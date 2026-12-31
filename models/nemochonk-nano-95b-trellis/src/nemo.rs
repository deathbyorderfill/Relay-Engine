//! NemoChonk Nano 95B-A7B (Mistral 5 Nano preview) on ferrite: v1 forward pass (kernels/nemo.cu).
//! 40 blocks = GDP or sparse-attention mixer + optional dense FFN / shortcut MoE, on 3 wide residual streams.
//! Maths: models/nemochonk-nano-95b/spec/*.md; checked block by block against the numpy reference (nemo-taps).
#![allow(dead_code)]
use crate::args;
use crate::cuda::{self, DBuf, Device, Func, Module, Stream};
use crate::fp::bf16_to_f32;
use crate::safetensors::View;
use crate::weights::Weights;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;
type R<T> = Result<T, Box<dyn std::error::Error>>;

pub const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
pub const D: usize = 3072;
pub const VOCAB: usize = 262144;
const GDP_U: usize = 18432;     // q 3072 | k 9216 | v 4608 | gate 1536
const GDP_C: usize = 16896;     // conv channels
const TOPK: usize = 2048;
const TC_MIN: usize = 32;
/// candidates per row kept by the screened head; a row with more falls back to the exact full head
const SCREEN_CAP: usize = 2048;
/// slack (in logits) added to the caller's cut for the FP8 screening error
const SCREEN_SLACK: f32 = 1.5;
const NATT: usize = 9;         // 8 trunk attention layers + the MTP head's
/// state snapshots per sequence for speculative verification (a linear verify pass has at most SNAP + 1 rows, a tree pass at most SNAP nodes)
pub const SNAP: usize = 15;
const S_BYTES: usize = 32 * 24 * 8192 * 4;
const T_BYTES: usize = 32 * 3 * GDP_C * 2;

fn env_usize(n: &str, d: usize) -> usize { std::env::var(n).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
fn env_bool(n: &str, d: bool) -> bool { std::env::var(n).map(|x| x != "0").unwrap_or(d) }
fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn bf16r(x: f32) -> f32 { bf16_to_f32(crate::fp::f32_to_bf16(x)) }

#[derive(Clone, Copy, PartialEq)]
enum Mix { Gdp(usize), Att(usize) }
#[derive(Clone, Copy, PartialEq)]
enum Ffn { None, Dense, Moe }
#[derive(Clone, Copy, Default)]
struct Port { read: [f32; 3], wr: [f32; 3], ret: [f32; 3], norm: u64 }
struct Gdp { wq: u64, wk: u64, wv: u64, wg: u64, wdecay: u64, wbeta: u64, wab: Option<u64>, cq: u64, ck: u64, cv: u64, onw: u64, wo: u64, alog: DBuf, dtb: DBuf }
struct Att { wq: u64, wk: u64, wv: u64, wo: u64, wqb: u64, iwk: u64, iwp: u64, knw: u64, knb: u64, qnw: u64, qnb: u64 }
struct Moe { sc: Port, gate: u64, bias: u64, down: u64, enorm: u64, up: u64, tab: DBuf, sw1: u64, sw2: u64, /* our own expert codes (NEMO_NQ): records of the 512 experts */ nq: Option<DBuf> }
struct MtpW { lin: u64, norm_e: u64, norm_h: u64, norm: u64, att_norm: u64, ffn_norm: u64, sc_norm: u64, moe: Moe }
struct Block { mix: Mix, ffn: Ffn, att_port: Port, ffn_port: Port, moe: Option<Moe>, dw1: u64, dw2: u64 }

/// One sequence's recurrent state: GDP conv tails + delta states, attention K/V/indexer-key caches.
pub struct Slot { tails: DBuf, s: DBuf, k: DBuf, v: DBuf, ik: DBuf, pub len: usize,
    /// save points in `ck`, ascending by length: each the recurrent (GDP) state after `len` tokens and the final hidden state
    /// of token len-1. The attention caches need no copy: the positions below a save point stay as they were.
    pub saves: Vec<Save>, ck: DBuf, snap_s: DBuf, snap_t: DBuf,
    /// which buffer holds what: place 0 = the live recurrent state, place t + 1 = the snapshot after row t of the last pass. Buffer 0 is
    /// `s`/`tails`, buffer j is number j - 1 of `snap_s`/`snap_t`. Accepting part of a pass swaps two places; nothing is copied.
    at: [u8; SNAP + 1],
    /// NEMO_SLOG: `s` is the state before the rows `pend` of the last verify pass; what they do to it stands in `log`, half `side` (nm_gdp_rec_log). `settle` brings it up to date.
    log: DBuf, side: usize, pend: Vec<usize> }
/// verify passes write down what each row does to the recurrent state (1.2 MB a row) instead of a copy of it (25 MB)
fn slog() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| env_bool("NEMO_SLOG", true)) }
const LOG_ROW: usize = 32 * 24 * 1600;
const LOG_HALF: usize = (SNAP + 1) * LOG_ROW;
impl Slot {
    fn log_at(&self, half: usize) -> u64 { self.log.ptr + (half * LOG_HALF) as u64 }
    fn pend_ids(&self) -> [i32; 17] { let mut a = [0i32; 17]; a[0] = self.pend.len() as i32; for (i, &p) in self.pend.iter().enumerate() { a[1 + i] = p as i32; } a }
    fn sp(&self, place: usize) -> u64 { if slog() { return self.s.ptr; } match self.at[place] as usize { 0 => self.s.ptr, j => self.snap_s.ptr + ((j - 1) * S_BYTES) as u64 } }
    fn tp(&self, place: usize) -> u64 { match self.at[place] as usize { 0 => self.tails.ptr, j => self.snap_t.ptr + ((j - 1) * T_BYTES) as u64 } }
}
/// `at`: place in the slot's `ck` buffer. `keep`: 0, or 1 = where another prompt went a different way, so a likely place to
/// return to, or 2 = the end of the instructions, which every new chat shares: never given up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Save { pub len: usize, at: usize, keep: u8 }
const CK_BYTES: usize = T_BYTES + S_BYTES + D * 2;
/// NEMO_SAVES: save points per slot (about 28 MB each)
fn max_saves() -> usize { env_usize("NEMO_SAVES", 16).max(1) }
/// Most save points one pass can leave behind.
pub const CUTS: usize = 10;
/// Which save point to give up when all are taken: the one whose neighbours are closest together for how far it lies from
/// the end, never the last (the end of the newest prompt). So the ones left are dense near the end and thin out before it:
/// whatever is changed, reading again costs in proportion to how far back the change is. `keep` 1 counts four times.
fn spare(v: &[Save]) -> usize {
    let end = v.last().map_or(0, |x| x.len);
    let worth = |i: usize| (v[i + 1].len - if i == 0 { 0 } else { v[i - 1].len }) as f64 / (end - v[i].len + 64) as f64 * match v[i].keep { 0 => 1.0, 1 => 4.0, _ => 1e9 };
    (0..v.len().saturating_sub(1)).min_by(|&a, &b| worth(a).partial_cmp(&worth(b)).unwrap()).unwrap_or(0)
}
/// Add a save point after `len` tokens to the list (lengths ascend; the same length again takes over its place).
fn add_save(v: &mut Vec<Save>, max: usize, len: usize, keep: u8) {
    let old = match v.last() { Some(x) if x.len == len => v.pop(), _ if v.len() >= max => { let k = spare(v); Some(v.remove(k)) } _ => None };
    let at = old.map(|x| x.at).unwrap_or_else(|| (0..max).find(|a| v.iter().all(|x| x.at != *a)).unwrap());
    let keep = keep.max(old.map_or(0, |x| if x.len == len { x.keep } else { 0 }));
    v.push(Save { len, at, keep });
}
#[derive(Clone, Copy, Debug)]
pub struct Row { pub slot: usize, pub tok: u32, pub pos: usize }

struct Bufs {
    r: DBuf, xmix: DBuf, xsc: DBuf, xffn: DBuf, xq: DBuf, u: DBuf, ab: DBuf, yc: DBuf, nn: DBuf, mo: DBuf, h1: DBuf, fo: DBuf, ro: DBuf,
    rl: DBuf, ids: DBuf, wts: DBuf, z: DBuf, ea: DBuf, eo: DBuf, xq8: DBuf, xs8: DBuf, nl: DBuf, nm: DBuf, nw: DBuf, nx: DBuf, ns: DBuf, ey: DBuf, eyn: DBuf,
    qin: DBuf, iq: DBuf, kw: DBuf, ikn: DBuf, ao: DBuf, sel: DBuf, score: DBuf, hfin: DBuf, logits: DBuf, amax: DBuf, prob: DBuf, cut: DBuf, cids: DBuf, ccnt: DBuf, clog: DBuf, ent: DBuf, est: DBuf, yb: DBuf, prs: DBuf, nexp: DBuf,
    tok: DBuf, rpos: DBuf, nk: DBuf, gfirst: DBuf, gcnt: DBuf, glast: DBuf, tails: DBuf, gstate: DBuf, kdst: DBuf, vdst: DBuf, ikdst: DBuf, kc: DBuf, vc: DBuf, ikc: DBuf,
    snaps: DBuf, snapt: DBuf, hm: DBuf, hs: DBuf, qc: DBuf, vt: DBuf, lg: DBuf, pb: DBuf, mask: DBuf, sdot: DBuf, t1: DBuf, t2: DBuf, mc: DBuf, r0: DBuf, r1: DBuf,
    lgs: DBuf, pnd: DBuf, tpar: DBuf, tbase: DBuf, tmask: DBuf, top4_id: DBuf, top4_p: DBuf,
}

pub struct Nemo {
    /// tensor-core GEMMs (kernels/tcg.cu) for passes of >= TC_MIN rows; smaller passes use the row-shape-invariant nm_gemm
    tc: Option<crate::tc::Tc>, skp: DBuf, tc_small: bool,
    /// side stream for the shared expert of MoE blocks on decode passes (runs beside the routed experts; NEMO_OVERLAP),
    /// with its own split-K scratch; `side` selects it for launches
    s2: Stream, skp2: DBuf, side: std::cell::Cell<bool>, ev_fork: cuda::Event, ev_join: cuda::Event, overlap: bool,
    /// NEMO_OVERLAP2: decode passes start the routed experts (which read only the pre-mixer state) on the side stream at the
    /// top of each MoE block, so they run alongside the mixer; the shared expert then runs on the main stream
    overlap2: bool,
    /// FP8 byte copies (codes, scale bytes) of the snapped MXFP8 weights, keyed by the bf16 weight pointer (decode-sized passes)
    mx8: HashMap<u64, (u64, u64)>, _mx8_bufs: Vec<DBuf>,
    /// FP8 copy of the output head (codes, scales) for the screening pass; (0, 0) = no screening
    head8: (u64, u64),
    /// NEMO_HEAD4: NVFP4 copy of the output head (codes, scales, global scale) for screening and drafting; slack in logits
    head4: Option<(DBuf, DBuf, f32)>, slack4: f32,
    /// NEMO_HEAD2: 2-bit (Q2G32) copy of the output head (227 MB, ~1.0 ms) for greedy screening (falls back to head4 on overflow)
    head2: Option<(DBuf, DBuf, f32)>, slack2: f32,
    /// NEMO_TRUNK4: NVFP4 copies (codes, scales, power-of-two global scale) of the big trunk matrices, keyed by the bf16 weight
    /// pointer; the bf16 weight itself holds the same values (dequantized in place) for large passes
    fp4: HashMap<u64, (u64, u64, f32)>, _fp4_bufs: Vec<DBuf>,
    /// NVFP4 candidates (bf16 pointer -> name, n, k), and the GPTQ capture (nemo-capture): key weight -> (H = X^T X, k, rows),
    /// other weights fed the same input -> key
    t4: HashMap<u64, (String, usize, usize)>, cap: std::cell::RefCell<Option<HashMap<u64, (DBuf, usize, u64)>>>,
    cap_alias: std::cell::RefCell<HashMap<u64, u64>>, in_gemms: std::cell::Cell<bool>,
    body: Option<super::nemo_fq::Body>,
    _dev: Device, pub s: Stream, _m: Module, f: HashMap<&'static str, Func>, w: Weights,
    /// name of the expert weights under trial (nemo-kl), empty = the loaded ones
    trial: std::cell::RefCell<String>,
    blocks: Vec<Block>, gdp: Vec<Gdp>, att: Vec<Att>, mtp: Option<MtpW>,
    emb: u64, out_w: u64, readout: Port, full: bool,
    pub slots: Vec<Slot>, b: Bufs, pub mmax: usize, pub maxpos: usize, pub lmax: usize,
    /// rows per attention cache layer (maxpos + slack so GEMMs over the cache can read whole 128-key tiles)
    cpos: usize,
    /// CUDA graphs of the decode-sized passes, keyed by (rows, groups, snapshots, sparse rows, tree); MTP passes by (rows, sparse, tree)
    graphs: std::cell::RefCell<HashMap<(usize, usize, bool, bool, bool), cuda::Graph>>, mtp_graphs: std::cell::RefCell<HashMap<(usize, bool, bool), cuda::Graph>>, graphs_on: bool,
    tree_on: std::cell::Cell<bool>,
    /// set per pass: (slot, first position) when all rows belong to one sequence
    pass: std::cell::Cell<Option<(usize, usize)>>,
    /// longest context the dense (GEMM) attention handles; longer contexts gather their 2048 keys per row
    dense_ctx: usize,
    /// the MTP drafts are picked among a part of the vocabulary only (the head pass is bandwidth-bound; drafts need not be exact): the first
    /// `draft_vocab` ids, which cover many languages evenly, or the tokens of `draft_head` (rows gathered from head4: codes, scales, token
    /// ids), the most frequent ones in English text and code. The engine picks per pass by what the requests have used lately.
    pub draft_vocab: usize, draft_head: Option<(DBuf, DBuf, Vec<u32>)>, pub frequent: Vec<bool>,
    /// NEMO_FUSE (default on): fused decode kernels (route2, read2+snap, act_q8, combine_norm, gemv768)
    fuse: bool,
    expert_a8: bool, expert_a8_2: bool, trunk_q8: bool, kv8: bool, sparse_w2: bool,
    /// debug: after each block, R of every row is appended here when enabled
    pub taps: std::cell::RefCell<Option<Vec<Vec<f32>>>>,
    /// pinned staging buffer for small-M async HtoD metadata uploads (avoids per-step host alloc + sync memcpy)
    stage: std::cell::RefCell<cuda::Pinned>,
    /// NEMO_PROF=1: wall time per stage (the stream is synced at every mark, so only use it for profiling)
    prof: Option<std::cell::RefCell<(Instant, Vec<(&'static str, f64)>)>>,
    kprof: Option<std::cell::RefCell<Vec<(String, cuda::Event, cuda::Event)>>>,
    /// with NEMO_KPROF: (MoE layers, distinct experts used) since the last kprof_take
    kexp: std::cell::Cell<(u64, u64)>,
    /// NEMO_VISION (default on when vision weights exist; disable with --no-vision or NEMO_VISION=0): Pixtral 30-layer ViT
    vision: Option<crate::nemo_vision::NemoVision>,
    img_ovr_src: DBuf,
    img_ovr_dst: DBuf,
    /// long prompts: sampled index keys, then per row the cut, the list length, and the count of rows that did not fit
    lst: DBuf, lst_off: [u64; 3],
    img_ovr: std::cell::Cell<Option<(u64, usize)>>,
    /// NEMO_PF: prefill kernels in use (PF_* bits; 0 = the older ones)
    // g4_min: decode passes of at least this many (and < 32) rows use the long-run multiply, which is faster there but rounds differently from
    // the 1-4 row kernels. g4_mode 1 (default): only when two or more sequences share the pass, so a request that runs alone does not depend
    // on how many rows a pass has; 0: never; 2: always. The MTP head may always use it: drafts do not change the output.
    /// save points the next pass writes on its way (row of the pass, place in the slot's `ck`), and their lists on the GPU
    cuts: Vec<(usize, usize)>, cutr: DBuf, cutd: DBuf,
    pf: usize, dk: usize, g4_min: usize, g4_mode: usize, g4_on: std::cell::Cell<bool>, px_min: usize, ovl_pf: bool, skip_max: i32, _mpf: Module, _mnq: Module, _nq_bufs: Vec<DBuf>,
    /// nemo-decbench: kernels left out of the pass (their cost = the wall time saved; results are then meaningless)
    skip: std::cell::RefCell<Vec<String>>,
    /// the MTP pass in progress only writes the attention cache
    cache_only: std::cell::Cell<bool>,
}

/// kernels/nemo_pf.cu: name, dynamic shared memory
/// entries of one row's key list in kernels/nemo_tr_pf.cu (LCAP)
const LIST_CAP: usize = 5120;
const PF_KERNELS: &[(&str, i32)] = &[("np_tiles", 0), ("np_fill", 0), ("np_e1", 128 * 144 + 64 * 288 + 128 * 8 + 64 * 8), ("np_e2", 4 * (128 * 64 + 512 + 64 * 144 + 512 + 256) + 128 * 144 + 512 + 512), ("np_mask", 0), ("np_rec", 0), ("np_rec1", 0), ("np_rec_norm", 0),
    ("np_score", 2 * 128 * 272), ("np_score_cut", 2 * 64 * 272 + 32768 + 3072), ("np_pick", 0), ("np_cut", 0), ("np_topk_list", 4 * LIST_CAP as i32 + 65536), ("np_topk", 0), ("np_attn", 16 * 4112 + 256 * 80 + 128), ("np_t4", 2 * 128 * (80 + 272)), ("nd_g4_c1", 0), ("nd_g4_c2", 0), ("nd_g4_c3", 0), ("nd_g4_c4", 0), ("nd_e2", 0)];
/// NEMO_DK bits: decode-pass kernels: trunk products in one long-run launch, stage-2 experts with many reads in flight, copy + snap in one
/// length of a row of scores: nm_topk2 reads them 4 at a time, so every row has to start on 16 bytes
fn score_ld(maxpos: usize) -> usize { (maxpos + 3) & !3 }
/// kernels/nemo_nq.cu: name, dynamic shared memory
const NQ_KERNELS: &[(&str, i32)] = &[("nq_x", 0), ("nq_e1_1", 82 << 10), ("nq_e1_2", 90 << 10), ("nq_e1_4", 68 << 10), ("nq_e1_8", 99 << 10), ("nq_tiles", 0), ("nq_p1", 99 << 10), ("nq_p2", 97 << 10), ("nq_tiles2", 0), ("nq_p1b", 99 << 10), ("nq_p2b", 99 << 10), ("nq_comb", 0), ("nq_e2", 62 << 10), ("nq_e2_c2", 44 << 10), ("nq_e2_s3", 38 << 10), ("nq_list", 27 << 10), ("nq_e2p", 98 << 10)];
const DK_G4: usize = 1; const DK_E2: usize = 2; const DK_Q8: usize = 4;
/// NEMO_PF bits: the prefill kernels of nemo_pf.cu for passes of >= TC_MIN rows
const PF_MOE: usize = 1; const PF_REC: usize = 2; const PF_ATT: usize = 4; const PF_MTP: usize = 8; const PF_GEMM: usize = 16; const PF_T4: usize = 32; const PF_X: usize = 64;
const KERNELS: &[&str] = &["nm_embed", "nm_embed_override", "nm_norm", "nm_read", "nm_write", "nm_add", "nm_q8", "nm_q8o", "nm_q8w", "nm_gemm", "nm_act", "nm_route", "nm_exp1", "nm_exp2",
    "nm_combine", "nm_gdp_conv", "nm_gdp_conv_fused", "nm_gdp_tail", "nm_gdp_rec", "nm_layernorm", "nm_put", "nm_attn", "nm_idx_score", "nm_topk", "nm_topk2", "nm_cat", "nm_argmax", "nm_gdp_tail_snap", "nm_argmax_p", "nm_xexp1", "nm_xexp2", "nm_enc8", "nm_wscale", "nm_screen", "nm_rescore", "nm_compact", "nm_transpose", "nm_idx_combine", "nm_selmask", "nm_softmax_mask", "nm_group", "nm_dexp1", "nm_dexp2", "nm_dx1", "nm_dx2", "nm_dx2_sp", "nm_dx2_sp4", "nm_tr_w2_to_tmp", "nm_tr_w2_copyback", "nm_dx1_r2", "nm_dx1_r1", "nm_route2", "nm_read2", "nm_act_q8", "nm_combine_norm", "nm_gemv768", "nm_gemv768_fp8", "nm_gdp_rec8", "nm_write_read", "nm_dx1_l4", "nm_dx1_l2", "nm_dx1c", "nm_dx1c8", "nm_group2", "nm_gdp_rec9", "nm_deq4", "nm_syrk",
    "nm_gdp_conv_tree", "nm_gdp_rec_tree", "nm_attn_tree", "nm_idx_score_tree", "nm_gdp_rec_log", "nm_gdp_settle", "nm_kv_compact", "nm_top4_p"];

/// from this context on, prompt rows pick their 2048 keys from short lists (NEMO_CUT_FROM; huge = never)
fn cut_from() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_CUT_FROM", 12288)) }
fn env_att_dense() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| env_bool("NEMO_ATT_DENSE", true)) }
fn mem_available_gib() -> f64 {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable")).and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse::<f64>().ok())))
        .map(|kb| kb / 1048576.0).unwrap_or(0.0)
}

impl Nemo {
    /// `nslot` sequences of up to `maxpos` tokens, passes of up to `mmax` rows.
    pub fn load(dir: &str, nslot: usize, maxpos: usize, mmax: usize) -> R<Nemo> {
        let t0 = Instant::now();
        let dev = Device::open(0)?;
        // every nemo kernel starts with PDL_ENTRY (kernels/pdl.h), so programmatic dependent launch is safe; NEMO_PDL=0 turns it off
        cuda::set_pdl_paused(!env_bool("NEMO_PDL", false));      // measured slower with CUDA graphs on (2026-12-18)
        let v = View::open(&PathBuf::from(dir))?;
        let nblk = env_usize("NEMO_BLOCKS", 40);
        // blocks from the pattern
        let pat: Vec<char> = PATTERN.chars().collect();
        let mut spec = vec![];     // (mixer sublayer, is_att, ffn kind, ffn tensor sublayer)
        let mut i = 0;
        while i < pat.len() {
            let is_att = pat[i] == '*';
            let (mut ffn, mut fi) = (Ffn::None, i);
            if i + 1 < pat.len() && (pat[i + 1] == '-' || pat[i + 1] == 'E') {
                if pat[i + 1] == '-' { ffn = Ffn::Dense; fi = i + 1; } else { ffn = Ffn::Moe; }
                spec.push((i, is_att, ffn, fi)); i += 2;
            } else { spec.push((i, is_att, ffn, fi)); i += 1; }
        }
        assert_eq!(spec.len(), 40);
        let full = nblk >= 40;
        spec.truncate(nblk);
        let want_mtp = full && env_bool("NEMO_MTP", true);
        let want_vision = full && env_bool("NEMO_VISION", true) && v.info("vision_encoder.patch_conv.weight").is_some();
        let last_sub = spec.last().map(|s| s.0.max(s.3)).unwrap_or(0);
        // NEMO_NQ=<dir>: layers with a file <dir>/<layer>.nq take their experts and the latent projections around them from it
        let nqd = std::env::var("NEMO_NQ").ok();
        let nqf = |l: &str| nqd.as_ref().map(|d| PathBuf::from(d).join(format!("{l}.nq"))).filter(|p| p.exists());
        let nq_layers: std::collections::HashSet<String> = spec.iter().map(|s| s.0.to_string()).filter(|l| nqf(l).is_some()).collect();
        // NEMO_BODY=<dir>: the matrices of the main body with a file there come from it, in trellis codes
        let body_dir = std::env::var("NEMO_BODY").ok();
        let mut body_names: Vec<String> = body_dir.as_ref().and_then(|d| std::fs::read_dir(d).ok()).into_iter().flatten().filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix(".bq").map(String::from))
            .filter(|n| n.starts_with("layers.") && n.ends_with(".weight") && !n.contains(".w_ab.") && n[7..].split('.').next().unwrap().parse::<usize>().map_or(false, |l| l <= last_sub)).collect();
        // w_ab = w_decay and w_beta of a state layer as one matrix of 96 outputs (no tensor of its own in the checkpoint)
        let abs: Vec<String> = body_names.iter().filter_map(|n| n.strip_suffix(".wq.weight").map(|a| format!("{a}.w_ab.weight"))).filter(|n| PathBuf::from(body_dir.as_ref().unwrap()).join(format!("{n}.bq")).exists()).collect(); body_names.extend(abs);
        // the products of one input in the order of their codes, so that equal codes share a launch
        let code_of = |n: &str| -> u32 { use std::io::Read; let mut h = [0u8; 16]; std::fs::File::open(format!("{}/{n}.bq", body_dir.as_ref().unwrap())).and_then(|mut f| f.read_exact(&mut h)).map(|_| u32::from_le_bytes(h[12..16].try_into().unwrap())).unwrap_or(0) };
        body_names.sort_by_cached_key(|n| { let l: usize = n[7..].split('.').next().unwrap().parse().unwrap(); let k = [".wq.", ".wk.", ".wv.", ".wo_gate.", ".w_ab.", ".wo.", "w1.", "w2."].iter().position(|x| n.contains(x)).unwrap_or(9); (l, k > 4, if k <= 4 { code_of(n) } else { 0 }, k) });
        let in_body: std::collections::HashSet<String> = body_names.iter().flat_map(|n| [n.clone(), format!("{}.qscale_weight", n.strip_suffix(".weight").unwrap())]).collect();
        let want = |n: &str| {
            if in_body.contains(n) { return false; }
            if n.contains(".experts.") && n.strip_prefix("layers.").map_or(false, |r| nq_layers.contains(r.split('.').next().unwrap())) { return false; }
            if let Some(r) = n.strip_prefix("layers.") { return r.split('.').next().unwrap().parse::<usize>().unwrap() <= last_sub; }
            if n.starts_with("tok_embeddings.") { return true; }
            if want_vision && crate::nemo_vision::NemoVision::is_vision_tensor(n) { return true; }
            full && (n.starts_with("output.") || n.starts_with("norm.") || n.starts_with("wide_residual_readout.") || (want_mtp && n.starts_with("mtp_")))
        };
        let need: usize = v.tensors.iter().filter(|t| want(&t.name)).map(|t| t.nbytes).sum::<usize>() + nq_layers.iter().map(|l| std::fs::metadata(nqf(l).unwrap()).map(|m| m.len() as usize).unwrap_or(0)).sum::<usize>()
            + body_names.iter().map(|n| std::fs::metadata(format!("{}/{n}.bq", body_dir.as_ref().unwrap())).map(|m| m.len() as usize).unwrap_or(0)).sum::<usize>();
        let state = nslot * ((1 + SNAP) * T_BYTES + if slog() { S_BYTES + 2 * LOG_HALF } else { (1 + SNAP) * S_BYTES } + max_saves() * CK_BYTES + NATT * maxpos * (512 + 512 + 256));
        let avail = mem_available_gib();
        let need_gib = (need + state) as f64 / 1073741824.0 + 4.0;
        eprintln!("nemo: weights {:.1} GiB + state {:.1} GiB (+4 margin); MemAvailable {:.1} GiB", need as f64 / 1073741824.0, state as f64 / 1073741824.0, avail);
        if need_gib > avail { return Err(format!("refusing to load: needs {need_gib:.1} GiB, only {avail:.1} GiB available").into()); }
        let mut w = Weights::load(&v, &want, true, true)?;
        let mut nq: HashMap<String, (DBuf, DBuf)> = HashMap::new();
        for l in &nq_layers {
            use std::io::Read;
            const H: usize = 4096; const LAT: usize = 768 * D * 2;
            let p = nqf(l).unwrap(); let n = std::fs::metadata(&p)?.len() as usize;
            if n < H + 2 * LAT { return Err(format!("{}: too short", p.display()).into()); }
            let mut fl = std::fs::File::open(&p)?; let mut hd = vec![0u8; H + 2 * LAT]; fl.read_exact(&mut hd)?;
            unsafe {
                cuda::htod_raw(w.ptr(&format!("layers.{l}.routed_expert_down_proj.weight")), hd[H..].as_ptr(), LAT)?;
                cuda::htod_raw(w.ptr(&format!("layers.{l}.routed_expert_up_proj.weight")), hd[H + LAT..].as_ptr(), LAT)?;
                let one = vec![0x3F80u16; 768]; cuda::htod_raw(w.ptr(&format!("layers.{l}.routed_expert_norm.weight")), one.as_ptr() as *const u8, 1536)?;     // its gain is folded into the up projection
            }
            let rec = DBuf::new(n - H - 2 * LAT)?; let (mut at, mut buf) = (0usize, vec![0u8; 64 << 20]);
            while at < rec.bytes { let k = buf.len().min(rec.bytes - at); fl.read_exact(&mut buf[..k])?; rec.upload_at(at, &buf[..k])?; at += k; }
            cuda::ctx_sync()?;
            let tab: Vec<u64> = hd[..H].chunks_exact(8).map(|c| rec.ptr + u64::from_le_bytes(c.try_into().unwrap())).collect();
            if tab.iter().any(|&t| t + 18432 > rec.ptr + rec.bytes as u64) { return Err(format!("{}: bad record table", p.display()).into()); }
            nq.insert(l.clone(), (DBuf::from_slice(&tab)?, rec));
        }
        if !nq.is_empty() { eprintln!("nemo: NEMO_NQ: {} layers with our own expert codes ({:.2} GB)", nq.len(), nq.values().map(|x| x.1.bytes).sum::<usize>() as f64 / 1e9); }
        let s = Stream::new()?;
        let body = if body_names.is_empty() { None } else {
            let b = super::nemo_fq::Body::load(body_dir.as_ref().unwrap(), &body_names, mmax, &s)?;
            for n in body_names.iter().filter(|n| !n.contains(".w_ab.")) { let l = &b.mats[&b.names[n]];
                // the published folder leaves out the tensors that these files replace
                let i = v.info(n).cloned().unwrap_or_else(|| crate::safetensors::TensorInfo { name: n.clone(), dtype: crate::safetensors::DType::BF16, shape: vec![l.n, l.k], file: 0, offset: 0, nbytes: 0 }); if i.shape != [l.n, l.k] { return Err(format!("{n}.bq: wrong shape").into()); } w.map.insert(n.clone(), crate::weights::DTensor { ptr: b.names[n], info: i }); }
            eprintln!("nemo: NEMO_BODY: {} matrices of the main body in trellis codes ({:.2} GB)", body_names.len(), b.bytes as f64 / 1e9); Some(b) };
        let m = Module::load(cuda::cubin("nemo_tr"))?;
        let mut f = HashMap::new();
        for k in KERNELS { f.insert(*k, m.func(k)?); }
        let mpf = Module::load(cuda::cubin("nemo_tr_pf"))?;
        for (k, sm) in PF_KERNELS { let fx = mpf.func(k)?; if *sm > 0 { fx.set_max_dyn_smem(*sm)?; } f.insert(*k, fx); }
        let mnq = Module::load(cuda::cubin("nemo_nq"))?;
        for (k, sm) in NQ_KERNELS { let fx = mnq.func(k)?; if *sm > 0 { fx.set_max_dyn_smem(*sm)?; } f.insert(*k, fx); }
        let host = |name: &str| -> R<Vec<f32>> {
            let b = v.bytes(name).ok_or_else(|| format!("missing tensor {name}"))?;
            Ok(b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
        };
        // the big trunk matrices that NEMO_TRUNK4 stores in NVFP4 (and nemo-capture calibrates): name, bf16 pointer, n, k
        let skip4 = std::env::var("NEMO_TRUNK4_SKIP").unwrap_or_default();
        let t4list: Vec<(String, u64, usize, usize)> = {
            let gdp = ["attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight", "attention.wo_gate.weight"];
            let cls = |n: &str| -> Option<&'static str> {
                if n.ends_with("shared_experts.w1.weight") || n.ends_with("shared_experts.w2.weight") { Some("shared") }
                else if n.ends_with("ffn.ffn.w1.weight") || n.ends_with("ffn.ffn.w2.weight") { Some("dense") }
                else if gdp.iter().any(|x| n.ends_with(x)) { Some(if v.info(&format!("{}.qscale_weight", n.strip_suffix(".weight").unwrap())).is_some() { "att" } else { "gdp" }) }
                else { None }
            };
            v.tensors.iter().filter(|t| t.name.starts_with("layers.") && want(&t.name) && t.shape.len() == 2 && t.shape[0] >= 384 && t.shape[1] % 512 == 0)
                .filter_map(|t| cls(&t.name).filter(|c| !skip4.split(',').any(|x| x == *c)).map(|_| (t.name.clone(), w.ptr(&t.name), t.shape[0], t.shape[1]))).collect()
        };
        // NEMO_TRUNK4 (lossy, gated): those matrices in NVFP4. NEMO_TRUNK4_GPTQ=<dir>: GPTQ-calibrated codes from
        // tools/gptq4.py (<name>.q4codes / .q4scales / .q4g); otherwise round-to-nearest from the original bf16 values
        let (mut fp4, mut fp4_bufs) = (HashMap::new(), vec![]);
        if env_bool("NEMO_TRUNK4", false) {
            let gv = match std::env::var("NEMO_TRUNK4_GPTQ") { Ok(d) => Some(crate::safetensors::View::open(std::path::Path::new(&d))?), Err(_) => None };
            let (mut nq, mut ng, mut bytes) = (0usize, 0usize, 0usize);
            for (name, wp, n, k) in &t4list {
                let (wp, n, k) = (*wp, *n, *k);
                let pre = gv.as_ref().and_then(|g| Some((g.bytes(&format!("{name}.q4codes"))?, g.bytes(&format!("{name}.q4scales"))?, g.f32_scalar(&format!("{name}.q4g"))?)));
                let (codes, scales, g) = match pre {
                    Some((c, sc, g)) => {
                        if c.len() != n * k / 2 || sc.len() != n * k / 16 { return Err(format!("{name}: GPTQ overlay has the wrong size").into()); }
                        ng += 1; (DBuf::from_slice(c)?, DBuf::from_slice(sc)?, g)
                    }
                    None => {
                        let am = crate::tc::amax4(wp, 0, n, k, 1, &s)?[0];
                        let g = if am > 0.0 { 2f32.powi((am / (6.0 * 448.0)).log2().ceil() as i32) } else { 1.0 };
                        let (c, sc, _) = crate::tc::requant4_g(wp, 0, n, k, 1, vec![g], &s)?;
                        (c, sc, g)
                    }
                };
                let (cp, sp, k_) = (codes.ptr, scales.ptr, k as i32);
                unsafe { f["nm_deq4"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![cp, sp, g, wp, k_])?; }
                fp4.insert(wp, (cp, sp, g)); bytes += codes.bytes + scales.bytes; fp4_bufs.push(codes); fp4_bufs.push(scales);
                nq += 1;
            }
            s.sync()?;
            eprintln!("nemo: NEMO_TRUNK4: {nq} trunk matrices in NVFP4 ({:.2} GB, {ng} GPTQ-calibrated){}", bytes as f64 / 1e9, if skip4.is_empty() { String::new() } else { format!(", skipping {skip4}") });
        }
        // NEMO_MTP4 (default on): quantize the 5 big MTP trunk matrices to NVFP4 (MTP only proposes drafts, verified exactly by backbone)
        if want_mtp && env_bool("NEMO_MTP4", true) {
            let mtp_names = ["mtp_linear.weight", "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wo.weight",
                "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight"];
            let mut nq = 0usize;
            for name in mtp_names {
                if let Some(wt) = w.get(name) {
                    let (wp, n, k) = (wt.ptr, wt.info.shape[0], wt.info.shape[1]);
                    let am = crate::tc::amax4(wp, 0, n, k, 1, &s)?[0];
                    let g = if am > 0.0 { 2f32.powi((am / (6.0 * 448.0)).log2().ceil() as i32) } else { 1.0 };
                    let (codes, scales, _) = crate::tc::requant4_g(wp, 0, n, k, 1, vec![g], &s)?;
                    let (cp, sp, k_) = (codes.ptr, scales.ptr, k as i32);
                    unsafe { f["nm_deq4"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![cp, sp, g, wp, k_])?; }
                    fp4.insert(wp, (cp, sp, g)); fp4_bufs.push(codes); fp4_bufs.push(scales);
                    nq += 1;
                }
            }
            s.sync()?;
            if nq > 0 { eprintln!("nemo: NEMO_MTP4: {nq} MTP trunk matrices in NVFP4"); }
        }
        let trunk_q8 = env_bool("NEMO_TRUNK_Q8", true);
        // snap the MXFP8 trunk weights onto the FP8 grid (stored values are unrounded)
        let (mut mx8, mut mx8_bufs) = (HashMap::new(), vec![]);
        let want_codes = env_bool("NEMO_MX8_CODES", true);
        if trunk_q8 {
            let mut n8 = 0usize;
            for t in v.tensors.iter().filter(|t| t.name.ends_with(".qscale_weight") && want(&t.name)) {
                let base = format!("{}.weight", t.name.strip_suffix(".qscale_weight").unwrap());
                let wt = w.get(&base).ok_or_else(|| format!("{base} missing"))?;
                if fp4.contains_key(&wt.ptr) { continue; }
                let (n, k) = (wt.info.shape[0], wt.info.shape[1]);
                let (wp, qp, k_) = (wt.ptr, w.ptr(&t.name), k as i32);
                unsafe { f["nm_q8w"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![wp, qp, k_])?; }
                if want_codes && n >= 384 && k % 512 == 0 {
                    let (c, sc) = (DBuf::new(n * k)?, DBuf::new(n * k / 32)?);
                    let (cp, sp) = (c.ptr, sc.ptr);
                    unsafe { f["nm_enc8"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![wp, qp, k_, cp, sp])?; }
                    mx8.insert(wp, (cp, sp)); mx8_bufs.push(c); mx8_bufs.push(sc);
                }
                n8 += 1;
            }
            s.sync()?;
            eprintln!("nemo: {n8} MXFP8 weight tensors snapped to FP8");
        }
        // FP8 byte copy from a bf16 [n][k] weight with its own power-of-two block scales; `snap` also rounds the bf16 original
        // in place so large passes (bf16 tensor-core GEMM) and small passes (FP8 streaming GEMV) use the same values
        let fp8_copy = |wp: u64, n: usize, k: usize, snap: bool, mx8: &mut HashMap<u64, (u64, u64)>, bufs: &mut Vec<DBuf>| -> R<()> {
            let (qs, c, sc) = (DBuf::new(n * k / 32 * 4)?, DBuf::new(n * k)?, DBuf::new(n * k / 32)?);
            let (qp, cp, sp, k_) = (qs.ptr, c.ptr, sc.ptr, k as i32);
            unsafe {
                f["nm_wscale"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![wp, k_, qp])?;
                if snap { f["nm_q8w"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![wp, qp, k_])?; }
                f["nm_enc8"].launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![wp, qp, k_, cp, sp])?;
            }
            s.sync()?;
            mx8.insert(wp, (cp, sp)); bufs.push(c); bufs.push(sc);
            Ok(())
        };
        // NEMO_GDP_FP8 (default on; =0 keeps them BF16 like the reference): GDP projections as FP8 weights with bf16 activations.
        // Lossy, gated 2026-12-17: GSM8K-200 194/200 both ways with identical per-problem outcomes, loss change within noise.
        let gdp_fp8 = env_bool("NEMO_GDP_FP8", true);
        if gdp_fp8 {
            let mut ng = 0;
            for t in v.tensors.iter().filter(|t| want(&t.name) && t.name.starts_with("layers.")
                && ["attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo_gate.weight", "attention.wo.weight"].iter().any(|x| t.name.ends_with(x))
                && v.info(&format!("{}.qscale_weight", t.name.strip_suffix(".weight").unwrap())).is_none()) {
                if fp4.contains_key(&w.ptr(&t.name)) { continue; }
                fp8_copy(w.ptr(&t.name), t.shape[0], t.shape[1], true, &mut mx8, &mut mx8_bufs)?;
                ng += 1;
            }
            eprintln!("nemo: NEMO_GDP_FP8: {ng} GDP projection tensors in FP8 (block-32 power-of-two scales)");
        }
        // NEMO_LATENT_FP8 (default on): MoE latent down_proj (768x3072) and up_proj (3072x768) in FP8 (saves ~132 MB/pass)
        if env_bool("NEMO_LATENT_FP8", true) {
            let mut nl = 0;
            for t in v.tensors.iter().filter(|t| want(&t.name)
                && (t.name.ends_with("routed_expert_down_proj.weight") || t.name.ends_with("routed_expert_up_proj.weight"))) {
                let wp = w.ptr(&t.name);
                if fp4.contains_key(&wp) || mx8.contains_key(&wp) { continue; }
                fp8_copy(wp, t.shape[0], t.shape[1], true, &mut mx8, &mut mx8_bufs)?;
                nl += 1;
            }
            if nl > 0 { eprintln!("nemo: NEMO_LATENT_FP8: {nl} latent projection tensors in FP8"); }
        }
        // NEMO_GATE_FP8 (default on, gated 2026-12-19: mix1500 NLL 2.01444 vs 2.01527 baseline, top-1 61.51%):
        // MoE router gate (512x3072) in FP8 (saves ~44 MB/pass)
        if env_bool("NEMO_GATE_FP8", true) {
            let mut ngt = 0;
            for t in v.tensors.iter().filter(|t| want(&t.name) && t.name.starts_with("layers.") && t.name.ends_with(".gate.weight")) {
                let wp = w.ptr(&t.name);
                if fp4.contains_key(&wp) || mx8.contains_key(&wp) { continue; }
                fp8_copy(wp, t.shape[0], t.shape[1], true, &mut mx8, &mut mx8_bufs)?;
                ngt += 1;
            }
            if ngt > 0 { eprintln!("nemo: NEMO_GATE_FP8: {ngt} router gate tensors in FP8"); }
        }
        // MTP gate + down_proj in FP8 when NEMO_MTP4 is on (draft-only, exact verification)
        if want_mtp && env_bool("NEMO_MTP4", true) {
            for name in ["mtp_layers.0.gate.weight", "mtp_layers.0.routed_expert_down_proj.weight"] {
                if let Some(wt) = w.get(name) {
                    if !fp4.contains_key(&wt.ptr) && !mx8.contains_key(&wt.ptr) {
                        fp8_copy(wt.ptr, wt.info.shape[0], wt.info.shape[1], true, &mut mx8, &mut mx8_bufs)?;
                    }
                }
            }
        }
        // FP8 copy of the output head for the screening pass (skipped when NEMO_HEAD4 is on, saving 830 MB)
        let head_screen = full && env_bool("NEMO_HEAD_SCREEN", true);
        let want_head4 = head_screen && env_bool("NEMO_HEAD4", true);
        let mut head8 = (0u64, 0u64);
        if head_screen && (!want_head4 || env_bool("NEMO_HEAD8_KEEP", false)) {
            let mut hm = HashMap::new();
            fp8_copy(w.ptr("output.weight"), VOCAB, D, false, &mut hm, &mut mx8_bufs)?;
            head8 = hm[&w.ptr("output.weight")];
        }
        let port = |pfx: &str, norm: &str| -> R<Port> {
            let mut p = Port::default();
            let r = host(&format!("{pfx}.reader.read_logit"))?;
            for i in 0..3 { p.read[i] = bf16r(sig(r[i])); }
            if v.info(&format!("{pfx}.writer.write_logit")).is_some() {
                let (wl, rl) = (host(&format!("{pfx}.writer.write_logit"))?, host(&format!("{pfx}.writer.discount.retention_logit"))?);
                for i in 0..3 { p.wr[i] = 2.0 * sig(wl[i]); p.ret[i] = 1.0 - 0.1 * sig(-rl[i]); }
            }
            p.norm = w.ptr(norm);
            Ok(p)
        };
        let (mut blocks, mut gdp, mut att) = (vec![], vec![], vec![]);
        let mut nq_bufs: Vec<DBuf> = vec![];
        for &(mi, is_att, ffn, fi) in &spec {
            let a = format!("layers.{mi}.attention");
            let p = |n: &str| w.ptr(&format!("{a}.{n}"));
            let mix = if is_att {
                att.push(Att { wq: p("wq.weight"), wk: p("wk.weight"), wv: p("wv.weight"), wo: p("wo.weight"), wqb: p("indexer.wq_b.weight"),
                    iwk: p("indexer.wk.weight"), iwp: p("indexer.weights_proj.weight"), knw: p("indexer.k_norm.weight"), knb: p("indexer.k_norm.bias"),
                    qnw: p("indexer.q_input_norm.weight"), qnb: p("indexer.q_input_norm.bias") });
                Mix::Att(att.len() - 1)
            } else {
                gdp.push(Gdp { wq: p("wq.weight"), wk: p("wk.weight"), wv: p("wv.weight"), wg: p("wo_gate.weight"), wdecay: p("w_decay.weight"), wbeta: p("w_beta.weight"), wab: body.as_ref().and_then(|b| b.names.get(&format!("{a}.w_ab.weight")).copied()),
                    cq: p("q_conv1d.weight"), ck: p("k_conv1d.weight"), cv: p("v_conv1d.weight"), onw: p("o_norm.weight"), wo: p("wo.weight"),
                    alog: DBuf::from_slice(&host(&format!("{a}.decay.A_log"))?)?, dtb: DBuf::from_slice(&host(&format!("{a}.decay.dt_bias"))?)? });
                Mix::Gdp(gdp.len() - 1)
            };
            let att_port = port(&format!("layers.{mi}.attention_connection"), &format!("layers.{mi}.attention_norm.weight"))?;
            let ffn_port = if ffn == Ffn::None { Port::default() } else { port(&format!("layers.{fi}.ffn_connection"), &format!("layers.{fi}.ffn_norm.weight"))? };
            let (mut dw1, mut dw2) = (0, 0);
            if ffn == Ffn::Dense { dw1 = w.ptr(&format!("layers.{fi}.ffn.ffn.w1.weight")); dw2 = w.ptr(&format!("layers.{fi}.ffn.ffn.w2.weight")); }
            let moe = if ffn == Ffn::Moe {
                let l = format!("layers.{mi}");
                let mut sc = Port::default();
                let r = host(&format!("{l}.shortcut_moe_reader.read_logit"))?;
                for i in 0..3 { sc.read[i] = bf16r(sig(r[i])); }
                sc.norm = w.ptr(&format!("{l}.shortcut_moe_pre_norm.weight"));
                let mut tab = vec![0u64; 512 * 4];
                let own = nq.remove(&mi.to_string());
                if own.is_none() { for e in 0..512 {
                    tab[e * 4] = w.ptr(&format!("{l}.experts.{e}.w1.weight")); tab[e * 4 + 1] = w.ptr(&format!("{l}.experts.{e}.w1.weight_scale"));
                    tab[e * 4 + 2] = w.ptr(&format!("{l}.experts.{e}.w2.weight")); tab[e * 4 + 3] = w.ptr(&format!("{l}.experts.{e}.w2.weight_scale"));
                } }
                let (tab, own) = match own { Some((t, r)) => { nq_bufs.push(r); (DBuf::new(16)?, Some(t)) } None => (DBuf::from_slice(&tab)?, None) };
                Some(Moe { sc, gate: w.ptr(&format!("{l}.gate.weight")), bias: w.ptr(&format!("{l}.router_biases")), down: w.ptr(&format!("{l}.routed_expert_down_proj.weight")),
                    enorm: w.ptr(&format!("{l}.routed_expert_norm.weight")), up: w.ptr(&format!("{l}.routed_expert_up_proj.weight")), tab, nq: own,
                    sw1: w.ptr(&format!("{l}.shared_experts.w1.weight")), sw2: w.ptr(&format!("{l}.shared_experts.w2.weight")) })
            } else { None };
            blocks.push(Block { mix, ffn, att_port, ffn_port, moe, dw1, dw2 });
        }
        let mut readout = Port::default();
        let mut out_w = 0;
        if full {
            let r = host("wide_residual_readout.read_logit")?;
            for i in 0..3 { readout.read[i] = bf16r(sig(r[i])); }
            readout.norm = w.ptr("norm.weight");
            out_w = w.ptr("output.weight");
        }
        let mut mtp = None;
        if want_mtp {
            let l = "mtp_layers.0";
            let p = |n: &str| w.ptr(&format!("{l}.attention.{n}"));
            att.resize_with(NATT - 1, || unreachable!());
            att.push(Att { wq: p("wq.weight"), wk: p("wk.weight"), wv: p("wv.weight"), wo: p("wo.weight"), wqb: p("indexer.wq_b.weight"),
                iwk: p("indexer.wk.weight"), iwp: p("indexer.weights_proj.weight"), knw: p("indexer.k_norm.weight"), knb: p("indexer.k_norm.bias"),
                qnw: p("indexer.q_input_norm.weight"), qnb: p("indexer.q_input_norm.bias") });
            let mut tab = vec![0u64; 512 * 4];
            for e in 0..512 {
                tab[e * 4] = w.ptr(&format!("{l}.experts.{e}.w1.weight")); tab[e * 4 + 1] = w.ptr(&format!("{l}.experts.{e}.w1.weight_scale"));
                tab[e * 4 + 2] = w.ptr(&format!("{l}.experts.{e}.w2.weight")); tab[e * 4 + 3] = w.ptr(&format!("{l}.experts.{e}.w2.weight_scale"));
            }
            let moe = Moe { sc: Port::default(), gate: w.ptr(&format!("{l}.gate.weight")), bias: w.ptr(&format!("{l}.router_biases")), down: w.ptr(&format!("{l}.routed_expert_down_proj.weight")),
                enorm: w.ptr(&format!("{l}.routed_expert_norm.weight")), up: w.ptr(&format!("{l}.routed_expert_up_proj.weight")), tab: DBuf::from_slice(&tab)?,
                sw1: w.ptr(&format!("{l}.shared_experts.w1.weight")), sw2: w.ptr(&format!("{l}.shared_experts.w2.weight")), nq: None };
            mtp = Some(MtpW { lin: w.ptr("mtp_linear.weight"), norm_e: w.ptr("mtp_norm_e.weight"), norm_h: w.ptr("mtp_norm_h.weight"), norm: w.ptr("mtp_norm.weight"),
                att_norm: w.ptr(&format!("{l}.attention_norm.weight")), ffn_norm: w.ptr(&format!("{l}.ffn_norm.weight")), sc_norm: w.ptr(&format!("{l}.shortcut_moe_pre_norm.weight")), moe });
        }
        // NEMO_SPARSE_W2 (default on): transpose routed expert w2/s2 in place to column-major [4096][384] / [128][768]
        // so nm_dx2_sp skips exact ReLU^2 zeros (~88-95% of columns) with zero extra persistent RAM and exact weights.
        let sparse_w2 = env_bool("NEMO_SPARSE_W2", true) && env_bool("NEMO_DEXP", true) && env_bool("NEMO_DX", true);
        if sparse_w2 {
            let tt = Instant::now();
            let tmp_w = DBuf::new(32 * 1_572_864)?;
            let tmp_s = DBuf::new(32 * 98_304)?;
            let (twp, tsp) = (tmp_w.ptr, tmp_s.ptr);
            let mut n_exp = 0usize;
            let tr_tab = |tab_ptr: u64, n_exp: &mut usize| -> R<()> {
                for e0 in (0..512).step_by(32) {
                    let e0_ = e0 as i32;
                    unsafe {
                        f["nm_tr_w2_to_tmp"].launch((128, 32, 1), (256, 1, 1), 0, s.s, &mut args![tab_ptr, e0_, twp, tsp])?;
                        f["nm_tr_w2_copyback"].launch((128, 32, 1), (256, 1, 1), 0, s.s, &mut args![tab_ptr, e0_, twp, tsp])?;
                    }
                    *n_exp += 32;
                }
                Ok(())
            };
            for blk in &blocks { if let Some(mo) = blk.moe.as_ref().filter(|m| m.nq.is_none()) { tr_tab(mo.tab.ptr, &mut n_exp)?; } }
            if let Some(mt) = &mtp { tr_tab(mt.moe.tab.ptr, &mut n_exp)?; }
            s.sync()?;
            eprintln!("nemo: NEMO_SPARSE_W2: transposed {n_exp} routed experts in place ({:.2} s)", tt.elapsed().as_secs_f64());
        }
        let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n.max(16))?; b.zero()?; Ok(b) };
        let cpos = (maxpos + 255) / 128 * 128;
        let dense_ctx = env_usize("NEMO_DENSE_CTX", 65536);
        let mut slots = vec![];
        for _ in 0..nslot {
            slots.push(Slot { tails: z(T_BYTES)?, s: z(S_BYTES)?, k: z(NATT * cpos * 512)?, v: z(NATT * cpos * 512)?, ik: z(NATT * cpos * 256)?, len: 0,
                saves: vec![], ck: z(max_saves() * CK_BYTES)?, snap_s: z(if slog() { 16 } else { SNAP * S_BYTES })?, snap_t: z(SNAP * T_BYTES)?, at: std::array::from_fn(|i| i as u8),
                log: z(if slog() { 2 * LOG_HALF } else { 16 })?, side: 0, pend: vec![] });
        }
        let mm = mmax;
        // rows of one verify pass: every slot with a full draft, below the row count where the prompt kernels (other rounding) take over
        let lmax = env_usize("NEMO_LMAX", (nslot * (SNAP + 1)).clamp(16, TC_MIN - 1).max(nslot)).min(mm);
        let score_rows = if maxpos > TOPK { (((256usize << 20) / (maxpos * 4)).max(1)).min(mm) } else { 0 };
        // dense attention scratch: logits fp32 [16 R][ctx] within a 1 GiB budget (R rows per sub-batch), probabilities, masks
        let dctx = cpos.min((dense_ctx + 255) / 128 * 128);
        let lgb = (1usize << 30).min(16 * mm * dctx * 4).max(1 << 20);
        // prompt passes of our own expert codes: tiles, and rows of all tiles rounded up to 8
        let nq_t = if blocks.iter().any(|b| b.moe.as_ref().map_or(false, |m| m.nq.is_some())) { 1024 + mm * 10 / 64 + 2 } else { 0 };
        let nq_r = if nq_t > 0 { mm * 10 + 8 * nq_t } else { 0 };
        let b = Bufs {
            r: z(mm * 3 * D * 2)?, xmix: z(mm * D * 2)?, xsc: z(mm * D * 2)?, xffn: z(mm * D * 2)?, xq: z(mm * D * 2)?, u: z(mm * GDP_U * 2)?, ab: z(mm * 96 * 2)?,
            yc: z(mm * GDP_C * 2)?, nn: z(mm * 1536 * 2)?, mo: z(mm * D * 2)?, h1: z(mm * 12288 * 2)?, fo: z(mm * D * 2)?, ro: z(mm * D * 2)?,
            rl: z(mm * 512 * 4)?, ids: z(mm * 10 * 4)?, wts: z(mm * 10 * 4)?, z: z(mm * 768 * 2)?, xq8: z(mm * 768)?, xs8: z(mm * 32)?, nl: z(nq_t * 4448 * 2)?, nm: z((nq_t * 512).max((513 + mm * 10 / 256) << 10))?, nw: z(nq_t * 4)?, nx: z(nq_r * 4448)?, ns: z((nq_r * 32).max(if nq_t > 0 { ((513 + mm * 10 / 128) << 14).max((513 + mm * 10 / 256) * 3 << 14) } else { 0 }))?, ea: z(mm * 10 * 4096 * 2 + mm * 10 * 128)?, eo: z(mm * 10 * 768 * 4)?,
            ey: z(mm * 768 * 2)?, eyn: z(mm * 768 * 2)?, qin: z(mm * D * 2)?, iq: z(mm * 512 * 2)?, kw: z(mm * 132 * 2)?, ikn: z(mm * 128 * 2)?, ao: z(mm * 4096 * 2)?,
            sel: z(mm * TOPK * 4)?, score: z(score_rows * score_ld(maxpos) * 4)?, hfin: z(mm * D * 2)?, logits: z(lmax * VOCAB * 4)?, amax: z(mm * 4)?, prob: z(mm * 4)?, cut: z(lmax * 4)?, cids: z(lmax * SCREEN_CAP * 4)?, ccnt: z(lmax * 4)?, clog: z(lmax * SCREEN_CAP * 4)?, ent: z((512 + mm * 10 / 64 + 1) * 3 * 4)?, est: z(513 * 4)?, yb: z(mm * 1536 * 4)?, prs: z(mm * 10 * 4)?, nexp: z(16)?,
            tok: z(mm * 4)?, rpos: z(mm * 4)?, nk: z(mm * 4)?, gfirst: z(mm * 4)?, gcnt: z(mm * 4)?, glast: z(mm * 4)?, tails: z(32 * mm * 8)?, gstate: z(32 * mm * 8)?,
            kdst: z(NATT * mm * 8)?, vdst: z(NATT * mm * 8)?, ikdst: z(NATT * mm * 8)?, kc: z(NATT * mm * 8)?, vc: z(NATT * mm * 8)?, ikc: z(NATT * mm * 8)?,
            qc: z(mm * 4096 * 2)?, vt: z(256 * dctx * 2)?, lg: z(lgb)?, pb: z(lgb / 2)?, mask: z(lgb / 64)?,
            sdot: z(if maxpos > TOPK { (512usize << 20).min(16 * mm * cpos) } else { 16 })?,
            snaps: z(32 * mm * 8)?, snapt: z(32 * mm * 8)?, hm: z(mm * D * 2)?, hs: z(mm * D * 2)?, t1: z(mm * D * 2)?, t2: z(mm * D * 2)?, mc: z(mm * 2 * D * 2)?, r0: z(mm * D * 2)?, r1: z(mm * D * 2)?,
            lgs: z(TC_MIN * 16)?, pnd: z(TC_MIN * 17 * 4)?, tpar: z(mm * 4)?, tbase: z(mm * 4)?, tmask: z(mm * 4)?, top4_id: z(mm * 4 * 4)?, top4_p: z(mm * 4 * 4)?,
        };
        eprintln!("nemo: {} blocks ({} GDP, {} attention), {} slots x {} tokens, loaded in {:.1} s", blocks.len(), gdp.len(), att.len(), nslot, maxpos, t0.elapsed().as_secs_f64());
        let mut tc = if env_bool("NEMO_TC", true) { Some(crate::tc::Tc::load()?) } else { None };
        let skp = DBuf::new(tc.as_ref().map(|t| t.skp_bytes).unwrap_or(16))?;
        if let Some(t) = &mut tc {
            t.cls.set(1);
            if std::env::var("FERRITE_WARP_SUB").is_err() { t.warp_sub = 16; }
        }
        let skp2 = DBuf::new(tc.as_ref().map(|t| t.skp_bytes).unwrap_or(16))?;
        let draft_vocab = env_usize("NEMO_DRAFT_VOCAB", 49152).clamp(1024, VOCAB);
        let head4 = if want_head4 {
            let (c, sc, g) = crate::tc::requant4(w.ptr("output.weight"), 0, VOCAB, D, 1, &s)?;
            eprintln!("nemo: NVFP4 head copy for screening and drafting ({:.0} MB)", (c.bytes + sc.bytes) as f64 / 1e6);
            Some((c, sc, g[0]))
        } else { None };
        let head2 = if want_head4 && env_bool("NEMO_HEAD2", true) && tc.is_some() {
            let (c, sc, g) = crate::tc::requant2(w.ptr("output.weight"), VOCAB, D, &s)?;
            eprintln!("nemo: Q2G32 head copy for greedy screening ({:.0} MB)", (c.bytes + sc.bytes) as f64 / 1e6);
            Some((c, sc, g))
        } else { None };
        // draft_vocab.bin: token ids (u32) by falling frequency in model answers, prose, math, documentation and code
        let draft_head = match &head4 {
            Some((c, sc, _)) if env_usize("NEMO_DRAFT_FREQ", 32768) > 0 => {
                let ids: Vec<u32> = include_bytes!("../../nemochonk-nano-95b/draft_vocab.bin").chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).take(env_usize("NEMO_DRAFT_FREQ", 32768)).collect();
                let ix: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                Some((crate::tc::gather_bytes(c.ptr, &ix, D / 2, &s)?, crate::tc::gather_bytes(sc.ptr, &ix, D / 16, &s)?, ids))
            }
            _ => None,
        };
        let mut frequent = vec![false; VOCAB];
        if let Some(d) = &draft_head { for &t in &d.2 { frequent[t as usize] = true; } }
        let vision = if want_vision {
            let vis = crate::nemo_vision::NemoVision::load(&w)?;
            eprintln!("nemo: Pixtral vision encoder loaded (30 layers, 2x2 patch merger, 3.11 GiB BF16)");
            Some(vis)
        } else { None };
        let (img_ovr_src, img_ovr_dst) = (DBuf::new(mmax * 4)?, DBuf::new(mmax * 4)?);
        let lst_off = { let k = ((cpos / 16 + 256) * 256) as u64; [k, k + (mmax * 4) as u64, k + (mmax * 8) as u64] };
        let lst = DBuf::new(lst_off[2] as usize + 256)?;
        let stage = std::cell::RefCell::new(cuda::Pinned::new(128 * 1024)?);
        let pf = env_usize("NEMO_PF", 0xFFFF);
        Ok(Nemo { body, _mnq: mnq, _nq_bufs: nq_bufs, trial: Default::default(), cuts: vec![], cutr: z(CUTS * 4)?, cutd: z(CUTS * 8)?, pf, px_min: env_usize("NEMO_PX_MIN", 384).max(TC_MIN), ovl_pf: env_bool("NEMO_OVERLAP_PF", true), skip_max: env_usize("NEMO_SKIP_MAX", 32) as i32, g4_min: env_usize("NEMO_G4_MIN", 5), g4_mode: env_usize("NEMO_G4", 1), g4_on: Default::default(), skip: Default::default(), dk: env_usize("NEMO_DK", 0xFFFF), _mpf: mpf, cache_only: std::cell::Cell::new(false), t4: t4list.iter().map(|(n, p, a, b)| (*p, (n.clone(), *a, *b))).collect(), cap: std::cell::RefCell::new(None),
            cap_alias: std::cell::RefCell::new(HashMap::new()), in_gemms: std::cell::Cell::new(false), fp4, _fp4_bufs: fp4_bufs, s2: Stream::new()?, skp2, side: std::cell::Cell::new(false), ev_fork: cuda::Event::new()?, ev_join: cuda::Event::new()?, overlap: env_bool("NEMO_OVERLAP", true), overlap2: env_bool("NEMO_OVERLAP2", true),
            head4, slack4: std::env::var("NEMO_SLACK4").ok().and_then(|x| x.parse().ok()).unwrap_or(4.0), head2, slack2: std::env::var("NEMO_SLACK2").ok().and_then(|x| x.parse().ok()).unwrap_or(8.5), head8, mx8, _mx8_bufs: mx8_bufs, tc, skp, tc_small: env_bool("NEMO_TC_SMALL", true), _dev: dev, s, _m: m, f, emb: w.ptr("tok_embeddings.weight"), w, blocks, gdp, att, mtp, out_w, readout, full, slots, b, mmax, maxpos, lmax, cpos, graphs: Default::default(), mtp_graphs: Default::default(), graphs_on: env_bool("NEMO_GRAPH", true), tree_on: std::cell::Cell::new(false), pass: std::cell::Cell::new(None), dense_ctx,
            draft_vocab, draft_head, frequent,
            fuse: env_bool("NEMO_FUSE", true),
            expert_a8: env_bool("NEMO_EXPERT_A8", true), expert_a8_2: env_bool("NEMO_EXPERT_A8_2", true), trunk_q8, kv8: env_bool("NEMO_KV8", true), sparse_w2, taps: std::cell::RefCell::new(None),
            stage,
            kexp: std::cell::Cell::new((0, 0)),
            vision, lst, lst_off, img_ovr_src, img_ovr_dst, img_ovr: std::cell::Cell::new(None),
            kprof: if env_bool("NEMO_KPROF", false) { Some(std::cell::RefCell::new(vec![])) } else { None },
            prof: if env_bool("NEMO_PROF", false) { Some(std::cell::RefCell::new((Instant::now(), vec![]))) } else { None } })
    }

    /// The accepted rows of the last verify pass onto the slot's state. Before anything but another verify pass uses it.
    fn settle(&mut self, i: usize) -> R<()> {
        if self.slots[i].pend.is_empty() { return Ok(()); }
        let (s, lg, pd) = (self.slots[i].s.ptr, self.slots[i].log_at(self.slots[i].side), self.slots[i].pend_ids());
        self.l("nm_gdp_settle", (24, self.gdp.len() as u32), 512, &mut args![s, lg, pd])?;
        self.slots[i].pend.clear();
        Ok(())
    }
    /// The logs of a verify pass: every sequence reads the half of its last pass and writes the other. `chain`: until `commit` says otherwise all rows count as accepted.
    fn stage_logs(&mut self, slots: &[usize], cnt: &[i32], chain: bool, soff: &mut usize) -> R<()> {
        let (mut lgs, mut pnd) = (vec![], vec![]);
        for (&i, &c) in slots.iter().zip(cnt) {
            let sl = &mut self.slots[i];
            lgs.extend([sl.log_at(sl.side), sl.log_at(sl.side ^ 1)]); pnd.extend(sl.pend_ids());
            sl.side ^= 1; sl.pend = if chain { (0..c as usize).collect() } else { vec![] };
        }
        self.stage_htod(self.b.lgs.ptr, soff, &lgs)?; self.stage_htod(self.b.pnd.ptr, soff, &pnd)
    }
    pub fn reset_slot(&mut self, i: usize) -> R<()> { 
        let sl = &mut self.slots[i]; sl.pend.clear();
        // on the engine's stream, behind anything still queued for this slot
        cuda::zero_async(sl.tp(0), T_BYTES, &self.s)?; cuda::zero_async(sl.sp(0), S_BYTES, &self.s)?;
        sl.len = 0; sl.saves.clear();
        Ok(self.s.sync()?)
    }
    /// Add a save point to slot `i` at its present end, which must be the last forward's row `row`: a later request that
    /// shares the tokens up to here can go on from it.
    pub fn save(&mut self, i: usize, row: usize, keep: u8) -> R<()> {
        self.settle(i)?;
        let len = self.slots[i].len;
        add_save(&mut self.slots[i].saves, max_saves(), len, keep);
        let sl = &self.slots[i];
        let at = sl.saves.last().unwrap().at;
        let p = sl.ck.ptr + (at * CK_BYTES) as u64;
        cuda::copy_d2d(p, sl.tp(0), T_BYTES, &self.s)?;
        cuda::copy_d2d(p + T_BYTES as u64, sl.sp(0), S_BYTES, &self.s)?;
        cuda::copy_d2d(p + (T_BYTES + S_BYTES) as u64, self.b.hfin.ptr + (row * D * 2) as u64, D * 2, &self.s)?;
        self.s.sync()
            .map_err(|e| e.into())
    }
    /// The save points `want` (tokens read, keep; ascending) for the next pass, which reads `rows` for one sequence: the pass
    /// writes the state down as it goes by, so they cost next to nothing and change nothing in the result. Ends of the pass
    /// and passes too short for the prompt kernels are left out. Follow the pass with `cuts_done`.
    pub fn cuts_for(&mut self, rows: &[Row], want: &[(usize, u8)]) -> R<()> {
        self.cuts.clear();
        let (Some(a), Some(z)) = (rows.first(), rows.last()) else { return Ok(()) };
        if self.pf & PF_REC == 0 || rows.len() < TC_MIN || a.slot != z.slot { return Ok(()); }
        let v = &mut self.slots[a.slot].saves;
        for &(len, keep) in want.iter().filter(|w| w.0 >= a.pos + 3 && w.0 <= z.pos).take(CUTS) { add_save(v, max_saves(), len, keep); }
        self.cuts = v.iter().filter(|x| x.len > a.pos).map(|x| (x.len - 1 - a.pos, x.at)).collect();
        if self.cuts.is_empty() { return Ok(()); }
        let ck = self.slots[a.slot].ck.ptr;
        let (r, d): (Vec<i32>, Vec<u64>) = self.cuts.iter().map(|&(r, at)| (r as i32, ck + (at * CK_BYTES) as u64)).unzip();
        self.cutr.upload(&r)?; self.cutd.upload(&d)?;
        Ok(())
    }
    pub fn cuts_done(&mut self, slot: usize) -> R<()> {
        for (r, at) in std::mem::take(&mut self.cuts) {
            cuda::copy_d2d(self.slots[slot].ck.ptr + (at * CK_BYTES + T_BYTES + S_BYTES) as u64, self.b.hfin.ptr + (r * D * 2) as u64, D * 2, &self.s)?;
        }
        self.s.sync()?;
        Ok(())
    }
    /// Take slot `i` back to its save point at `len` tokens (later ones are dropped); the saved last hidden state becomes
    /// row 0 of hfin (for its logits).
    pub fn restore(&mut self, i: usize, len: usize) -> R<()> {
        let k = self.slots[i].saves.iter().position(|x| x.len == len).ok_or("restore: no save point there")?;
        self.slots[i].saves.truncate(k + 1); self.slots[i].pend.clear();
        let sl = &self.slots[i];
        let p = sl.ck.ptr + (sl.saves[k].at * CK_BYTES) as u64;
        cuda::copy_d2d(sl.tp(0), p, T_BYTES, &self.s)?;
        cuda::copy_d2d(sl.sp(0), p + T_BYTES as u64, S_BYTES, &self.s)?;
        cuda::copy_d2d(self.b.hfin.ptr, p + (T_BYTES + S_BYTES) as u64, D * 2, &self.s)?;
        self.s.sync()?;
        self.slots[i].len = len;
        Ok(())
    }
    /// Slot `to` becomes a copy of slot `from` as it was at its save point at `len` tokens, and stands there as after
    /// `restore`. `from` may be in use: what is copied lies before anything it still writes.
    pub fn fork(&mut self, from: usize, to: usize, len: usize) -> R<()> {
        let k = self.slots[from].saves.iter().position(|x| x.len == len).ok_or("fork: no save point there")?;
        if from == to { return self.restore(to, len); }
        self.slots[to].saves.clear(); self.slots[to].pend.clear();
        let (a, b) = (&self.slots[from], &self.slots[to]);
        for ai in 0..NATT {
            for (d, s, w) in [(&b.k, &a.k, 512), (&b.v, &a.v, 512), (&b.ik, &a.ik, 256)] {
                let off = (ai * self.cpos * w) as u64;
                cuda::copy_d2d(d.ptr + off, s.ptr + off, len * w, &self.s)?;
            }
        }
        cuda::copy_d2d(b.ck.ptr, a.ck.ptr + (a.saves[k].at * CK_BYTES) as u64, CK_BYTES, &self.s)?;
        self.s.sync()?;
        let keep = a.saves[k].keep.max(1);
        self.slots[to].saves.push(Save { len, at: 0, keep });
        self.restore(to, len)
    }

    /// profiling mark: time since the previous mark is charged to `name`
    fn pm(&self, name: &'static str) {
        let Some(p) = &self.prof else { return };
        let _ = self.s.sync();
        let mut p = p.borrow_mut();
        let dt = p.0.elapsed().as_secs_f64(); p.0 = Instant::now();
        match p.1.iter_mut().find(|x| x.0 == name) { Some(x) => x.1 += dt, None => p.1.push((name, dt)) }
    }
    /// NEMO_KPROF=1: GPU time of every launch, by name (events around each launch; graphs off)
    fn kp<T>(&self, name: &str, f: impl FnOnce() -> R<T>) -> R<T> {
        let Some(k) = &self.kprof else { return f() };
        let (a, b) = (cuda::Event::new()?, cuda::Event::new()?);
        a.record(self.cs())?; let r = f(); b.record(self.cs())?;
        k.borrow_mut().push((name.to_string(), a, b));
        r
    }
    /// per-name (calls, total ms) of the launches since the last call, sorted by time
    pub fn kprof_take(&self) -> R<Vec<(String, usize, f64)>> {
        let Some(k) = &self.kprof else { return Ok(vec![]) };
        self.s.sync()?;
        let mut m: HashMap<String, (usize, f64)> = HashMap::new();
        for (n, a, b) in k.borrow_mut().drain(..) { let e = m.entry(n).or_default(); e.0 += 1; e.1 += b.elapsed_ms(&a)? as f64; }
        let mut v: Vec<_> = m.into_iter().map(|(n, (c, t))| (n, c, t)).collect();
        v.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        Ok(v)
    }
    pub fn prof_take(&self) -> Vec<(&'static str, f64)> { self.prof.as_ref().map(|p| std::mem::take(&mut p.borrow_mut().1)).unwrap_or_default() }
    /// the stream launches go to (the side stream while `side` is set)
    fn cs(&self) -> &Stream { if self.side.get() { &self.s2 } else { &self.s } }
    fn cskp(&self) -> u64 { if self.side.get() { self.skp2.ptr } else { self.skp.ptr } }
    /// launch of a nemo_pf.cu kernel with its dynamic shared memory
    fn lp(&self, name: &'static str, grid: (u32, u32), block: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        if self.skipped(name) { return Ok(()); }
        let sm = PF_KERNELS.iter().chain(NQ_KERNELS).find(|k| k.0 == name).unwrap().1 as u32;
        self.kp(name, || { unsafe { self.f[name].launch((grid.0, grid.1, 1), (block, 1, 1), sm, self.cs().s, a)?; } Ok(()) })
    }
    fn skipped(&self, name: &str) -> bool { let k = self.skip.borrow(); !k.is_empty() && k.iter().any(|x| x == name) }
    fn l(&self, name: &str, grid: (u32, u32), block: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        if self.skipped(name) { return Ok(()); }
        self.kp(name, || { unsafe { self.f[name].launch((grid.0, grid.1, 1), (block, 1, 1), 0, self.cs().s, a)?; } Ok(()) })
    }
    /// a main-body matrix in our own codes (its launches carry their own names in the profile)
    fn own(&self, w: u64) -> bool { self.body.as_ref().is_some_and(|b| b.mats.contains_key(&w)) }
    /// Y[m][n] = X[m][k] . W^T ; bf16 output with leading dim ldy when `bf`, else fp32.
    fn gemm(&self, w: u64, x: u64, ldx: usize, y: u64, ldy: usize, bf: bool, n: usize, k: usize, m: usize) -> R<()> {
        if self.skipped(&format!("{n}x{k}")) { return Ok(()); }
        if self.kprof.is_some() && !self.own(w) { let nm = format!("gemm {n}x{k}{}", if self.fp4.contains_key(&w) { " fp4" } else if self.mx8.contains_key(&w) { " fp8" } else { "" }); return self.kp(&nm, || self.gemm_(w, x, ldx, y, ldy, bf, n, k, m)); }
        self.gemm_(w, x, ldx, y, ldy, bf, n, k, m)
    }
    /// GPTQ capture: H += X^T X for the input of the NVFP4 candidates among `ws` (one H per distinct input)
    fn cap_acc(&self, ws: &[u64], x: u64, ldx: usize, k: usize, m: usize) -> R<()> {
        let mut cap = self.cap.borrow_mut();
        let Some(c) = cap.as_mut() else { return Ok(()) };
        let t: Vec<u64> = ws.iter().copied().filter(|w| self.t4.contains_key(w)).collect();
        let Some(&key) = t.first() else { return Ok(()) };
        for &o in &t[1..] { self.cap_alias.borrow_mut().insert(o, key); }
        if !c.contains_key(&key) { let b = DBuf::new(k * k * 4)?; b.zero()?; c.insert(key, (b, k, 0)); }
        let e = c.get_mut(&key).unwrap();
        e.2 += m as u64;
        let (hp, ld, k_, m_) = (e.0.ptr, ldx as i32, k as i32, m as i32);
        unsafe { self.f["nm_syrk"].launch(((k / 64) as u32, (k / 64) as u32, 1), (256, 1, 1), 0, self.cs().s, &mut args![x, ld, k_, m_, hp])?; }
        Ok(())
    }
    /// large passes read NVFP4 trunk matrices in their own format (np_t4)
    fn t4_tile(&self, w: u64, n: usize, k: usize, m: usize, bf: bool) -> bool {
        self.pf & PF_T4 != 0 && bf && m >= 128 && n % 8 == 0 && k % 128 == 0 && self.fp4.contains_key(&w)
    }
    fn gemm_(&self, w: u64, x: u64, ldx: usize, y: u64, ldy: usize, bf: bool, n: usize, k: usize, m: usize) -> R<()> {
        if !self.in_gemms.get() { self.cap_acc(&[w], x, ldx, k, m)?; }
        if let Some(bd) = self.body.as_ref().filter(|b| b.mats.contains_key(&w)) { assert!(ldx == k); return bd.mm(&[(w, y, ldy, bf)], x, m, m >= TC_MIN, self.side.get(), self.cs(), &|n, f| self.kp(n, || f())); }
        if self.g4(x, ldx, k, m, &[(w, n, y, ldy, bf)])? { return Ok(()); }
        if self.t4_tile(w, n, k, m, bf) {
            let (c, sc, g) = self.fp4[&w];
            let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, ldy as i32, n as i32, k as i32, m as i32);
            return self.lp("np_t4", (((m + 127) / 128) as u32, ((n + 127) / 128) as u32), 256, &mut args![c, sc, g, x, ldx_, y, ldy_, n_, k_, m_]);
        }
        if let (true, Some(tc)) = (self.pf & PF_GEMM != 0 && m >= 128 && k % 64 == 0 && ldx == k, &self.tc) {
            return tc.gx.dense(0, &[(w, 0, 1.0, n, y, if bf { ldy | crate::tc::BF16_OUT } else { ldy })], x, 0, k, m, self.cs()).map_err(|e| e.into());
        }
        if let Some(tc) = &self.tc {
            if m < TC_MIN && self.tc_small && n >= 384 && k % 512 == 0 {
                if let Some(&(c, sc, g)) = self.fp4.get(&w) {
                    return tc.dense(crate::tc::FP4, c, sc, g, x, ldx, y, if bf { ldy | crate::tc::BF16_OUT } else { ldy }, n, k, m, 4 * self.mmax, self.cskp(), self.cs());
                }
                if let Some(&(c, sc)) = self.mx8.get(&w) {
                    return tc.dense(crate::tc::MX8, c, sc, 1.0, x, ldx, y, if bf { ldy | crate::tc::BF16_OUT } else { ldy }, n, k, m, 4 * self.mmax, self.cskp(), self.cs());
                }
            }
            // large passes: tiled tensor-core GEMM; small passes: the streaming warp GEMV (one kernel family for 1..31 rows)
            if (m >= TC_MIN && n >= 256 && k % 128 == 0) || (m < TC_MIN && self.tc_small && n >= 384 && k % 512 == 0) {
                return tc.dense(crate::tc::BF16, w, 0, 1.0, x, ldx, y, if bf { ldy | crate::tc::BF16_OUT } else { ldy }, n, k, m, 4 * self.mmax, self.cskp(), self.cs());
            }
        }
        let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, if bf { -(ldy as i32) } else { ldy as i32 }, n as i32, k as i32, m as i32);
        self.l("nm_gemm", (((n + 7) / 8) as u32, ((m + 7) / 8) as u32), 256, &mut args![w, x, ldx_, y, ldy_, n_, k_, m_])
    }
    /// Several products of the same input: Y_i = X . W_i^T, (w, n, y, ldy, bf16 out). Decode-sized passes run them as one
    /// streaming launch (FP8 codes where the weight has them, BF16 otherwise); larger passes one GEMM each.
    fn gemms(&self, x: u64, ldx: usize, k: usize, m: usize, mats: &[(u64, usize, u64, usize, bool)]) -> R<()> {
        if self.skipped(&format!("+{}", mats[0].1)) { return Ok(()); }
        if self.kprof.is_some() && mats.len() > 1 && !mats.iter().any(|q| self.own(q.0)) { let nm = format!("gemms {}x{k}", mats.iter().map(|x| x.1.to_string()).collect::<Vec<_>>().join("+")); return self.kp(&nm, || self.gemms_(x, ldx, k, m, mats)); }
        self.gemms_(x, ldx, k, m, mats)
    }
    fn gemms_(&self, x: u64, ldx: usize, k: usize, m: usize, mats: &[(u64, usize, u64, usize, bool)]) -> R<()> {
        self.cap_acc(&mats.iter().map(|m| m.0).collect::<Vec<_>>(), x, ldx, k, m)?;
        if let Some(bd) = &self.body {
            let (own, rest): (Vec<_>, Vec<_>) = mats.iter().copied().partition(|q| bd.mats.contains_key(&q.0));
            if !own.is_empty() {
                assert!(ldx == k); bd.mm(&own.iter().map(|&(w, _, y, ldy, bf)| (w, y, ldy, bf)).collect::<Vec<_>>(), x, m, m >= TC_MIN, self.side.get(), self.cs(), &|n, f| self.kp(n, || f()))?;
                return if rest.is_empty() { Ok(()) } else { self.gemms(x, ldx, k, m, &rest) };
            }
        }
        if self.g4(x, ldx, k, m, mats)? { return Ok(()); }
        if let Some(tc) = &self.tc {
            if m < TC_MIN && self.tc_small && k % 512 == 0 && mats.len() <= 6 && env_bool("NEMO_MULTI", true) {
                let mm: Vec<(usize, u64, u64, f32, usize, u64, usize)> = mats.iter().map(|&(w, n, y, ldy, bf)| {
                    let ld = if bf { ldy | crate::tc::BF16_OUT } else { ldy };
                    if let Some(&(c, sc, g)) = self.fp4.get(&w) { return (crate::tc::FP4, c, sc, g, n, y, ld); }
                    match self.mx8.get(&w) { Some(&(c, sc)) => (crate::tc::MX8, c, sc, 1.0, n, y, ld), None => (crate::tc::BF16, w, 0, 1.0, n, y, ld) }
                }).collect();
                return tc.multi_mix(&mm, x, ldx, k, m, 4 * self.mmax, self.cskp(), self.cs());
            }
        }
        if let (true, Some(tc)) = (self.pf & PF_GEMM != 0 && m >= 128 && k % 64 == 0 && ldx == k, &self.tc) {
            // 128 x 128 bf16 tiles, up to four matrices per launch
            let (t4, rest): (Vec<_>, Vec<_>) = mats.iter().partition(|&&(w, n, _, _, bf)| self.t4_tile(w, n, k, m, bf));
            self.in_gemms.set(true);
            let r = t4.iter().try_for_each(|&(w, n, y, ldy, bf)| self.gemm_(w, x, ldx, y, ldy, bf, n, k, m));
            self.in_gemms.set(false);
            r?;
            for ch in rest.chunks(4) {
                let mm: Vec<(u64, u64, f32, usize, u64, usize)> = ch.iter().map(|&(w, n, y, ldy, bf)| (w, 0, 1.0, n, y, if bf { ldy | crate::tc::BF16_OUT } else { ldy })).collect();
                tc.gx.dense(0, &mm, x, 0, k, m, self.cs())?;
            }
            return Ok(());
        }
        self.in_gemms.set(true);
        let r = mats.iter().try_for_each(|&(w, n, y, ldy, bf)| self.gemm(w, x, ldx, y, ldy, bf, n, k, m));
        self.in_gemms.set(false);
        r
    }
    fn q8(&self, x: u64, ldx: usize, k: usize, grp: usize, rule: i32, m: usize) -> R<()> {
        let (ldx_, k_, g_) = (ldx as i32, k as i32, grp as i32);
        self.l("nm_q8", (m as u32, 1), 256, &mut args![x, ldx_, k_, g_, rule])
    }
    /// xq = x snapped to the FP8 grid (plain copy without NEMO_TRUNK_Q8)
    fn snap_copy(&self, x: u64, xq: u64, m: usize) -> R<()> {
        if self.trunk_q8 && self.dk & DK_Q8 != 0 {
            let (ld, k, g, rule) = (D as i32, D as i32, 32i32, 0i32);
            return self.l("nm_q8o", (m as u32, 1), 256, &mut args![x, xq, ld, k, g, rule]);
        }
        self.kp("copy x->xq", || Ok(cuda::copy_d2d(xq, x, m * D * 2, &self.s)?))?;
        if self.trunk_q8 { self.q8(xq, D, D, 32, 0, m)?; }
        Ok(())
    }
    /// decode-sized products of one input with NVFP4 (and small bf16) matrices in one launch; false = not for this kernel
    fn g4(&self, x: u64, ldx: usize, k: usize, m: usize, mats: &[(u64, usize, u64, usize, bool)]) -> R<bool> {
        if self.dk & DK_G4 == 0 || !self.g4_on.get() || m < self.g4_min || m >= TC_MIN || k % 512 != 0 || mats.len() > 6 { return Ok(false); }
        if !mats.iter().any(|x| self.fp4.contains_key(&x.0)) || mats.iter().any(|x| !self.fp4.contains_key(&x.0) && x.1 > 128) { return Ok(false); }
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct Mt { w: u64, s: u64, y: u64, g: f32, n: i32, b0: i32, ldy: i32, f32_: i32, fmt: i32 }
        #[repr(C)] #[derive(Clone, Copy)]
        struct Ma { m: [Mt; 6], nm: i32, pad: i32 }
        let mut a = Ma { m: [Mt::default(); 6], nm: mats.len() as i32, pad: 0 };
        let mut b0 = 0usize;
        for (i, &(w, n, y, ldy, bf)) in mats.iter().enumerate() {
            let q = self.fp4.get(&w);
            let (c, sc, g) = q.copied().unwrap_or((w, 0, 1.0));
            a.m[i] = Mt { w: c, s: sc, y, g, n: n as i32, b0: b0 as i32, ldy: ldy as i32, f32_: !bf as i32, fmt: q.is_some() as i32 };
            b0 += if q.is_some() { (n + 63) / 64 } else { (n + 15) / 16 };
        }
        let name = ["nd_g4_c1", "nd_g4_c2", "nd_g4_c3", "nd_g4_c4"][(m - 1) / 8];
        let (ldx_, k_, m_) = (ldx as i32, k as i32, m as i32);
        self.lp(name, (b0 as u32, 1), 128, &mut args![a, x, ldx_, k_, m_])?;
        Ok(true)
    }
    fn read(&self, p: &Port, out: u64, m: usize) -> R<()> {
        let (r, a0, a1, a2, nw, ld) = (self.b.r.ptr, p.read[0], p.read[1], p.read[2], p.norm, D as i32);
        self.l("nm_read", (m as u32, 1), 256, &mut args![r, a0, a1, a2, nw, out, ld])
    }
    /// read whose output feeds only an MXFP8 linear: snapped to the FP8 grid in the same kernel (when fused)
    fn read_q8(&self, p: &Port, out: u64, m: usize) -> R<bool> {
        if !(self.fuse && self.trunk_q8) { self.read(p, out, m)?; return Ok(false); }
        let (r, a0, a1, a2, nw, ld, one) = (self.b.r.ptr, p.read[0], p.read[1], p.read[2], p.norm, D as i32, 1i32);
        self.l("nm_read2", (m as u32, 1), 256, &mut args![r, a0, a1, a2, nw, out, ld, one])?;
        Ok(true)
    }
    fn write(&self, p: &Port, u: u64, u2: u64, m: usize) -> R<()> {
        let (r, ld) = (self.b.r.ptr, D as i32);
        let (w0, w1, w2, r0, r1, r2) = (p.wr[0], p.wr[1], p.wr[2], p.ret[0], p.ret[1], p.ret[2]);
        self.l("nm_write", (m as u32, 1), 256, &mut args![r, u, ld, u2, ld, w0, w1, w2, r0, r1, r2])
    }
    /// residual write fused with the reads that follow it: reads = (port read logits, norm weight, out, snap)
    fn write_reads(&self, p: &Port, u: u64, u2: u64, m: usize, reads: &[([f32; 3], u64, u64, bool)]) -> R<()> {
        #[repr(C)] #[derive(Clone, Copy, Default)]
        struct Rd { w: u64, y: u64, a0: f32, a1: f32, a2: f32, snap: i32 }
        let mk = |i: usize| reads.get(i).map(|r| Rd { w: r.1, y: r.2, a0: r.0[0], a1: r.0[1], a2: r.0[2], snap: r.3 as i32 }).unwrap_or_default();
        let (d0, d1, nrd) = (mk(0), mk(1), reads.len() as i32);
        let (r, ld) = (self.b.r.ptr, D as i32);
        let (w0, w1, w2, r0, r1, r2) = (p.wr[0], p.wr[1], p.wr[2], p.ret[0], p.ret[1], p.ret[2]);
        self.l("nm_write_read", (m as u32, 1), 1024, &mut args![r, u, ld, u2, ld, w0, w1, w2, r0, r1, r2, nrd, d0, d1])
    }
    /// long passes: the step before a body matrix can make its input rows (NEMO_DIRECT=0: never)
    fn direct(&self, w: u64, m: usize) -> Option<&super::nemo_fq::Body> { if m < TC_MIN || self.cap.borrow().is_some() || env_usize("NEMO_DIRECT", 1) == 0 { return None; } self.body.as_ref().filter(|b| b.direct(w)) }
    /// attention write, then the read of the feed-forward block whose first matrix is w1
    fn write_ffn(&self, blk: &Block, w1: u64, m: usize, q8: bool) -> R<()> {
        let (b, p, f) = (&self.b, &blk.att_port, &blk.ffn_port);
        if let (true, Some(bd)) = (q8, self.direct(w1, m)) { return self.kp("nb_wr", || bd.from_write(w1, b.r.ptr, b.mo.ptr, p.wr, p.ret, f.norm, f.read, m, self.side.get(), self.cs())); }
        self.write_reads(p, b.mo.ptr, 0, m, &[(f.read, f.norm, b.xffn.ptr, q8)])
    }
    fn norm(&self, x: u64, ldx: usize, n: usize, w: u64, y: u64, ldy: usize, m: usize) -> R<()> {
        let (ldx_, n_, ldy_, eps) = (ldx as i32, n as i32, ldy as i32, 1e-5f32);
        self.l("nm_norm", (m as u32, 1), 256, &mut args![x, ldx_, n_, w, y, ldy_, eps])
    }
    /// MXFP8 linear: FP8-snap the input in place (unless disabled), then GEMM on the pre-snapped weights.
    fn lin8(&self, w: u64, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, k: usize, m: usize) -> R<()> {
        if self.trunk_q8 { self.q8(x, ldx, k, 32, 0, m)?; }
        self.gemm(w, x, ldx, y, ldy, true, n, k, m)
    }
    /// w2( act( w1(x) ) ) for the dense MLP (hid 12288) and the shared expert (hid 4096). x is consumed (snapped in place).
    fn ffn(&self, w1: u64, w2: u64, hid: usize, x: u64, y: u64, m: usize, x_snapped: bool) -> R<()> {
        let h = self.b.h1.ptr;
        if x_snapped { self.gemm(w1, x, D, h, hid, true, hid, D, m)?; } else { self.lin8(w1, x, D, h, hid, hid, D, m)?; }
        let (ld, n_) = (hid as i32, hid as i32);
        if self.fuse && self.trunk_q8 {
            if let Some(bd) = self.direct(w2, m) { self.kp("nb_act", || bd.from_act(w2, h, m, self.side.get(), self.cs()))?; }
            else { self.l("nm_act_q8", (m as u32, 1), 1024, &mut args![h, ld, n_])?; }
            self.gemm(w2, h, hid, y, D, true, D, hid, m)?;
        } else {
            self.l("nm_act", (m as u32, 1), 256, &mut args![h, ld, n_])?;
            self.lin8(w2, h, hid, y, D, D, hid, m)?;
        }
        self.pm(if hid == 4096 { "shared expert" } else { "dense ffn" });
        Ok(())
    }

    fn pstride(&self, m: usize) -> usize { if m < TC_MIN { TC_MIN.min(self.mmax) } else { self.mmax } }
    fn stage_htod<T: Copy>(&self, dst: u64, off: &mut usize, data: &[T]) -> R<()> {
        let nb = std::mem::size_of_val(data);
        if nb == 0 { return Ok(()); }
        let st = self.stage.borrow_mut();
        let o = (*off + 15) & !15;
        assert!(o + nb <= st.bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, st.ptr.add(o), nb);
            cuda::htod_async(dst, st.ptr.add(o), nb, &self.s)?;
        }
        *off = o + nb;
        Ok(())
    }
    fn gdp_mix(&self, gi: usize, m: usize, ng: usize, snap: bool) -> R<()> {
        let (g, b) = (&self.gdp[gi], &self.b);
        let (x, u) = (b.xmix.ptr, b.u.ptr);
        let p = [(g.wq, 3072, u, GDP_U, true), (g.wk, 9216, u + 3072 * 2, GDP_U, true), (g.wv, 4608, u + 12288 * 2, GDP_U, true),
            (g.wg, 1536, u + 16896 * 2, GDP_U, true), (g.wdecay, 24, b.ab.ptr, 96, true), (g.wbeta, 72, b.ab.ptr + 24 * 2, 96, true)];
        match g.wab { Some(w) => self.gemms(x, D, D, m, &[p[0], p[1], p[2], p[3], (w, 96, b.ab.ptr, 96, true)])?, None => self.gemms(x, D, D, m, &p)? }
        self.pm("gdp proj");
        let ps = self.pstride(m);
        let (ldu, rpos, tails, yc) = (GDP_U as i32, b.rpos.ptr, b.tails.ptr + (gi * ps * 8) as u64, b.yc.ptr);
        let (cq, ck, cv) = (g.cq, g.ck, g.cv);
        let (ab, al, db, onw, gf, gc, gs, snp, nn) = (b.ab.ptr, g.alog.ptr, g.dtb.ptr, g.onw, b.gfirst.ptr, b.gcnt.ptr, b.gstate.ptr + (gi * ps * 8) as u64, if snap { b.snaps.ptr + (gi * ps * 8) as u64 } else { 0u64 }, b.nn.ptr);
        let fuse_conv = self.fuse && m < TC_MIN;
        let pf_rec = self.pf & PF_REC != 0 && m >= TC_MIN && !snap;     // np_rec convolves on its own
        if self.tree_on.get() {
            let (tpar, st) = (b.tpar.ptr, b.snapt.ptr + (gi * ps * 8) as u64);
            self.l("nm_gdp_conv_tree", (66, ng as u32), 256, &mut args![u, ldu, gf, gc, tpar, tails, st, cq, ck, cv, yc])?;
            if slog() { let (lgs, pnd, gi_) = (b.lgs.ptr, b.pnd.ptr, gi as i32); self.l("nm_gdp_rec_log", (24, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, tpar, gs, lgs, pnd, gi_, nn])?; }
            else { self.l("nm_gdp_rec_tree", (24, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, tpar, gs, snp, nn])?; }
        } else {
            if pf_rec {
            } else if fuse_conv {
                let st = if snap { b.snapt.ptr + (gi * ps * 8) as u64 } else { 0u64 };
                self.l("nm_gdp_conv_fused", (66, ng as u32), 256, &mut args![u, ldu, gf, gc, tails, st, cq, ck, cv, yc])?;
            } else {
                self.l("nm_gdp_conv", (66, m as u32), 256, &mut args![u, ldu, rpos, tails, cq, ck, cv, yc])?;
            }
            if pf_rec {
                let (yb, ldab, m_) = (b.yb.ptr, 96i32, m as i32);
                let (cutr, cutd, nc, coff) = (self.cutr.ptr, self.cutd.ptr, self.cuts.len() as i32, (T_BYTES + gi * 24 * 8192 * 4) as i32);
                self.lp(if env_usize("NEMO_REC1", 1) != 0 { "np_rec1" } else { "np_rec" }, (48, ng as u32), 384, &mut args![u, ldu, ab, ldab, tails, cq, ck, cv, al, db, gf, gc, gs, yb, cutr, cutd, nc, coff])?;
                // the last three input rows before each save point (the pass's own start is at least three rows back)
                for &(r, at) in &self.cuts {
                    let ckp = self.slots[self.pass.get().ok_or("save points in a shared pass")?.0].ck.ptr + (at * CK_BYTES + gi * 3 * GDP_C * 2) as u64;
                    for j in 0..3 { cuda::copy_d2d(ckp + (j * GDP_C * 2) as u64, u + ((r - 2 + j) * GDP_U * 2) as u64, GDP_C * 2, self.cs())?; }
                }
                self.lp("np_rec_norm", (((24 * m * 16 + 255) / 256) as u32, 1), 256, &mut args![yb, onw, nn, m_])?;
            } else if snap && slog() {
                let (lgs, pnd, gi_, none) = (b.lgs.ptr, b.pnd.ptr, gi as i32, 0u64);
                self.l("nm_gdp_rec_log", (24, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, none, gs, lgs, pnd, gi_, nn])?;
            } else if env_bool("NEMO_REC9", true) { self.l("nm_gdp_rec9", (24, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, gs, snp, nn])?; }
            else if env_bool("NEMO_REC8", true) { self.l("nm_gdp_rec8", (24, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, gs, snp, nn])?; }
            else { self.l("nm_gdp_rec", (24, ng as u32), 256, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, gs, snp, nn])?; }
            if !fuse_conv {
                if snap { let st = b.snapt.ptr + (gi * ps * 8) as u64; self.l("nm_gdp_tail_snap", (66, m as u32), 256, &mut args![u, ldu, rpos, tails, st])?; }
                let gl = b.glast.ptr;
                self.l("nm_gdp_tail", (66, ng as u32), 256, &mut args![u, ldu, rpos, tails, gl])?;
            }
        }
        self.pm("gdp conv+rec");
        self.gemm(g.wo, nn, 1536, b.mo.ptr, D, true, D, 1536, m)?;
        self.pm("gdp out");
        Ok(())
    }

    /// the cache writes of att_mix alone (keys, values, indexer keys): same kernels on the same inputs
    fn att_cache(&self, ai: usize, m: usize) -> R<()> {
        let (a, b) = (&self.att[ai], &self.b);
        let (x, u, xq) = (b.xmix.ptr, b.u.ptr, b.xq.ptr);
        self.snap_copy(x, xq, m)?;
        self.gemms(xq, D, D, m, &[(a.wk, 256, u + 4096 * 2, GDP_U, true), (a.wv, 256, u + 4352 * 2, GDP_U, true)])?;
        self.gemm(a.iwk, x, D, b.kw.ptr, 132, true, 128, D, m)?;
        let (kw, ld132, n128, knw, knb, ikn) = (b.kw.ptr, 132i32, 128i32, a.knw, a.knb, b.ikn.ptr);
        self.l("nm_layernorm", (m as u32, 1), 128, &mut args![kw, ld132, n128, knw, knb, ikn, n128])?;
        self.q8(ikn, 128, 128, 128, 1, m)?;
        if self.kv8 && ai < NATT - 1 { self.q8(u + 4096 * 2, GDP_U, 512, 128, 1, m)?; }
        let off = (ai * self.pstride(m) * 8) as u64;
        let (ldu, o_k, o_v, w256, zero, w128) = (GDP_U as i32, 4096i32, 4352i32, 256i32, 0i32, 128i32);
        let (kd, vd, ikd) = (b.kdst.ptr + off, b.vdst.ptr + off, b.ikdst.ptr + off);
        self.l("nm_put", (m as u32, 1), 128, &mut args![u, ldu, o_k, w256, kd])?;
        self.l("nm_put", (m as u32, 1), 128, &mut args![u, ldu, o_v, w256, vd])?;
        self.l("nm_put", (m as u32, 1), 128, &mut args![ikn, n128, zero, w128, ikd])
    }
    fn att_mix(&self, ai: usize, m: usize, any_sparse: bool) -> R<()> {
        let (a, b) = (&self.att[ai], &self.b);
        let (x, u, xq) = (b.xmix.ptr, b.u.ptr, b.xq.ptr);
        self.snap_copy(x, xq, m)?;
        self.gemms(xq, D, D, m, &[(a.wq, 4096, u, GDP_U, true), (a.wk, 256, u + 4096 * 2, GDP_U, true), (a.wv, 256, u + 4352 * 2, GDP_U, true)])?;
        // indexer
        let (ld, n_, qin, qnw, qnb) = (D as i32, D as i32, b.qin.ptr, a.qnw, a.qnb);
        self.l("nm_layernorm", (m as u32, 1), 256, &mut args![x, ld, n_, qnw, qnb, qin, ld])?;
        self.lin8(a.wqb, qin, D, b.iq.ptr, 512, 512, D, m)?;
        self.gemms(x, D, D, m, &[(a.iwk, 128, b.kw.ptr, 132, true), (a.iwp, 4, b.kw.ptr + 128 * 2, 132, true)])?;
        let (kw, ld132, n128, knw, knb, ikn) = (b.kw.ptr, 132i32, 128i32, a.knw, a.knb, b.ikn.ptr);
        self.l("nm_layernorm", (m as u32, 1), 128, &mut args![kw, ld132, n128, knw, knb, ikn, n128])?;
        self.q8(b.iq.ptr, 512, 512, 128, 1, m)?;
        self.q8(ikn, 128, 128, 128, 1, m)?;
        if self.kv8 && ai < NATT - 1 { self.q8(u + 4096 * 2, GDP_U, 512, 128, 1, m)?; }
        let off = (ai * self.pstride(m) * 8) as u64;
        let (ldu, o_k, o_v, w256, zero, w128) = (GDP_U as i32, 4096i32, 4352i32, 256i32, 0i32, 128i32);
        let (kd, vd, ikd) = (b.kdst.ptr + off, b.vdst.ptr + off, b.ikdst.ptr + off);
        self.l("nm_put", (m as u32, 1), 128, &mut args![u, ldu, o_k, w256, kd])?;
        self.l("nm_put", (m as u32, 1), 128, &mut args![u, ldu, o_v, w256, vd])?;
        self.l("nm_put", (m as u32, 1), 128, &mut args![ikn, n128, zero, w128, ikd])?;
        let (kc, vc, ikc, nk, ao) = (b.kc.ptr + off, b.vc.ptr + off, b.ikc.ptr + off, b.nk.ptr, b.ao.ptr);
        let sel = if any_sparse { b.sel.ptr } else { 0u64 };
        // a chunk of one sequence (prefill): keys 0..ctx_end are one contiguous cache range, so scoring and attention are GEMMs
        let one = if self.tc.is_some() && m >= TC_MIN && env_att_dense() { self.pass.get() } else { None };
        let split = |per: usize| -> usize { let nb = (m + per.max(8) - 1) / per.max(8); (m + nb - 1) / nb };      // equal sub-batches of <= per rows
        if let (Some((slot, p0)), true) = (one, self.pf & PF_ATT != 0) {
            // every row reads only its own keys: all of them up to 2048, else the indexer's 2048
            if any_sparse {
                let npad = (p0 + m + 127) / 128 * 128;
                let ikb = self.slots[slot].ik.ptr + (ai * self.cpos * 256) as u64;
                let (mut r0, mut plain) = (0, npad < cut_from() || npad > self.cpos.min(262144));
                if !plain {
                    // the lists of kernels/nemo_tr_pf.cu instead of the score matrix; any row that does not fit: everything the plain way
                    let ns = (npad / 16 + 127) / 128 * 128;
                    let per = (b.score.bytes / (4 * ns).max(8 * LIST_CAP) / 128 * 128).max(128);
                    let (pk, cut, cnt, bad) = (self.lst.ptr, self.lst.ptr + self.lst_off[0], self.lst.ptr + self.lst_off[1], self.lst.ptr + self.lst_off[2]);
                    cuda::zero_async(bad, 4, &self.s)?;
                    let (np_, ns_, want) = (npad as i32, ns as i32, env_usize("NEMO_CUT_WANT", 192) as i32);
                    self.lp("np_pick", ((ns / 16) as u32, 1), 256, &mut args![ikb, np_, ns_, pk])?;
                    while r0 < m {
                        let mc = per.min(m - r0);
                        let (iqp, kwp, nk_, sc, selp, m_) = (b.iq.ptr + (r0 * 512 * 2) as u64, b.kw.ptr + (r0 * 132 * 2) as u64, nk + (r0 * 4) as u64, b.score.ptr, b.sel.ptr + (r0 * TOPK * 4) as u64, mc as i32);
                        self.lp("np_score", ((ns / 128) as u32, ((mc + 31) / 32) as u32), 256, &mut args![iqp, pk, kwp, sc, ns_, m_])?;
                        self.lp("np_cut", (mc as u32, 1), 256, &mut args![sc, ns_, ns_, nk_, want, cut, cnt])?;
                        self.lp("np_score_cut", (((mc + 127) / 128) as u32, ((npad + 4095) / 4096) as u32), 512, &mut args![iqp, ikb, kwp, cut, nk_, cnt, sc, m_, np_])?;
                        self.lp("np_topk_list", (mc as u32, 1), 1024, &mut args![sc, cnt, nk_, selp, bad])?;
                        r0 += mc;
                    }
                    self.s.sync()?;
                    let miss = self.lst.download_at::<i32>(self.lst_off[2] as usize / 4, 1)?[0];
                    if miss != 0 { if env_bool("LAB_CUT_LOG", false) { eprintln!("key lists: {miss} of {m} rows did not fit"); } plain = true; r0 = 0; }
                }
                let per = (b.score.bytes / (4 * npad) / 32 * 32).max(32);
                while plain && r0 < m {
                    let mc = per.min(m - r0);
                    let (iqp, kwp, nk_, sc, selp, ld, m_) = (b.iq.ptr + (r0 * 512 * 2) as u64, b.kw.ptr + (r0 * 132 * 2) as u64, nk + (r0 * 4) as u64, b.score.ptr, b.sel.ptr + (r0 * TOPK * 4) as u64, npad as i32, mc as i32);
                    self.lp("np_score", ((npad / 128) as u32, ((mc + 31) / 32) as u32), 256, &mut args![iqp, ikb, kwp, sc, ld, m_])?;
                    self.l("nm_topk2", (mc as u32, 1), 1024, &mut args![sc, ld, nk_, selp])?;
                    r0 += mc;
                }
            }
            let (kb, vb) = (self.slots[slot].k.ptr + (ai * self.cpos * 512) as u64, self.slots[slot].v.ptr + (ai * self.cpos * 512) as u64);
            self.lp("np_attn", (m as u32, 1), 512, &mut args![u, ldu, kb, vb, nk, sel, ao])?;
            self.lin8(a.wo, ao, 4096, b.mo.ptr, D, D, 4096, m)?;
            self.pm("attention");
            return Ok(());
        }
        if any_sparse {
            if let Some((slot, p0)) = one {
                let (tc, npad) = (self.tc.as_ref().unwrap(), (p0 + m + 127) / 128 * 128);
                let ikb = self.slots[slot].ik.ptr + (ai * self.cpos * 256) as u64;
                let per = split((b.sdot.bytes / (16 * npad)).min(b.score.bytes / (4 * npad)));
                let mut r0 = 0;
                while r0 < m {
                    let mc = per.min(m - r0);
                    tc.dense(crate::tc::BF16, ikb, 0, 1.0, b.iq.ptr + (r0 * 512 * 2) as u64, 128, b.sdot.ptr, npad, npad, 128, 4 * mc, 4 * self.mmax, self.skp.ptr, &self.s)?;
                    let (y, ld, kwp, nk_, sc, selp) = (b.sdot.ptr, npad as i32, b.kw.ptr + (r0 * 132 * 2) as u64, nk + (r0 * 4) as u64, b.score.ptr, b.sel.ptr + (r0 * TOPK * 4) as u64);
                    self.l("nm_idx_combine", ((npad / 1024 + 1) as u32, mc as u32), 256, &mut args![y, ld, kwp, nk_, sc, ld])?;
                    self.l("nm_topk", (mc as u32, 1), 1024, &mut args![sc, ld, nk_, selp])?;
                    r0 += mc;
                }
            } else {
                // score + exact top-2048 for rows whose context exceeds 2048 keys, a few rows at a time (score buffer is rows x score_ld(maxpos))
                let cap = score_ld(self.maxpos); let rows_per = (b.score.bytes / (cap * 4)).max(1);
                let mut r0 = 0;
                while r0 < m {
                    let mc = rows_per.min(m - r0);
                    let (iq, kwp, ikc_, nk_, sc, cap_, mc_) = (b.iq.ptr + (r0 * 512 * 2) as u64, b.kw.ptr + (r0 * 132 * 2) as u64, ikc + (r0 * 8) as u64, nk + (r0 * 4) as u64, b.score.ptr, cap as i32, mc as i32);
                    if self.tree_on.get() {
                        let (tb_, tm_) = (b.tbase.ptr + (r0 * 4) as u64, b.tmask.ptr + (r0 * 4) as u64);
                        self.l("nm_idx_score_tree", (((mc + 3) / 4) as u32, ((cap + 1023) / 1024) as u32), 256, &mut args![iq, kwp, ikc_, nk_, tb_, tm_, sc, cap_, mc_])?;
                    } else {
                        self.l("nm_idx_score", (((mc + 3) / 4) as u32, ((cap + 1023) / 1024) as u32), 256, &mut args![iq, kwp, ikc_, nk_, sc, cap_, mc_])?;
                    }
                    let selp = b.sel.ptr + (r0 * TOPK * 4) as u64;
                    self.l("nm_topk2", (mc as u32, 1), 1024, &mut args![sc, cap_, nk_, selp])?;
                    r0 += mc;
                }
            }
        }
        match one {
            Some((slot, p0)) if p0 + m <= self.dense_ctx => {
                // logits = Q K^T over every cached key, masked softmax (causal + selection), then P V as a second GEMM
                let (tc, n, npad) = (self.tc.as_ref().unwrap(), p0 + m, (p0 + m + 127) / 128 * 128);
                let (kb, vb) = (self.slots[slot].k.ptr + (ai * self.cpos * 512) as u64, self.slots[slot].v.ptr + (ai * self.cpos * 512) as u64);
                let (qc, vt, zero, w4096, n_, np_) = (b.qc.ptr, b.vt.ptr, 0i32, 4096i32, n as i32, npad as i32);
                self.l("nm_compact", (m as u32, 1), 256, &mut args![u, ldu, zero, w4096, qc])?;
                self.l("nm_transpose", ((npad / 64) as u32, 1), 256, &mut args![vb, n_, np_, vt])?;
                let per = split((b.lg.bytes / (64 * npad)).max(2));
                let mut r0 = 0;
                while r0 < m {
                    let mc = per.min(m - r0);
                    tc.dense(crate::tc::BF16, kb, 0, 1.0, qc + (r0 * 4096 * 2) as u64, 256, b.lg.ptr, npad, npad, 256, 16 * mc, 4 * self.mmax, self.skp.ptr, &self.s)?;
                    let (lg, mk, pb, nk_, selp) = (b.lg.ptr, b.mask.ptr, b.pb.ptr, nk + (r0 * 4) as u64, b.sel.ptr + (r0 * TOPK * 4) as u64);
                    if any_sparse { self.l("nm_selmask", (mc as u32, 1), 1024, &mut args![selp, nk_, mk, np_])?; }
                    self.l("nm_softmax_mask", ((16 * mc) as u32, 1), 1024, &mut args![lg, mk, nk_, pb, np_])?;
                    tc.dense(crate::tc::BF16, vt, 0, 1.0, pb, npad, ao + (r0 * 4096 * 2) as u64, 256 | crate::tc::BF16_OUT, 256, npad, 16 * mc, 4 * self.mmax, self.skp.ptr, &self.s)?;
                    r0 += mc;
                }
            }
            _ if self.tree_on.get() => {
                let (tb, tm) = (b.tbase.ptr, b.tmask.ptr);
                self.l("nm_attn_tree", (4, m as u32), 1024, &mut args![u, ldu, kc, vc, nk, sel, tb, tm, ao])?;
            }
            _ => self.l("nm_attn", (4, m as u32), 1024, &mut args![u, ldu, kc, vc, nk, sel, ao])?,
        }
        self.lin8(a.wo, ao, 4096, b.mo.ptr, D, D, 4096, m)?;
        self.pm("attention");
        Ok(())
    }

    /// Measurement only: what the experts of the chosen MoE layers (NEMO_TRIAL_LAYERS, counted 0..27) get, as z bf16 [m,768], ids i32
    /// [m,10], weights f32 [m,10]. Appended to NEMO_TRIAL_CAP/L<n>.{z,ids,wts}, or returned when a trial is set.
    fn trial_read(&self, mo: &Moe, m: usize) -> R<Option<(usize, Vec<u8>)>> {
        let cap = std::env::var("NEMO_TRIAL_CAP").ok();
        if cap.is_none() && self.trial.borrow().is_empty() { return Ok(None); }
        let Some(li) = self.blocks.iter().filter_map(|b| b.moe.as_ref()).position(|x| std::ptr::eq(x, mo)) else { return Ok(None) };
        if !std::env::var("NEMO_TRIAL_LAYERS").unwrap_or_default().split(',').any(|x| x.trim().parse() == Ok(li)) { return Ok(None); }
        self.cs().sync()?;
        let (nz, nk) = (m * 768 * 2, m * 40);
        let mut buf = vec![0u8; nz + 2 * nk];
        unsafe {
            cuda::dtoh_raw(buf.as_mut_ptr(), self.b.z.ptr, nz)?;
            cuda::dtoh_raw(buf.as_mut_ptr().add(nz), self.b.ids.ptr, nk)?;
            cuda::dtoh_raw(buf.as_mut_ptr().add(nz + nk), self.b.wts.ptr, nk)?;
        }
        if let Some(d) = cap {
            for (n, r) in [("z", 0..nz), ("ids", nz..nz + nk), ("wts", nz + nk..nz + 2 * nk)] {
                std::io::Write::write_all(&mut std::fs::OpenOptions::new().create(true).append(true).open(format!("{d}/L{li}.{n}"))?, &buf[r])?;
            }
            return Ok(None);
        }
        Ok(Some((li, buf)))
    }

    /// Measurement only: hand the experts' input to the helper on NEMO_TRIAL_DIR and take its summed output (bf16 [m,768]) instead of ours.
    fn trial_answer(&self, li: usize, buf: Vec<u8>, m: usize) -> R<()> {
        self.cs().sync()?;
        let dir = std::env::var("NEMO_TRIAL_DIR")?;
        let (req, rsp) = (format!("{dir}/{}.L{li}.req", self.trial.borrow()), format!("{dir}/L{li}.rsp"));
        std::fs::write(format!("{req}.tmp"), &buf)?; std::fs::rename(format!("{req}.tmp"), &req)?;
        let t0 = Instant::now();
        while !std::path::Path::new(&rsp).exists() {
            if t0.elapsed().as_secs() > 120 { return Err(format!("the trial helper did not answer for layer {li}").into()); }
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
        let out = std::fs::read(&rsp)?; std::fs::remove_file(&rsp)?;
        if out.len() != m * 1536 { return Err(format!("trial helper: {} bytes, wanted {}", out.len(), m * 1536).into()); }
        unsafe { cuda::htod_raw(self.b.ey.ptr, out.as_ptr(), out.len())?; }
        Ok(())
    }

    fn routed(&self, mo: &Moe, m: usize) -> R<()> {
        let b = &self.b;
        let x = b.xsc.ptr;
        self.gemms(x, D, D, m, &[(mo.gate, 512, b.rl.ptr, 512, false), (mo.down, 768, b.z.ptr, 768, true)])?;
        let (rl, bias, ids, wts) = (b.rl.ptr, mo.bias, b.ids.ptr, b.wts.ptr);
        let grouped = self.fuse && m == 1;
        if self.fuse {
            let (g, entp, prsp, nx, zp, sz) = (grouped as i32, b.ent.ptr, b.prs.ptr, b.nexp.ptr, b.z.ptr, (self.expert_a8 && m < TC_MIN && mo.nq.is_none()) as i32);
            self.l("nm_route2", (m as u32, 1), 512, &mut args![rl, bias, ids, wts, g, entp, prsp, nx, zp, sz])?;
        } else { self.l("nm_route", (m as u32, 1), 512, &mut args![rl, bias, ids, wts])?; }
        let trial = if m >= TC_MIN { self.trial_read(mo, m)? } else { None };
        // decode passes with fused kernels snap z inside nm_dx1
        let pf_moe = self.pf & PF_MOE != 0 && m >= TC_MIN && self.tc.is_some() && self.expert_a8 && self.expert_a8_2 && self.sparse_w2;
        if self.expert_a8 && mo.nq.is_none() && !(self.fuse && m < TC_MIN) && !pf_moe { self.q8(b.z.ptr, 768, 768, 32, 0, m)?; }
        let (tab, z, ldz, ea, eo) = (mo.tab.ptr, b.z.ptr, 768i32, b.ea.ptr, b.eo.ptr);
        let p = (m * 10) as u32; let mut half = false;          // expert outputs in bf16
        if let Some(tab) = &mo.nq {
            let (tab, entp, prsp, nx, pp, xq, xs) = (tab.ptr, b.ent.ptr, b.prs.ptr, b.nexp.ptr, p as i32, b.xq8.ptr, b.xs8.ptr);
            self.lp("nq_x", (m as u32, 1), 192, &mut args![z, xq, xs])?;
            if self.pf & PF_X != 0 && m >= self.px_min {
                let (est, msk, xp, sc, tiles) = (b.est.ptr, b.nm.ptr, b.nx.ptr, b.ns.ptr, 512 + p / 128);
                if self.fuse && env_usize("NEMO_NQ256", 1) != 0 {
                    half = true;
                    let tiles = 512 + p / 256;
                    self.lp("nq_tiles2", (1, 1), 1024, &mut args![ids, pp, est, entp, nx])?;
                    self.lp("np_fill", (512, 1), 256, &mut args![ids, pp, est, prsp])?;
                    self.lp("nq_p1b", (8, tiles), 512, &mut args![tab, entp, nx, prsp, xq, xs, xp, sc, msk])?;
                    let pk = sc + ((tiles as u64) << 15); self.lp("nq_p2b", (6, tiles), 512, &mut args![tab, entp, nx, prsp, xp, sc, msk, eo, pk])?;
                } else {
                self.lp("nq_tiles", (1, 1), 1024, &mut args![ids, pp, est, entp, nx])?;
                if env_usize("NEMO_TILESTAT", 0) != 0 {           // measurement: rows per expert and tiles of this pass
                    self.cs().sync()?; let v: Vec<i32> = b.est.download(513)?; let c: Vec<usize> = v.windows(2).map(|w| (w[1] - w[0]) as usize).collect(); let t = |n: usize| c.iter().map(|x| x.div_ceil(n)).sum::<usize>();
                    let mut o = c.clone(); o.sort(); eprintln!("tiles rows {m}: experts used {} | median {} p90 {} max {} | tiles of 64 {} 128 {} 256 {} 512 {}", c.iter().filter(|x| **x > 0).count(), o[256], o[460], o[511], t(64), t(128), t(256), t(512));
                }
                self.lp("np_fill", (512, 1), 256, &mut args![ids, pp, est, prsp])?;
                self.lp("nq_p1", (4, tiles), 512, &mut args![tab, entp, nx, prsp, xq, xs, xp, sc, msk])?;
                self.lp("nq_p2", (6, tiles), 512, &mut args![tab, entp, nx, prsp, xp, sc, msk, eo])?; }
            } else {
            let (k, tiles) = if m >= TC_MIN {
                let est = b.est.ptr;
                self.lp("np_tiles", (1, 1), 1024, &mut args![ids, pp, est, entp, nx])?;
                self.lp("np_fill", (512, 1), 256, &mut args![ids, pp, est, prsp])?;
                ("nq_e1_8", 512 + p / 64)
            } else {
                if !grouped { self.l("nm_group2", (1, 1), 512, &mut args![ids, pp, entp, prsp, nx])?; }
                (if m <= 8 { "nq_e1_1" } else if m <= 16 { "nq_e1_2" } else { "nq_e1_4" }, p)
            };
            let nw = if m <= 16 { 8 } else { 4 };      // NW_of in nemo_nq.cu
            let block_e1 = if m >= TC_MIN { 256 } else { 32 * nw };
            let msk = if m >= TC_MIN { b.nm.ptr } else { 0u64 };
            self.lp(k, (64 / nw, tiles), block_e1, &mut args![tab, entp, nx, prsp, xq, xs, ea, msk])?;
            if m >= TC_MIN {
                let (lst, lw, xp, sc) = (b.nl.ptr, b.nw.ptr, b.nx.ptr, b.ns.ptr);
                self.lp("nq_list", (tiles, 1), 256, &mut args![tab, entp, nx, prsp, ea, msk, lst, lw, xp, sc])?;
                self.lp("nq_e2p", (3, tiles), 256, &mut args![tab, entp, nx, prsp, lst, lw, xp, sc, eo])?;
            } else {
                static S3_MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                static USE_C2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let s3_max = *S3_MAX.get_or_init(|| env_usize("NEMO_NQ_S3", 16) as u32);
                let use_c2 = *USE_C2.get_or_init(|| env_bool("NEMO_NQ_C2", true));
                if p <= s3_max { self.lp("nq_e2_s3", (p, 3), 256, &mut args![tab, ids, prsp, ea, eo])?; }
                else { self.lp(if use_c2 { "nq_e2_c2" } else { "nq_e2" }, (p, 1), 256, &mut args![tab, ids, prsp, ea, eo])?; }
            }
            }
        } else if pf_moe {
            // tiles of <= 64 pairs of one expert, grouped on the device; both stages on the FP8 tensor cores
            let (zq, zs) = self.kp("pack z", || Ok(self.tc.as_ref().unwrap().gx.pack_mx8(z, 768, 768, m, 0, self.cs())?))?;
            let (entp, prsp, nx, est, pp, asp, tiles) = (b.ent.ptr, b.prs.ptr, b.nexp.ptr, b.est.ptr, p as i32, ea + (self.mmax * 10 * 4096) as u64, (512 + p / 64) as u32);
            self.lp("np_tiles", (1, 1), 1024, &mut args![ids, pp, est, entp, nx])?;
            self.lp("np_fill", (512, 1), 256, &mut args![ids, pp, est, prsp])?;
            self.lp("np_e1", (32, tiles), 256, &mut args![tab, entp, nx, prsp, zq, zs, ea, asp])?;
            let (mask, maxc) = (asp + (self.mmax * 10 * 128) as u64, self.skip_max);
            self.lp("np_mask", (tiles, 1), 256, &mut args![entp, nx, ea, mask, maxc])?;
            self.lp("np_e2", (6, tiles), 256, &mut args![tab, entp, nx, prsp, ea, asp, eo, mask])?;
        } else if self.tc.is_some() && m >= TC_MIN {
            // group the (row, k) pairs by expert on the host so each used expert's weights are read once
            self.s.sync()?;
            let idv: Vec<i32> = b.ids.download(m * 10)?;
            let mut order: Vec<u32> = (0..(m * 10) as u32).collect();
            order.sort_unstable_by_key(|&q| (idv[q as usize], q));
            let (mut ent, mut i) = (Vec::with_capacity(512 * 3), 0usize);
            while i < order.len() {
                let e = idv[order[i] as usize]; let st = i;
                while i < order.len() && idv[order[i] as usize] == e { i += 1; }
                ent.extend_from_slice(&[e, st as i32, (i - st) as i32]);
            }
            let ne = (ent.len() / 3) as u32;
            b.ent.upload(&ent)?; b.prs.upload(&order)?;
            cuda::ctx_sync()?;      // a small pageable upload may return before it reaches the device, and is not ordered with stream s
            let (entp, prsp) = (b.ent.ptr, b.prs.ptr);
            self.pm("moe route+group");
            self.l("nm_xexp1", (32, ne), 256, &mut args![tab, entp, prsp, z, ea])?;
            self.pm("moe w1");
            if self.expert_a8 && self.expert_a8_2 { self.q8(ea, 4096, 4096, 32, 0, m * 10)?; }
            self.pm("moe q8");
            if self.sparse_w2 {
                self.l("nm_dx2_sp", (2, p), 192, &mut args![tab, ids, prsp, ea, eo])?;
            } else {
                self.l("nm_xexp2", (6, ne), 256, &mut args![tab, entp, prsp, ea, eo])?;
            }
            self.pm("moe w2");
        } else if env_bool("NEMO_DEXP", true) {
            // decode: group the pairs by expert on the device, read each used expert once
            let (entp, prsp, nx, pp) = (b.ent.ptr, b.prs.ptr, b.nexp.ptr, p as i32);
            self.pm("dmoe route+down");
            if !grouped { self.l(if self.fuse { "nm_group2" } else { "nm_group" }, (1, 1), 512, &mut args![ids, pp, entp, prsp, nx])?; }
            if self.kprof.is_some() { self.cs().sync()?; let ne: Vec<i32> = b.nexp.download(1)?; let (l, e) = self.kexp.get(); self.kexp.set((l + 1, e + ne[0] as u64)); }
            self.pm("dmoe group");
            if env_bool("NEMO_DX", true) {
                let snap = (self.expert_a8 && self.expert_a8_2) as i32;
                match env_usize("NEMO_DX1_L", 16) {
                    16 => self.l("nm_dx1c", (128, p), 256, &mut args![tab, entp, prsp, nx, z, ea, snap])?,
                    32 => self.l("nm_dx1c8", (64, p), 256, &mut args![tab, entp, prsp, nx, z, ea, snap])?,
                    l @ (2 | 4) => { let kn = if l == 4 { "nm_dx1_l4" } else { "nm_dx1_l2" }; self.l(kn, ((4096 * l / 256) as u32, p), 256, &mut args![tab, entp, prsp, nx, z, ea, snap])?; }
                    _ => { let snapz = 0i32; self.l("nm_dx1_r1", (128, p), 256, &mut args![tab, entp, prsp, nx, z, ea, snap, snapz])?; }      // z is snapped by nm_route2
                }
                self.pm("dmoe w1");
                if self.sparse_w2 {
                    if self.dk & DK_E2 != 0 {
                        self.lp("nd_e2", (2, p), 256, &mut args![tab, ids, prsp, ea, eo])?;
                    } else if m == 1 {
                        self.l("nm_dx2_sp4", (4, p), 96, &mut args![tab, ids, prsp, ea, eo])?;
                    } else {
                        self.l("nm_dx2_sp", (2, p), 192, &mut args![tab, ids, prsp, ea, eo])?;
                    }
                } else {
                    self.l("nm_dx2", (48, p), 256, &mut args![tab, entp, prsp, nx, ea, eo])?;
                }
            } else {
                self.l("nm_dexp1", (128, p), 256, &mut args![tab, entp, prsp, nx, z, ea])?;
                self.pm("dmoe w1");
                if self.expert_a8 && self.expert_a8_2 { self.q8(ea, 4096, 4096, 32, 0, m * 10)?; }
                self.pm("dmoe q8");
                self.l("nm_dexp2", (96, p), 256, &mut args![tab, entp, prsp, nx, ea, eo])?;
            }
            self.pm("dmoe w2");
        } else {
            self.l("nm_exp1", (512, p), 256, &mut args![tab, ids, z, ldz, ea])?;
            if self.expert_a8 && self.expert_a8_2 { self.q8(ea, 4096, 4096, 32, 0, m * 10)?; }
            self.l("nm_exp2", (96, p), 256, &mut args![tab, ids, ea, eo])?;
        }
        let ey = b.ey.ptr;
        if self.fuse {
            let (en, eyn) = (mo.enorm, b.eyn.ptr);
            self.l(if half { "nq_comb" } else { "nm_combine_norm" }, (m as u32, 1), 256, &mut args![eo, wts, en, eyn])?;
        } else {
            self.l("nm_combine", (m as u32, 1), 256, &mut args![eo, wts, ey])?;
            self.norm(ey, 768, 768, mo.enorm, b.eyn.ptr, 768, m)?;
        }
        if let Some((li, buf)) = trial { self.trial_answer(li, buf, m)?; self.norm(ey, 768, 768, mo.enorm, b.eyn.ptr, 768, m)?; }
        if self.fuse && m < TC_MIN {
            let (x, ldx, y, ldy, mm) = (b.eyn.ptr, 768i32, b.ro.ptr, D as i32, m as i32);
            if let Some(&(wc, ws)) = self.mx8.get(&mo.up) {
                self.l("nm_gemv768_fp8", ((D / 16) as u32, 1), 256, &mut args![wc, ws, x, ldx, y, ldy, mm])?;
            } else {
                let w = mo.up;
                self.l("nm_gemv768", ((D / 16) as u32, 1), 256, &mut args![w, x, ldx, y, ldy, mm])?;
            }
        } else { self.gemm(mo.up, b.eyn.ptr, 768, b.ro.ptr, D, true, D, 768, m)?; }
        self.pm("moe routed");
        Ok(())
    }

    /// Run the backbone over `rows` (rows of one sequence must be consecutive and in position order, continuing that
    /// sequence's state). Leaves the final-normed hidden states in hfin [m][3072].
    pub fn forward(&mut self, rows: &[Row]) -> R<()> { self.forward_x(rows, false) }
    /// Prefill pass with optional vision embedding overrides (`src_idx[k]` in `img_ptr` -> row `dst_row[k]` in `rows`).
    pub fn forward_img(&mut self, rows: &[Row], img_ptr: u64, src_idx: &[i32], dst_row: &[i32]) -> R<()> {
        if src_idx.is_empty() { return self.forward(rows); }
        self.img_ovr_src.upload(src_idx)?;
        self.img_ovr_dst.upload(dst_row)?;
        cuda::ctx_sync()?;
        self.img_ovr.set(Some((img_ptr, src_idx.len())));
        let res = self.forward_x(rows, false);
        self.img_ovr.set(None);
        res
    }
    pub fn has_vision(&self) -> bool { self.vision.is_some() }
    pub fn encode_images(&self, images: &[crate::server::ImageInput]) -> R<DBuf> {
        let vis = self.vision.as_ref().ok_or("model loaded without vision encoder (--no-vision / NEMO_VISION=0)")?;
        let tc = self.tc.as_ref().ok_or("vision encoder requires NEMO_TC=1")?;
        vis.encode_images(images, tc, self.mmax, self.skp.ptr, &self.s)
    }
    /// Speculative verify pass: as `forward`, with at most SNAP + 1 rows per sequence, keeping a state snapshot after every
    /// row but the last. Follow with `commit(slot, accepted)` for each sequence.
    pub fn forward_spec(&mut self, rows: &[Row]) -> R<()> { self.forward_x(rows, true) }
    /// Branching tree verify pass (m < TC_MIN, <= SNAP nodes per sequence): `tpar[i]` is local parent (-1 for root, 0..t-1),
    /// `tbase[i]` is slot.len, `tmask[i]` is bitmask of ancestor local indices (including self). Leaves live slot.s/tails
    /// untouched; follow with `commit_tree(slot, &accepted_path)` for each sequence.
    pub fn forward_spec_tree(&mut self, rows: &[Row], tpar: &[i32], tbase: &[i32], tmask: &[u32]) -> R<()> {
        let m = rows.len();
        if m == 0 || m >= TC_MIN { return Err(format!("forward_spec_tree: {m} rows (must be 1..{})", TC_MIN - 1).into()); }
        if tpar.len() != m || tbase.len() != m || tmask.len() != m { return Err("forward_spec_tree: metadata length mismatch".into()); }
        let (mut tok, mut rpos) = (vec![0i32; m], vec![0i32; m]);
        let (mut gfirst, mut gcnt, mut glast): (Vec<i32>, Vec<i32>, Vec<i32>) = (vec![], vec![], vec![]);
        for (i, r) in rows.iter().enumerate() {
            if r.pos >= self.maxpos { return Err(format!("position {} beyond maxpos {}", r.pos, self.maxpos).into()); }
            tok[i] = r.tok as i32;
            let cont = i > 0 && rows[i - 1].slot == r.slot;
            if cont {
                if rows[i - 1].pos + 1 != r.pos { return Err("tree rows of a sequence must have consecutive temporary KV positions".into()); }
                rpos[i] = rpos[i - 1] + 1; *gcnt.last_mut().unwrap() += 1; *glast.last_mut().unwrap() = i as i32;
            } else {
                if r.pos != self.slots[r.slot].len { return Err(format!("slot {} is at {} tokens, tree root says {}", r.slot, self.slots[r.slot].len, r.pos).into()); }
                gfirst.push(i as i32); gcnt.push(1); glast.push(i as i32);
            }
        }
        let ng = gfirst.len();
        if gcnt.iter().any(|&c| c as usize > SNAP) { return Err("forward_spec_tree: more than SNAP nodes for a sequence".into()); }
        self.g4_on.set(self.g4_mode == 2 || (self.g4_mode == 1 && ng > 1));
        let st = self.pstride(m);
        let (mut tails, mut gstate, mut snaps, mut snapt) = (vec![0u64; 32 * st], vec![0u64; 32 * st], vec![0u64; 32 * st], vec![0u64; 32 * st]);
        for gi in 0..self.gdp.len() {
            for (i, r) in rows.iter().enumerate() {
                let sl = &self.slots[r.slot];
                let t = rpos[i] as usize;
                tails[gi * st + i] = sl.tp(0) + (gi * 3 * GDP_C * 2) as u64;
                snaps[gi * st + i] = sl.sp(t + 1) + (gi * 24 * 8192 * 4) as u64;
                snapt[gi * st + i] = sl.tp(t + 1) + (gi * 3 * GDP_C * 2) as u64;
            }
            for g in 0..ng { gstate[gi * st + g] = self.slots[rows[gfirst[g] as usize].slot].sp(0) + (gi * 24 * 8192 * 4) as u64; }
        }
        let mut soff = 0usize;
        let any_sparse = self.prep_att(rows, false, &mut soff)?;
        self.pass.set(None);
        if slog() { let sl: Vec<usize> = gfirst.iter().map(|&f| rows[f as usize].slot).collect(); self.stage_logs(&sl, &gcnt, false, &mut soff)?; }
        let b = &self.b;
        self.stage_htod(b.tok.ptr, &mut soff, &tok)?; self.stage_htod(b.rpos.ptr, &mut soff, &rpos)?;
        self.stage_htod(b.gfirst.ptr, &mut soff, &gfirst)?; self.stage_htod(b.gcnt.ptr, &mut soff, &gcnt)?; self.stage_htod(b.glast.ptr, &mut soff, &glast)?;
        self.stage_htod(b.tails.ptr, &mut soff, &tails)?; self.stage_htod(b.gstate.ptr, &mut soff, &gstate)?;
        self.stage_htod(b.snaps.ptr, &mut soff, &snaps)?; self.stage_htod(b.snapt.ptr, &mut soff, &snapt)?;
        self.stage_htod(b.tpar.ptr, &mut soff, tpar)?; self.stage_htod(b.tbase.ptr, &mut soff, tbase)?; self.stage_htod(b.tmask.ptr, &mut soff, tmask)?;
        self.tree_on.set(true);
        let res = if self.graphs_on && self.prof.is_none() && self.kprof.is_none() && self.taps.borrow().is_none() && self.img_ovr.get().is_none() {
            let key = (m, ng, true, any_sparse, true);
            if !self.graphs.borrow().contains_key(&key) {
                self.s.begin_capture()?;
                let r = self.blocks_pass(m, ng, true, any_sparse);
                let g = self.s.end_capture()?;
                r?;
                self.graphs.borrow_mut().insert(key, g);
            }
            self.s.launch_graph(&self.graphs.borrow()[&key]).map_err(|e| e.into())
        } else { self.blocks_pass(m, ng, true, any_sparse) };
        self.tree_on.set(false);
        res?;
        self.s.sync()?;
        Ok(())
    }
    /// After forward_spec_tree for slot `i`: commit the accepted root-to-node `path` (local node indices, path[0] == 0).
    /// Call once per pass. The accepted node's snapshot becomes the live GDP state/tail; compacts accepted KV/IK entries, and advances slot.len.
    pub fn commit_tree(&mut self, i: usize, path: &[usize]) -> R<()> {
        if path.is_empty() || path[0] != 0 || path.iter().any(|&n| n >= SNAP) { return Err("commit_tree: bad accepted path".into()); }
        let last = *path.last().unwrap();
        let base = self.slots[i].len;
        let sl = &self.slots[i];
        #[repr(C)] #[derive(Clone, Copy)]
        struct KvMoves { src: [i32; 16], dst: [i32; 16], n: i32 }
        let mut mv = KvMoves { src: [0; 16], dst: [0; 16], n: 0 };
        for (d, &node) in path.iter().enumerate().skip(1) {
            if node != d {
                mv.src[mv.n as usize] = node as i32;
                mv.dst[mv.n as usize] = d as i32;
                mv.n += 1;
            }
        }
        if mv.n > 0 {
            let (kp, vp, ikp, cpos, base_) = (sl.k.ptr, sl.v.ptr, sl.ik.ptr, self.cpos, base as i32);
            self.l("nm_kv_compact", ((NATT - 1) as u32, 1), 128, &mut args![kp, vp, ikp, cpos, base_, mv])?;
        }
        self.slots[i].at.swap(0, last + 1); if slog() { self.slots[i].pend = path.to_vec(); }
        self.slots[i].len = base + path.len();
        Ok(())
    }
    /// After forward_spec with `w` rows for slot `i`: keep the first `accepted` (1..=w) rows, roll the rest back.
    /// Call once per pass: the snapshot after the last kept row becomes the live state (no copy).
    pub fn commit(&mut self, i: usize, accepted: usize, w: usize) -> R<()> {
        if accepted == 0 || accepted > w || w > SNAP + 1 { return Err("commit: bad accepted count".into()); }
        if accepted < w {
            self.slots[i].at.swap(0, accepted); if slog() { self.slots[i].pend = (0..accepted).collect(); }
            self.slots[i].len -= w - accepted;
        }
        Ok(())
    }
    /// per-row attention cache pointers and key counts; when `mtp_only` and `m < TC_MIN`, only layer NATT-1 is uploaded
    fn prep_att(&self, rows: &[Row], mtp_only: bool, stage_off: &mut usize) -> R<bool> {
        let m = rows.len();
        let st = self.pstride(m);
        let nk: Vec<i32> = rows.iter().map(|r| r.pos as i32 + 1).collect();
        let b = &self.b;
        if m < TC_MIN {
            self.stage_htod(b.nk.ptr, stage_off, &nk)?;
            if mtp_only {
                let ai = NATT - 1;
                let loff = (ai * st * 8) as u64;
                let mut cp = [[0u64; TC_MIN]; 6];
                for (i, r) in rows.iter().enumerate() {
                    let sl = &self.slots[r.slot];
                    let (kb, vb, ib) = (sl.k.ptr + (ai * self.cpos * 512) as u64, sl.v.ptr + (ai * self.cpos * 512) as u64, sl.ik.ptr + (ai * self.cpos * 256) as u64);
                    cp[0][i] = kb + (r.pos * 512) as u64; cp[1][i] = vb + (r.pos * 512) as u64; cp[2][i] = ib + (r.pos * 256) as u64;
                    cp[3][i] = kb; cp[4][i] = vb; cp[5][i] = ib;
                }
                for (k, dst) in [b.kdst.ptr, b.vdst.ptr, b.ikdst.ptr, b.kc.ptr, b.vc.ptr, b.ikc.ptr].iter().enumerate() {
                    self.stage_htod(dst + loff, stage_off, &cp[k][..m])?;
                }
            } else {
                let mut cp = vec![vec![0u64; NATT * st]; 6];
                for ai in 0..NATT - 1 {
                    for (i, r) in rows.iter().enumerate() {
                        let sl = &self.slots[r.slot];
                        let (kb, vb, ib) = (sl.k.ptr + (ai * self.cpos * 512) as u64, sl.v.ptr + (ai * self.cpos * 512) as u64, sl.ik.ptr + (ai * self.cpos * 256) as u64);
                        cp[0][ai * st + i] = kb + (r.pos * 512) as u64; cp[1][ai * st + i] = vb + (r.pos * 512) as u64; cp[2][ai * st + i] = ib + (r.pos * 256) as u64;
                        cp[3][ai * st + i] = kb; cp[4][ai * st + i] = vb; cp[5][ai * st + i] = ib;
                    }
                }
                for (k, dst) in [b.kdst.ptr, b.vdst.ptr, b.ikdst.ptr, b.kc.ptr, b.vc.ptr, b.ikc.ptr].iter().enumerate() {
                    self.stage_htod(*dst, stage_off, &cp[k][..(NATT - 1) * st])?;
                }
            }
        } else {
            let mut cp = vec![vec![0u64; NATT * st]; 6];
            let (a0, a1) = if mtp_only { (NATT - 1, NATT) } else { (0, NATT) };
            for ai in a0..a1 {
                for (i, r) in rows.iter().enumerate() {
                    let sl = &self.slots[r.slot];
                    let (kb, vb, ib) = (sl.k.ptr + (ai * self.cpos * 512) as u64, sl.v.ptr + (ai * self.cpos * 512) as u64, sl.ik.ptr + (ai * self.cpos * 256) as u64);
                    cp[0][ai * st + i] = kb + (r.pos * 512) as u64; cp[1][ai * st + i] = vb + (r.pos * 512) as u64; cp[2][ai * st + i] = ib + (r.pos * 256) as u64;
                    cp[3][ai * st + i] = kb; cp[4][ai * st + i] = vb; cp[5][ai * st + i] = ib;
                }
            }
            b.nk.upload(&nk)?;
            b.kdst.upload(&cp[0])?; b.vdst.upload(&cp[1])?; b.ikdst.upload(&cp[2])?; b.kc.upload(&cp[3])?; b.vc.upload(&cp[4])?; b.ikc.upload(&cp[5])?;
            cuda::ctx_sync()?;
        }
        Ok(nk.iter().any(|&n| n as usize > TOPK))
    }
    /// MTP head over `rows`: row = (slot, position q of the hidden state, tok = the token at q+1); row i's hidden state is
    /// row src[i] of the last backbone pass (`from_mtp` false) or of the previous MTP pass (true). Leaves the MTP hidden
    /// states (whose logits predict the token at q+2) in hm, and writes the head's attention cache at position q.
    pub fn mtp(&mut self, rows: &[Row], from_mtp: bool, src: &[usize]) -> R<()> { self.mtp_ex(rows, from_mtp, src, true) }
    /// prompt reading: only the head's attention cache entries are wanted (hm is not written). Large passes stop after them.
    pub fn mtp_cache(&mut self, rows: &[Row], src: &[usize]) -> R<()> {
        self.cache_only.set(self.pf & PF_MTP != 0 && rows.len() >= TC_MIN);
        let r = self.mtp_ex(rows, false, src, true);
        self.cache_only.set(false);
        r
    }
    pub fn mtp_img(&mut self, rows: &[Row], from_mtp: bool, src: &[usize], img_ptr: u64, src_idx: &[i32], dst_row: &[i32]) -> R<()> {
        if src_idx.is_empty() { return self.mtp(rows, from_mtp, src); }
        self.img_ovr_src.upload(src_idx)?;
        self.img_ovr_dst.upload(dst_row)?;
        cuda::ctx_sync()?;
        self.img_ovr.set(Some((img_ptr, src_idx.len())));
        self.cache_only.set(!from_mtp && self.pf & PF_MTP != 0 && rows.len() >= TC_MIN);
        let res = self.mtp_ex(rows, from_mtp, src, true);
        self.cache_only.set(false);
        self.img_ovr.set(None);
        res
    }
    pub fn mtp_ex(&mut self, rows: &[Row], from_mtp: bool, src: &[usize], sync: bool) -> R<()> {
        self.mtp_ex_tree(rows, from_mtp, src, None, None, sync)
    }
    pub fn mtp_ex_tree(&mut self, rows: &[Row], from_mtp: bool, src: &[usize], tbase: Option<&[i32]>, tmask: Option<&[u32]>, sync: bool) -> R<()> {
        self.g4_on.set(self.g4_mode != 0);
        let m = rows.len();
        if self.mtp.is_none() { return Err("model loaded without the MTP head".into()); }
        if m == 0 || m > self.mmax { return Err("mtp: bad row count".into()); }
        if rows.iter().any(|r| r.pos >= self.maxpos) { return Err("mtp: position beyond maxpos".into()); }
        let is_tree = tbase.is_some() && tmask.is_some();
        if is_tree && m >= TC_MIN { return Err("mtp_ex_tree: tree mode requires m < TC_MIN".into()); }
        let mut soff = 0usize;
        let any_sparse = self.prep_att(rows, true, &mut soff)?;
        self.pass.set(if !is_tree && rows.windows(2).all(|w| w[0].slot == w[1].slot && w[0].pos + 1 == w[1].pos) { Some((rows[0].slot, rows[0].pos)) } else { None });
        let b = &self.b;
        let tok: Vec<i32> = rows.iter().map(|r| r.tok as i32).collect();
        if m < TC_MIN {
            self.stage_htod(b.tok.ptr, &mut soff, &tok)?;
            if let (Some(tb), Some(tm)) = (tbase, tmask) {
                self.stage_htod(b.tbase.ptr, &mut soff, tb)?;
                self.stage_htod(b.tmask.ptr, &mut soff, tm)?;
            }
        } else { b.tok.upload(&tok)?; cuda::ctx_sync()?; }
        if src.len() != m { return Err("mtp: one source row per row".into()); }
        let hbase = if from_mtp { b.hm.ptr } else { b.hfin.ptr };
        let hsrc = b.hs.ptr;
        if src.windows(2).all(|w| w[1] == w[0] + 1) { cuda::copy_d2d(hsrc, hbase + (src[0] * D * 2) as u64, m * D * 2, &self.s)?; }
        else { for (i, &r) in src.iter().enumerate() { cuda::copy_d2d(hsrc + (i * D * 2) as u64, hbase + (r * D * 2) as u64, D * 2, &self.s)?; } }
        self.tree_on.set(is_tree);
        let res = if self.graphs_on && m < TC_MIN && self.prof.is_none() && self.kprof.is_none() && self.img_ovr.get().is_none() {
            let key = (m, any_sparse, is_tree);
            if !self.mtp_graphs.borrow().contains_key(&key) {
                self.s.begin_capture()?;
                let r = self.mtp_pass(m, any_sparse);
                let g = self.s.end_capture()?;
                r?;
                self.mtp_graphs.borrow_mut().insert(key, g);
            }
            self.s.launch_graph(&self.mtp_graphs.borrow()[&key]).map_err(|e| e.into())
        } else { self.mtp_pass(m, any_sparse) };
        self.tree_on.set(false);
        res?;
        if sync { self.s.sync()?; }
        Ok(())
    }
    /// the MTP block's launches after the embedding lookup and hidden-state gather
    fn mtp_pass(&self, m: usize, any_sparse: bool) -> R<()> {
        let (b, mt) = (&self.b, self.mtp.as_ref().unwrap());
        let (r, hsrc, ld, n_) = (b.r.ptr, b.hs.ptr, D as i32, D as i32);
        let (emb, tokp) = (self.emb, b.tok.ptr);
        self.l("nm_embed", (m as u32, 1), 256, &mut args![emb, tokp, r])?;
        if let Some((img_ptr, n_ovr)) = self.img_ovr.get() {
            let (sp, dp) = (self.img_ovr_src.ptr, self.img_ovr_dst.ptr);
            self.l("nm_embed_override", (n_ovr as u32, 1), 256, &mut args![img_ptr, sp, dp, r])?;
        }
        self.norm(r, 3 * D, D, mt.norm_e, b.t1.ptr, D, m)?;
        self.norm(hsrc, D, D, mt.norm_h, b.t2.ptr, D, m)?;
        let (t1, t2, mc) = (b.t1.ptr, b.t2.ptr, b.mc.ptr);
        self.l("nm_cat", (m as u32, 1), 256, &mut args![t1, ld, n_, t2, ld, n_, mc])?;
        self.lin8(mt.lin, mc, 2 * D, b.r0.ptr, D, D, 2 * D, m)?;
        if self.cache_only.get() { self.norm(b.r0.ptr, D, D, mt.att_norm, b.xmix.ptr, D, m)?; return self.att_cache(NATT - 1, m); }
        let early = self.overlap && self.overlap2 && m < TC_MIN;
        if early {
            self.norm(b.r0.ptr, D, D, mt.sc_norm, b.xsc.ptr, D, m)?;
            self.ev_fork.record(&self.s)?; self.ev_fork.wait_on(&self.s2)?;
            self.side.set(true);
            let res = self.routed(&mt.moe, m);
            self.side.set(false);
            res?;
            self.ev_join.record(&self.s2)?;
            self.norm(b.r0.ptr, D, D, mt.att_norm, b.xmix.ptr, D, m)?;
            self.att_mix(NATT - 1, m, any_sparse)?;
            let (mo, r0, r1) = (b.mo.ptr, b.r0.ptr, b.r1.ptr);
            self.l("nm_add", (m as u32, 1), 256, &mut args![mo, ld, r0, ld, r1, ld, n_])?;
            self.norm(r1, D, D, mt.ffn_norm, b.xffn.ptr, D, m)?;
            self.ffn(mt.moe.sw1, mt.moe.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, false)?;
            self.ev_join.wait_on(&self.s)?;
        } else {
            self.norm(b.r0.ptr, D, D, mt.att_norm, b.xmix.ptr, D, m)?;
            self.att_mix(NATT - 1, m, any_sparse)?;
            let (mo, r0, r1) = (b.mo.ptr, b.r0.ptr, b.r1.ptr);
            self.l("nm_add", (m as u32, 1), 256, &mut args![mo, ld, r0, ld, r1, ld, n_])?;
            self.norm(r1, D, D, mt.ffn_norm, b.xffn.ptr, D, m)?;
            self.norm(r0, D, D, mt.sc_norm, b.xsc.ptr, D, m)?;
            self.routed(&mt.moe, m)?;
            self.ffn(mt.moe.sw1, mt.moe.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, false)?;
        }
        let (ro, fo, r1) = (b.ro.ptr, b.fo.ptr, b.r1.ptr);
        self.l("nm_add", (m as u32, 1), 256, &mut args![ro, ld, fo, ld, t1, ld, n_])?;
        self.l("nm_add", (m as u32, 1), 256, &mut args![t1, ld, r1, ld, t2, ld, n_])?;
        self.norm(t2, D, D, mt.norm, b.hm.ptr, D, m)?;
        Ok(())
    }
    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// every launch of one backbone pass (embedding .. final read); the per-pass host arrays are already uploaded
    fn blocks_pass(&self, m: usize, ng: usize, snap: bool, any_sparse: bool) -> R<()> {
        let b = &self.b;
        let (emb, tokp, r) = (self.emb, b.tok.ptr, b.r.ptr);
        self.l("nm_embed", (m as u32, 1), 256, &mut args![emb, tokp, r])?;
        if let Some((img_ptr, n_ovr)) = self.img_ovr.get() {
            let (sp, dp) = (self.img_ovr_src.ptr, self.img_ovr_dst.ptr);
            self.l("nm_embed_override", (n_ovr as u32, 1), 256, &mut args![img_ptr, sp, dp, r])?;
        }
        self.pm("setup");
        if self.fuse { return self.blocks_fused(m, ng, snap, any_sparse); }
        for bi in 0..self.blocks.len() {
            let blk = &self.blocks[bi];
            self.read(&blk.att_port, b.xmix.ptr, m)?;
            if let Some(mo) = &blk.moe { self.read(&mo.sc, b.xsc.ptr, m)?; }
            self.pm("read/write");
            match blk.mix { Mix::Gdp(gi) => self.gdp_mix(gi, m, ng, snap)?, Mix::Att(ai) => self.att_mix(ai, m, any_sparse)? }
            self.write(&blk.att_port, b.mo.ptr, 0, m)?;
            match blk.ffn {
                Ffn::None => {}
                Ffn::Dense => {
                    let sn = self.read_q8(&blk.ffn_port, b.xffn.ptr, m)?;
                    self.ffn(blk.dw1, blk.dw2, 12288, b.xffn.ptr, b.fo.ptr, m, sn)?;
                    self.write(&blk.ffn_port, b.fo.ptr, 0, m)?;
                }
                Ffn::Moe => {
                    let mo = blk.moe.as_ref().unwrap();
                    let sn = self.read_q8(&blk.ffn_port, b.xffn.ptr, m)?;
                    self.routed(mo, m)?;
                    self.ffn(mo.sw1, mo.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, sn)?;
                    self.write(&blk.ffn_port, b.ro.ptr, b.fo.ptr, m)?;
                }
            }
            if let Some(t) = self.taps.borrow_mut().as_mut() {
                self.s.sync()?;
                let raw: Vec<u16> = b.r.download(m * 3 * D)?;
                t.push(raw.iter().map(|&x| bf16_to_f32(x)).collect());
            }
        }
        if self.full { self.read(&self.readout, b.hfin.ptr, m)?; }
        Ok(())
    }

    /// the block loop with every residual write fused with the reads that follow it (NEMO_FUSE)
    fn blocks_fused(&self, m: usize, ng: usize, snap: bool, any_sparse: bool) -> R<()> {
        let b = &self.b;
        let q8 = self.trunk_q8;
        let nb = self.blocks.len();
        // the reads that open block i (or the final readout after the last block)
        let opening = |i: usize| -> Vec<([f32; 3], u64, u64, bool)> {
            if i < nb {
                let blk = &self.blocks[i];
                let mut v = vec![(blk.att_port.read, blk.att_port.norm, b.xmix.ptr, false)];
                if let Some(mo) = &blk.moe { v.push((mo.sc.read, mo.sc.norm, b.xsc.ptr, false)); }
                v
            } else if self.full { vec![(self.readout.read, self.readout.norm, b.hfin.ptr, false)] } else { vec![] }
        };
        self.read(&self.blocks[0].att_port, b.xmix.ptr, m)?;
        if let Some(mo) = &self.blocks[0].moe { self.read(&mo.sc, b.xsc.ptr, m)?; }
        for bi in 0..nb {
            let blk = &self.blocks[bi];
            let early = self.overlap && self.overlap2 && (m < TC_MIN || self.ovl_pf) && blk.moe.is_some() && matches!(blk.ffn, Ffn::Moe);
            if early {
                self.ev_fork.record(&self.s)?; self.ev_fork.wait_on(&self.s2)?;
                self.side.set(true);
                let r = self.routed(blk.moe.as_ref().unwrap(), m);
                self.side.set(false);
                r?;
                self.ev_join.record(&self.s2)?;
            }
            match blk.mix { Mix::Gdp(gi) => self.gdp_mix(gi, m, ng, snap)?, Mix::Att(ai) => self.att_mix(ai, m, any_sparse)? }
            let next = opening(bi + 1);
            match blk.ffn {
                Ffn::None => self.write_reads(&blk.att_port, b.mo.ptr, 0, m, &next)?,
                Ffn::Dense => {
                    self.write_ffn(blk, blk.dw1, m, q8)?;
                    self.ffn(blk.dw1, blk.dw2, 12288, b.xffn.ptr, b.fo.ptr, m, q8)?;
                    self.write_reads(&blk.ffn_port, b.fo.ptr, 0, m, &next)?;
                }
                Ffn::Moe => {
                    let mo = blk.moe.as_ref().unwrap();
                    self.write_ffn(blk, mo.sw1, m, q8)?;
                    if early {
                        self.ffn(mo.sw1, mo.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, q8)?;
                        self.ev_join.wait_on(&self.s)?;
                    } else if self.overlap && m < TC_MIN {
                        // shared expert on the side stream, routed experts on the main one; join before the write
                        self.ev_fork.record(&self.s)?; self.ev_fork.wait_on(&self.s2)?;
                        self.side.set(true);
                        let r = self.ffn(mo.sw1, mo.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, q8);
                        self.side.set(false);
                        r?;
                        self.ev_join.record(&self.s2)?;
                        self.routed(mo, m)?;
                        self.ev_join.wait_on(&self.s)?;
                    } else {
                        self.routed(mo, m)?;
                        self.ffn(mo.sw1, mo.sw2, 4096, b.xffn.ptr, b.fo.ptr, m, q8)?;
                    }
                    self.write_reads(&blk.ffn_port, b.ro.ptr, b.fo.ptr, m, &next)?;
                }
            }
            if let Some(t) = self.taps.borrow_mut().as_mut() {
                self.s.sync()?;
                let raw: Vec<u16> = b.r.download(m * 3 * D)?;
                t.push(raw.iter().map(|&x| bf16_to_f32(x)).collect());
            }
        }
        Ok(())
    }

    fn forward_x(&mut self, rows: &[Row], snap: bool) -> R<()> {
        let m = rows.len();
        if m == 0 || m > self.mmax { return Err(format!("forward: {m} rows (max {})", self.mmax).into()); }
        let (mut tok, mut rpos, mut nk) = (vec![0i32; m], vec![0i32; m], vec![0i32; m]);
        let (mut gfirst, mut gcnt, mut glast): (Vec<i32>, Vec<i32>, Vec<i32>) = (vec![], vec![], vec![]);
        for (i, r) in rows.iter().enumerate() {
            if r.pos >= self.maxpos { return Err(format!("position {} beyond maxpos {}", r.pos, self.maxpos).into()); }
            tok[i] = r.tok as i32; nk[i] = r.pos as i32 + 1;
            let cont = i > 0 && rows[i - 1].slot == r.slot;
            if cont { if rows[i - 1].pos + 1 != r.pos { return Err("rows of a sequence must be consecutive".into()); } rpos[i] = rpos[i - 1] + 1; *gcnt.last_mut().unwrap() += 1; *glast.last_mut().unwrap() = i as i32; }
            else { if r.pos != self.slots[r.slot].len { return Err(format!("slot {} is at {} tokens, row says {}", r.slot, self.slots[r.slot].len, r.pos).into()); } gfirst.push(i as i32); gcnt.push(1); glast.push(i as i32); }
        }
        let ng = gfirst.len();
        self.g4_on.set(self.g4_mode == 2 || (self.g4_mode == 1 && ng > 1));
        let _ = &nk;
        if snap && gcnt.iter().any(|&c| c as usize > SNAP + 1) { return Err("forward_spec: more than SNAP + 1 rows for a sequence".into()); }
        let st = self.pstride(m);
        let (mut tails, mut gstate, mut snaps, mut snapt) = (vec![0u64; 32 * st], vec![0u64; 32 * st], vec![0u64; 32 * st], vec![0u64; 32 * st]);
        for gi in 0..self.gdp.len() {
            for (i, r) in rows.iter().enumerate() {
                let sl = &self.slots[r.slot];
                tails[gi * st + i] = sl.tp(0) + (gi * 3 * GDP_C * 2) as u64;
                // snapshot after every row of a group except its last (whose state is the live state)
                let t = rpos[i] as usize;
                if snap && !(i + 1 == m || rows[i + 1].slot != r.slot) {
                    snaps[gi * st + i] = sl.sp(t + 1) + (gi * 24 * 8192 * 4) as u64;
                    snapt[gi * st + i] = sl.tp(t + 1) + (gi * 3 * GDP_C * 2) as u64;
                }
            }
            for g in 0..ng { gstate[gi * st + g] = self.slots[rows[gfirst[g] as usize].slot].sp(0) + (gi * 24 * 8192 * 4) as u64; }
        }
        let mut soff = 0usize;
        let any_sparse = self.prep_att(rows, false, &mut soff)?;
        if slog() {
            let sl: Vec<usize> = gfirst.iter().map(|&f| rows[f as usize].slot).collect();
            if snap { if m >= TC_MIN { return Err("forward_spec: too many rows".into()); } self.stage_logs(&sl, &gcnt, true, &mut soff)?; } else { for i in sl { self.settle(i)?; } }
        }
        self.pass.set(if ng == 1 { Some((rows[0].slot, rows[0].pos)) } else { None });
        let b = &self.b;
        if m < TC_MIN {
            self.stage_htod(b.tok.ptr, &mut soff, &tok)?; self.stage_htod(b.rpos.ptr, &mut soff, &rpos)?;
            self.stage_htod(b.gfirst.ptr, &mut soff, &gfirst)?; self.stage_htod(b.gcnt.ptr, &mut soff, &gcnt)?; self.stage_htod(b.glast.ptr, &mut soff, &glast)?;
            self.stage_htod(b.tails.ptr, &mut soff, &tails)?; self.stage_htod(b.gstate.ptr, &mut soff, &gstate)?;
            if snap { self.stage_htod(b.snaps.ptr, &mut soff, &snaps)?; self.stage_htod(b.snapt.ptr, &mut soff, &snapt)?; }
        } else {
            b.tok.upload(&tok)?; b.rpos.upload(&rpos)?; b.gfirst.upload(&gfirst)?; b.gcnt.upload(&gcnt)?; b.glast.upload(&glast)?;
            b.tails.upload(&tails)?; b.gstate.upload(&gstate)?;
            if snap { b.snaps.upload(&snaps)?; b.snapt.upload(&snapt)?; }
            cuda::ctx_sync()?;
        }
        // decode-sized passes replay a captured graph: the launch sequence only depends on the pass shape
        if self.graphs_on && m < TC_MIN && self.prof.is_none() && self.kprof.is_none() && self.taps.borrow().is_none() && self.img_ovr.get().is_none() {
            let key = (m, ng, snap, any_sparse, false);
            if !self.graphs.borrow().contains_key(&key) {
                self.s.begin_capture()?;
                let r = self.blocks_pass(m, ng, snap, any_sparse);
                let g = self.s.end_capture()?;
                r?;
                self.graphs.borrow_mut().insert(key, g);
            }
            self.s.launch_graph(&self.graphs.borrow()[&key])?;
        } else { self.blocks_pass(m, ng, snap, any_sparse)?; }
        self.s.sync()?;
        for r in rows { let sl = &mut self.slots[r.slot]; sl.len = sl.len.max(r.pos + 1); }
        Ok(())
    }

    /// fp32 logits of rows [first, first+count) of the last forward (count <= lmax); returned on the host.
    pub fn logits(&self, first: usize, count: usize) -> R<Vec<f32>> {
        if !self.full { return Err("truncated model has no head".into()); }
        if count > self.lmax { return Err("too many logit rows".into()); }
        self.gemm(self.out_w, self.b.hfin.ptr + (first * D * 2) as u64, D, self.b.logits.ptr, VOCAB, false, VOCAB, D, count)?;
        self.s.sync()?;
        Ok(self.b.logits.download(count * VOCAB)?)
    }
    /// Candidate tokens with EXACT logits for rows [first, first+count) of the last forward: every token whose exact logit is
    /// within cut[i] of the row's best is guaranteed present (the FP8 screening pass is given SCREEN_SLACK on top), others may
    /// be missing. Returns None when screening is off or a row overflows the candidate cap (use `logits`).
    pub fn candidates(&self, first: usize, cut: &[f32]) -> R<Option<Vec<Vec<(u32, f32)>>>> {
        let count = cut.len();
        if (self.head8.0 == 0 && self.head4.is_none()) || self.tc.is_none() || count > self.lmax || count >= TC_MIN { return Ok(None); }
        let (tc, b) = (self.tc.as_ref().unwrap(), &self.b);
        let h = b.hfin.ptr + (first * D * 2) as u64;
        // Fast 2-bit (Q2G32) greedy screening (~1.0 ms vs ~2.2 ms for NVFP4): falls through to head4 on any cap overflow.
        let prev_cls = tc.cls.get();
        if cut.iter().all(|&c| c == 0.0) {
            if let Some((c, sc, g)) = &self.head2 {
                tc.cls.set(2);
                let r = tc.dense(crate::tc::Q2G32, c.ptr, sc.ptr, *g, h, D, b.logits.ptr, VOCAB, VOCAB, D, count, 4 * self.mmax, self.skp.ptr, &self.s);
                tc.cls.set(prev_cls); r?;
                let mut soff = 0usize;
                let cuts = vec![self.slack2; count];
                self.stage_htod(b.cut.ptr, &mut soff, &cuts)?;
                let (lg, n, cutp, cap, ids, cnt, cl, ow) = (b.logits.ptr, VOCAB as i32, b.cut.ptr, SCREEN_CAP as i32, b.cids.ptr, b.ccnt.ptr, b.clog.ptr, self.out_w);
                self.l("nm_screen", (count as u32, 1), 1024, &mut args![lg, n, cutp, cap, ids, cnt])?;
                self.l("nm_rescore", (16, count as u32), 256, &mut args![ow, h, ids, cnt, cap, cl])?;
                self.s.sync()?;
                let cn: Vec<i32> = b.ccnt.download(count)?;
                if cn.iter().all(|&x| x as usize <= SCREEN_CAP) {
                    let (idv, lv): (Vec<i32>, Vec<f32>) = (b.cids.download(count * SCREEN_CAP)?, b.clog.download(count * SCREEN_CAP)?);
                    return Ok(Some((0..count).map(|r| (0..cn[r] as usize).map(|j| (idv[r * SCREEN_CAP + j] as u32, lv[r * SCREEN_CAP + j])).collect()).collect()));
                }
            }
        }
        // For count > 8 (multi-stream verify), tc_warp splits into multiple passes reading the 453 MB head twice;
        // tc_coal_dense (cls=2) reads it once on tensor cores (screening only; exact BF16 rescore follows).
        if count > 8 { tc.cls.set(2); }
        let slack = match &self.head4 {
            Some((c, sc, g)) => {
                let r = tc.dense(crate::tc::FP4, c.ptr, sc.ptr, *g, h, D, b.logits.ptr, VOCAB, VOCAB, D, count, 4 * self.mmax, self.skp.ptr, &self.s);
                tc.cls.set(prev_cls); r?; self.slack4
            }
            None => {
                let r = tc.dense(crate::tc::MX8, self.head8.0, self.head8.1, 1.0, h, D, b.logits.ptr, VOCAB, VOCAB, D, count, 4 * self.mmax, self.skp.ptr, &self.s);
                tc.cls.set(prev_cls); r?; SCREEN_SLACK
            }
        };
        let mut soff = 0usize;
        let cuts: Vec<f32> = cut.iter().map(|c| c + slack).collect();
        self.stage_htod(b.cut.ptr, &mut soff, &cuts)?;
        let (lg, n, cutp, cap, ids, cnt, cl, ow) = (b.logits.ptr, VOCAB as i32, b.cut.ptr, SCREEN_CAP as i32, b.cids.ptr, b.ccnt.ptr, b.clog.ptr, self.out_w);
        self.l("nm_screen", (count as u32, 1), 1024, &mut args![lg, n, cutp, cap, ids, cnt])?;
        // fixed grid (16, count) = 128 warps/row with grid-stride loop inside nm_rescore -> no mid-sync between screen & rescore
        self.l("nm_rescore", (16, count as u32), 256, &mut args![ow, h, ids, cnt, cap, cl])?;
        self.s.sync()?;
        let cn: Vec<i32> = b.ccnt.download(count)?;
        if cn.iter().any(|&c| c as usize > SCREEN_CAP) { return Ok(None); }
        let (idv, lv): (Vec<i32>, Vec<f32>) = (b.cids.download(count * SCREEN_CAP)?, b.clog.download(count * SCREEN_CAP)?);
        Ok(Some((0..count).map(|r| (0..cn[r] as usize).map(|j| (idv[r * SCREEN_CAP + j] as u32, lv[r * SCREEN_CAP + j])).collect()).collect()))
    }
    /// greedy token of rows [first, first+count) of the last forward
    pub fn argmax(&self, first: usize, count: usize) -> R<Vec<u32>> { self.argmax_x(false, first, count) }
    /// greedy token of rows of the last MTP pass
    pub fn argmax_mtp(&self, first: usize, count: usize) -> R<Vec<u32>> { self.argmax_x(true, first, count) }
    /// draft tokens of rows [0..count) of the last MTP pass with their softmax probability within the draft vocabulary
    pub fn draft_tokens(&self, count: usize) -> R<Vec<(u32, f32)>> {
        self.draft_tokens_at(&(0..count).collect::<Vec<_>>(), self.draft_head.is_some())
    }
    /// draft tokens for specific row indices in b.hm of the last MTP pass
    pub fn draft_tokens_at(&self, idxs: &[usize], freq: bool) -> R<Vec<(u32, f32)>> {
        let count = idxs.len();
        if count == 0 { return Ok(vec![]); }
        if count > self.lmax { return Err("too many draft rows".into()); }
        let hm_ptr = if idxs.windows(2).all(|w| w[1] == w[0] + 1) {
            self.b.hm.ptr + (idxs[0] * D * 2) as u64
        } else {
            for (k, &r) in idxs.iter().enumerate() {
                cuda::copy_d2d(self.b.t1.ptr + (k * D * 2) as u64, self.b.hm.ptr + (r * D * 2) as u64, D * 2, &self.s)?;
            }
            self.b.t1.ptr
        };
        // only the NVFP4 copy has the gathered rows
        let table = self.draft_head.as_ref().filter(|_| freq && self.tc.is_some() && count < TC_MIN);
        let nv = table.map_or(self.draft_vocab, |d| d.2.len());
        match (&self.tc, self.head8) {
            // the FP8/NVFP4 copy of the head is exact enough for drafting (drafts are verified against the exact head)
            (Some(tc), _) if self.head4.is_some() && count < TC_MIN =>
                { let (c, sc, g) = self.head4.as_ref().unwrap();
                  let (cp, sp) = table.map_or((c.ptr, sc.ptr), |d| (d.0.ptr, d.1.ptr));
                  tc.dense(crate::tc::FP4, cp, sp, *g, hm_ptr, D, self.b.logits.ptr, nv, nv, D, count, 4 * self.mmax, self.skp.ptr, &self.s)? }
            (Some(tc), (c, sc)) if c != 0 && count < TC_MIN && env_bool("NEMO_DRAFT_FP8", true) =>
                tc.dense(crate::tc::MX8, c, sc, 1.0, hm_ptr, D, self.b.logits.ptr, nv, nv, D, count, 4 * self.mmax, self.skp.ptr, &self.s)?,
            _ => self.gemm(self.out_w, hm_ptr, D, self.b.logits.ptr, nv, false, nv, D, count)?,
        }
        let (lg, n, out, pr) = (self.b.logits.ptr, nv as i32, self.b.amax.ptr, self.b.prob.ptr);
        self.l("nm_argmax_p", (count as u32, 1), 1024, &mut args![lg, n, n, out, pr])?;
        self.s.sync()?;
        let (ids, ps) = (self.b.amax.download::<i32>(count)?, self.b.prob.download::<f32>(count)?);
        Ok(ids.into_iter().zip(ps).map(|(i, p)| (table.map_or(i as u32, |d| d.2[i as usize]), p)).collect())
    }
    /// top-4 draft tokens and softmax probabilities for specific row indices in b.hm of the last MTP pass
    pub fn draft_top4_at(&self, idxs: &[usize], freq: bool) -> R<Vec<[(u32, f32); 4]>> {
        let count = idxs.len();
        if count == 0 { return Ok(vec![]); }
        if count > self.lmax { return Err("too many draft rows".into()); }
        let hm_ptr = if idxs.windows(2).all(|w| w[1] == w[0] + 1) {
            self.b.hm.ptr + (idxs[0] * D * 2) as u64
        } else {
            for (k, &r) in idxs.iter().enumerate() {
                cuda::copy_d2d(self.b.t1.ptr + (k * D * 2) as u64, self.b.hm.ptr + (r * D * 2) as u64, D * 2, &self.s)?;
            }
            self.b.t1.ptr
        };
        let table = self.draft_head.as_ref().filter(|_| freq && self.tc.is_some() && count < TC_MIN);
        let nv = table.map_or(self.draft_vocab, |d| d.2.len());
        match (&self.tc, self.head8) {
            (Some(tc), _) if self.head4.is_some() && count < TC_MIN => {
                let (c, sc, g) = self.head4.as_ref().unwrap();
                let (cp, sp) = table.map_or((c.ptr, sc.ptr), |d| (d.0.ptr, d.1.ptr));
                let prev_cls = tc.cls.get();
                if count > 8 { tc.cls.set(2); }
                let r = tc.dense(crate::tc::FP4, cp, sp, *g, hm_ptr, D, self.b.logits.ptr, nv, nv, D, count, 4 * self.mmax, self.skp.ptr, &self.s);
                tc.cls.set(prev_cls); r?;
            }
            (Some(tc), (c, sc)) if c != 0 && count < TC_MIN && env_bool("NEMO_DRAFT_FP8", true) =>
                tc.dense(crate::tc::MX8, c, sc, 1.0, hm_ptr, D, self.b.logits.ptr, nv, nv, D, count, 4 * self.mmax, self.skp.ptr, &self.s)?,
            _ => self.gemm(self.out_w, hm_ptr, D, self.b.logits.ptr, nv, false, nv, D, count)?,
        }
        let (lg, n, oid, op) = (self.b.logits.ptr, nv as i32, self.b.top4_id.ptr, self.b.top4_p.ptr);
        self.l("nm_top4_p", (count as u32, 1), 1024, &mut args![lg, n, n, oid, op])?;
        self.s.sync()?;
        let (ids, ps) = (self.b.top4_id.download::<i32>(count * 4)?, self.b.top4_p.download::<f32>(count * 4)?);
        let mut out = Vec::with_capacity(count);
        for r in 0..count {
            let mut row = [(0u32, 0f32); 4];
            for k in 0..4 {
                let id = ids[r * 4 + k];
                row[k] = (table.map_or(id as u32, |d| d.2[id as usize]), ps[r * 4 + k]);
            }
            out.push(row);
        }
        Ok(out)
    }
    fn argmax_x(&self, from_mtp: bool, first: usize, count: usize) -> R<Vec<u32>> {
        if count > self.lmax { return Err("too many logit rows".into()); }
        self.gemm(self.out_w, (if from_mtp { self.b.hm.ptr } else { self.b.hfin.ptr }) + (first * D * 2) as u64, D, self.b.logits.ptr, VOCAB, false, VOCAB, D, count)?;
        let (lg, n, out) = (self.b.logits.ptr, VOCAB as i32, self.b.amax.ptr);
        self.l("nm_argmax", (count as u32, 1), 1024, &mut args![lg, n, out])?;
        self.s.sync()?;
        Ok(self.b.amax.download::<i32>(count)?.into_iter().map(|x| x as u32).collect())
    }
    pub fn hidden(&self, rows: usize) -> R<Vec<f32>> {
        let raw: Vec<u16> = self.b.hfin.download(rows * D)?;
        Ok(raw.iter().map(|&x| bf16_to_f32(x)).collect())
    }
}

fn parse_ids(s: &str) -> Vec<u32> { s.split(|c: char| c == ',' || c == ' ').filter(|x| !x.is_empty()).map(|x| x.parse().expect("token id")).collect() }

/// nemo-taps <model dir> <ids> <out dir>: one prefill pass, R after every block written as raw fp32 [m][9216].
pub fn cli_taps(dir: &str, ids: &str, out: &str) -> R<()> {
    let ids = parse_ids(ids);
    let mut n = Nemo::load(dir, 1, 4096.max(ids.len() + 1), ids.len().max(8))?;
    *n.taps.borrow_mut() = Some(vec![]);
    let rows: Vec<Row> = ids.iter().enumerate().map(|(i, &t)| Row { slot: 0, tok: t, pos: i }).collect();
    let t0 = Instant::now();
    n.forward(&rows)?;
    eprintln!("forward: {} rows in {:.3} s", rows.len(), t0.elapsed().as_secs_f64());
    std::fs::create_dir_all(out)?;
    for (bi, t) in n.taps.borrow().as_ref().unwrap().iter().enumerate() {
        let bytes: Vec<u8> = t.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{out}/R{bi}.bin"), bytes)?;
    }
    if n.full {
        let h = n.hidden(rows.len())?;
        std::fs::write(format!("{out}/hfin.bin"), h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        let am = n.argmax(rows.len() - 1, 1)?;
        println!("next token (greedy): {}", am[0]);
    }
    Ok(())
}

/// nemo-gen <model dir> <ids> [n] [--step]: greedy continuation. --step feeds the prompt one token at a time (decode path).
pub fn cli_gen(dir: &str, ids: &str, ntok: usize, step: bool) -> R<()> {
    let ids = parse_ids(ids);
    let mut n = Nemo::load(dir, 1, env_usize("NEMO_MAXPOS", 8192), env_usize("NEMO_MMAX", 256))?;
    let t0 = Instant::now();
    if step { for (i, &t) in ids.iter().enumerate() { n.forward(&[Row { slot: 0, tok: t, pos: i }])?; } }
    else {
        let rows: Vec<Row> = ids.iter().enumerate().map(|(i, &t)| Row { slot: 0, tok: t, pos: i }).collect();
        for ch in rows.chunks(n.mmax) { n.forward(ch)?; }
    }
    let last = if step { 0 } else { (ids.len() - 1) % n.mmax };
    let mut next = n.argmax(last, 1)?[0];
    let t1 = Instant::now();
    eprintln!("prefill: {} tokens in {:.3} s ({:.1} tok/s)", ids.len(), (t1 - t0).as_secs_f64(), ids.len() as f64 / (t1 - t0).as_secs_f64());
    let mut out = vec![next];
    for i in 1..ntok {
        if next == 2 { break; }
        n.forward(&[Row { slot: 0, tok: next, pos: ids.len() + i - 1 }])?;
        next = n.argmax(0, 1)?[0];
        out.push(next);
    }
    let dt = t1.elapsed().as_secs_f64();
    eprintln!("decode: {} tokens in {:.3} s ({:.2} tok/s)", out.len(), dt, out.len() as f64 / dt);
    println!("{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    Ok(())
}

/// nemo-selftest <model dir> <ids>: prefill in one pass vs one token per pass must give bit-identical residual streams.
/// Random rounds against plain one-token steps: after a text of `pre` tokens, 1 or 2 sequences verify passes of random width with right
/// and wrong drafts, random trees, save points, restores, copies between slots and resets. Every accepted row's final hidden state must
/// be bit-identical to the one of a plain step at that position.
pub fn cli_soak(dir: &str, ids_path: &str, pre: usize, rounds: usize) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    let id = |p: usize| ids[p % ids.len()];
    let span = 160usize;                             // positions with a known truth
    let mut n = Nemo::load(dir, 3, pre + span + 64, 1024)?;
    let hash = |b: &[u16]| b.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
    let feed = |n: &mut Nemo, slot: usize| -> R<()> { let mut p = 0; while p < pre { let c = (pre - p).min(1024); let r: Vec<Row> = (p..p + c).map(|k| Row { slot, tok: id(k), pos: k }).collect(); n.forward(&r)?; p += c; if p == pre { n.save(slot, c - 1, 2)?; } } Ok(()) };
    feed(&mut n, 0)?;
    let mut truth = vec![];
    for p in pre..pre + span { n.forward(&[Row { slot: 0, tok: id(p), pos: p }])?; truth.push(hash(&n.b.hfin.download::<u16>(D)?)); }
    for sl in 1..3 { n.fork(0, sl, pre)?; }
    let mut x = 0x9E3779B97F4A7C15u64; let mut rnd = |m: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 20) as usize % m };
    let (mut rows_ok, mut bad, mut cnt) = (0usize, 0usize, [0usize; 6]);
    for round in 0..rounds {
        for sl in 1..3 {                             // back to an earlier point when the known text runs out, and now and then
            let far = n.slots[sl].len + 20 > pre + span;
            if far || rnd(12) == 0 {
                match rnd(4) {
                    0 if round % 50 == 7 => { n.reset_slot(sl)?; feed(&mut n, sl)?; cnt[3] += 1; }
                    1 => { let from = 3 - sl; let k = rnd(n.slots[from].saves.len()); let l = n.slots[from].saves[k].len; n.fork(from, sl, l)?; if l + 20 > pre + span { n.restore(sl, pre).or_else(|_| n.fork(0, sl, pre))?; } cnt[4] += 1; }
                    _ => { let k = if far { 0 } else { rnd(n.slots[sl].saves.len()) }; let l = n.slots[sl].saves[k].len; if l + 20 > pre + span { n.fork(0, sl, pre)?; } else { n.restore(sl, l)?; } cnt[5] += 1; }
                }
            }
        }
        let mut chk = |n: &Nemo, h: &[u16], k: usize, pos: usize, what: &str| { let _ = n; if hash(&h[k * D..(k + 1) * D]) == truth[pos - pre] { rows_ok += 1; } else { bad += 1; if bad <= 10 { println!("round {round}: {what}, position {pos} differs"); } } };
        if rnd(2) == 0 {                             // a tree for one sequence
            let sl = 1 + rnd(2); let len = n.slots[sl].len; let m = 2 + rnd(10); let depth = rnd(m.min(6));
            let (mut tok, mut par, mut mask, mut path) = (vec![id(len)], vec![-1i32], vec![1u32], vec![0usize]);
            for k in 1..m {
                let left = m - k;
                let good = path.len() <= depth && (left <= depth + 1 - path.len() || rnd(2) == 0);
                let pa = if good { *path.last().unwrap() } else { rnd(k) };
                let d = mask[pa].count_ones() as usize;
                tok.push(if good { id(len + d) } else { id(len + d) ^ (1 + rnd(30) as u32) }); par.push(pa as i32); mask.push(mask[pa] | 1 << k);
                if good { path.push(k); }
            }
            let r: Vec<Row> = (0..m).map(|k| Row { slot: sl, tok: tok[k], pos: len + k }).collect();
            n.forward_spec_tree(&r, &par, &vec![len as i32; m], &mask)?;
            let h: Vec<u16> = n.b.hfin.download(m * D)?;
            for (d, &k) in path.iter().enumerate() { chk(&n, &h, k, len + d, "tree"); }
            let keep = 1 + rnd(path.len());
            n.commit_tree(sl, &path[..keep])?; cnt[0] += 1;
        } else {
            let both = rnd(2) == 0; let who: Vec<usize> = if both { vec![1, 2] } else { vec![1 + rnd(2)] };
            let mut r = vec![]; let mut plan = vec![];
            for &sl in &who { let len = n.slots[sl].len; let w = 1 + rnd(8); let acc = 1 + rnd(w); plan.push((sl, r.len(), len, w, acc)); for k in 0..w { r.push(Row { slot: sl, tok: if k < acc { id(len + k) } else { id(len + k) ^ (1 + rnd(30) as u32) }, pos: len + k }); } }
            n.forward_spec(&r)?;
            let h: Vec<u16> = n.b.hfin.download(r.len() * D)?;
            for &(sl, f, len, w, acc) in &plan {
                for k in 0..acc { chk(&n, &h, f + k, len + k, "verify"); }
                n.commit(sl, acc, w)?;
                if acc == w && rnd(3) == 0 { n.save(sl, f + w - 1, 0)?; cnt[2] += 1; }
            }
            cnt[1] += 1;
        }
    }
    println!("soak after {pre} tokens: {rounds} rounds ({} trees, {} verify passes, {} save points, {} resets, {} copies, {} restores): {rows_ok} rows bit-identical, {bad} differ", cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], cnt[5]);
    if bad > 0 { return Err("soak failed".into()); }
    Ok(())
}
pub fn cli_selftest(dir: &str, ids: &str) -> R<()> {
    let ids = parse_ids(ids);
    let mut n = Nemo::load(dir, 2, 4096, ids.len().max(8))?;
    *n.taps.borrow_mut() = Some(vec![]);
    let rows: Vec<Row> = ids.iter().enumerate().map(|(i, &t)| Row { slot: 0, tok: t, pos: i }).collect();
    n.forward(&rows)?;
    let nb = n.blocks.len();
    let pre = n.taps.borrow_mut().as_mut().unwrap().pop().unwrap();      // R after the last block, [m][9216]
    *n.taps.borrow_mut() = Some(vec![]);
    let mut bad = 0usize;
    for (i, &t) in ids.iter().enumerate() {
        n.forward(&[Row { slot: 1, tok: t, pos: i }])?;
        let taps = n.taps.borrow_mut().take().unwrap(); *n.taps.borrow_mut() = Some(vec![]);
        let step = &taps[nb - 1];
        let d = step.iter().zip(&pre[i * 3 * D..(i + 1) * 3 * D]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if d > 0 { bad += 1; println!("token {i}: {d} of {} values differ between prefill and step", 3 * D); }
    }
    println!("prefill vs step: {} of {} tokens bit-identical", ids.len() - bad, ids.len());
    // speculative verify + rollback: slot 0 holds all ids. Rebuild it as prefix + a 4-row verify pass whose last rows are
    // wrong drafts, accept `acc` rows, then feed the remaining true tokens one by one; the last token's R must match.
    if ids.len() >= 8 {
        let np = ids.len() - 5;
        for acc in 1..=4usize {
            n.reset_slot(1)?;
            let rows: Vec<Row> = (0..np).map(|i| Row { slot: 1, tok: ids[i], pos: i }).collect();
            n.forward(&rows)?;
            let ver: Vec<Row> = (0..4).map(|k| Row { slot: 1, tok: if k < acc { ids[np + k] } else { ids[k] ^ 5 }, pos: np + k }).collect();
            n.forward_spec(&ver)?;
            n.commit(1, acc, 4)?;
            *n.taps.borrow_mut() = Some(vec![]);
            let mut last = vec![];
            for i in np + acc..ids.len() {
                n.forward(&[Row { slot: 1, tok: ids[i], pos: i }])?;
                last = n.taps.borrow_mut().as_mut().unwrap().pop().unwrap();
                n.taps.borrow_mut().as_mut().unwrap().clear();
            }
            let i = ids.len() - 1;
            let d = last.iter().zip(&pre[i * 3 * D..(i + 1) * 3 * D]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("verify 4 rows, accept {acc}: last token {}", if d == 0 { "bit-identical".to_string() } else { format!("{d} values differ") });
        }
        // Branching tree verify + commit_tree: true tokens at np..np+3 live on branch [0, 3, 5] while siblings 1, 2, 4, 6 are decoys.
        n.reset_slot(1)?;
        let rows: Vec<Row> = (0..np).map(|i| Row { slot: 1, tok: ids[i], pos: i }).collect();
        n.forward(&rows)?;
        // Tree topology (DFS-like):
        //   0 (root = ids[np], par=-1, mask=0b0000001)
        //   ├── 1 (decoy, par=0, mask=0b0000011)
        //   │   └── 2 (decoy, par=1, mask=0b0000111)
        //   ├── 3 (true = ids[np+1], par=0, mask=0b0001001)
        //   │   ├── 4 (decoy, par=3, mask=0b0011001)
        //   │   └── 5 (true = ids[np+2], par=3, mask=0b0101001)
        //   └── 6 (decoy, par=0, mask=0b1000001)
        let ttok = [ids[np], ids[0] ^ 7, ids[1] ^ 11, ids[np + 1], ids[2] ^ 13, ids[np + 2], ids[3] ^ 17];
        let tpar = [-1i32, 0, 1, 0, 3, 3, 0];
        let tbase = [np as i32; 7];
        let tmask = [0b0000001u32, 0b0000011, 0b0000111, 0b0001001, 0b0011001, 0b0101001, 0b1000001];
        let trows: Vec<Row> = (0..7).map(|k| Row { slot: 1, tok: ttok[k], pos: np + k }).collect();
        *n.taps.borrow_mut() = Some(vec![]);
        n.forward_spec_tree(&trows, &tpar, &tbase, &tmask)?;
        let tree_r = n.taps.borrow_mut().as_mut().unwrap().pop().unwrap();
        n.taps.borrow_mut().as_mut().unwrap().clear();
        for &(node, idx) in &[(0usize, np), (3, np + 1), (5, np + 2)] {
            let d = tree_r[node * 3 * D..(node + 1) * 3 * D].iter().zip(&pre[idx * 3 * D..(idx + 1) * 3 * D]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("tree node {node} (pos {idx}): {}", if d == 0 { "bit-identical".to_string() } else { format!("{d} values differ") });
        }
        n.commit_tree(1, &[0, 3, 5])?;
        let mut last = vec![];
        for i in np + 3..ids.len() {
            n.forward(&[Row { slot: 1, tok: ids[i], pos: i }])?;
            last = n.taps.borrow_mut().as_mut().unwrap().pop().unwrap();
            n.taps.borrow_mut().as_mut().unwrap().clear();
        }
        let i = ids.len() - 1;
        let d = last.iter().zip(&pre[i * 3 * D..(i + 1) * 3 * D]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("commit_tree [0,3,5] + remaining tokens: last token {}", if d == 0 { "bit-identical".to_string() } else { format!("{d} values differ") });
    }
    Ok(())
}

/// nemo-pfcheck <model dir> <ids file> <chunk> <settings> [tokens]: teacher-forced loss of the same text through several prefill settings in one
/// load, each compared token by token with the first. settings = comma list of <NEMO_PF bits>[:chunk]; chunk 4 = the decode kernels.
pub fn cli_pfcheck(dir: &str, ids_path: &str, chunk: usize, sets: &str, ntok: usize) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    let ids = &ids[..ids.len().min(ntok)];
    let sets: Vec<(usize, usize)> = sets.split(',').map(|x| { let mut i = x.split(':'); (i.next().unwrap().parse().unwrap(), i.next().map_or(chunk, |c| c.parse().unwrap())) }).collect();
    let mut n = Nemo::load(dir, 1, (ids.len() + 64).max(4096), sets.iter().map(|x| x.1).max().unwrap().max(64))?;
    let mut base: Option<(Vec<f64>, Vec<u32>, u64)> = None;
    for (pf, chunk) in sets {
        n.pf = pf; n.reset_slot(0)?;
        let (mut nll, mut top, mut hash, mut t_fwd) = (vec![], vec![], 0xcbf29ce484222325u64, 0.0);
        let mut pos = 0;
        while pos < ids.len() {
            let m = (ids.len() - pos).min(chunk);
            let rows: Vec<Row> = (0..m).map(|k| Row { slot: 0, tok: ids[pos + k], pos: pos + k }).collect();
            let t0 = Instant::now(); n.forward(&rows)?; t_fwd += t0.elapsed().as_secs_f64();
            let raw: Vec<u16> = n.b.hfin.download(m * D)?;
            for x in &raw { hash = (hash ^ *x as u64).wrapping_mul(0x100000001b3); }
            let mut r0 = 0;
            while r0 < m {
                let c = (m - r0).min(n.lmax);
                let lg = n.logits(r0, c)?;
                let res: Vec<Option<(f64, u32)>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..c).map(|k| { let (l, q) = (&lg[k * VOCAB..(k + 1) * VOCAB], pos + r0 + k); sc.spawn(move || {
                        if q + 1 >= ids.len() { return None; }
                        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                        for (i, &x) in l.iter().enumerate() { if x > bv { bv = x; bi = i; } }
                        let lse = bv as f64 + l.iter().map(|&x| ((x - bv) as f64).exp()).sum::<f64>().ln();
                        Some((lse - l[ids[q + 1] as usize] as f64, bi as u32))
                    }) }).collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for x in res.into_iter().flatten() { nll.push(x.0); top.push(x.1); }
                r0 += c;
            }
            pos += m;
        }
        if let Ok(f) = std::env::var("NEMO_NLL") { std::fs::write(f, nll.iter().map(|x| format!("{x:.5}\n")).collect::<String>())?; }      // loss of every token
        let cnt = nll.len() as f64;
        let mean = nll.iter().sum::<f64>() / cnt;
        let hit = top.iter().zip(&ids[1..]).filter(|(a, b)| a == b).count() as f64 / cnt;
        print!("pf {pf:5} chunk {chunk:4}: loss {mean:.5}  top-1 {:.2}%  final states {hash:016x}  {:.0} tok/s", 100.0 * hit, ids.len() as f64 / t_fwd);
        if let Some((b, t, h)) = &base {
            let d: Vec<f64> = nll.iter().zip(b).map(|(x, y)| x - y).collect();
            let md = d.iter().sum::<f64>() / cnt; let sd = (d.iter().map(|x| (x - md) * (x - md)).sum::<f64>() / cnt).sqrt();
            print!("  | vs first: {:+.5} +- {:.5} per token, same top-1 {:.2}%{}", md, sd / cnt.sqrt(), 100.0 * top.iter().zip(t).filter(|(a, b)| a == b).count() as f64 / cnt, if *h == hash { ", BIT-IDENTICAL" } else { "" });
        } else { base = Some((nll, top, hash)); }
        println!();
    }
    Ok(())
}

/// nemo-pfbench <model dir> <ids file> [chunk] [comma list of prompt lengths]: prompt reading as the server does it (backbone pass + MTP cache pass
/// per chunk), timed without profiling; then, with NEMO_KPROF=1, GPU time per kernel for the chunks that end at each length.
pub fn cli_pfbench(dir: &str, ids_path: &str, chunk: usize, lens: &[usize]) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    let top = lens.iter().copied().max().unwrap_or(8192).min(ids.len() - 1);
    let mut n = Nemo::load(dir, 1, env_usize("NEMO_MAXPOS", (top + 1024).max(32768)), chunk)?;
    let kp = n.kprof.take();
    let pass = |n: &mut Nemo, p: usize, m: usize| -> R<(f64, f64)> {
        let rows: Vec<Row> = (p..p + m).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect();
        let t0 = Instant::now(); n.forward(&rows)?; let t1 = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        if n.has_mtp() {
            let mr: Vec<Row> = (p..p + m).map(|i| Row { slot: 0, tok: ids[i + 1], pos: i }).collect();
            n.mtp_cache(&mr, &(0..m).collect::<Vec<_>>())?;
        }
        Ok((t1, t0.elapsed().as_secs_f64()))
    };
    // warm-up (first-use costs), then whole prompts from empty
    let mut p = 0; while p < top.min(2 * chunk) { let m = chunk.min(top - p); pass(&mut n, p, m)?; p += m; }
    for &len in lens {
        let len = len.min(top);
        let mut best = (f64::INFINITY, 0.0, 0.0);
        for _ in 0..if len <= 8192 { 3 } else { 1 } {
            n.reset_slot(0)?;
            let (mut p, mut a, mut b) = (0, 0.0, 0.0);
            while p < len { let m = chunk.min(len - p); let (x, y) = pass(&mut n, p, m)?; a += x; b += y; p += m; }
            if a + b < best.0 { best = (a + b, a, b); }
        }
        println!("prompt {len:6} tokens, chunk {chunk}: {:7.1} ms (backbone {:.1}, mtp {:.1}) = {:.0} tok/s", best.0 * 1e3, best.1 * 1e3, best.2 * 1e3, len as f64 / best.0);
    }
    if kp.is_none() { return Ok(()); }
    for &len in lens {
        let len = len.min(top);
        n.reset_slot(0)?; n.kprof = None;
        let mut p = 0;
        while p + chunk < len { pass(&mut n, p, chunk)?; p += chunk; }
        n.kprof = Some(std::cell::RefCell::new(vec![]));
        let m = len - p; let (t, tm) = pass(&mut n, p, m)?;
        let v = n.kprof_take()?;
        let tot: f64 = v.iter().map(|x| x.2).sum();
        println!("--- rows {p}..{len}: wall {:.1} + mtp {:.1} ms, kernels {tot:.1} ms in {} launches", t * 1e3, tm * 1e3, v.iter().map(|x| x.1).sum::<usize>());
        for (nm, c, t) in v.iter().take(34) { println!("  {:>8.3} ms {:5.1}%  x{:<4} {nm}", t, 100.0 * t / tot, c); }
    }
    Ok(())
}

/// nemo-cutcheck <model dir> <ids file>: a save point written inside a pass must hold, up to the rounding that depends on
/// the length of a pass, what a pass that ends there leaves behind, and writing it must not change the pass.
pub fn cli_cutcheck(dir: &str, ids_path: &str) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    let mut n = Nemo::load(dir, 1, 32768, 8192)?;
    let rows = |a: usize, b: usize| -> Vec<Row> { (a..b).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect() };
    let ck = |n: &Nemo, len: usize| -> R<Vec<u8>> { let s = &n.slots[0]; let x = s.saves.iter().find(|x| x.len == len).ok_or(format!("no save point at {len}"))?; Ok(s.ck.download_at::<u8>(x.at * CK_BYTES, CK_BYTES)?) };
    for (start, end) in [(0usize, 5000usize), (3000, 3400)] {
        let want: Vec<usize> = [3, 64, 100, 257, 333].iter().map(|d| start + d).chain([end - 1000, end - 64, end - 1]).filter(|&x| x > start + 2 && x < end).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let fresh = |n: &mut Nemo| -> R<()> { n.reset_slot(0)?; if start > 0 { n.forward(&rows(0, start))?; } Ok(()) };
        fresh(&mut n)?; n.forward(&rows(start, end))?; n.save(0, end - start - 1, 0)?; let plain = ck(&n, end)?;
        fresh(&mut n)?; let r = rows(start, end);
        n.cuts_for(&r, &want.iter().map(|&w| (w, 0)).collect::<Vec<_>>())?; n.forward(&r)?; n.cuts_done(0)?; n.save(0, end - start - 1, 0)?;
        let same = ck(&n, end)? == plain;
        let cut: Vec<Vec<u8>> = want.iter().map(|&w| ck(&n, w)).collect::<R<_>>()?;
        println!("{start}..{end}: the pass itself {}", if same { "unchanged" } else { "CHANGED" });
        for (&w, c) in want.iter().zip(&cut) {
            fresh(&mut n)?; n.forward(&rows(start, w))?; n.save(0, w - start - 1, 0)?; let d = ck(&n, w)?;
            // relative distance: bf16 parts (tails, hidden) and the fp32 states, by layer
            let bf = |v: &[u8]| -> Vec<f32> { v.chunks_exact(2).map(|x| bf16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect() };
            let fp = |v: &[u8]| -> Vec<f32> { v.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect() };
            let rel = |x: Vec<f32>, y: Vec<f32>| -> f64 { let (mut n, mut q) = (0f64, 0f64); for (a, b) in x.iter().zip(&y) { n += ((a - b) as f64).powi(2); q += (*b as f64).powi(2); } (n / q.max(1e-30)).sqrt() };
            let (tl, sl, h) = (T_BYTES / 32, S_BYTES / 32, T_BYTES + S_BYTES);
            let t: Vec<String> = [0, 1, 8, 16, 31].iter().map(|&g| format!("{:.1e}/{:.1e}", rel(bf(&c[g * tl..(g + 1) * tl]), bf(&d[g * tl..(g + 1) * tl])), rel(fp(&c[T_BYTES + g * sl..T_BYTES + (g + 1) * sl]), fp(&d[T_BYTES + g * sl..T_BYTES + (g + 1) * sl])))).collect();
            // the same hidden row without any save point: what the pass length alone does
            fresh(&mut n)?; n.forward(&rows(start, end))?; let hp = n.b.hfin.download_at::<u8>((w - start - 1) * D * 2, D * 2)?;
            println!("  after {w}: input/state distance in layers 0 1 8 16 31: {}  last hidden {:.1e} (pass length alone {:.1e}){}", t.join(" "), rel(bf(&c[h..]), bf(&d[h..])), rel(bf(&hp), bf(&d[h..])), if w - start < TC_MIN { "  (short pass)" } else { "" });
        }
    }
    Ok(())
}

/// nemo-bench <model dir>: stage timings of the decode step (run with NEMO_PROF=1 for the per-stage split).
/// nemo-decbench <weights> <ids> <NEMO_DK list> [rows list]: wall time of decode passes on real text with graphs on, settings
/// alternated pass block by pass block in one process (median per setting), and whether their hidden states are bit-identical
pub fn cli_decbench(dir: &str, ids: &str, dks: &str, rows: &str) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids)?.replace('\n', " "));
    let sets: Vec<(usize, Vec<String>)> = dks.split(',').map(|x| { let mut p = x.split(':'); (p.next().and_then(|v| v.parse().ok()).unwrap_or(0xFFFF), p.map(|v| v.to_string()).collect()) }).collect();
    let dks: Vec<&str> = dks.split(',').collect(); let rws: Vec<usize> = rows.split(',').filter_map(|x| x.parse().ok()).collect();
    let nslot = 4;
    let pre = env_usize("LAB_CTX", 512) / 256 * 256;
    let mut n = Nemo::load(dir, nslot, env_usize("NEMO_MAXPOS", 8192).max(pre + 4096), 1024)?;
    for sl in 0..nslot { let mut p = 0; while p < pre { let c = (pre - p).min(1024); let r: Vec<Row> = (p..p + c).map(|k| Row { slot: sl, tok: ids[k % ids.len()], pos: k }).collect(); n.forward(&r)?; p += c; if p == pre { n.save(sl, c - 1, 0)?; } } }
    let base = n.slots[0].len;
    for &rw in &rws {
        let (ns, per) = if rw > 4 { (rw.div_ceil(4), 4) } else { (1, rw) };
        let steps = 24;
        let mut t: Vec<Vec<f64>> = vec![vec![]; dks.len()]; let mut h: Vec<u64> = vec![0; dks.len()];
        for rep in 0..5 {
            for (di, (dk, sk)) in sets.iter().enumerate() {
                n.dk = *dk; *n.skip.borrow_mut() = sk.clone(); n.graphs.borrow_mut().clear(); n.mtp_graphs.borrow_mut().clear();
                cuda::set_pdl_paused(!sk.iter().any(|x| x == "+pdl"));      // "65535:+pdl": overlapping launches for this setting
                cuda::set_pdl_kernels(&sk.iter().filter_map(|x| x.strip_prefix('+')).filter(|x| *x != "pdl").map(|x| x.to_string()).collect::<Vec<_>>());      // "+name": for one kernel
                let mut hh = 0xcbf29ce484222325u64;
                for st in 0..steps {
                    let r: Vec<Row> = (0..ns).flat_map(|sl| (0..per).map(move |k| (sl, k))).map(|(sl, k)| Row { slot: sl, tok: ids[(base + sl * 100 + st * per + k) % ids.len()], pos: n.slots[sl].len + k }).collect();
                    let t0 = Instant::now();
                    n.forward_spec(&r)?; n.s.sync()?;
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    if st >= 4 { t[di].push(dt); }
                    for b in n.b.hfin.download::<u16>(r.len() * D)? { hh = (hh ^ b as u64).wrapping_mul(0x100000001b3); }
                    for sl in 0..ns { n.commit(sl, per, per)?; }
                }
                if rep == 0 { h[di] = hh; }
                for sl in 0..ns { { let at = n.slots[sl].len.min(n.slots[sl].saves[0].len); n.restore(sl, at)?; } }
            }
        }
        for (di, dk) in dks.iter().enumerate() {
            let mut v = t[di].clone(); v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("rows {rw:2}  DK {dk:<28}: median {:.2} ms  p10 {:.2}  p90 {:.2}  hash {:016x}", v[v.len() / 2], v[v.len() / 10], v[v.len() * 9 / 10], h[di]);
        }
    }
    Ok(())
}
/// Measurement: one prompt chunk of `chunk` rows behind LAB_CTX tokens, with each kernel left out in turn: what it costs in wall time.
pub fn cli_pfskip(dir: &str, ids: &str, chunk: usize) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids)?.replace('\n', " "));
    let pre = env_usize("LAB_CTX", 0) / chunk * chunk;
    let mut n = Nemo::load(dir, 1, (pre + chunk + 1024).max(32768), chunk)?;
    let rows = |p: usize| -> Vec<Row> { (p..p + chunk).map(|k| Row { slot: 0, tok: ids[k % ids.len()], pos: k }).collect() };
    let mut p = 0; while p < pre { n.forward(&rows(p))?; p += chunk; if p == pre { n.save(0, chunk - 1, 0)?; } }
    let back = |n: &mut Nemo| -> R<()> { if pre == 0 { n.reset_slot(0) } else { n.restore(0, pre) } };
    back(&mut n)?; cuda::trace(true); n.forward(&rows(pre))?; let tr = cuda::trace(false);
    let mut cnt: std::collections::BTreeMap<String, usize> = Default::default(); for t in &tr { *cnt.entry(format!("{} s{}", t.0, if t.3 == n.s2.s as usize { 2 } else { 1 })).or_default() += 1; }
    let mut run = |n: &mut Nemo, off: &[String]| -> R<f64> { let mut t = vec![]; for _ in 0..2 { back(n)?; cuda::set_skip_kernels(off); let t0 = Instant::now(); n.forward(&rows(pre))?; t.push(t0.elapsed().as_secs_f64() * 1e3); cuda::set_skip_kernels(&[]); } Ok(t[0].min(t[1])) };
    let mut out = vec![]; let mut base = vec![];
    for (k, c) in &cnt { base.push(run(&mut n, &[])?); let nm = k.split(' ').next().unwrap().to_string(); out.push((run(&mut n, &[nm])?, k.clone(), *c)); }
    base.sort_by(|a, b| a.partial_cmp(b).unwrap()); let b = base[base.len() / 2];
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("chunk of {chunk} behind {pre}: {b:.0} ms ({:.0}..{:.0})", base[0], base[base.len() - 1]);
    for (t, k, c) in out { println!("  {:+7.1} ms  x{c:<4} {k}", t - b); }
    Ok(())
}
/// Measurement: the residual write + read kernel on its own, over and over on the same rows.
pub fn cli_wrbench(dir: &str) -> R<()> {
    let n = Nemo::load(dir, 1, 16384, 8192)?;
    let i = n.blocks.iter().position(|b| !matches!(b.ffn, Ffn::None)).unwrap(); let (b, blk) = (&n.b, &n.blocks[i]);
    n.b.r.zero()?; n.b.mo.zero()?; n.b.fo.zero()?;
    for m in [64usize, 256, 512, 1024, 2048, 8192] {
        let reps = (65536 / m).min(200);
        let mut t = [0f64; 2];
        for k in 0..2 { for round in 0..2 { n.s.sync()?; let t0 = Instant::now();
            for _ in 0..reps { n.write_reads(&blk.att_port, b.mo.ptr, if k == 0 { 0 } else { b.fo.ptr }, m, &[(blk.ffn_port.read, blk.ffn_port.norm, b.xffn.ptr, true)])?; }
            n.s.sync()?; if round == 1 { t[k] = t0.elapsed().as_secs_f64() / (reps * m) as f64 * 1e9; } } }
        println!("rows {m:5}: {:6.1} ns a row, {:6.1} with a second input", t[0], t[1]);
    }
    Ok(())
}
/// nemo-trellis-pdltune <weights> <ids> <rows list> [kernels always on, comma list]: for every kernel of a decode pass, how the pass
/// time changes when only its launches (and those of the always-on list) may overlap the launch before them
pub fn cli_pdltune(dir: &str, ids: &str, rows: &str, keep: &str) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids)?.replace('\n', " "));
    let keep: Vec<String> = keep.split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect();
    let nslot = 4;
    let mut n = Nemo::load(dir, nslot, 8192, 256)?;
    for sl in 0..nslot { for c in 0..2 { let r: Vec<Row> = (0..256).map(|k| Row { slot: sl, tok: ids[c * 256 + k], pos: c * 256 + k }).collect(); n.forward(&r)?; } n.save(sl, 255, 0)?; }
    let base = n.slots[0].len;
    for rw in rows.split(',').filter_map(|x| x.parse::<usize>().ok()) {
        let (ns, per) = if rw > 4 { (rw.div_ceil(4), 4) } else { (1, rw) };
        // one block of passes over the same text: (times, hash)
        let block = |n: &mut Nemo, on: &[String], steps: usize| -> R<(Vec<f64>, u64)> {
            cuda::set_pdl_kernels(on); n.graphs.borrow_mut().clear();
            let (mut t, mut hh) = (vec![], 0xcbf29ce484222325u64);
            for st in 0..steps {
                let r: Vec<Row> = (0..ns).flat_map(|sl| (0..per).map(move |k| (sl, k))).map(|(sl, k)| Row { slot: sl, tok: ids[(base + sl * 100 + st * per + k) % ids.len()], pos: n.slots[sl].len + k }).collect();
                let t0 = Instant::now(); n.forward_spec(&r)?; let dt = t0.elapsed().as_secs_f64() * 1e3;
                if st >= 2 { t.push(dt); }
                for b in n.b.hfin.download::<u16>(r.len() * D)? { hh = (hh ^ b as u64).wrapping_mul(0x100000001b3); }
                for sl in 0..ns { n.commit(sl, per, per)?; }
            }
            for sl in 0..ns { let at = n.slots[sl].saves[0].len; n.restore(sl, at)?; }
            Ok((t, hh))
        };
        cuda::trace(true); let (_, h0) = block(&mut n, &keep, 3)?; let tr = cuda::trace(false);
        let mut cnt: std::collections::BTreeMap<String, usize> = Default::default(); for t in &tr { *cnt.entry(t.0.clone()).or_default() += 1; }
        println!("rows {rw}: {} launches in a pass, {} kernels", tr.len(), cnt.len());
        if std::env::var("LAB_TRACE").is_ok() { for t in &tr { println!("   {} {:?} {:?} s{}", t.0, t.1, t.2, if t.3 == n.s2.s as usize { 2 } else { 1 }); } }
        let steps = 14; let h0 = { let _ = h0; block(&mut n, &keep, steps)?.1 };
        // paired by pass: the same text and position, setting v reference blocks before and after
        let mut out: Vec<(f64, f64, String, usize, bool)> = vec![];
        for (k, c) in &cnt {
            if keep.contains(k) { continue; }
            let mut on = keep.clone(); on.push(k.clone());
            let (mut d, mut same) = (vec![], true);
            for _ in 0..3 { let a = block(&mut n, &keep, steps)?; let b = block(&mut n, &on, steps)?; same &= b.1 == h0 && a.1 == h0; d.extend(b.0.iter().zip(&a.0).map(|(x, y)| (x - y) * 1e3)); }
            d.sort_by(|a, b| a.partial_cmp(b).unwrap()); let m = d[d.len() / 2]; let iqr = (d[d.len() * 3 / 4] - d[d.len() / 4]) / 1.35 * 1.25 / (d.len() as f64).sqrt();
            out.push((m, iqr, k.clone(), *c, same));
        }
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (m, e, k, c, same) in &out { println!("  {m:+8.1} us +- {e:5.1}  x{c:<4} {k}{}", if *same { "" } else { "   HASH DIFFERS" }); }
    }
    cuda::set_pdl_kernels(&[]);
    Ok(())
}
pub fn cli_bench(dir: &str) -> R<()> {
    let nr = env_usize("NEMO_BENCH_ROWS", 256);
    let ctx = env_usize("LAB_CTX", 0) / 1024 * 1024;
    let mut n = Nemo::load(dir, 1, env_usize("NEMO_MAXPOS", 8192).max(ctx + 4096), if ctx > 0 { nr.max(1024) } else { nr })?;
    // NEMO_BENCH_IDS=<file of token ids>: real text for the prefill and the profiled passes (else synthetic ids)
    let real: Vec<u32> = std::env::var("NEMO_BENCH_IDS").ok().and_then(|f| std::fs::read_to_string(f).ok()).map(|t| parse_ids(&t.replace('\n', " "))).unwrap_or_default();
    let toks: Vec<u32> = (0..nr as u32).map(|i| real.get(i as usize).copied().unwrap_or(1000 + (i * 7919) % 200000)).collect();
    let rows: Vec<Row> = toks.iter().enumerate().map(|(i, &t)| Row { slot: 0, tok: t, pos: i }).collect();
    let t0 = Instant::now(); n.forward(&rows)?; let dt = t0.elapsed().as_secs_f64();
    println!("prefill {nr} rows: {:.3} s ({:.0} tok/s)", dt, nr as f64 / dt);
    let show = |n: &Nemo, what: &str| { let p = n.prof_take(); if !p.is_empty() { let tot: f64 = p.iter().map(|x| x.1).sum(); println!("  [{what}] {}", p.iter().map(|x| format!("{} {:.1}%", x.0, 100.0 * x.1 / tot)).collect::<Vec<_>>().join(", ")); } };
    show(&n, "prefill");
    // LAB_CTX: a longer text in front of the profiled passes
    while n.slots[0].len < ctx { let p = n.slots[0].len; let c = (ctx - p).min(1024); let r: Vec<Row> = (p..p + c).map(|k| Row { slot: 0, tok: real.get(k % real.len().max(1)).copied().unwrap_or(1000 + (k as u32 * 7919) % 200000), pos: k }).collect(); n.forward(&r)?; }
    let mut pos = n.slots[0].len;
    let mut time = |name: &str, n: &mut Nemo, f: &mut dyn FnMut(&mut Nemo, usize) -> R<usize>| -> R<()> {
        let it = 10; let t0 = Instant::now();
        for _ in 0..it { pos += f(n, pos)?; }
        println!("{name}: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3 / it as f64);
        Ok(())
    };
    time("decode 1 row", &mut n, &mut |n, _| { let p = n.slots[0].len; n.forward(&[Row { slot: 0, tok: 5000, pos: p }])?; Ok(1) })?; show(&n, "1 row");
    for (rows, tag) in [(1usize, "1 row"), (3, "3 rows"), (4, "4 rows")] {
        let _ = n.kprof_take()?;
        let it = 5;
        for _ in 0..it {
            let p0 = n.slots[0].len;
            let r: Vec<Row> = (0..rows).map(|k| Row { slot: 0, tok: real.get(p0 + k).copied().unwrap_or(5000 + k as u32), pos: p0 + k }).collect();
            if rows == 1 { n.forward(&r)?; } else { n.forward_spec(&r)?; n.commit(0, rows, rows)?; }
        }
        let v = n.kprof_take()?;
        if v.is_empty() { break; }
        let (ml, me) = n.kexp.replace((0, 0));
        if ml > 0 {
            let per = me as f64 / ml as f64;
            let gb = per * 28.0 * (4096.0 * 384.0 + 4096.0 * 24.0) / 1e9;      // one stage's weight bytes per pass
            let t1: f64 = v.iter().filter(|x| x.0.starts_with("nm_dx1") || x.0.starts_with("nm_dexp1")).map(|x| x.2).sum::<f64>() / it as f64;
            let t2: f64 = v.iter().filter(|x| x.0.starts_with("nm_dx2") || x.0 == "nd_e2" || x.0.starts_with("nm_dexp2")).map(|x| x.2).sum::<f64>() / it as f64;
            println!("--- {tag}: {per:.1} distinct experts per MoE layer; per stage {gb:.2} GB -> stage 1 {:.0} GB/s, stage 2 {:.0} GB/s", gb / t1 * 1e3, gb / t2 * 1e3);
        }
        let tot: f64 = v.iter().map(|x| x.2).sum::<f64>() / it as f64;
        println!("--- kernel GPU time per {tag} pass: {tot:.2} ms in {} launches", v.iter().map(|x| x.1).sum::<usize>() / it);
        for (nm, c, t) in v.iter().take(40) { println!("  {:>7.3} ms {:5.1}%  x{:<4} {nm}", t / it as f64, 100.0 * t / it as f64 / tot, c / it); }
    }
    if n.kprof.is_some() && n.has_mtp() {
        // one draft step (MTP block + draft head + pick), kernel by kernel
        let _ = n.kprof_take()?;
        let it = 10;
        for _ in 0..it { let p = n.slots[0].len; n.mtp(&[Row { slot: 0, tok: 5000, pos: p - 1 }], false, &[0])?; n.draft_tokens(1)?; }
        let v = n.kprof_take()?;
        let tot: f64 = v.iter().map(|x| x.2).sum::<f64>() / it as f64;
        println!("--- kernel GPU time per draft step: {tot:.2} ms in {} launches", v.iter().map(|x| x.1).sum::<usize>() / it);
        for (nm, c, t) in v.iter().take(25) { println!("  {:>7.3} ms {:5.1}%  x{:<4} {nm}", t / it as f64, 100.0 * t / it as f64 / tot, c / it); }
    }
    time("verify 4 rows", &mut n, &mut |n, _| { let p = n.slots[0].len; let r: Vec<Row> = (0..4).map(|k| Row { slot: 0, tok: 5000 + k as u32, pos: p + k }).collect(); n.forward_spec(&r)?; n.commit(0, 4, 4)?; Ok(4) })?; show(&n, "4 rows");
    time("head argmax 1 row", &mut n, &mut |n, _| { n.argmax(0, 1)?; Ok(0) })?;
    time("head logits 4 rows (+download)", &mut n, &mut |n, _| { n.logits(0, 4)?; Ok(0) })?;
    // screened head against the full head on the 4 rows of the last pass
    let full = n.logits(0, 4)?;
    for cut in [0.0f32, 5.3, 12.0] {
        match n.candidates(0, &[cut; 4])? {
            None => println!("screen cut {cut}: not available / overflow"),
            Some(c) => {
                let (mut missing, mut maxerr, mut tot) = (0usize, 0f32, 0usize);
                for r in 0..4 {
                    let l = &full[r * VOCAB..(r + 1) * VOCAB];
                    let bv = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let have: HashMap<u32, f32> = c[r].iter().cloned().collect();
                    tot += c[r].len();
                    for (i, &v) in l.iter().enumerate() { if bv - v <= cut { match have.get(&(i as u32)) { Some(&x) => maxerr = maxerr.max((x - v).abs()), None => missing += 1 } } }
                }
                println!("screen cut {cut}: {:.0} candidates/row, {missing} required tokens missing, max |exact rescore - full head| {maxerr:.5}", tot as f64 / 4.0);
            }
        }
    }
    time("screened head 4 rows (cut 5.3)", &mut n, &mut |n, _| { n.candidates(0, &[5.3; 4])?; Ok(0) })?;
    if n.has_mtp() {
        time("mtp 1 row", &mut n, &mut |n, _| { let p = n.slots[0].len; n.mtp(&[Row { slot: 0, tok: 5000, pos: p - 1 }], false, &[0])?; Ok(0) })?; show(&n, "mtp");
        time("mtp argmax 1 row", &mut n, &mut |n, _| { n.argmax_mtp(0, 1)?; Ok(0) })?;
    }
    Ok(())
}

/// nemo-score <model dir> <ids file> [out file]: teacher-forced next-token loss over a token file (one sequence).
/// Prints mean NLL / perplexity / top-1 accuracy; the optional out file gets "nll top1" per position for A/B comparison.
pub fn cli_score(dir: &str, ids_path: &str, out: Option<&str>) -> R<()> {
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    // NEMO_SCORE_CHUNK: rows per pass (< 32 runs the decode-path kernels, captured graphs included)
    let chunk = env_usize("NEMO_SCORE_CHUNK", 512);
    let mut n = Nemo::load(dir, 1, ids.len().max(4096), chunk.max(16))?;
    let (mut nll_sum, mut hit, mut cnt, mut lines) = (0f64, 0usize, 0usize, String::new());
    let t0 = Instant::now();
    let mut pos = 0;
    while pos < ids.len() {
        let m = (ids.len() - pos).min(chunk);
        let rows: Vec<Row> = (0..m).map(|k| Row { slot: 0, tok: ids[pos + k], pos: pos + k }).collect();
        n.forward(&rows)?;
        let mut r0 = 0;
        while r0 < m {
            let c = (m - r0).min(n.lmax);
            let lg = n.logits(r0, c)?;
            for k in 0..c {
                let q = pos + r0 + k;
                if q + 1 >= ids.len() { break; }
                let l = &lg[k * VOCAB..(k + 1) * VOCAB];
                let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                for (i, &x) in l.iter().enumerate() { if x > bv { bv = x; bi = i; } }
                let lse = bv as f64 + l.iter().map(|&x| ((x - bv) as f64).exp()).sum::<f64>().ln();
                let nll = lse - l[ids[q + 1] as usize] as f64;
                nll_sum += nll; cnt += 1; if bi == ids[q + 1] as usize { hit += 1; }
                lines.push_str(&format!("{nll:.5} {bi}\n"));
            }
            r0 += c;
        }
        pos += m;
    }
    println!("tokens {cnt}  mean NLL {:.5}  ppl {:.4}  top-1 {:.2}%  ({:.1} s)", nll_sum / cnt as f64, (nll_sum / cnt as f64).exp(), 100.0 * hit as f64 / cnt as f64, t0.elapsed().as_secs_f64());
    if let Some(o) = out { std::fs::write(o, lines)?; }
    Ok(())
}

fn read_seqs(p: &str) -> R<Vec<Vec<u32>>> { Ok(std::fs::read_to_string(p)?.lines().filter(|l| !l.trim().is_empty()).map(parse_ids).collect()) }

/// nemo-trialcap <model dir> <sequences, one per line>: record the experts' inputs (NEMO_TRIAL_CAP, NEMO_TRIAL_LAYERS)
pub fn cli_trialcap(dir: &str, seqs: &str) -> R<()> {
    let step = env_usize("NEMO_TRIAL_CHUNK", 512); let q = read_seqs(seqs)?; let mut n = Nemo::load(dir, 1, q.iter().map(|x| x.len()).max().unwrap_or(0).max(4096), step)?;
    let (t0, mut tot) = (Instant::now(), 0);
    for ids in &q {
        n.reset_slot(0)?;
        for c in (0..ids.len()).step_by(step) {
            let e = (c + step).min(ids.len()); if e - c < TC_MIN { break; }
            n.forward(&(c..e).map(|p| Row { slot: 0, tok: ids[p], pos: p }).collect::<Vec<_>>())?; tot += e - c;
        }
    }
    println!("recorded {tot} tokens of {} texts in {:.0} s", q.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// nemo-kl <model dir> <sequences, one per line> <trial,trial,..>: how far each trial's next-token distribution is from the first one's.
/// "-" = the loaded experts through our own kernels. Prints per text: tokens, then per trial the summed KL, equal best tokens, summed loss.
pub fn cli_kl(dir: &str, seqs: &str, trials: &str) -> R<()> {
    let q = read_seqs(seqs)?; let tr: Vec<&str> = trials.split(',').collect();
    let mut n = Nemo::load(dir, 1, q.iter().map(|x| x.len()).max().unwrap_or(0).max(4096), 512)?;
    for (qi, ids) in q.iter().enumerate() {
        let mut base: Vec<f32> = vec![]; let mut line = format!("text {qi} {}", ids.len());
        for (ti, t) in tr.iter().enumerate() {
            *n.trial.borrow_mut() = if *t == "-" { String::new() } else { t.to_string() };
            n.reset_slot(0)?;
            let mut lp: Vec<f32> = Vec::with_capacity(ids.len() * VOCAB);
            for c in (0..ids.len()).step_by(512) {
                let e = (c + 512).min(ids.len()); if e - c < TC_MIN { break; }
                n.forward(&(c..e).map(|p| Row { slot: 0, tok: ids[p], pos: p }).collect::<Vec<_>>())?;
                let mut r = 0; while r < e - c { let w = (e - c - r).min(n.lmax); lp.extend_from_slice(&n.logits(r, w)?[..w * VOCAB]); r += w; }
            }
            let rows = lp.len() / VOCAB;
            std::thread::scope(|s| for part in lp.chunks_mut(VOCAB * rows.div_ceil(16).max(1)) { s.spawn(move || for l in part.chunks_mut(VOCAB) {
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z = (l.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln() + mx as f64) as f32;
                for x in l.iter_mut() { *x -= z; } }); });
            // NEMO_KL_SAVE=<dir>: keep the first trial's distributions (u16: -log p x 1024); NEMO_KL_BASE=<dir>: compare with kept ones
            let kept = |d: String| format!("{d}/{qi}.lp");
            if ti == 0 {
                if let Ok(d) = std::env::var("NEMO_KL_BASE") {
                    let f = std::fs::read(kept(d))?; if f.len() != lp.len() * 2 { return Err(format!("text {qi}: kept distributions have the wrong size").into()); }
                    base = f.chunks_exact(2).map(|c| -(u16::from_le_bytes([c[0], c[1]]) as f32) / 1024.0).collect();
                } else { base = lp.clone(); }
                if let Ok(d) = std::env::var("NEMO_KL_SAVE") {
                    std::fs::create_dir_all(&d)?; let f: Vec<u8> = lp.iter().flat_map(|x| ((-x * 1024.0).round().clamp(0.0, 65535.0) as u16).to_le_bytes()).collect(); std::fs::write(kept(d), f)?;
                }
            }
            let per = rows.div_ceil(16).max(1);
            let res: Vec<(f64, usize, f64)> = std::thread::scope(|s| { let h: Vec<_> = (0..rows).step_by(per).map(|a| { let (lp, base) = (&lp, &base); s.spawn(move || {
                let mut o = (0f64, 0usize, 0f64);
                for i in a..(a + per).min(rows) {
                    let (p, v) = (&base[i * VOCAB..(i + 1) * VOCAB], &lp[i * VOCAB..(i + 1) * VOCAB]);
                    let am = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (j, &y)| if y > b.1 { (j, y) } else { b }).0;
                    o.0 += p.iter().zip(v).map(|(&a, &b)| if a > -40.0 { (a as f64).exp() * (a - b) as f64 } else { 0.0 }).sum::<f64>();
                    o.1 += (am(p) == am(v)) as usize;
                    if i + 1 < ids.len() { o.2 -= v[ids[i + 1] as usize] as f64; }
                } o }) }).collect(); h.into_iter().map(|x| x.join().unwrap()).collect() });
            let o = res.iter().fold((0.0, 0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
            line.push_str(&format!(" | {t} {:.4} {} {:.3}", o.0, o.1, o.2));
        }
        println!("{line}");
    }
    Ok(())
}

/// nemo-gemm-bench <model dir>: every distinct decode GEMM shape in isolation (1 and 4 rows), time and achieved bandwidth.
pub fn cli_gemm_bench(dir: &str) -> R<()> {
    std::env::set_var("NEMO_BLOCKS", "8");
    let n = Nemo::load(dir, 1, 4096, 64)?;
    let g = &n.gdp[0]; let a = &n.att[0];
    let mo = n.blocks.iter().find_map(|b| b.moe.as_ref()).unwrap();
    let dense = n.blocks.iter().find(|b| b.ffn == Ffn::Dense).unwrap();
    let fp8 = |w: u64| n.mx8.contains_key(&w);
    let shapes: Vec<(&str, u64, usize, usize, bool)> = vec![
        ("gdp wq", g.wq, 3072, D, true), ("gdp wk", g.wk, 9216, D, true), ("gdp wv", g.wv, 4608, D, true), ("gdp wo_gate", g.wg, 1536, D, true),
        ("gdp w_decay", g.wdecay, 24, D, true), ("gdp w_beta", g.wbeta, 72, D, true), ("gdp wo", g.wo, D, 1536, true),
        ("att wq", a.wq, 4096, D, true), ("att wk", a.wk, 256, D, true), ("att wo", a.wo, D, 4096, true), ("idx wq_b", a.wqb, 512, D, true),
        ("idx wk", a.iwk, 128, D, true), ("router gate (fp32 out)", mo.gate, 512, D, false), ("latent down", mo.down, 768, D, true), ("latent up", mo.up, D, 768, true),
        ("shared w1", mo.sw1, 4096, D, true), ("shared w2", mo.sw2, D, 4096, true), ("dense w1", dense.dw1, 12288, D, true), ("dense w2", dense.dw2, D, 12288, true),
    ];
    let x = DBuf::new(64 * 12288 * 2)?; x.zero()?;
    let y = DBuf::new(64 * 12288 * 4)?;
    for m in [1usize, 4] {
        println!("--- {m} row(s)");
        for &(name, w, nn, k, bf) in &shapes {
            for _ in 0..3 { n.gemm(w, x.ptr, k, y.ptr, nn, bf, nn, k, m)?; }
            n.s.sync()?;
            let it = 200; let t0 = Instant::now();
            for _ in 0..it { n.gemm(w, x.ptr, k, y.ptr, nn, bf, nn, k, m)?; }
            n.s.sync()?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
            let bytes = if fp8(w) { nn * k + nn * k / 32 } else { nn * k * 2 };
            println!("{name:24} {nn:6} x {k:6} {:5}  {us:8.1} us  {:6.1} GB/s", if fp8(w) { "FP8" } else { "BF16" }, bytes as f64 / us / 1e3);
        }
    }
    Ok(())
}

/// nemo-head-err <model dir> <ids file>: worst-case error of the FP8 and NVFP4 head copies against the exact BF16 head, over
/// the next-token logits of real text, for tokens within 15 logits of the top (the ones a screen must never miss).
pub fn cli_head_err(dir: &str, ids_path: &str) -> R<()> {
    std::env::set_var("NEMO_HEAD4", "1");
    std::env::set_var("NEMO_HEAD8_KEEP", "1");
    let ids = parse_ids(&std::fs::read_to_string(ids_path)?.replace('\n', " "));
    let n_rows = env_usize("NEMO_HEADERR_ROWS", 1024).min(ids.len());
    let mut n = Nemo::load(dir, 1, n_rows.max(4096), 16)?;
    let (q2c, q2s, q2g) = crate::tc::requant2(n.out_w, VOCAB, D, &n.s)?;
    let (mut e8, mut e4, mut e2, mut rows) = (0f32, 0f32, 0f32, 0usize);
    let mut hist4 = vec![0usize; 12];
    let mut hist2 = vec![0usize; 24];
    let slacks = [5.0f32, 6.0, 7.0, 8.0, 9.0];
    // [cut_idx (0=greedy 0.0, 1=min_p 5.3)][slack_idx] -> (missing, sum_cand, max_cand, ov2048, ov4096)
    let mut sc2 = [[(0usize, 0usize, 0usize, 0usize, 0usize); 5]; 2];
    // mixed screen: 4-bit for the draft_vocab.bin tokens, 2-bit for the rest. [cut][slack for the rest] -> (missing, sum, max of kept rest tokens)
    let mut frequent = vec![false; VOCAB];
    frequent.copy_from_slice(&n.frequent);
    let mslack = [6.0f32, 7.0, 8.0, 10.0, 12.0]; let mut mx = [[(0usize, 0usize, 0usize); 5]; 2]; let mut e2r = 0f32;
    let mut pos = 0;
    while pos + 16 <= n_rows {
        let r: Vec<Row> = (0..16).map(|k| Row { slot: 0, tok: ids[pos + k], pos: pos + k }).collect();
        n.forward(&r)?;
        let mut r0 = 0;
        while r0 < 16 {
            let c = n.lmax.min(16 - r0);
            let exact = n.logits(r0, c)?;
            let h = n.b.hfin.ptr + (r0 * D * 2) as u64;
            let tcr = n.tc.as_ref().unwrap();
            tcr.dense(crate::tc::MX8, n.head8.0, n.head8.1, 1.0, h, D, n.b.logits.ptr, VOCAB, VOCAB, D, c, 4 * n.mmax, n.skp.ptr, &n.s)?; n.s.sync()?;
            let l8: Vec<f32> = n.b.logits.download(c * VOCAB)?;
            let (cc, sc, g) = n.head4.as_ref().unwrap();
            tcr.dense(crate::tc::FP4, cc.ptr, sc.ptr, *g, h, D, n.b.logits.ptr, VOCAB, VOCAB, D, c, 4 * n.mmax, n.skp.ptr, &n.s)?; n.s.sync()?;
            let l4: Vec<f32> = n.b.logits.download(c * VOCAB)?;
            tcr.cls.set(2);
            tcr.dense(crate::tc::Q2G32, q2c.ptr, q2s.ptr, q2g, h, D, n.b.logits.ptr, VOCAB, VOCAB, D, c, 4 * n.mmax, n.skp.ptr, &n.s)?; n.s.sync()?;
            tcr.cls.set(1);
            let l2: Vec<f32> = n.b.logits.download(c * VOCAB)?;
            for k in 0..c {
                let ex = &exact[k * VOCAB..(k + 1) * VOCAB];
                let a2 = &l2[k * VOCAB..(k + 1) * VOCAB];
                let top = ex.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let top2 = a2.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                for (ci, &cut) in [0.0f32, 5.3f32].iter().enumerate() {
                    for (si, &sl) in slacks.iter().enumerate() {
                        let thr = top2 - (cut + sl);
                        let (mut miss, mut cnt) = (0usize, 0usize);
                        for v in 0..VOCAB {
                            let kept = a2[v] >= thr;
                            if kept { cnt += 1; }
                            if top - ex[v] <= cut && !kept { miss += 1; }
                        }
                        let st = &mut sc2[ci][si];
                        st.0 += miss; st.1 += cnt; st.2 = st.2.max(cnt);
                        if cnt > 2048 { st.3 += 1; }
                        if cnt > 4096 { st.4 += 1; }
                    }
                }
                let a4 = &l4[k * VOCAB..(k + 1) * VOCAB];
                let best = (0..VOCAB).map(|v| if frequent[v] { a4[v] } else { a2[v] }).fold(f32::NEG_INFINITY, f32::max);
                for (ci, &cut) in [0.0f32, 5.3f32].iter().enumerate() {
                    for (si, &sl) in mslack.iter().enumerate() {
                        let (mut miss, mut cnt) = (0usize, 0usize);
                        for v in 0..VOCAB {
                            let kept = if frequent[v] { a4[v] >= best - cut - sl.min(6.0) } else { a2[v] >= best - cut - sl };
                            if kept && !frequent[v] { cnt += 1; }
                            if top - ex[v] <= cut && !kept { miss += 1; }
                        }
                        let q = &mut mx[ci][si]; q.0 += miss; q.1 += cnt; q.2 = q.2.max(cnt);
                    }
                }
                for v in 0..VOCAB { if !frequent[v] && top - ex[v] <= 15.0 { e2r = e2r.max((a2[v] - ex[v]).abs()); } }
                for v in 0..VOCAB {
                    if top - ex[v] > 15.0 { continue; }
                    let d8 = (l8[k * VOCAB + v] - ex[v]).abs(); let d4 = (l4[k * VOCAB + v] - ex[v]).abs();
                    let d2 = (a2[v] - ex[v]).abs();
                    e8 = e8.max(d8); e4 = e4.max(d4); e2 = e2.max(d2);
                    hist4[((d4 * 2.0) as usize).min(11)] += 1;
                    hist2[((d2 * 2.0) as usize).min(23)] += 1;
                }
                rows += 1;
            }
            r0 += c;
        }
        pos += 16;
    }
    // Also time 4-row Q2G32 head and 1-row 65k draft head (Q2G32 vs NVFP4)
    let tcr = n.tc.as_ref().unwrap();
    let h = n.b.hfin.ptr;
    tcr.cls.set(2);
    for _ in 0..3 { tcr.dense(crate::tc::Q2G32, q2c.ptr, q2s.ptr, q2g, h, D, n.b.logits.ptr, VOCAB, VOCAB, D, 4, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t0 = Instant::now();
    for _ in 0..20 { tcr.dense(crate::tc::Q2G32, q2c.ptr, q2s.ptr, q2g, h, D, n.b.logits.ptr, VOCAB, VOCAB, D, 4, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t_q2 = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
    for _ in 0..3 { tcr.dense(crate::tc::Q2G32, q2c.ptr, q2s.ptr, q2g, h, D, n.b.logits.ptr, 65536, 65536, D, 1, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t0 = Instant::now();
    for _ in 0..40 { tcr.dense(crate::tc::Q2G32, q2c.ptr, q2s.ptr, q2g, h, D, n.b.logits.ptr, 65536, 65536, D, 1, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t_d2 = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
    tcr.cls.set(1);
    let (cc, sc, g) = n.head4.as_ref().unwrap();
    for _ in 0..3 { tcr.dense(crate::tc::FP4, cc.ptr, sc.ptr, *g, h, D, n.b.logits.ptr, 65536, 65536, D, 1, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t0 = Instant::now();
    for _ in 0..40 { tcr.dense(crate::tc::FP4, cc.ptr, sc.ptr, *g, h, D, n.b.logits.ptr, 65536, 65536, D, 1, 4 * n.mmax, n.skp.ptr, &n.s)?; }
    n.s.sync()?;
    let t_d4 = t0.elapsed().as_secs_f64() * 1e3 / 40.0;
    println!("rows {rows}: max |FP8 - exact| {e8:.3}, max |NVFP4 - exact| {e4:.3}, max |Q2G32 - exact| {e2:.3} (4-row Q2G32 head: {t_q2:.2} ms, 1-row 65k draft Q2G32: {t_d2:.2} ms vs NVFP4: {t_d4:.2} ms)");
    println!("NVFP4 error histogram (0.5-logit bins): {:?}", hist4);
    println!("Q2G32 error histogram (0.5-logit bins): {:?}", hist2);
    for (ci, cut) in [0.0f32, 5.3f32].iter().enumerate() {
        for (si, &sl) in slacks.iter().enumerate() {
            let (miss, sumc, maxc, ov2, ov4) = sc2[ci][si];
            println!("Q2G32 screen cut={cut:.1} slack={sl:.1}: missing={miss}, avg_cand={:.1}, max_cand={maxc}, ov2048={ov2}/{rows}, ov4096={ov4}/{rows}", sumc as f64 / rows as f64);
        }
    }
    println!("mixed screen, {} tokens at 4 bits: largest 2-bit error on the rest {e2r:.2}", frequent.iter().filter(|&&x| x).count());
    for (ci, c) in ["greedy", "min_p"].iter().enumerate() { for (si, sl) in mslack.iter().enumerate() { let q = mx[ci][si]; println!("  {c:<7} slack {sl:>4}: missing {}  kept rest tokens per row {:.1} (max {})", q.0, q.1 as f64 / rows as f64, q.2); } }
    Ok(())
}

/// nemo-capture <model dir> <sequences file: one sequence of token ids per line, each a multiple of 256 long> <out dir>:
/// GPTQ calibration statistics H = X^T X of the input of every NVFP4 candidate (tools/gptq4.py reads them).
pub fn cli_capture(dir: &str, seqs: &str, out: &str) -> R<()> {
    std::env::remove_var("NEMO_TRUNK4");
    let lines: Vec<Vec<u32>> = std::fs::read_to_string(seqs)?.lines().filter(|l| !l.trim().is_empty()).map(parse_ids).collect();
    let maxlen = lines.iter().map(|l| l.len()).max().unwrap_or(256);
    let mut n = Nemo::load(dir, 1, maxlen.max(4096), 256)?;
    *n.cap.borrow_mut() = Some(HashMap::new());
    let t0 = Instant::now();
    let mut tot = 0usize;
    for (i, ids) in lines.iter().enumerate() {
        if ids.len() % 256 != 0 { return Err(format!("sequence {i}: {} tokens, not a multiple of 256", ids.len()).into()); }
        n.reset_slot(0)?;
        for c0 in (0..ids.len()).step_by(256) {
            let rows: Vec<Row> = (c0..c0 + 256).map(|p| Row { slot: 0, tok: ids[p], pos: p }).collect();
            n.forward(&rows)?;
        }
        tot += ids.len();
        if i % 20 == 0 { eprintln!("capture: {} sequences, {tot} tokens, {:.0} s", i + 1, t0.elapsed().as_secs_f64()); }
    }
    n.s.sync()?;
    std::fs::create_dir_all(out)?;
    let cap = n.cap.borrow_mut().take().unwrap();
    let mut meta = String::new();
    for (key, (h, k, rows)) in &cap {
        let name = &n.t4[key].0;
        let v: Vec<f32> = h.download(k * k)?;
        std::fs::write(format!("{out}/{name}.H"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        meta.push_str(&format!("{name} {name} {k} {rows}\n"));
    }
    for (w, key) in n.cap_alias.borrow().iter() {
        let (kn, k, rows) = (&n.t4[key].0, cap[key].1, cap[key].2);
        meta.push_str(&format!("{} {kn} {k} {rows}\n", n.t4[w].0));
    }
    let missing: Vec<&String> = n.t4.iter().filter(|(w, _)| !cap.contains_key(w) && !n.cap_alias.borrow().contains_key(w)).map(|(_, v)| &v.0).collect();
    std::fs::write(format!("{out}/meta.txt"), meta)?;
    eprintln!("capture: {tot} tokens, {} input statistics for {} matrices, {} not seen {:?}", cap.len(), n.t4.len(), missing.len(), &missing[..missing.len().min(4)]);
    Ok(())
}

#[cfg(test)]
mod save_tests {
    use super::*;
    fn v(x: &[(usize, u8)]) -> Vec<Save> { x.iter().enumerate().map(|(i, &(len, keep))| Save { len, at: i, keep }).collect() }
    #[test]
    fn the_save_point_that_is_missed_least_goes() {
        assert_eq!(spare(&v(&[(8, 0), (16, 0), (17, 0), (32, 0)])), 1);
        assert_eq!(spare(&v(&[(8, 0), (16, 1), (17, 0), (32, 0)])), 0, "a kept one stays longer");
        assert_eq!(spare(&v(&[(5, 1)])), 0);
        assert_eq!(spare(&v(&[(5, 0), (6, 0)])), 0, "never the last of several");
    }
    /// A long chat with more save points than places: going back `d` tokens never reads much more than `d` again.
    #[test]
    fn going_back_costs_what_was_changed() {
        let (mut s, mut len) = (vec![], 0usize);
        add_save(&mut s, 16, 3000, 2);
        for turn in 0..150 {
            let end = len.max(3000) + 200 + turn * 37 % 1500;
            for b in [4096, 1024, 256, 64] { if end > b + len.max(3000) { add_save(&mut s, 16, end - b, 0); } }
            add_save(&mut s, 16, end, 0);
            len = end;
        }
        assert!(s.len() == 16 && s.windows(2).all(|w| w[0].len < w[1].len) && s[0].len == 3000, "{s:?}");
        let mut at: Vec<usize> = s.iter().map(|x| x.at).collect(); at.sort(); at.dedup();
        assert_eq!(at.len(), 16, "every save point has a place of its own");
        for d in [100usize, 300, 1000, 5000, 20_000, 60_000] {
            let from = s.iter().filter(|x| x.len <= len - d).last().unwrap().len;
            assert!(len - d - from <= 2 * d + 200, "{d} back: reads {} again; {s:?}", len - d - from);
        }
    }
}
