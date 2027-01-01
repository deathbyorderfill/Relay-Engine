//! NemoChonk Flash 422B-A24B (Mistral 5 Flash Preview) NVFP2+NVFP4+FP8 forward + built-in MTP speculative engine.
//! - Routed experts: 2.125 bpw H16-NVFP2-Dual-G64 (100.41 GiB) with adaptive logit-space routing (default mass=0.85)
//! - Trunk: 4.500 bpw exhaustive-MSE NVFP4 (6.89 GiB) + 0.50 GiB BF16 small tensors
//! - Embeddings: host mmap'd FP8-G64 (0 GiB GPU arena, <0.01 ms/step staging) -> frees 1.46 GiB for full 2.125 bpw MTP!
//! - LM head: 8.250 bpw FP8-G64 batched across 1..4 verify rows in 1 pass (~6.8 ms total) + 49k hot-vocab MTP draft (~1.2 ms)
//! - Built-in MTP (2.95 GiB): exact lossless speculative verification with GDP snapshot rollback (SNAP = 3, depth = 3)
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

pub const PATTERN: &str = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
pub const D: usize = 5632;
pub const VOCAB: usize = 262144;
pub const SNAP: usize = 6; // Dynamic MTP depth up to 6 + N-gram lookup -> verify width <= 7 -> at most 6 rollback snapshots
const H_DENSE: usize = 22528;
const GDP_H: usize = 40;
const GDP_C: usize = 28160;   // q 5120 | k 15360 | v 7680
const GDP_U: usize = 30720;   // conv 28160 | gate 2560
const GDP_G: usize = 2560;
const GDP_AB: usize = 160;    // decay 40 | beta 120
const ATT_Q: usize = 8192;    // 32 heads * 256
const DSA_Q: usize = 1024;    // 8 heads * 128
const DSA_KW: usize = 136;    // ik 128 | iw 8
const MOE_L: usize = 1536;
const MOE_H: usize = 7168;
const NQ_LMAX: usize = MOE_H + 352; // LMAX in nemo_nqf.cu
const TOPK: usize = 2048;
const N_GDP: usize = 40;
const N_ATT_CORE: usize = 12;
const N_ATT_ALL: usize = 13;  // 12 backbone + 1 MTP
const S_BYTES: usize = N_GDP * GDP_H * 64 * 128 * 4;     // 50.0 MiB per slot (FP32)
const T_BYTES: usize = N_GDP * 3 * GDP_C * 2;            // 6.45 MiB per slot (BF16)

fn env_usize(n: &str, d: usize) -> usize { std::env::var(n).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
/// FLASH_PF bits, for passes of more than 31 rows (PF_SYNC: every pass)
const PF_MOE: usize = 1; const PF_REC: usize = 2; const PF_ATT: usize = 4; const PF_MTP: usize = 8; const PF_EXACT: usize = 16; const PF_SYNC: usize = 32;
fn env_f32(n: &str, d: f32) -> f32 { std::env::var(n).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
fn env_bool(n: &str, d: bool) -> bool { std::env::var(n).map(|x| x != "0").unwrap_or(d) }
fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn bf16r(x: f32) -> f32 { bf16_to_f32(crate::fp::f32_to_bf16(x)) }

fn mem_available_gib() -> f64 {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable"))
            .and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse::<f64>().ok())))
        .map(|kb| kb / 1048576.0).unwrap_or(0.0)
}

#[derive(Clone, Copy)]
struct Fp4W { c: u64, sc: u64, g: f32 }

#[derive(Clone, Copy)]
enum TrunkW {
    Fp4(Fp4W),
    Lm3 { c: u64, sc: u64, g: f32 },
    Own(u64), // our own codes (FLASH_BODY): key in flash_fq::Body
}

#[derive(Clone, Copy)]
enum GateW {
    Bf16(u64),
    Mx8 { c: u64, sc: u64 },
}

#[derive(Clone, Copy)]
enum HeadW {
    Fp8 { w: u64, sc: u64 },
    Fp4 { c: u64, sc: u64, g: f32 },
}

#[derive(Clone, Copy, PartialEq)]
enum Mix { Gdp(usize), Att(usize) }
#[derive(Clone, Copy, PartialEq)]
enum Ffn { None, Dense, Moe }
#[derive(Clone, Copy, Default)]
struct Port { read: [f32; 3], wr: [f32; 3], ret: [f32; 3], norm: u64 }

struct Gdp {
    wq: TrunkW, wk: TrunkW, wv: TrunkW, wg: TrunkW, wo: TrunkW,
    wdecay: u64, wbeta: u64,
    cq: u64, ck: u64, cv: u64, onw: u64,
    alog: DBuf, dtb: DBuf,
}
struct Att {
    wq: TrunkW, wo: TrunkW,
    wk: u64, wv: u64,
    wqb: GateW, iwk: u64, iwp: u64,
    knw: u64, knb: u64, qnw: u64, qnb: u64,
}
struct Moe {
    sc: Port,
    gate: GateW, bias: u64,
    down: TrunkW, up: TrunkW, enorm: u64,
    sw1: TrunkW, sw2: TrunkW,
    h: usize,
    tab: DBuf, // [512 * 6] u64: w1, s1, g1_bits, w2, s2, g2_bits
    nq: Option<DBuf>, // [512] u64: records of our own expert codes (FLASH_NQ)
}
struct MtpW {
    lin: TrunkW,
    norm_e: u64, norm_h: u64, norm: u64,
    att_norm: u64, ffn_norm: u64,
    att: Att,
    moe: Moe,
}
struct Block {
    mi: usize, fi: usize,
    mix: Mix, ffn: Ffn,
    att_port: Port, ffn_port: Port,
    moe: Option<Moe>,
    dw1: Option<TrunkW>, dw2: Option<TrunkW>,
}

struct CapState {
    files: HashMap<String, (std::io::BufWriter<std::fs::File>, usize, usize)>, // key -> (writer, k, rows)
    aliases: Vec<(String, String, usize)>, // (tensor_name, hook_key, k)
    buf: Vec<u8>,
}

pub struct PrefixCk {
    pub tokens: Vec<u32>,
    s: DBuf,
    tails: DBuf,
    h: DBuf,
}

pub struct Slot {
    tails: DBuf, s: DBuf,
    snap_s: Option<DBuf>, snap_t: Option<DBuf>,
    k: DBuf, v: DBuf, ik: DBuf,
    pub len: usize,
    pub cks: Vec<PrefixCk>,
}
#[derive(Clone, Copy, Debug)]
pub struct Row { pub slot: usize, pub tok: u32, pub pos: usize }

struct Bufs {
    emb_fp8_st: DBuf, emb_sc_st: DBuf,
    r: DBuf, xmix: DBuf, xsc: DBuf, xffn: DBuf,
    u: DBuf, ab: DBuf, yc: DBuf, yb: DBuf, est: DBuf, nn: DBuf, mo: DBuf,
    h1: DBuf, fo: DBuf, ro: DBuf,
    rl: DBuf, ids: DBuf, wts: DBuf,
    z: DBuf, zh: DBuf, ea: DBuf, eo: DBuf, ey: DBuf, eyn: DBuf,
    ent: DBuf, prs: DBuf, nexp: DBuf,
    xq8: DBuf, xs8: DBuf, nl: DBuf, nm: DBuf, nw: DBuf, nx: DBuf, ns: DBuf, // FLASH_NQ: inputs as whole numbers; lists, masks, windows, values and scales of prompt tiles
    qin: DBuf, iq: DBuf, kw: DBuf, ikn: DBuf, ao: DBuf, sel: DBuf, score: DBuf,
    hfin: DBuf, hm: DBuf, hs: DBuf, t1: DBuf, t2: DBuf, mc: DBuf, r0: DBuf, r1: DBuf, last_h: DBuf,
    xh: DBuf, xh2: DBuf,
    logits: DBuf, argmax: DBuf, prob: DBuf, top32: DBuf,
    cand_ids: DBuf, cand_vals: DBuf, cand_cnt: DBuf,
    rpos: DBuf, nk: DBuf, gfirst: DBuf, gcnt: DBuf, glast: DBuf,
    tails: DBuf, gstate: DBuf, snaps: DBuf, snapt: DBuf,
    kdst: DBuf, vdst: DBuf, ikdst: DBuf, kc: DBuf, vc: DBuf, ikc: DBuf,
}

const KERNELS: &[&str] = &[
    "nf_embed_fp8_rows", "nf_norm", "nf_read", "nf_write", "nf_add", "nf_cat", "nf_act", "nf_layernorm",
    "nf_gemm_bf16", "nf_h16", "nf_route_logit", "nf_group", "nf_exp1_fp2", "nf_exp2_fp2", "nf_combine",
    "nf_gdp_conv", "nf_gdp_conv_fused", "nf_gdp_tail", "nf_gdp_rec",
    "nf_put", "nf_attn", "nf_attn_mqa", "nf_idx_score", "nf_topk",
    "nf_lm_head_fp8_batch", "nf_lm_head_fp4_batch", "nf_gemm_lm3", "nf_gemm_lm3_gdp4", "nf_gemm_lm3_m16", "nf_gemm_lm3_gdp4_m16", "nf_tc_lm3", "nf_tc_lm3_gdp4", "nf_tc_exp1_fp2", "nf_tc_exp2_fp2", "nf_top32_screen", "nf_argmax_conf", "nf_candidates",
];

/// kernels/nemo_flash_pf.cu: name, dynamic shared memory
const PF_KERNELS: &[(&str, i32)] = &[("fp_tiles", 0), ("fp_fill", 0), ("fp_e1", 64 * 272), ("fp_e2", 64 * 128 * 4), ("fp_t4", 2 * 128 * (80 + 272)), ("fp_rec", 0),
    ("fp_rec_norm", 0), ("fp_score", 2 * 128 * 272), ("fp_topk", 0), ("fp_attn", 16 * 4112 + 256 * 80)];

/// kernels/nemo_nqf.cu
const NQ_KERNELS: &[(&str, i32)] = &[("nqf_x", 0), ("nqf_e1_1", 90 << 10), ("nqf_e1_2", 66 << 10), ("nqf_e1_4", 96 << 10), ("nqf_e1_8", 97 << 10), ("nqf_e2", 98 << 10), ("nqf_list", 31 << 10), ("nqf_e2p", 91 << 10)];

pub struct NemoFlash {
    _nq: Vec<DBuf>,
    body: Option<crate::flash_fq::Body>,
    tc: crate::tc::Tc,
    skp: DBuf,
    s2: Stream,
    skp2: DBuf,
    side: std::cell::Cell<bool>,
    ev_fork: cuda::Event,
    ev_join: cuda::Event,
    pub overlap: bool,
    _dev: Device,
    pub s: Stream,
    _m: Module, _mpf: Module, _mnq: Option<Module>,
    /// the slot and first position of a pass over one sequence
    one: std::cell::Cell<Option<(usize, usize)>>,
    f: HashMap<&'static str, Func>,
    view: View, // keeps mmap alive for host-staged tok_embeddings (frees 1.46 GiB GPU RAM!)
    _w: Weights,
    _w_gptq: Option<Weights>,
    blocks: Vec<Block>,
    gdp: Vec<Gdp>,
    att: Vec<Att>,
    mtp: Option<MtpW>,
    head: HeadW,
    e4m3_lut: [f32; 256],
    readout: Port,
    pub slots: Vec<Slot>,
    b: Bufs,
    pub mmax: usize,
    pub maxpos: usize,
    cpos: usize,
    n_att: usize,
    graphs: std::cell::RefCell<HashMap<(usize, usize, bool, bool), cuda::Graph>>,
    mtp_graphs: std::cell::RefCell<HashMap<(usize, bool), cuda::Graph>>,
    pub graphs_on: bool,
    pub draft_vocab: usize,
    pub draft_conf: f32,
    pub draft_max: usize,
    pub ngram_on: bool,
    pub head4_rescore: bool,
    pub route_topk: i32,
    pub route_min_k: i32,
    pub route_mass: f32,
    pub route_min_rel: f32,
    pub prof_on: bool,
    kprof: bool,
    kms: std::cell::RefCell<HashMap<String, (f64, usize)>>,
    /// FLASH_PF: prefill paths in use (PF_* bits; 0 = the older ones)
    pub pf: usize,
    prof_ms: std::cell::RefCell<HashMap<&'static str, f64>>,
    prof_nexp: std::cell::Cell<(u64, u64)>,
    cap: std::cell::RefCell<Option<CapState>>,
}

impl NemoFlash {
    pub fn load(dir: &str, nslot: usize, maxpos: usize, mmax: usize) -> R<NemoFlash> {
        let t0 = Instant::now();
        let dev = Device::open(0)?;
        cuda::set_pdl_paused(!env_bool("FLASH_PDL", true));
        let v = View::open(&PathBuf::from(dir))?;

        let pat: Vec<char> = PATTERN.chars().collect();
        let mut spec = vec![];
        let mut i = 0;
        while i < pat.len() {
            let is_att = pat[i] == '*';
            let (mut ffn, mut fi) = (Ffn::None, i);
            if i + 1 < pat.len() && (pat[i + 1] == '-' || pat[i + 1] == 'E') {
                if pat[i + 1] == '-' { ffn = Ffn::Dense; fi = i + 1; } else { ffn = Ffn::Moe; }
                spec.push((i, is_att, ffn, fi));
                i += 2;
            } else {
                spec.push((i, is_att, ffn, fi));
                i += 1;
            }
        }
        assert_eq!(spec.len(), 52);

        let has_mtp_files = v.info("mtp_linear.weight.q4codes").is_some();
        let want_mtp = has_mtp_files && env_bool("FLASH_MTP", true);
        let ngram_on = env_bool("FLASH_NGRAM", true);
        let use_head4 = v.info("output.weight.q4codes").is_some() && env_bool("FLASH_HEAD4", true);
        let use_gate8 = v.info("layers.5.gate.weight.mx8codes").is_some() && env_bool("FLASH_GATE8", true);
        let gptq_dir = std::env::var("FLASH_TRUNK_LM3_GPTQ").ok().filter(|s| !s.is_empty());
        let v_gptq = match &gptq_dir {
            Some(d) => Some(View::open(&PathBuf::from(d))?),
            None => None,
        };
        let has_lm3 = v_gptq.as_ref().map(|vg| vg.info("layers.0.attention.wq.weight.lm3codes").is_some()).unwrap_or(false)
            || v.info("layers.0.attention.wq.weight.lm3codes").is_some();
        let use_lm3 = has_lm3 && (v_gptq.is_some() || env_bool("FLASH_TRUNK_LM3", true));
        let lm3_from_gptq = use_lm3 && v_gptq.is_some();

        // FLASH_BODY=<dir>: matrices of the main body with a file <dir>/<tensor name>.bq come from it, in our own codes
        let sub = |env: &str, name: &str| std::env::var(env).ok().or_else(|| { let p = PathBuf::from(dir).join(name); p.is_dir().then(|| p.to_string_lossy().into_owned()) }).filter(|d| !d.is_empty());
        let bd_dir = sub("FLASH_BODY", "body");
        let mut body_names: Vec<String> = vec![];
        if let Some(d) = &bd_dir {
            for (i, _, ffn, fi) in &spec {
                let mut c: Vec<String> = ["wq", "wv", "wo_gate", "wk", "wo"].iter().map(|x| format!("layers.{i}.attention.{x}.weight")).collect();
                let f = match ffn { Ffn::Dense => format!("layers.{fi}.ffn.ffn"), _ => format!("layers.{fi}.shared_experts") };
                c.push(format!("{f}.w1.weight")); c.push(format!("{f}.w2.weight"));
                body_names.extend(c.into_iter().filter(|n| PathBuf::from(d).join(format!("{n}.bq")).exists()));
            }
            if body_names.is_empty() { return Err(format!("FLASH_BODY: no .bq files in {d}").into()); }
        }
        let body_bytes: usize = body_names.iter().map(|n| std::fs::metadata(format!("{}/{n}.bq", bd_dir.as_ref().unwrap())).map(|m| m.len() as usize).unwrap_or(0)).sum();
        let in_body: std::collections::HashSet<String> = body_names.iter().flat_map(|n| [format!("{n}.q4codes"), format!("{n}.q4scales")]).collect();

        // Skip tok_embeddings (host mmap), vision, scalar .q4g/.lm3g/.weight_scale_2, and superseded weight formats!
        let want = |n: &str| -> bool {
            if n.starts_with("vision_") || n.starts_with("tok_embeddings.") { return false; }
            if !want_mtp && n.starts_with("mtp_") { return false; }
            if in_body.contains(n) { return false; }
            if n.ends_with(".q4g") || n.ends_with(".lm3g") || n.ends_with(".weight_scale_2") { return false; }
            if n.starts_with("output.weight.") {
                if use_head4 { return n.ends_with(".q4codes") || n.ends_with(".q4scales"); }
                return n.ends_with(".fp8") || n.ends_with(".fp8_scale");
            }
            if n.ends_with(".mx8codes") || n.ends_with(".mx8scales") { return use_gate8; }
            if use_gate8 && (n.ends_with(".gate.weight") || n.ends_with(".attention.indexer.wq_b.weight")) { return false; }
            if n.ends_with(".lm3codes") || n.ends_with(".lm3scales") { return use_lm3 && !lm3_from_gptq; }
            if use_lm3 && n.starts_with("layers.") && (n.ends_with(".q4codes") || n.ends_with(".q4scales")) { return false; }
            true
        };
        let want_gptq = |n: &str| -> bool {
            n.ends_with(".lm3codes") || n.ends_with(".lm3scales")
        };
        let need_base: usize = v.tensors.iter().filter(|t| want(&t.name)).map(|t| t.nbytes).sum();
        let need_gptq: usize = v_gptq.as_ref().map(|vg| vg.tensors.iter().filter(|t| want_gptq(&t.name)).map(|t| t.nbytes).sum()).unwrap_or(0);
        // FLASH_NQ=<dir>: layers with a file <dir>/<layer>.nq take their experts from it (their folded projections are ordinary tensors)
        let nqd = sub("FLASH_NQ", "nq");
        let nqf = |l: usize| nqd.as_ref().map(|d| PathBuf::from(d).join(format!("{l}.nq"))).filter(|p| p.exists());
        let nq_bytes: usize = spec.iter().filter_map(|b| nqf(b.0)).map(|p| std::fs::metadata(p).map(|m| m.len() as usize).unwrap_or(0)).sum();
        let need = need_base + need_gptq + nq_bytes + body_bytes;
        let n_att = if want_mtp { N_ATT_ALL } else { N_ATT_CORE };
        let cpos = (maxpos + 127) / 128 * 128;
        let slot_kv = n_att * cpos * (512 + 512 + 256);
        let need_snaps = want_mtp || ngram_on;
        let snap_bytes = if need_snaps { SNAP * (S_BYTES + T_BYTES) } else { 0 };
        let state_bytes = nslot * (S_BYTES + T_BYTES + snap_bytes + slot_kv);
        let avail = mem_available_gib();
        let need_gib = (need + state_bytes) as f64 / 1073741824.0 + 1.0;
        eprintln!(
            "flash: weights {:.2} GiB (mtp={want_mtp}, head4={use_head4}, gate8={use_gate8}, trunk_lm3={use_lm3}, gptq={lm3_from_gptq}) + state {:.2} GiB; MemAvailable {:.2} GiB",
            need as f64 / 1073741824.0, state_bytes as f64 / 1073741824.0, avail
        );
        if need_gib > avail {
            return Err(format!("flash: refusing to load: needs ~{need_gib:.1} GiB, only {avail:.1} GiB available (try FLASH_MTP=0)").into());
        }

        let w = Weights::load(&v, &want, true, true)?;
        let mut nq: HashMap<String, DBuf> = HashMap::new();
        let mut nq_own: Vec<DBuf> = vec![];
        for l in spec.iter().map(|b| b.0) {
            use std::io::{Read, Seek, SeekFrom};
            let p = match nqf(l) { Some(p) => p, None => continue };
            const H: usize = 4096 + 2 * MOE_L * D * 2; const HEAD: usize = 32256;
            let n = std::fs::metadata(&p)?.len() as usize;
            if n < H + 512 * HEAD { return Err(format!("{}: too short", p.display()).into()); }
            let mut fl = std::fs::File::open(&p)?; let mut hd = vec![0u8; 4096]; fl.read_exact(&mut hd)?; fl.seek(SeekFrom::Start(H as u64))?;
            let rec = DBuf::new(n - H + 256)?; let base = (rec.ptr + 255) / 256 * 256; let (mut at, mut buf) = (0usize, vec![0u8; 64 << 20]);
            while at < n - H { let k = buf.len().min(n - H - at); fl.read_exact(&mut buf[..k])?; rec.upload_at((base - rec.ptr) as usize + at, &buf[..k])?; at += k; }
            cuda::ctx_sync()?;
            { use std::os::fd::AsRawFd; extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, adv: i32) -> i32; } unsafe { posix_fadvise(fl.as_raw_fd(), 0, 0, 4); } }      // give the file's pages back
            let tab: Vec<u64> = hd.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
            if tab.iter().any(|&t| t % 256 != 0 || t as usize + HEAD > n - H) { return Err(format!("{}: bad record table", p.display()).into()); }
            nq.insert(format!("layers.{l}"), DBuf::from_slice(&tab.iter().map(|t| base + t).collect::<Vec<u64>>())?); nq_own.push(rec);
        }
        if !nq.is_empty() { eprintln!("flash: FLASH_NQ: {} layers with our own expert codes ({:.2} GiB)", nq.len(), nq_own.iter().map(|x| x.bytes).sum::<usize>() as f64 / 1073741824.0); }
        let any_nq = !nq.is_empty(); let nq = std::cell::RefCell::new(nq);
        let w_gptq = match &v_gptq {
            Some(vg) if lm3_from_gptq => Some(Weights::load(vg, &want_gptq, true, true)?),
            _ => None,
        };
        let s = Stream::new()?;
        let s2 = Stream::new()?;
        let body = if body_names.is_empty() { None } else {
            let b = crate::flash_fq::Body::load(bd_dir.as_ref().unwrap(), &body_names, mmax, &s)?;
            eprintln!("flash: FLASH_BODY: {} matrices of the main body in our own codes ({:.2} GiB)", body_names.len(), b.bytes as f64 / 1073741824.0); Some(b) };
        let m = Module::load(cuda::cubin("nemo_flash"))?;
        let mut f = HashMap::new();
        for k in KERNELS { f.insert(*k, m.func(k)?); }
        let mpf = Module::load(cuda::cubin("nemo_flash_pf"))?;
        for (k, sm) in PF_KERNELS { let fx = mpf.func(k)?; if *sm > 0 { fx.set_max_dyn_smem(*sm)?; } f.insert(*k, fx); }
        let mnq = if any_nq { let m = Module::load(cuda::cubin("nemo_nqf"))?; for (k, sm) in NQ_KERNELS { let fx = m.func(k)?; if *sm > 0 { fx.set_max_dyn_smem(*sm)?; } f.insert(*k, fx); } Some(m) } else { None };
        let tc = crate::tc::Tc::load()?;
        let skp = DBuf::new(64 * 1024 * 1024)?;
        let skp2 = DBuf::new(16 * 1024 * 1024)?;

        let host_bf16 = |name: &str| -> R<Vec<f32>> {
            let b = v.bytes(name).ok_or_else(|| format!("missing tensor {name}"))?;
            Ok(b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
        };
        let trunkw = |base: &str, allow_lm3: bool| -> R<TrunkW> {
            if let Some(k) = body.as_ref().and_then(|b| b.names.get(base)) { return Ok(TrunkW::Own(*k)); }
            if allow_lm3 && use_lm3 {
                let (wt, vw) = if lm3_from_gptq {
                    (w_gptq.as_ref().unwrap(), v_gptq.as_ref().unwrap())
                } else { (&w, &v) };
                let c = wt.ptr(&format!("{base}.lm3codes"));
                let sc = wt.ptr(&format!("{base}.lm3scales"));
                let g = vw.f32_scalar(&format!("{base}.lm3g")).ok_or_else(|| format!("missing {base}.lm3g"))?;
                Ok(TrunkW::Lm3 { c, sc, g })
            } else {
                let c = w.ptr(&format!("{base}.q4codes"));
                let sc = w.ptr(&format!("{base}.q4scales"));
                let g = v.f32_scalar(&format!("{base}.q4g")).ok_or_else(|| format!("missing {base}.q4g"))?;
                Ok(TrunkW::Fp4(Fp4W { c, sc, g }))
            }
        };
        let gatew = |base: &str| -> GateW {
            if use_gate8 {
                GateW::Mx8 { c: w.ptr(&format!("{base}.mx8codes")), sc: w.ptr(&format!("{base}.mx8scales")) }
            } else {
                GateW::Bf16(w.ptr(base))
            }
        };
        let load_att = |a: &str, allow_lm3: bool| -> R<Att> {
            Ok(Att {
                wq: trunkw(&format!("{a}.wq.weight"), allow_lm3)?,
                wo: trunkw(&format!("{a}.wo.weight"), allow_lm3)?,
                wk: w.ptr(&format!("{a}.wk.weight")),
                wv: w.ptr(&format!("{a}.wv.weight")),
                wqb: gatew(&format!("{a}.indexer.wq_b.weight")),
                iwk: w.ptr(&format!("{a}.indexer.wk.weight")),
                iwp: w.ptr(&format!("{a}.indexer.weights_proj.weight")),
                knw: w.ptr(&format!("{a}.indexer.k_norm.weight")),
                knb: w.ptr(&format!("{a}.indexer.k_norm.bias")),
                qnw: w.ptr(&format!("{a}.indexer.q_input_norm.weight")),
                qnb: w.ptr(&format!("{a}.indexer.q_input_norm.bias")),
            })
        };
        let load_moe = |l: &str, with_sc: bool, allow_lm3: bool| -> R<Moe> {
            let mut sc = Port::default();
            if with_sc {
                let r = host_bf16(&format!("{l}.shortcut_moe_reader.read_logit"))?;
                for j in 0..3 { sc.read[j] = bf16r(sig(r[j])); }
                sc.norm = w.ptr(&format!("{l}.shortcut_moe_pre_norm.weight"));
            }
            let mut tab = vec![0u64; 512 * 6];
            let own = nq.borrow_mut().remove(l);
            if own.is_none() { for e in 0..512 {
                let g1 = v.f32_scalar(&format!("{l}.experts.{e}.w1.weight_scale_2"))
                    .ok_or_else(|| format!("missing {l}.experts.{e}.w1.weight_scale_2"))?;
                let g2 = v.f32_scalar(&format!("{l}.experts.{e}.w2.weight_scale_2"))
                    .ok_or_else(|| format!("missing {l}.experts.{e}.w2.weight_scale_2"))?;
                tab[e * 6 + 0] = w.ptr(&format!("{l}.experts.{e}.w1.weight"));
                tab[e * 6 + 1] = w.ptr(&format!("{l}.experts.{e}.w1.weight_scale"));
                tab[e * 6 + 2] = g1.to_bits() as u64;
                tab[e * 6 + 3] = w.ptr(&format!("{l}.experts.{e}.w2.weight"));
                tab[e * 6 + 4] = w.ptr(&format!("{l}.experts.{e}.w2.weight_scale"));
                tab[e * 6 + 5] = g2.to_bits() as u64;
            } }
            let h = v.info(&format!("{l}.experts.0.w1.weight"))
                .map(|ti| ti.shape[0])
                .unwrap_or(MOE_H);
            assert!(h > 0 && h <= MOE_H && h % 64 == 0, "invalid expert hidden dim {h} for {l}");
            Ok(Moe {
                sc,
                gate: gatew(&format!("{l}.gate.weight")),
                bias: w.ptr(&format!("{l}.router_biases")),
                down: trunkw(&format!("{l}.routed_expert_down_proj.weight"), allow_lm3)?,
                up: trunkw(&format!("{l}.routed_expert_up_proj.weight"), allow_lm3)?,
                enorm: w.ptr(&format!("{l}.routed_expert_norm.weight")),
                sw1: trunkw(&format!("{l}.shared_experts.w1.weight"), allow_lm3)?,
                sw2: trunkw(&format!("{l}.shared_experts.w2.weight"), allow_lm3)?,
                h,
                tab: DBuf::from_slice(&tab)?,
                nq: own,
            })
        };
        let port = |pfx: &str, norm: &str| -> R<Port> {
            let mut p = Port::default();
            let r = host_bf16(&format!("{pfx}.reader.read_logit"))?;
            for j in 0..3 { p.read[j] = bf16r(sig(r[j])); }
            if v.info(&format!("{pfx}.writer.write_logit")).is_some() {
                let wl = host_bf16(&format!("{pfx}.writer.write_logit"))?;
                let rl = host_bf16(&format!("{pfx}.writer.discount.retention_logit"))?;
                for j in 0..3 { p.wr[j] = 2.0 * sig(wl[j]); p.ret[j] = 1.0 - 0.1 * sig(-rl[j]); }
            }
            p.norm = w.ptr(norm);
            Ok(p)
        };

        let (mut blocks, mut gdp, mut att) = (vec![], vec![], vec![]);
        for &(mi, is_att, ffn, fi) in &spec {
            let a = format!("layers.{mi}.attention");
            let mix = if is_att {
                att.push(load_att(&a, true)?);
                Mix::Att(att.len() - 1)
            } else {
                gdp.push(Gdp {
                    wq: trunkw(&format!("{a}.wq.weight"), true)?,
                    wk: trunkw(&format!("{a}.wk.weight"), true)?,
                    wv: trunkw(&format!("{a}.wv.weight"), true)?,
                    wg: trunkw(&format!("{a}.wo_gate.weight"), true)?,
                    wo: trunkw(&format!("{a}.wo.weight"), true)?,
                    wdecay: w.ptr(&format!("{a}.w_decay.weight")),
                    wbeta: w.ptr(&format!("{a}.w_beta.weight")),
                    cq: w.ptr(&format!("{a}.q_conv1d.weight")),
                    ck: w.ptr(&format!("{a}.k_conv1d.weight")),
                    cv: w.ptr(&format!("{a}.v_conv1d.weight")),
                    onw: w.ptr(&format!("{a}.o_norm.weight")),
                    alog: DBuf::from_slice(&host_bf16(&format!("{a}.decay.A_log"))?)?,
                    dtb: DBuf::from_slice(&host_bf16(&format!("{a}.decay.dt_bias"))?)?,
                });
                Mix::Gdp(gdp.len() - 1)
            };
            let att_port = port(&format!("layers.{mi}.attention_connection"), &format!("layers.{mi}.attention_norm.weight"))?;
            let ffn_port = if ffn == Ffn::None { Port::default() } else {
                port(&format!("layers.{fi}.ffn_connection"), &format!("layers.{fi}.ffn_norm.weight"))?
            };
            let (dw1, dw2) = if ffn == Ffn::Dense {
                (Some(trunkw(&format!("layers.{fi}.ffn.ffn.w1.weight"), true)?),
                 Some(trunkw(&format!("layers.{fi}.ffn.ffn.w2.weight"), true)?))
            } else { (None, None) };
            let moe = if ffn == Ffn::Moe { Some(load_moe(&format!("layers.{mi}"), true, true)?) } else { None };
            blocks.push(Block { mi, fi, mix, ffn, att_port, ffn_port, moe, dw1, dw2 });
        }

        let mtp = if want_mtp {
            Some(MtpW {
                lin: trunkw("mtp_linear.weight", false)?,
                norm_e: w.ptr("mtp_norm_e.weight"),
                norm_h: w.ptr("mtp_norm_h.weight"),
                norm: w.ptr("mtp_norm.weight"),
                att_norm: w.ptr("mtp_layers.0.attention_norm.weight"),
                ffn_norm: w.ptr("mtp_layers.0.ffn_norm.weight"),
                att: load_att("mtp_layers.0.attention", false)?,
                moe: load_moe("mtp_layers.0", false, false)?,
            })
        } else { None };

        let mut readout = Port::default();
        let rr = host_bf16("wide_residual_readout.read_logit")?;
        for j in 0..3 { readout.read[j] = bf16r(sig(rr[j])); }
        readout.norm = w.ptr("norm.weight");

        let head = if use_head4 {
            HeadW::Fp4 {
                c: w.ptr("output.weight.q4codes"),
                sc: w.ptr("output.weight.q4scales"),
                g: v.f32_scalar("output.weight.q4g").ok_or("missing output.weight.q4g")?,
            }
        } else {
            HeadW::Fp8 { w: w.ptr("output.weight.fp8"), sc: w.ptr("output.weight.fp8_scale") }
        };
        let mut e4m3_lut = [0.0f32; 256];
        for b in 0..256usize {
            let sg = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let e = (b >> 3) & 0xF;
            let m = b & 7;
            let mag = if e == 15 && m == 7 { 0.0 }
                else if e == 0 { (m as f32 / 8.0) * 2f32.powi(-6) }
                else { (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7) };
            e4m3_lut[b] = sg * mag;
        }

        let mut slots = Vec::with_capacity(nslot);
        for _ in 0..nslot {
            let sl = Slot {
                tails: DBuf::new(T_BYTES)?,
                s: DBuf::new(S_BYTES)?,
                snap_s: if need_snaps { Some(DBuf::new(SNAP * S_BYTES)?) } else { None },
                snap_t: if need_snaps { Some(DBuf::new(SNAP * T_BYTES)?) } else { None },
                k: DBuf::new(n_att * cpos * 512)?,
                v: DBuf::new(n_att * cpos * 512)?,
                ik: DBuf::new(n_att * cpos * 256)?,
                len: 0,
                cks: Vec::new(),
            };
            sl.tails.zero()?;
            sl.s.zero()?;
            slots.push(sl);
        }

        let pmax = mmax * 10;
        let score_rows = 64usize.min(mmax);
        let nt = if any_nq { 512 + pmax / 64 + 1 } else { 1 }; let nr = if any_nq { pmax + 8 * nt } else { 1 }; let nq_m = if any_nq { mmax } else { 1 };
        let b = Bufs {
            xq8: DBuf::new(nq_m * MOE_L)?, xs8: DBuf::new(nq_m * 64)?, nl: DBuf::new(nt * NQ_LMAX * 2)?, nm: DBuf::new(nt * 448 * 2)?, nw: DBuf::new(nt * 4)?, nx: DBuf::new(nr * NQ_LMAX)?, ns: DBuf::new(nr * 64)?,
            emb_fp8_st: DBuf::new(mmax * D)?,
            emb_sc_st: DBuf::new(mmax * (D / 64) * 2)?,
            r: DBuf::new(mmax * 3 * D * 2)?,
            xmix: DBuf::new(mmax * D * 2)?,
            xsc: DBuf::new(mmax * D * 2)?,
            xffn: DBuf::new(mmax * D * 2)?,
            u: DBuf::new(mmax * GDP_U * 2)?,
            ab: DBuf::new(mmax * GDP_AB * 2)?,
            yc: DBuf::new(mmax * GDP_C * 2)?,
            yb: DBuf::new(mmax * GDP_G * 4)?,
            est: DBuf::new(513 * 4)?,
            nn: DBuf::new(mmax * GDP_G * 2)?,
            mo: DBuf::new(mmax * D * 2)?,
            h1: DBuf::new(mmax * H_DENSE * 2)?,
            fo: DBuf::new(mmax * D * 2)?,
            ro: DBuf::new(mmax * D * 2)?,
            rl: DBuf::new(mmax * 512 * 4)?,
            ids: DBuf::new(pmax * 4)?,
            wts: DBuf::new(pmax * 4)?,
            z: DBuf::new(mmax * MOE_L * 2)?,
            zh: DBuf::new(mmax * MOE_L * 2)?,
            ea: DBuf::new(pmax * MOE_H * 2)?,
            eo: DBuf::new(pmax * MOE_L * 4)?,
            ey: DBuf::new(mmax * MOE_L * 2)?,
            eyn: DBuf::new(mmax * MOE_L * 2)?,
            ent: DBuf::new((512 + pmax / 64 + 1) * 3 * 4)?,
            prs: DBuf::new(pmax * 4)?,
            nexp: DBuf::new(4)?,
            qin: DBuf::new(mmax * D * 2)?,
            iq: DBuf::new(mmax * DSA_Q * 2)?,
            kw: DBuf::new(mmax * DSA_KW * 2)?,
            ikn: DBuf::new(mmax * 128 * 2)?,
            ao: DBuf::new(mmax * ATT_Q * 2)?,
            sel: DBuf::new(mmax * TOPK * 4)?,
            score: DBuf::new(score_rows * maxpos * 4)?,
            hfin: DBuf::new(mmax * D * 2)?,
            hm: DBuf::new(mmax * D * 2)?,
            hs: DBuf::new(mmax * D * 2)?,
            t1: DBuf::new(mmax * D * 2)?,
            t2: DBuf::new(mmax * D * 2)?,
            mc: DBuf::new(mmax * 2 * D * 2)?,
            r0: DBuf::new(mmax * D * 2)?,
            r1: DBuf::new(mmax * D * 2)?,
            last_h: DBuf::new(D * 2)?,
            xh: DBuf::new(mmax * H_DENSE * 2)?,
            xh2: DBuf::new(mmax * D * 2)?,
            logits: DBuf::new((SNAP + 1) * VOCAB * 4)?,
            argmax: DBuf::new(8 * 4)?,
            prob: DBuf::new(8 * 4)?,
            top32: DBuf::new((SNAP + 1) * 32 * 4)?,
            cand_ids: DBuf::new((SNAP + 1) * 256 * 4)?,
            cand_vals: DBuf::new((SNAP + 1) * 256 * 4)?,
            cand_cnt: DBuf::new((SNAP + 1) * 4)?,
            rpos: DBuf::new(mmax * 4)?,
            nk: DBuf::new(mmax * 4)?,
            gfirst: DBuf::new(mmax * 4)?,
            gcnt: DBuf::new(mmax * 4)?,
            glast: DBuf::new(mmax * 4)?,
            tails: DBuf::new(N_GDP * mmax * 8)?,
            gstate: DBuf::new(N_GDP * mmax * 8)?,
            snaps: DBuf::new(N_GDP * mmax * 8)?,
            snapt: DBuf::new(N_GDP * mmax * 8)?,
            kdst: DBuf::new(n_att * mmax * 8)?,
            vdst: DBuf::new(n_att * mmax * 8)?,
            ikdst: DBuf::new(n_att * mmax * 8)?,
            kc: DBuf::new(n_att * mmax * 8)?,
            vc: DBuf::new(n_att * mmax * 8)?,
            ikc: DBuf::new(n_att * mmax * 8)?,
        };

        let route_mass = env_f32("FLASH_ROUTE_MASS", 0.85);
        let route_min_k = env_usize("FLASH_MIN_K", 2) as i32;
        let route_topk = env_usize("FLASH_TOPK", 10) as i32;
        let route_min_rel = env_f32("FLASH_ROUTE_MIN_REL", 0.0);
        let draft_vocab = env_usize("FLASH_DRAFT_VOCAB", 49152).min(VOCAB);
        let draft_conf = env_f32("FLASH_DRAFT_CONF", 0.25);
        let draft_max = env_usize("FLASH_DRAFT_MAX", SNAP).clamp(1, SNAP);

        eprintln!(
            "flash: 52 blocks + mtp={want_mtp}, route(topk={route_topk}, min_k={route_min_k}, mass={route_mass:.2}), draft(max={draft_max}, vocab={draft_vocab}, conf={draft_conf:.2}, ngram={ngram_on}), loaded in {:.1}s (MemAvailable {:.2} GiB)",
            t0.elapsed().as_secs_f64(), mem_available_gib()
        );
        Ok(NemoFlash {
            body,
            tc, skp, s2, skp2, side: std::cell::Cell::new(false),
            ev_fork: cuda::Event::new()?, ev_join: cuda::Event::new()?,
            overlap: env_bool("FLASH_OVERLAP", true),
            _dev: dev, s, _m: m, _mpf: mpf, _mnq: mnq, _nq: nq_own, one: std::cell::Cell::new(None), f, view: v, _w: w, _w_gptq: w_gptq, blocks, gdp, att, mtp,
            head, e4m3_lut, readout, slots, b,
            mmax, maxpos, cpos, n_att,
            graphs: std::cell::RefCell::new(HashMap::new()),
            mtp_graphs: std::cell::RefCell::new(HashMap::new()),
            graphs_on: env_bool("FLASH_GRAPHS", true),
            draft_vocab, draft_conf, draft_max, ngram_on,
            head4_rescore: env_bool("FLASH_HEAD4_RESCORE", false),
            route_topk, route_min_k, route_mass, route_min_rel,
            prof_on: env_bool("FLASH_PROF", false),
            kprof: env_bool("FLASH_KPROF", false),
            kms: Default::default(),
            pf: env_usize("FLASH_PF", 0xFFFF),
            prof_ms: std::cell::RefCell::new(HashMap::new()),
            prof_nexp: std::cell::Cell::new((0, 0)),
            cap: std::cell::RefCell::new(None),
        })
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    pub fn reset(&mut self, slot: usize) -> R<()> {
        self.slots[slot].tails.zero()?;
        self.slots[slot].s.zero()?;
        self.slots[slot].len = 0;
        Ok(())
    }

    pub fn clear_graphs(&self) {
        self.graphs.borrow_mut().clear();
        self.mtp_graphs.borrow_mut().clear();
    }

    fn cs(&self) -> &Stream { if self.side.get() { &self.s2 } else { &self.s } }
    fn cskp(&self) -> u64 { if self.side.get() { self.skp2.ptr } else { self.skp.ptr } }

    fn l(&self, name: &str, g: (u32, u32), b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        self.kp(name, a.len(), || unsafe { Ok(self.f[name].launch((g.0, g.1, 1), (b, 1, 1), 0, self.cs().s, a)?) })
    }

    /// FLASH_KPROF=1: time every launch of this file's kernels on its own (prefill passes)
    fn kp<F: FnOnce() -> R<()>>(&self, name: &str, _n: usize, f: F) -> R<()> {
        if !self.kprof { return f(); }
        self.s.sync()?;
        let t0 = Instant::now(); f()?; self.s.sync()?;
        let mut m = self.kms.borrow_mut(); let e = m.entry(name.to_string()).or_insert((0.0, 0));
        e.0 += t0.elapsed().as_secs_f64() * 1e3; e.1 += 1;
        Ok(())
    }
    /// a kernel of nemo_flash_pf.cu with its dynamic shared memory
    fn lp(&self, name: &str, g: (u32, u32), b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        let sm = PF_KERNELS.iter().chain(NQ_KERNELS).find(|k| k.0 == name).unwrap().1 as u32;
        self.kp(name, a.len(), || unsafe { Ok(self.f[name].launch((g.0, g.1, 1), (b, 1, 1), sm, self.cs().s, a)?) })
    }
    /// is the prefill path `bit` in use for a pass of m rows?
    fn on(&self, bit: usize, m: usize) -> bool { self.pf & bit != 0 && m > 31 }

    fn pm<F: FnOnce() -> R<()>>(&self, tag: &'static str, f: F) -> R<()> {
        if !self.prof_on { return f(); }
        self.s.sync()?;
        let t0 = Instant::now();
        f()?;
        self.s.sync()?;
        *self.prof_ms.borrow_mut().entry(tag).or_insert(0.0) += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn stage_embeddings(&self, toks: &[u32]) -> R<()> {
        let m = toks.len();
        let e_all = self.view.bytes("tok_embeddings.weight.fp8").ok_or("missing tok_embeddings.weight.fp8")?;
        let s_all = self.view.bytes("tok_embeddings.weight.fp8_scale").ok_or("missing tok_embeddings.weight.fp8_scale")?;
        let mut eb = vec![0u8; m * D];
        let mut sb = vec![0u8; m * (D / 64) * 2];
        let sc_row = (D / 64) * 2;
        for (i, &t) in toks.iter().enumerate() {
            let ti = t as usize;
            eb[i * D..(i + 1) * D].copy_from_slice(&e_all[ti * D..(ti + 1) * D]);
            sb[i * sc_row..(i + 1) * sc_row].copy_from_slice(&s_all[ti * sc_row..(ti + 1) * sc_row]);
        }
        self.b.emb_fp8_st.upload(&eb)?;
        self.b.emb_sc_st.upload(&sb)?;
        Ok(())
    }

    /// A small pageable upload may return before it reaches the device, and is not ordered with the launch streams.
    fn uploaded(&self) -> R<()> { if self.pf & PF_SYNC != 0 { cuda::ctx_sync()?; } Ok(()) }

    fn cxh(&self) -> u64 { if self.side.get() { self.b.xh2.ptr } else { self.b.xh.ptr } }

    /// matrices of the main body that share their input, in our own codes
    fn own(&self, mats: &[(u64, u64, usize, bool)], x: u64, m: usize) -> R<()> {
        self.body.as_ref().unwrap().mm(mats, x, m, m > 31, self.side.get(), self.cs(), &|n, f| self.kp(n, 0, || f()))
    }

    fn gemm_trunk(&self, w: TrunkW, x: u64, ldx: usize, y: u64, ldy: usize, bf: bool, n: usize, k: usize, m: usize) -> R<()> {
        match w {
            TrunkW::Own(key) => { assert!(ldx == k); self.own(&[(key, y, ldy, bf)], x, m) }
            TrunkW::Fp4(w4) if self.on(PF_EXACT, m) && bf && k % 128 == 0 && n % 8 == 0 => {
                let (c, sc, g, ldx_, ldy_, n_, k_, m_) = (w4.c, w4.sc, w4.g, ldx as i32, ldy as i32, n as i32, k as i32, m as i32);
                self.lp("fp_t4", (((m + 127) / 128) as u32, ((n + 127) / 128) as u32), 256, &mut args![c, sc, g, x, ldx_, y, ldy_, n_, k_, m_])
            }
            TrunkW::Fp4(w4) => {
                let ld = if bf { ldy | crate::tc::BF16_OUT } else { ldy };
                self.tc.dense(crate::tc::FP4, w4.c, w4.sc, w4.g, x, ldx, y, ld, n, k, m, 4 * self.mmax, self.cskp(), self.cs())
            }
            TrunkW::Lm3 { c, sc, g } => {
                debug_assert!(bf && ldx == k);
                let xh = self.cxh();
                let (k_, m_) = (k as i32, m as i32);
                self.l("nf_h16", ((k / 256) as u32, m as u32), 256, &mut args![x, xh, k_, m_])?;
                let (ldx_, ldy_, n_) = (k as i32, ldy as i32, n as i32);
                if m > 8 {
                    self.lm3_rows(m, |r0, mc| {
                        let (xh, y, m_) = (xh + (r0 * k * 2) as u64, y + (r0 * ldy * 2) as u64, mc as i32);
                        self.l("nf_tc_lm3", (((mc + 63) / 64) as u32, ((n + 63) / 64) as u32), 128, &mut args![c, sc, g, xh, ldx_, y, ldy_, n_, k_, m_])
                    })
                } else {
                    self.l("nf_gemm_lm3", (((n + 7) / 8) as u32, ((m + 7) / 8) as u32), 256, &mut args![c, sc, g, xh, ldx_, y, ldy_, n_, k_, m_])
                }
            }
        }
    }

    /// the LM3 kernels walk all rows per weight tile: 1024 rows at a time keep the activations in L2
    fn lm3_rows<G: Fn(usize, usize) -> R<()>>(&self, m: usize, f: G) -> R<()> {
        let mut r0 = 0;
        while r0 < m { let mc = 1024.min(m - r0); f(r0, mc)?; r0 += mc; }
        Ok(())
    }

    fn gemm_trunk_pre_h16(&self, w: TrunkW, xh: u64, y: u64, ldy: usize, n: usize, k: usize, m: usize) -> R<()> {
        match w {
            TrunkW::Lm3 { c, sc, g } => {
                let (ldx_, ldy_, n_, k_, m_) = (k as i32, ldy as i32, n as i32, k as i32, m as i32);
                self.l("nf_gemm_lm3", (((n + 7) / 8) as u32, ((m + 3) / 4) as u32), 256, &mut args![c, sc, g, xh, ldx_, y, ldy_, n_, k_, m_])
            }
            _ => unreachable!(),
        }
    }

    fn gemm_gate(&self, w: GateW, x: u64, ldx: usize, y: u64, ldy: usize, bf: bool, n: usize, k: usize, m: usize) -> R<()> {
        let ld = if bf { ldy | crate::tc::BF16_OUT } else { ldy };
        match w {
            GateW::Mx8 { c, sc } => {
                self.kp("tc mx8", 0, || Ok(self.tc.dense(crate::tc::MX8, c, sc, 1.0, x, ldx, y, ld, n, k, m, 4 * self.mmax, self.cskp(), self.cs())?))
            }
            GateW::Bf16(ptr) => self.gemm_bf16(ptr, x, ldx, y, ldy, bf, n, k, m),
        }
    }

    fn gemm_bf16(&self, w: u64, x: u64, ldx: usize, y: u64, ldy: usize, bf: bool, n: usize, k: usize, m: usize) -> R<()> {
        if n >= 384 && k % 512 == 0 {
            let ld = if bf { ldy | crate::tc::BF16_OUT } else { ldy };
            return self.tc.dense(crate::tc::BF16, w, 0, 1.0, x, ldx, y, ld, n, k, m, 4 * self.mmax, self.cskp(), self.cs());
        }
        let (ldx_, ldy_, n_, k_, m_) = (ldx as i32, if bf { -(ldy as i32) } else { ldy as i32 }, n as i32, k as i32, m as i32);
        self.l("nf_gemm_bf16", (((n + 7) / 8) as u32, ((m + 7) / 8) as u32), 256, &mut args![w, x, ldx_, y, ldy_, n_, k_, m_])
    }

    /// small bf16 projections (weights, outputs, y, ldy) of the same trunk rows x: one tiled launch in large passes
    fn gemms_bf16(&self, mats: &[(u64, usize, u64, usize)], x: u64, m: usize) -> R<()> {
        if self.on(PF_EXACT, m) {
            let mm: Vec<_> = mats.iter().map(|&(w, n, y, ldy)| (w, 0u64, 1.0f32, n, y, ldy | crate::tc::BF16_OUT)).collect();
            return self.kp("gx bf16", 0, || Ok(self.tc.gx.dense(0, &mm, x, 0, D, m, self.cs())?));
        }
        for &(w, n, y, ldy) in mats { self.gemm_bf16(w, x, D, y, ldy, true, n, D, m)?; }
        Ok(())
    }

    fn norm(&self, x: u64, ldx: usize, n: usize, w: u64, y: u64, ldy: usize, m: usize) -> R<()> {
        let (ldx_, n_, ldy_, eps) = (ldx as i32, n as i32, ldy as i32, 1e-5f32);
        self.l("nf_norm", (m as u32, 1), 256, &mut args![x, ldx_, n_, w, y, ldy_, eps])
    }

    fn read(&self, p: &Port, dst: u64, m: usize) -> R<()> {
        let (r, a0, a1, a2, w, ld) = (self.b.r.ptr, p.read[0], p.read[1], p.read[2], p.norm, D as i32);
        self.l("nf_read", (m as u32, 1), 256, &mut args![r, a0, a1, a2, w, dst, ld])
    }

    fn write(&self, p: &Port, u: u64, u2: u64, m: usize) -> R<()> {
        let (r, ld, w0, w1, w2, r0, r1, r2) = (self.b.r.ptr, D as i32, p.wr[0], p.wr[1], p.wr[2], p.ret[0], p.ret[1], p.ret[2]);
        self.l("nf_write", (m as u32, 1), 256, &mut args![r, u, ld, u2, ld, w0, w1, w2, r0, r1, r2])
    }

    fn cap_record(&self, key: &str, x: u64, k: usize, m: usize) -> R<()> {
        if self.cap.borrow().is_none() { return Ok(()); }
        let xh = self.b.xh.ptr;
        let (k_, m_) = (k as i32, m as i32);
        self.l("nf_h16", ((k / 256) as u32, m as u32), 256, &mut args![x, xh, k_, m_])?;
        self.s.sync()?;
        let nbytes = m * k * 2;
        let mut cap_ref = self.cap.borrow_mut();
        let cap = cap_ref.as_mut().unwrap();
        if cap.buf.len() < nbytes { cap.buf.resize(nbytes, 0); }
        unsafe { cuda::dtoh_raw(cap.buf.as_mut_ptr(), xh, nbytes)?; }
        let (w, ck, rows) = cap.files.get_mut(key).ok_or_else(|| format!("missing cap key {key}"))?;
        debug_assert_eq!(*ck, k);
        std::io::Write::write_all(w, &cap.buf[..nbytes])?;
        *rows += m;
        Ok(())
    }

    fn gdp_mix(&self, mi: usize, gi: usize, m: usize, ng: usize, snap: bool) -> R<()> {
        let (g, b) = (&self.gdp[gi], &self.b);
        let (x, u) = (b.xmix.ptr, b.u.ptr);
        if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.gdp_in"), x, D, m)?; }
        self.pm("gdp_proj", || {
            match (g.wq, g.wk, g.wv, g.wg) {
                (TrunkW::Fp4(wq), TrunkW::Fp4(wk), TrunkW::Fp4(wv), TrunkW::Fp4(wg)) if m <= 31 => {
                    let mm = [
                        (crate::tc::FP4, wq.c, wq.sc, wq.g, 5120usize, u, GDP_U | crate::tc::BF16_OUT),
                        (crate::tc::FP4, wk.c, wk.sc, wk.g, 15360usize, u + 5120 * 2, GDP_U | crate::tc::BF16_OUT),
                        (crate::tc::FP4, wv.c, wv.sc, wv.g, 7680usize, u + 20480 * 2, GDP_U | crate::tc::BF16_OUT),
                        (crate::tc::FP4, wg.c, wg.sc, wg.g, 2560usize, u + 28160 * 2, GDP_U | crate::tc::BF16_OUT),
                    ];
                    self.tc.multi_mix(&mm, x, D, D, m, 4 * self.mmax, self.cskp(), self.cs())?;
                }
                (TrunkW::Own(wq), TrunkW::Own(wk), TrunkW::Own(wv), TrunkW::Own(wg)) =>
                    self.own(&[(wq, u, GDP_U, true), (wk, u + 5120 * 2, GDP_U, true), (wv, u + 20480 * 2, GDP_U, true), (wg, u + 28160 * 2, GDP_U, true)], x, m)?,
                (
                    TrunkW::Lm3 { c: wqc, sc: wqs, g: gq },
                    TrunkW::Lm3 { c: wkc, sc: wks, g: gk },
                    TrunkW::Lm3 { c: wvc, sc: wvs, g: gv },
                    TrunkW::Lm3 { c: wgc, sc: wgs, g: gg },
                ) => {
                    let xh = self.cxh();
                    let (k_, m_) = (D as i32, m as i32);
                    self.l("nf_h16", ((D / 256) as u32, m as u32), 256, &mut args![x, xh, k_, m_])?;
                    if m > 8 {
                        self.lm3_rows(m, |r0, mc| {
                            let (xh, u, m_) = (xh + (r0 * D * 2) as u64, u + (r0 * GDP_U * 2) as u64, mc as i32);
                            self.l("nf_tc_lm3_gdp4", (((mc + 63) / 64) as u32, (GDP_U / 64) as u32), 128,
                                &mut args![wqc, wqs, gq, wkc, wks, gk, wvc, wvs, gv, wgc, wgs, gg, xh, u, m_])
                        })?;
                    } else {
                        self.l(
                            "nf_gemm_lm3_gdp4",
                            ((GDP_U / 8) as u32, ((m + 7) / 8) as u32),
                            256,
                            &mut args![wqc, wqs, gq, wkc, wks, gk, wvc, wvs, gv, wgc, wgs, gg, xh, u, m_],
                        )?;
                    }
                }
                _ => {
                    self.gemm_trunk(g.wq, x, D, u, GDP_U, true, 5120, D, m)?;
                    self.gemm_trunk(g.wk, x, D, u + 5120 * 2, GDP_U, true, 15360, D, m)?;
                    self.gemm_trunk(g.wv, x, D, u + 20480 * 2, GDP_U, true, 7680, D, m)?;
                    self.gemm_trunk(g.wg, x, D, u + 28160 * 2, GDP_U, true, 2560, D, m)?;
                }
            }
            self.gemms_bf16(&[(g.wdecay, 40, b.ab.ptr, GDP_AB), (g.wbeta, 120, b.ab.ptr + 40 * 2, GDP_AB)], x, m)
        })?;

        self.pm("gdp_conv_rec", || {
            let ldu = GDP_U as i32;
            let (rpos, tails, yc) = (b.rpos.ptr, b.tails.ptr + (gi * self.mmax * 8) as u64, b.yc.ptr);
            let (cq, ck, cv) = (g.cq, g.ck, g.cv);
            let (ab, al, db, onw, gf, gc, gs, nn) = (
                b.ab.ptr, g.alog.ptr, g.dtb.ptr, g.onw, b.gfirst.ptr, b.gcnt.ptr,
                b.gstate.ptr + (gi * self.mmax * 8) as u64, b.nn.ptr,
            );
            let snp = if snap { b.snaps.ptr + (gi * self.mmax * 8) as u64 } else { 0u64 };
            if m <= 31 {
                let snt = if snap { b.snapt.ptr + (gi * self.mmax * 8) as u64 } else { 0u64 };
                self.l("nf_gdp_conv_fused", (110, ng as u32), 256, &mut args![u, ldu, gf, gc, tails, snt, cq, ck, cv, yc])?;
                self.l("nf_gdp_rec", (GDP_H as u32, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, gs, snp, nn])
            } else if self.on(PF_REC, m) && !snap {
                let (yb, ldab, m_, gl) = (b.yb.ptr, GDP_AB as i32, m as i32, b.glast.ptr);
                self.lp("fp_rec", (2 * GDP_H as u32, ng as u32), 128, &mut args![u, ldu, ab, ldab, tails, cq, ck, cv, al, db, gf, gc, gs, yb])?;
                self.lp("fp_rec_norm", (((GDP_H * m + 255) / 256) as u32, 1), 256, &mut args![yb, onw, nn, m_])?;
                self.l("nf_gdp_tail", (110, ng as u32), 256, &mut args![u, ldu, rpos, tails, gl])
            } else {
                self.l("nf_gdp_conv", (110, m as u32), 256, &mut args![u, ldu, rpos, tails, cq, ck, cv, yc])?;
                self.l("nf_gdp_rec", (GDP_H as u32, ng as u32), 512, &mut args![yc, u, ldu, ab, al, db, onw, gf, gc, gs, snp, nn])?;
                let gl = b.glast.ptr;
                self.l("nf_gdp_tail", (110, ng as u32), 256, &mut args![u, ldu, rpos, tails, gl])
            }
        })?;
        if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.gdp_wo"), b.nn.ptr, GDP_G, m)?; }
        self.pm("gdp_out", || self.gemm_trunk(g.wo, b.nn.ptr, GDP_G, b.mo.ptr, D, true, D, GDP_G, m))
    }

    /// the cache writes of att_mix_ref alone (keys, values, indexer keys)
    fn att_cache(&self, a: &Att, ai: usize, m: usize) -> R<()> {
        let b = &self.b;
        let (x, u) = (b.xmix.ptr, b.u.ptr);
        self.gemms_bf16(&[(a.wk, 256, u + (ATT_Q * 2) as u64, GDP_U), (a.wv, 256, u + ((ATT_Q + 256) * 2) as u64, GDP_U)], x, m)?;
        self.gemms_bf16(&[(a.iwk, 128, b.kw.ptr, DSA_KW)], x, m)?;
        let (kw, ldkw, n128, knw, knb, ikn) = (b.kw.ptr, DSA_KW as i32, 128i32, a.knw, a.knb, b.ikn.ptr);
        self.l("nf_layernorm", (m as u32, 1), 128, &mut args![kw, ldkw, n128, knw, knb, ikn, n128])?;
        let off = (ai * self.mmax * 8) as u64;
        let (ldu, ok, ov, w256, zero, w128) = (GDP_U as i32, ATT_Q as i32, (ATT_Q + 256) as i32, 256i32, 0i32, 128i32);
        let (kd, vd, ikd) = (b.kdst.ptr + off, b.vdst.ptr + off, b.ikdst.ptr + off);
        self.l("nf_put", (m as u32, 1), 128, &mut args![u, ldu, ok, w256, kd])?;
        self.l("nf_put", (m as u32, 1), 128, &mut args![u, ldu, ov, w256, vd])?;
        self.l("nf_put", (m as u32, 1), 128, &mut args![ikn, n128, zero, w128, ikd])
    }

    fn att_mix_ref(&self, cap_mi: Option<usize>, a: &Att, ai: usize, m: usize, any_sparse: bool) -> R<()> {
        let b = &self.b;
        let (x, u) = (b.xmix.ptr, b.u.ptr);
        if let Some(mi) = cap_mi {
            if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.att_wq"), x, D, m)?; }
        }
        self.gemm_trunk(a.wq, x, D, u, GDP_U, true, ATT_Q, D, m)?;
        self.gemms_bf16(&[(a.wk, 256, u + (ATT_Q * 2) as u64, GDP_U), (a.wv, 256, u + ((ATT_Q + 256) * 2) as u64, GDP_U)], x, m)?;

        let (ld, n_, qin, qnw, qnb) = (D as i32, D as i32, b.qin.ptr, a.qnw, a.qnb);
        self.l("nf_layernorm", (m as u32, 1), 256, &mut args![x, ld, n_, qnw, qnb, qin, ld])?;
        self.gemm_gate(a.wqb, qin, D, b.iq.ptr, DSA_Q, true, DSA_Q, D, m)?;
        self.gemms_bf16(&[(a.iwk, 128, b.kw.ptr, DSA_KW), (a.iwp, 8, b.kw.ptr + 128 * 2, DSA_KW)], x, m)?;
        let (kw, ldkw, n128, knw, knb, ikn) = (b.kw.ptr, DSA_KW as i32, 128i32, a.knw, a.knb, b.ikn.ptr);
        self.l("nf_layernorm", (m as u32, 1), 128, &mut args![kw, ldkw, n128, knw, knb, ikn, n128])?;

        let off = (ai * self.mmax * 8) as u64;
        let (ldu, ok, ov, w256, zero, w128) = (GDP_U as i32, ATT_Q as i32, (ATT_Q + 256) as i32, 256i32, 0i32, 128i32);
        let (kd, vd, ikd) = (b.kdst.ptr + off, b.vdst.ptr + off, b.ikdst.ptr + off);
        self.l("nf_put", (m as u32, 1), 128, &mut args![u, ldu, ok, w256, kd])?;
        self.l("nf_put", (m as u32, 1), 128, &mut args![u, ldu, ov, w256, vd])?;
        self.l("nf_put", (m as u32, 1), 128, &mut args![ikn, n128, zero, w128, ikd])?;

        let (kc, vc, ikc, nk, ao) = (b.kc.ptr + off, b.vc.ptr + off, b.ikc.ptr + off, b.nk.ptr, b.ao.ptr);
        let sel = if any_sparse { b.sel.ptr } else { 0u64 };
        let one = if self.on(PF_ATT, m) { self.one.get() } else { None };
        if let (Some((slot, p0)), true) = (one, any_sparse) {
            let npad = (p0 + m + 127) / 128 * 128;
            let ikb = self.slots[slot].ik.ptr + (ai * self.cpos * 256) as u64;
            let per = (b.score.bytes / (4 * npad) / 16 * 16).max(16);
            let mut r0 = 0;
            while r0 < m {
                let mc = per.min(m - r0);
                let (iq, kwp, nk_, sc, selp, ld_, m_) = (b.iq.ptr + (r0 * DSA_Q * 2) as u64, b.kw.ptr + (r0 * DSA_KW * 2) as u64, nk + (r0 * 4) as u64,
                    b.score.ptr, b.sel.ptr + (r0 * TOPK * 4) as u64, npad as i32, mc as i32);
                self.lp("fp_score", ((npad / 128) as u32, ((mc + 15) / 16) as u32), 256, &mut args![iq, ikb, kwp, sc, ld_, m_])?;
                self.lp("fp_topk", (mc as u32, 1), 1024, &mut args![sc, ld_, nk_, selp])?;
                r0 += mc;
            }
        } else if any_sparse {
            let cap = self.maxpos;
            let rows_per = (b.score.bytes / (cap * 4)).max(1);
            let mut r0 = 0;
            while r0 < m {
                let mc = rows_per.min(m - r0);
                let (iq, kwp, ikc_, nk_, sc, cap_) = (
                    b.iq.ptr + (r0 * DSA_Q * 2) as u64,
                    b.kw.ptr + (r0 * DSA_KW * 2) as u64,
                    ikc + (r0 * 8) as u64,
                    nk + (r0 * 4) as u64,
                    b.score.ptr,
                    cap as i32,
                );
                self.l("nf_idx_score", (256u32.min(((cap + 7) / 8) as u32), mc as u32), 256, &mut args![iq, kwp, ikc_, nk_, sc, cap_])?;
                let selp = b.sel.ptr + (r0 * TOPK * 4) as u64;
                self.l("nf_topk", (mc as u32, 1), 1024, &mut args![sc, cap_, nk_, selp])?;
                r0 += mc;
            }
        }
        if let Some((slot, _)) = one {
            let (kb, vb) = (self.slots[slot].k.ptr + (ai * self.cpos * 512) as u64, self.slots[slot].v.ptr + (ai * self.cpos * 512) as u64);
            self.lp("fp_attn", (m as u32, 2), 512, &mut args![u, ldu, kb, vb, nk, sel, ao])?;
        } else if m >= 16 {
            self.l("nf_attn_mqa", (2, m as u32), 256, &mut args![u, ldu, kc, vc, nk, sel, ao])?;
        } else {
            self.l("nf_attn", (32, m as u32), 256, &mut args![u, ldu, kc, vc, nk, sel, ao])?;
        }
        if let Some(mi) = cap_mi {
            if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.att_wo"), ao, ATT_Q, m)?; }
        }
        self.gemm_trunk(a.wo, ao, ATT_Q, b.mo.ptr, D, true, D, ATT_Q, m)
    }

    fn routed_from(&self, cap_mi: Option<usize>, mo: &Moe, x: u64, m: usize) -> R<()> {
        let b = &self.b;
        let (p, entp, prsp, nx) = ((m * 10) as i32, b.ent.ptr, b.prs.ptr, b.nexp.ptr);
        if let Some(mi) = cap_mi {
            if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.moe_down"), x, D, m)?; }
        }
        let pf_moe = (self.on(PF_MOE, m) || mo.nq.is_some() && m > 31) && mo.h % 128 == 0;
        self.pm("moe_route_down", || {
            match (mo.gate, mo.down) {
                (GateW::Mx8 { c: gc, sc: gs }, TrunkW::Fp4(dn)) if m <= 31 => {
                    let mm = [
                        (crate::tc::MX8, gc, gs, 1.0f32, 512usize, b.rl.ptr, 512usize),
                        (crate::tc::FP4, dn.c, dn.sc, dn.g, MOE_L, b.z.ptr, MOE_L | crate::tc::BF16_OUT),
                    ];
                    self.tc.multi_mix(&mm, x, D, D, m, 4 * self.mmax, self.cskp(), self.cs())?;
                }
                (GateW::Bf16(gp), TrunkW::Fp4(dn)) if m <= 31 => {
                    let mm = [
                        (crate::tc::BF16, gp, 0u64, 1.0f32, 512usize, b.rl.ptr, 512usize),
                        (crate::tc::FP4, dn.c, dn.sc, dn.g, MOE_L, b.z.ptr, MOE_L | crate::tc::BF16_OUT),
                    ];
                    self.tc.multi_mix(&mm, x, D, D, m, 4 * self.mmax, self.cskp(), self.cs())?;
                }
                _ => {
                    self.gemm_gate(mo.gate, x, D, b.rl.ptr, 512, false, 512, D, m)?;
                    self.gemm_trunk(mo.down, x, D, b.z.ptr, MOE_L, true, MOE_L, D, m)?;
                }
            }
            let (rl, bias, ids, wts) = (b.rl.ptr, mo.bias, b.ids.ptr, b.wts.ptr);
            let (tk, mk, mc, mr) = (self.route_topk, self.route_min_k, self.route_mass, self.route_min_rel);
            self.l("nf_route_logit", (m as u32, 1), 512, &mut args![rl, bias, ids, wts, tk, mk, mc, mr])?;
            if pf_moe {
                let est = b.est.ptr;
                self.lp("fp_tiles", (1, 1), 1024, &mut args![ids, p, est, entp, nx])?;
                return self.lp("fp_fill", (512, 1), 256, &mut args![ids, p, est, prsp]);
            }
            self.l("nf_group", (1, 1), 512, &mut args![ids, p, entp, prsp, nx])
        })?;
        if self.prof_on {
            self.s.sync()?;
            let ne: Vec<i32> = b.nexp.download(1)?;
            let (l, e) = self.prof_nexp.get();
            self.prof_nexp.set((l + 1, e + ne[0] as u64));
        }

        let tiles = (512 + m * 10 / 64) as u32;
        if pf_moe && self.kprof && env_bool("FLASH_STAT", false) {
            self.s.sync()?;
            let es: Vec<i32> = b.est.download(513)?; let nt: Vec<i32> = b.nexp.download(1)?;
            let used = (0..512).filter(|&i| es[i + 1] > es[i]).count(); let mx = (0..512).map(|i| es[i + 1] - es[i]).max().unwrap();
            eprintln!("STAT h {} pairs {} tiles {} used {} max {}", mo.h, es[512], nt[0], used, mx);
        }
        let max_ne = ((m as i32 * self.route_topk).min(512).max(1)) as u32;
        let (tab, ea, eo) = (mo.tab.ptr, b.ea.ptr, b.eo.ptr);
        let (z, zh, kl, mr) = (b.z.ptr, b.zh.ptr, MOE_L as i32, m as i32);
        let kh = mo.h as i32;
        if let Some(tab) = &mo.nq {
            let (tab, ids, xq, xs) = (tab.ptr, b.ids.ptr, b.xq8.ptr, b.xs8.ptr);
            let msk = if pf_moe { b.nm.ptr } else { 0u64 };
            let (k, nb, th, ents) = if pf_moe { ("nqf_e1_8", 16, 128, tiles) } else if m <= 8 { ("nqf_e1_1", 8, 256, max_ne) } else if m <= 16 { ("nqf_e1_2", 16, 128, max_ne) } else { ("nqf_e1_4", 16, 128, max_ne) };
            self.pm("moe_w1_nq", || {
                self.lp("nqf_x", (m as u32, 1), 384, &mut args![z, xq, xs])?;
                self.lp(k, (nb, ents), th, &mut args![tab, entp, nx, prsp, xq, xs, ea, msk])
            })?;
            self.pm("moe_w2_nq", || {
                if pf_moe {
                    let (lst, lw, xp, sc) = (b.nl.ptr, b.nw.ptr, b.nx.ptr, b.ns.ptr);
                    self.lp("nqf_list", (tiles, 1), 448, &mut args![tab, entp, nx, prsp, ea, msk, lst, lw, xp, sc])?;
                    self.lp("nqf_e2p", (6, tiles), 128, &mut args![tab, entp, nx, prsp, lst, lw, xp, sc, eo])
                } else { self.lp("nqf_e2", ((m as i32 * self.route_topk) as u32, 2), 256, &mut args![tab, ids, entp, nx, prsp, ea, eo]) }
            })?;
        } else {
        self.pm("moe_w1_fp2", || {
            self.l("nf_h16", ((MOE_L / 256) as u32, m as u32), 256, &mut args![z, zh, kl, mr])?;
            if pf_moe {
                self.lp("fp_e1", ((mo.h / 128) as u32, tiles), 256, &mut args![tab, entp, nx, prsp, zh, ea, kh])
            } else if m > 8 {
                self.l("nf_tc_exp1_fp2", ((mo.h / 128) as u32, max_ne), 256, &mut args![tab, entp, prsp, nx, zh, ea, kh])
            } else {
                self.l("nf_exp1_fp2", ((mo.h / 16) as u32, max_ne), 256, &mut args![tab, entp, prsp, nx, zh, ea, kh])
            }
        })?;
        self.pm("moe_w2_fp2", || {
            // H_16 is fused into both nf_tc_exp1_fp2 (m > 8) and nf_exp1_fp2 (m <= 8)!
            if pf_moe {
                self.lp("fp_e2", ((MOE_L / 128) as u32, tiles), 256, &mut args![tab, entp, nx, prsp, ea, eo, kh])
            } else if m > 8 {
                self.l("nf_tc_exp2_fp2", ((MOE_L / 128) as u32, max_ne), 256, &mut args![tab, entp, prsp, nx, ea, eo, kh])
            } else {
                self.l("nf_exp2_fp2", ((MOE_L / 16) as u32, max_ne), 256, &mut args![tab, entp, prsp, nx, ea, eo, kh])
            }
        })?;
        }
        self.pm("moe_up", || {
            let (ey, wts, enorm, eyn, eps) = (b.ey.ptr, b.wts.ptr, mo.enorm, b.eyn.ptr, 1e-5f32);
            self.l("nf_combine", (m as u32, 1), 256, &mut args![eo, wts, ey])?;
            self.l("nf_norm", (m as u32, 1), 256, &mut args![ey, kl, kl, enorm, eyn, kl, eps])?;
            if let Some(mi) = cap_mi {
                if self.cap.borrow().is_some() { self.cap_record(&format!("l{mi}.moe_up"), eyn, MOE_L, m)?; }
            }
            self.gemm_trunk(mo.up, eyn, MOE_L, b.ro.ptr, D, true, D, MOE_L, m)
        })
    }

    fn dense_ffn(&self, cap_keys: Option<(&str, &str)>, w1: TrunkW, w2: TrunkW, h: usize, x: u64, y: u64, m: usize) -> R<()> {
        let h1 = self.b.h1.ptr;
        if let Some((k1, _)) = cap_keys {
            if self.cap.borrow().is_some() { self.cap_record(k1, x, D, m)?; }
        }
        self.gemm_trunk(w1, x, D, h1, h, true, h, D, m)?;
        let h_ = h as i32;
        self.l("nf_act", (m as u32, 1), 256, &mut args![h1, h_, h_])?;
        if let Some((_, k2)) = cap_keys {
            if self.cap.borrow().is_some() { self.cap_record(k2, h1, h, m)?; }
        }
        self.gemm_trunk(w2, h1, h, y, D, true, D, h, m)
    }

    fn blocks_pass(&self, m: usize, ng: usize, any_sparse: bool, snap: bool) -> R<()> {
        let b = &self.b;
        let (ef, es, r, st3) = (b.emb_fp8_st.ptr, b.emb_sc_st.ptr, b.r.ptr, (3 * D) as i32);
        self.l("nf_embed_fp8_rows", (m as u32, 1), 256, &mut args![ef, es, r, st3])?;
        let capturing = self.cap.borrow().is_some();

        for blk in &self.blocks {
            self.read(&blk.att_port, b.xmix.ptr, m)?;
            let early_ov = self.overlap && !self.prof_on && !capturing && m <= 8 && blk.ffn == Ffn::Moe;
            if let Some(mo) = &blk.moe {
                self.read(&mo.sc, b.xsc.ptr, m)?;
                if early_ov {
                    // Shortcut MoE reads pre-mixer state -> launch routed experts on side stream s2 alongside mixer!
                    self.ev_fork.record(&self.s)?;
                    self.ev_fork.wait_on(&self.s2)?;
                    self.side.set(true);
                    let res = self.routed_from(None, mo, b.xsc.ptr, m);
                    self.side.set(false);
                    res?;
                    self.ev_join.record(&self.s2)?;
                }
            }
            match blk.mix {
                Mix::Gdp(gi) => self.gdp_mix(blk.mi, gi, m, ng, snap)?,
                Mix::Att(ai) => self.pm("att", || self.att_mix_ref(Some(blk.mi), &self.att[ai], ai, m, any_sparse))?,
            }
            self.write(&blk.att_port, b.mo.ptr, 0, m)?;
            match blk.ffn {
                Ffn::None => {}
                Ffn::Dense => {
                    self.read(&blk.ffn_port, b.xffn.ptr, m)?;
                    let (k1, k2) = if capturing { (format!("l{}.dense_w1", blk.fi), format!("l{}.dense_w2", blk.fi)) } else { (String::new(), String::new()) };
                    let ck = if capturing { Some((k1.as_str(), k2.as_str())) } else { None };
                    self.pm("dense_ffn", || self.dense_ffn(ck, blk.dw1.unwrap(), blk.dw2.unwrap(), H_DENSE, b.xffn.ptr, b.fo.ptr, m))?;
                    self.write(&blk.ffn_port, b.fo.ptr, 0, m)?;
                }
                Ffn::Moe => {
                    let mo = blk.moe.as_ref().unwrap();
                    self.read(&blk.ffn_port, b.xffn.ptr, m)?;
                    if early_ov {
                        self.dense_ffn(None, mo.sw1, mo.sw2, MOE_H, b.xffn.ptr, b.fo.ptr, m)?;
                        self.ev_join.wait_on(&self.s)?;
                    } else {
                        self.routed_from(Some(blk.mi), mo, b.xsc.ptr, m)?;
                        let (k1, k2) = if capturing { (format!("l{}.moe_sw1", blk.mi), format!("l{}.moe_sw2", blk.mi)) } else { (String::new(), String::new()) };
                        let ck = if capturing { Some((k1.as_str(), k2.as_str())) } else { None };
                        self.pm("moe_shared", || self.dense_ffn(ck, mo.sw1, mo.sw2, MOE_H, b.xffn.ptr, b.fo.ptr, m))?;
                    }
                    self.write(&blk.ffn_port, b.ro.ptr, b.fo.ptr, m)?;
                }
            }
        }
        self.read(&self.readout, b.hfin.ptr, m)?;
        Ok(())
    }

    fn forward_x(&mut self, rows: &[Row], snap: bool) -> R<()> {
        let m = rows.len();
        if m == 0 || m > self.mmax { return Err(format!("flash forward: {m} rows (max {})", self.mmax).into()); }
        let (mut toks, mut rpos, mut nk) = (vec![0u32; m], vec![0i32; m], vec![0i32; m]);
        let (mut gfirst, mut gcnt, mut glast): (Vec<i32>, Vec<i32>, Vec<i32>) = (vec![], vec![], vec![]);
        for (i, r) in rows.iter().enumerate() {
            if r.pos >= self.maxpos { return Err(format!("pos {} >= maxpos {}", r.pos, self.maxpos).into()); }
            toks[i] = r.tok;
            nk[i] = r.pos as i32 + 1;
            let cont = i > 0 && rows[i - 1].slot == r.slot;
            if cont {
                if rows[i - 1].pos + 1 != r.pos { return Err("rows of a sequence must be consecutive".into()); }
                rpos[i] = rpos[i - 1] + 1;
                *gcnt.last_mut().unwrap() += 1;
                *glast.last_mut().unwrap() = i as i32;
            } else {
                if r.pos != self.slots[r.slot].len { return Err(format!("slot {} len {} != pos {}", r.slot, self.slots[r.slot].len, r.pos).into()); }
                gfirst.push(i as i32); gcnt.push(1); glast.push(i as i32);
            }
        }
        let ng = gfirst.len();
        if snap && gcnt.iter().any(|&c| c as usize > SNAP + 1) { return Err("forward_spec: more than SNAP+1 rows".into()); }
        let any_sparse = rows.iter().any(|r| r.pos + 1 > TOPK);

        self.stage_embeddings(&toks)?;

        let mut tails = vec![0u64; N_GDP * self.mmax];
        let mut gstate = vec![0u64; N_GDP * self.mmax];
        let mut snaps = vec![0u64; N_GDP * self.mmax];
        let mut snapt = vec![0u64; N_GDP * self.mmax];
        for gi in 0..N_GDP {
            for (i, r) in rows.iter().enumerate() {
                let sl = &self.slots[r.slot];
                tails[gi * self.mmax + i] = sl.tails.ptr + (gi * 3 * GDP_C * 2) as u64;
                let t = rpos[i] as usize;
                if snap && !(i + 1 == m || rows[i + 1].slot != r.slot) {
                    snaps[gi * self.mmax + i] = sl.snap_s.as_ref().unwrap().ptr + (t * S_BYTES + gi * GDP_H * 64 * 128 * 4) as u64;
                    snapt[gi * self.mmax + i] = sl.snap_t.as_ref().unwrap().ptr + (t * T_BYTES + gi * 3 * GDP_C * 2) as u64;
                }
            }
            for (g, &fi) in gfirst.iter().enumerate() {
                gstate[gi * self.mmax + g] = self.slots[rows[fi as usize].slot].s.ptr + (gi * GDP_H * 64 * 128 * 4) as u64;
            }
        }
        let mut kdst = vec![0u64; N_ATT_CORE * self.mmax];
        let mut vdst = vec![0u64; N_ATT_CORE * self.mmax];
        let mut ikdst = vec![0u64; N_ATT_CORE * self.mmax];
        let mut kc = vec![0u64; N_ATT_CORE * self.mmax];
        let mut vc = vec![0u64; N_ATT_CORE * self.mmax];
        let mut ikc = vec![0u64; N_ATT_CORE * self.mmax];
        for ai in 0..N_ATT_CORE {
            for (i, r) in rows.iter().enumerate() {
                let sl = &self.slots[r.slot];
                let kb = sl.k.ptr + (ai * self.cpos * 512) as u64;
                let vb = sl.v.ptr + (ai * self.cpos * 512) as u64;
                let ib = sl.ik.ptr + (ai * self.cpos * 256) as u64;
                kdst[ai * self.mmax + i] = kb + (r.pos * 512) as u64;
                vdst[ai * self.mmax + i] = vb + (r.pos * 512) as u64;
                ikdst[ai * self.mmax + i] = ib + (r.pos * 256) as u64;
                kc[ai * self.mmax + i] = kb;
                vc[ai * self.mmax + i] = vb;
                ikc[ai * self.mmax + i] = ib;
            }
        }

        self.b.rpos.upload(&rpos)?;
        self.b.nk.upload(&nk)?;
        self.b.gfirst.upload(&gfirst)?;
        self.b.gcnt.upload(&gcnt)?;
        self.b.glast.upload(&glast)?;
        self.b.tails.upload(&tails)?;
        self.b.gstate.upload(&gstate)?;
        if snap {
            self.b.snaps.upload(&snaps)?;
            self.b.snapt.upload(&snapt)?;
        }
        self.b.kdst.upload(&kdst)?;
        self.b.vdst.upload(&vdst)?;
        self.b.ikdst.upload(&ikdst)?;
        self.b.kc.upload(&kc)?;
        self.b.vc.upload(&vc)?;
        self.b.ikc.upload(&ikc)?;
        self.uploaded()?;
        self.one.set(if ng == 1 { Some((rows[0].slot, rows[0].pos)) } else { None });
        self.tc.gx.no_a4.set(self.pf & PF_EXACT != 0);

        if self.graphs_on && !self.prof_on && m <= 8 {
            let key = (m, ng, any_sparse, snap);
            if !self.graphs.borrow().contains_key(&key) {
                self.s.begin_capture()?;
                let res = self.blocks_pass(m, ng, any_sparse, snap);
                let g = self.s.end_capture()?;
                res?;
                self.graphs.borrow_mut().insert(key, g);
            }
            self.s.launch_graph(&self.graphs.borrow()[&key])?;
        } else {
            self.blocks_pass(m, ng, any_sparse, snap)?;
        }
        self.s.sync()?;
        for r in rows { self.slots[r.slot].len = r.pos + 1; }
        Ok(())
    }

    pub fn forward(&mut self, rows: &[Row]) -> R<()> { self.forward_x(rows, false) }
    pub fn forward_spec(&mut self, rows: &[Row]) -> R<()> { self.forward_x(rows, true) }

    /// Roll back GDP recurrent state + conv tails when fewer than `w` speculative rows were accepted.
    pub fn commit(&mut self, slot: usize, accepted: usize, w: usize) -> R<()> {
        if accepted == 0 || accepted > w || w > SNAP + 1 { return Err("commit: bad accepted count".into()); }
        if accepted < w {
            let sl = &self.slots[slot];
            cuda::copy_d2d(sl.s.ptr, sl.snap_s.as_ref().unwrap().ptr + ((accepted - 1) * S_BYTES) as u64, S_BYTES, &self.s)?;
            cuda::copy_d2d(sl.tails.ptr, sl.snap_t.as_ref().unwrap().ptr + ((accepted - 1) * T_BYTES) as u64, T_BYTES, &self.s)?;
            self.s.sync()?;
            self.slots[slot].len -= w - accepted;
        }
        Ok(())
    }

    /// Run built-in 1-layer MoE MTP block on `rows`, reading hidden states from `hfin` (`from_mtp=false`) or `hm` (`from_mtp=true`).
    pub fn mtp_step(&mut self, rows: &[Row], from_mtp: bool, src: &[usize]) -> R<()> { self.mtp_rows(rows, from_mtp, src, false) }
    /// mtp_step over prompt rows: only the MTP attention caches are needed, not its hidden states (hm)
    pub fn mtp_cache(&mut self, rows: &[Row], src: &[usize]) -> R<()> { self.mtp_rows(rows, false, src, true) }
    fn mtp_rows(&mut self, rows: &[Row], from_mtp: bool, src: &[usize], cache_only: bool) -> R<()> {
        let m = rows.len();
        if self.mtp.is_none() || m == 0 { return Ok(()); }
        let ai = N_ATT_CORE; // layer 12
        let toks: Vec<u32> = rows.iter().map(|r| r.tok).collect();
        let nk: Vec<i32> = rows.iter().map(|r| r.pos as i32 + 1).collect();
        let any_sparse = rows.iter().any(|r| r.pos + 1 > TOPK);
        self.stage_embeddings(&toks)?;
        self.b.nk.upload(&nk)?;
        self.uploaded()?;

        let mut cp = vec![vec![0u64; m]; 6];
        for (i, r) in rows.iter().enumerate() {
            let sl = &self.slots[r.slot];
            let kb = sl.k.ptr + (ai * self.cpos * 512) as u64;
            let vb = sl.v.ptr + (ai * self.cpos * 512) as u64;
            let ib = sl.ik.ptr + (ai * self.cpos * 256) as u64;
            cp[0][i] = kb + (r.pos * 512) as u64;
            cp[1][i] = vb + (r.pos * 512) as u64;
            cp[2][i] = ib + (r.pos * 256) as u64;
            cp[3][i] = kb; cp[4][i] = vb; cp[5][i] = ib;
        }
        let loff = (ai * self.mmax * 8) as u64;
        for (k, dst) in [self.b.kdst.ptr, self.b.vdst.ptr, self.b.ikdst.ptr, self.b.kc.ptr, self.b.vc.ptr, self.b.ikc.ptr].iter().enumerate() {
            unsafe { cuda::htod_async(*dst + loff, cp[k].as_ptr() as *const u8, m * 8, &self.s)?; }
        }
        let hbase = if from_mtp { self.b.hm.ptr } else { self.b.hfin.ptr };
        for (i, &sr) in src.iter().enumerate() {
            cuda::copy_d2d(self.b.hs.ptr + (i * D * 2) as u64, hbase + (sr * D * 2) as u64, D * 2, &self.s)?;
        }

        if self.graphs_on && !self.prof_on && m <= 8 {
            let key = (m, any_sparse);
            if !self.mtp_graphs.borrow().contains_key(&key) {
                self.s.begin_capture()?;
                let res = self.mtp_pass(m, any_sparse, false);
                let g = self.s.end_capture()?;
                res?;
                self.mtp_graphs.borrow_mut().insert(key, g);
            }
            self.s.launch_graph(&self.mtp_graphs.borrow()[&key])?;
        } else {
            self.one.set(if rows.iter().all(|r| r.slot == rows[0].slot) { Some((rows[0].slot, rows[0].pos)) } else { None });
            self.mtp_pass(m, any_sparse, cache_only && self.on(PF_MTP, m))?;
        }
        self.s.sync()?;
        Ok(())
    }

    /// Save a prefix-cache checkpoint (GDP state + conv tails + last token hidden state) for `tokens` on `slot`.
    pub fn save_ck(&mut self, slot: usize, last_h_row: usize, tokens: Vec<u32>) -> R<()> {
        let max_cks = env_usize("FLASH_CK_MAX", 4);
        if max_cks == 0 || tokens.is_empty() { return Ok(()); }
        let sl = &mut self.slots[slot];
        if sl.cks.last().map_or(false, |c| c.tokens.len() == tokens.len()) { return Ok(()); }
        let mut ck = if sl.cks.len() >= max_cks {
            // Preserve cks[0] (system/tools base prefix) and recycle the oldest intermediate checkpoint
            let ev = if max_cks >= 2 { 1 } else { 0 };
            sl.cks.remove(ev)
        } else {
            PrefixCk { tokens: Vec::new(), s: DBuf::new(S_BYTES)?, tails: DBuf::new(T_BYTES)?, h: DBuf::new(D * 2)? }
        };
        cuda::copy_d2d(ck.s.ptr, sl.s.ptr, S_BYTES, &self.s)?;
        cuda::copy_d2d(ck.tails.ptr, sl.tails.ptr, T_BYTES, &self.s)?;
        cuda::copy_d2d(ck.h.ptr, self.b.hfin.ptr + (last_h_row * D * 2) as u64, D * 2, &self.s)?;
        self.s.sync()?;
        ck.tokens = tokens;
        sl.cks.push(ck);
        Ok(())
    }

    /// Restore the longest strict prefix checkpoint matching `prompt`, or reset `slot` to 0 if none matches.
    /// Places the restored last-token hidden state into `b.hfin[0]` and `b.last_h`.
    pub fn restore_best_ck(&mut self, slot: usize, prompt: &[u32]) -> R<usize> {
        let best_idx = self.slots[slot].cks.iter().enumerate().rev().find_map(|(idx, ck)| {
            let n = ck.tokens.len();
            if n <= prompt.len() && &prompt[..n] == ck.tokens.as_slice() { Some(idx) } else { None }
        });
        if let Some(idx) = best_idx {
            self.slots[slot].cks.truncate(idx + 1);
            let sl = &mut self.slots[slot];
            let ck = &sl.cks[idx];
            let n = ck.tokens.len();
            cuda::copy_d2d(sl.s.ptr, ck.s.ptr, S_BYTES, &self.s)?;
            cuda::copy_d2d(sl.tails.ptr, ck.tails.ptr, T_BYTES, &self.s)?;
            cuda::copy_d2d(self.b.hfin.ptr, ck.h.ptr, D * 2, &self.s)?;
            cuda::copy_d2d(self.b.last_h.ptr, ck.h.ptr, D * 2, &self.s)?;
            self.s.sync()?;
            sl.len = n;
            Ok(n)
        } else {
            self.slots[slot].cks.clear();
            self.reset(slot)?;
            Ok(0)
        }
    }

    /// Prefix-cached chunked prefill with exact MTP KV catch-up and optional mid-prefill cancellation.
    /// Optionally splits right at `sys_split` (e.g. end of system prompt + tools) to cache it across new chats!
    /// Returns `(last_h_row_in_hfin, cached_prefix_tokens)`.
    pub fn prefill_cached(&mut self, slot: usize, prompt: &[u32], sys_split: Option<usize>) -> R<(usize, usize)> {
        self.prefill_cached_cancel(slot, prompt, sys_split, None)
    }

    pub fn prefill_cached_cancel(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sys_split: Option<usize>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> R<(usize, usize)> {
        self.prefill_cached_with_progress(slot, prompt, sys_split, cancel, None)
    }

    pub fn prefill_cached_with_progress(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sys_split: Option<usize>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut progress: Option<&mut dyn FnMut(usize)>,
    ) -> R<(usize, usize)> {
        let plen = prompt.len();
        let cached = self.restore_best_ck(slot, prompt)?;
        if cached == plen {
            return Ok((0, cached));
        }
        let mut pos = cached;
        let mut last_idx = 0usize;
        while pos < plen {
            if cancel.map_or(false, |c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                if pos > cached {
                    let _ = self.save_ck(slot, last_idx, prompt[..pos].to_vec());
                }
                return Ok((last_idx, cached));
            }
            let mut end = (pos + self.mmax).min(plen);
            if let Some(sp) = sys_split {
                if sp > pos && sp < end { end = sp; }
            }
            let rows: Vec<Row> = (pos..end).map(|p| Row { slot, tok: prompt[p], pos: p }).collect();
            last_idx = rows.len() - 1;
            self.forward(&rows)?;
            if self.has_mtp() {
                if pos > 0 {
                    self.mtp_catchup_one(slot, prompt[pos], pos - 1)?;
                }
                if end - pos >= 2 {
                    let mr: Vec<Row> = (pos..end - 1).map(|p| Row { slot, tok: prompt[p + 1], pos: p }).collect();
                    let ms: Vec<usize> = (0..mr.len()).collect();
                    self.mtp_cache(&mr, &ms)?;
                }
                if end < plen {
                    cuda::copy_d2d(self.b.last_h.ptr, self.b.hfin.ptr + (last_idx * D * 2) as u64, D * 2, &self.s)?;
                    self.s.sync()?;
                }
            }
            if sys_split == Some(end) && end < plen {
                self.save_ck(slot, last_idx, prompt[..end].to_vec())?;
            }
            if let Some(report) = progress.as_mut() { report(end - pos); }
            pos = end;
        }
        self.save_ck(slot, last_idx, prompt.to_vec())?;
        Ok((last_idx, cached))
    }

    /// Prefill MTP KV cache for prompt positions [0..plen-2] during chunked prefill (no prefix caching).
    pub fn prefill_with_mtp(&mut self, slot: usize, prompt: &[u32]) -> R<usize> {
        let plen = prompt.len();
        let mut pos = 0usize;
        let mut last_idx = 0usize;
        while pos < plen {
            let end = (pos + self.mmax).min(plen);
            let rows: Vec<Row> = (pos..end).map(|p| Row { slot, tok: prompt[p], pos: p }).collect();
            last_idx = rows.len() - 1;
            self.forward(&rows)?;
            if self.has_mtp() {
                // First, if pos > 0, catch up MTP at position (pos - 1) using saved last_h + prompt[pos]
                if pos > 0 {
                    // copy last_h -> hfin slot? Use hs directly via a 1-row catchup helper!
                    self.mtp_catchup_one(slot, prompt[pos], pos - 1)?;
                }
                // Next, catch up MTP for positions pos .. end - 2 (all have next token prompt[p+1] in this chunk!)
                if end - pos >= 2 {
                    let mr: Vec<Row> = (pos..end - 1).map(|p| Row { slot, tok: prompt[p + 1], pos: p }).collect();
                    let ms: Vec<usize> = (0..mr.len()).collect();
                    self.mtp_cache(&mr, &ms)?;
                }
                // Save last row hidden state in case there's another prefill chunk
                if end < plen {
                    cuda::copy_d2d(self.b.last_h.ptr, self.b.hfin.ptr + (last_idx * D * 2) as u64, D * 2, &self.s)?;
                    self.s.sync()?;
                }
            }
            pos = end;
        }
        Ok(last_idx)
    }

    fn mtp_catchup_one(&mut self, slot: usize, tok: u32, pos: usize) -> R<()> {
        let ai = N_ATT_CORE;
        self.stage_embeddings(&[tok])?;
        self.b.nk.upload(&[pos as i32 + 1])?;
        self.uploaded()?;
        let sl = &self.slots[slot];
        let kb = sl.k.ptr + (ai * self.cpos * 512) as u64;
        let vb = sl.v.ptr + (ai * self.cpos * 512) as u64;
        let ib = sl.ik.ptr + (ai * self.cpos * 256) as u64;
        let loff = (ai * self.mmax * 8) as u64;
        let ptrs = [kb + (pos * 512) as u64, vb + (pos * 512) as u64, ib + (pos * 256) as u64, kb, vb, ib];
        for (k, dst) in [self.b.kdst.ptr, self.b.vdst.ptr, self.b.ikdst.ptr, self.b.kc.ptr, self.b.vc.ptr, self.b.ikc.ptr].iter().enumerate() {
            unsafe { cuda::htod_async(*dst + loff, &ptrs[k] as *const u64 as *const u8, 8, &self.s)?; }
        }
        cuda::copy_d2d(self.b.hs.ptr, self.b.last_h.ptr, D * 2, &self.s)?;
        self.mtp_pass(1, pos + 1 > TOPK, self.pf & PF_MTP != 0)?;
        self.s.sync()?;
        Ok(())
    }

    fn mtp_pass(&self, m: usize, any_sparse: bool, cache_only: bool) -> R<()> {
        let (b, mt) = (&self.b, self.mtp.as_ref().unwrap());
        let (ef, es, r0_emb, ld, n_) = (b.emb_fp8_st.ptr, b.emb_sc_st.ptr, b.r.ptr, D as i32, D as i32);
        // Decode staged FP8 embeddings into b.r (stride D)
        self.l("nf_embed_fp8_rows", (m as u32, 1), 256, &mut args![ef, es, r0_emb, ld])?;
        self.norm(r0_emb, D, D, mt.norm_e, b.t1.ptr, D, m)?;
        self.norm(b.hs.ptr, D, D, mt.norm_h, b.t2.ptr, D, m)?;
        let (t1, t2, mc) = (b.t1.ptr, b.t2.ptr, b.mc.ptr);
        self.l("nf_cat", (m as u32, 1), 256, &mut args![t1, ld, n_, t2, ld, n_, mc])?;
        self.gemm_trunk(mt.lin, mc, 2 * D, b.r0.ptr, D, true, D, 2 * D, m)?;
        self.norm(b.r0.ptr, D, D, mt.att_norm, b.xmix.ptr, D, m)?;
        if cache_only { return self.att_cache(&mt.att, N_ATT_CORE, m); }
        self.att_mix_ref(None, &mt.att, N_ATT_CORE, m, any_sparse)?;
        let (mo, r0, r1) = (b.mo.ptr, b.r0.ptr, b.r1.ptr);
        self.l("nf_add", (m as u32, 1), 256, &mut args![mo, ld, r0, ld, r1, ld, n_])?;
        self.norm(r1, D, D, mt.ffn_norm, b.xffn.ptr, D, m)?;
        // Flash MTP has no shortcut_moe: both routed and shared experts read xffn!
        if self.overlap && !self.prof_on && m <= 8 {
            self.ev_fork.record(&self.s)?;
            self.ev_fork.wait_on(&self.s2)?;
            self.side.set(true);
            let res = self.dense_ffn(None, mt.moe.sw1, mt.moe.sw2, MOE_H, b.xffn.ptr, b.fo.ptr, m);
            self.side.set(false);
            res?;
            self.ev_join.record(&self.s2)?;
            self.routed_from(None, &mt.moe, b.xffn.ptr, m)?;
            self.ev_join.wait_on(&self.s)?;
        } else {
            self.routed_from(None, &mt.moe, b.xffn.ptr, m)?;
            self.dense_ffn(None, mt.moe.sw1, mt.moe.sw2, MOE_H, b.xffn.ptr, b.fo.ptr, m)?;
        }
        let (ro, fo) = (b.ro.ptr, b.fo.ptr);
        self.l("nf_add", (m as u32, 1), 256, &mut args![ro, ld, fo, ld, t1, ld, n_])?;
        self.l("nf_add", (m as u32, 1), 256, &mut args![t1, ld, r1, ld, t2, ld, n_])?;
        self.norm(t2, D, D, mt.norm, b.hm.ptr, D, m)
    }

    /// Exact host-mmap FP8 dot product for one candidate vocab token `vid` against hidden state `xf[D]`.
    fn rescore_fp8_one(&self, vid: usize, xf: &[f32]) -> f32 {
        let w_all = self.view.bytes("output.weight.fp8").unwrap();
        let s_all = self.view.bytes("output.weight.fp8_scale").unwrap();
        let wrow = &w_all[vid * D..(vid + 1) * D];
        let srow = &s_all[vid * (D / 64) * 2..(vid + 1) * (D / 64) * 2];
        let mut tot = 0.0f32;
        for blk in 0..(D / 64) {
            let sb = u16::from_le_bytes([srow[blk * 2], srow[blk * 2 + 1]]);
            let sc = bf16_to_f32(sb);
            let mut acc = 0.0f32;
            let off = blk * 64;
            for j in 0..64 {
                acc += self.e4m3_lut[wrow[off + j] as usize] * xf[off + j];
            }
            tot += acc * sc;
        }
        tot
    }

    fn launch_head(&self, x: u64, nv: usize, m: usize) -> R<()> {
        let (out, nv_, m_) = (self.b.logits.ptr, nv as i32, m as i32);
        match self.head {
            HeadW::Fp8 { w, sc } => {
                self.l("nf_lm_head_fp8_batch", (((nv + 7) / 8) as u32, 1), 256, &mut args![w, sc, x, out, nv_, m_])
            }
            HeadW::Fp4 { c, sc, g } => {
                self.l("nf_lm_head_fp4_batch", (((nv + 7) / 8) as u32, 1), 256, &mut args![c, sc, g, x, out, nv_, m_])
            }
        }
    }

    /// Batched exact 262k logits for `m` (`1..=SNAP+1`) consecutive rows starting at `first` of `hfin`.
    pub fn logits_batch(&self, first: usize, m: usize) -> R<Vec<f32>> {
        assert!(m >= 1 && m <= SNAP + 1);
        let x = self.b.hfin.ptr + (first * D * 2) as u64;
        self.launch_head(x, VOCAB, m)?;
        match self.head {
            HeadW::Fp8 { .. } => {
                self.s.sync()?;
                Ok(self.b.logits.download(m * VOCAB)?)
            }
            HeadW::Fp4 { .. } if !self.head4_rescore => {
                self.s.sync()?;
                Ok(self.b.logits.download(m * VOCAB)?)
            }
            HeadW::Fp4 { .. } => {
                let (out, nv_, t32) = (self.b.logits.ptr, VOCAB as i32, self.b.top32.ptr);
                self.l("nf_top32_screen", (m as u32, 1), 1024, &mut args![out, nv_, t32])?;
                self.s.sync()?;
                let mut lgs: Vec<f32> = self.b.logits.download(m * VOCAB)?;
                let cands: Vec<i32> = self.b.top32.download(m * 32)?;
                let mut h_bf = vec![0u16; m * D];
                unsafe { cuda::dtoh_raw(h_bf.as_mut_ptr() as *mut u8, x, m * D * 2)?; }
                let mut xf = vec![0.0f32; D];
                for r in 0..m {
                    for j in 0..D { xf[j] = bf16_to_f32(h_bf[r * D + j]); }
                    for k in 0..32 {
                        let vid = cands[r * 32 + k] as usize;
                        lgs[r * VOCAB + vid] = self.rescore_fp8_one(vid, &xf);
                    }
                }
                Ok(lgs)
            }
        }
    }

    pub fn logits_row(&self, row: usize) -> R<Vec<f32>> { self.logits_batch(row, 1) }

    /// Batched exact 262k argmax for `m` (`1..=SNAP+1`) consecutive rows starting at `first` of `hfin`.
    pub fn argmax_batch(&self, first: usize, m: usize) -> R<Vec<u32>> {
        assert!(m >= 1 && m <= SNAP + 1);
        let x = self.b.hfin.ptr + (first * D * 2) as u64;
        self.launch_head(x, VOCAB, m)?;
        let (out, nv_) = (self.b.logits.ptr, VOCAB as i32);
        match self.head {
            HeadW::Fp8 { .. } => {
                let (am, zero_p) = (self.b.argmax.ptr, 0u64);
                self.l("nf_argmax_conf", (m as u32, 1), 1024, &mut args![out, nv_, am, zero_p])?;
                self.s.sync()?;
                let v: Vec<i32> = self.b.argmax.download(m)?;
                Ok(v.into_iter().map(|x| x as u32).collect())
            }
            HeadW::Fp4 { .. } if !self.head4_rescore => {
                let (am, zero_p) = (self.b.argmax.ptr, 0u64);
                self.l("nf_argmax_conf", (m as u32, 1), 1024, &mut args![out, nv_, am, zero_p])?;
                self.s.sync()?;
                let v: Vec<i32> = self.b.argmax.download(m)?;
                Ok(v.into_iter().map(|x| x as u32).collect())
            }
            HeadW::Fp4 { .. } => {
                let t32 = self.b.top32.ptr;
                self.l("nf_top32_screen", (m as u32, 1), 1024, &mut args![out, nv_, t32])?;
                self.s.sync()?;
                let cands: Vec<i32> = self.b.top32.download(m * 32)?;
                let mut h_bf = vec![0u16; m * D];
                unsafe { cuda::dtoh_raw(h_bf.as_mut_ptr() as *mut u8, x, m * D * 2)?; }
                let mut xf = vec![0.0f32; D];
                let mut res = Vec::with_capacity(m);
                for r in 0..m {
                    for j in 0..D { xf[j] = bf16_to_f32(h_bf[r * D + j]); }
                    let (mut bi, mut bv) = (0u32, f32::NEG_INFINITY);
                    for k in 0..32 {
                        let vid = cands[r * 32 + k] as usize;
                        let v = self.rescore_fp8_one(vid, &xf);
                        if v > bv || (v == bv && (vid as u32) < bi) { bv = v; bi = vid as u32; }
                    }
                    res.push(bi);
                }
                Ok(res)
            }
        }
    }

    pub fn argmax_row(&self, row: usize) -> R<u32> { Ok(self.argmax_batch(row, 1)?[0]) }

    /// Fast GPU candidate extraction for `temperature > 0` sampling (only downloads tokens within `cut` logits of max!).
    /// Returns `Ok(Some(rows))` when every row has <= 256 candidates, else `Ok(None)` so caller falls back to full `logits_batch`.
    pub fn candidates_batch(&self, first: usize, m: usize, cut: f32) -> R<Option<Vec<Vec<(u32, f32)>>>> {
        assert!(m >= 1 && m <= SNAP + 1);
        let x = self.b.hfin.ptr + (first * D * 2) as u64;
        self.launch_head(x, VOCAB, m)?;
        let (out, nv_, cap_) = (self.b.logits.ptr, VOCAB as i32, 256i32);
        let (cids, cvals, ccnt) = (self.b.cand_ids.ptr, self.b.cand_vals.ptr, self.b.cand_cnt.ptr);
        self.l("nf_candidates", (m as u32, 1), 1024, &mut args![out, nv_, cut, cap_, cids, cvals, ccnt])?;
        self.s.sync()?;
        let cnts: Vec<i32> = self.b.cand_cnt.download(m)?;
        if cnts.iter().any(|&c| c <= 0) {
            return Ok(None);
        }
        let ids: Vec<i32> = self.b.cand_ids.download(m * 256)?;
        let vals: Vec<f32> = self.b.cand_vals.download(m * 256)?;
        let mut res = Vec::with_capacity(m);
        for r in 0..m {
            let n = cnts[r] as usize;
            let mut v = Vec::with_capacity(n);
            for k in 0..n {
                v.push((ids[r * 256 + k] as u32, vals[r * 256 + k]));
            }
            res.push(v);
        }
        Ok(Some(res))
    }

    /// Fast hot-vocab (49k) draft argmax + confidence from row `pick` of `b.hm` (~0.65 ms in NVFP4, ~1.2 ms in FP8!).
    fn draft_pick(&self, pick: usize) -> R<(u32, f32)> {
        let nv = self.draft_vocab;
        let x = self.b.hm.ptr + (pick * D * 2) as u64;
        self.launch_head(x, nv, 1)?;
        let (out, am, pr, nv_) = (self.b.logits.ptr, self.b.argmax.ptr, self.b.prob.ptr, nv as i32);
        self.l("nf_argmax_conf", (1, 1), 1024, &mut args![out, nv_, am, pr])?;
        self.s.sync()?;
        let id: Vec<i32> = self.b.argmax.download(1)?;
        let pb: Vec<f32> = self.b.prob.download(1)?;
        Ok((id[0] as u32, pb[0]))
    }

    /// Zero-cost suffix N-gram / prompt-lookup draft (<0.02 ms CPU).
    /// Scans recent context (up to 8192 tokens) backwards for longest matching suffix n in {5, 4, 3}.
    pub fn ngram_draft(history: &[u32], max_draft: usize) -> Option<(usize, Vec<u32>)> {
        let hlen = history.len();
        if max_draft == 0 || hlen < 4 { return None; }
        let win_start = hlen.saturating_sub(8192);
        for n in [5usize, 4, 3] {
            if hlen <= n + 1 { continue; }
            let needle = &history[hlen - n..hlen];
            let last_start = hlen - n - 1;
            if last_start < win_start { continue; }
            let mut i = last_start;
            loop {
                if &history[i..i + n] == needle {
                    let avail = (hlen - (i + n)).min(max_draft);
                    if avail >= 2 {
                        return Some((n, history[i + n..i + n + avail].to_vec()));
                    }
                }
                if i == win_start { break; }
                i -= 1;
            }
        }
        None
    }

    /// Hybrid Dynamic Depth-6 MTP + Zero-Cost N-Gram / Prompt-Lookup drafter (100% lossless via backbone verify).
    /// - Always runs 1-layer MTP catch-up on committed rows so MTP KV cache stays bit-exact.
    /// - Always checks MTP token-1 (~0.66 ms in PTX-FP4) BEFORE trusting N-gram so code-edits never waste a w=7 MoE verify pass!
    /// - When a 4/5-gram matches AND agrees with MTP token-1: extends up to min(n, max_d) tokens in 0.01 ms (skips chained MTP!).
    /// - Otherwise chains MTP: depths 1..3 use `draft_conf`, depths 4..6 only trigger on high-confidence runs (p_step >= 0.80 && cum >= 0.50)
    ///   so 512-expert MoE verify bandwidth is never wasted on low-probability deep drafts!
    pub fn draft_hybrid(&mut self, rows0: &[Row], src0: &[usize], history: &[u32]) -> R<Vec<u32>> {
        let max_d = self.draft_max.min(SNAP);
        if max_d == 0 || rows0.is_empty() { return Ok(vec![]); }
        let ng = if self.ngram_on { Self::ngram_draft(history, max_d) } else { None };
        if !self.has_mtp() {
            return Ok(match ng {
                Some((n, v)) if n >= 4 && v.len() >= 2 => v,
                _ => vec![],
            });
        }
        self.mtp_step(rows0, false, src0)?;
        let pick0 = rows0.len() - 1;
        let (mut tok, prob) = self.draft_pick(pick0)?;
        if let Some((n, mut v)) = ng {
            if n >= 4 && v.len() >= 2 && v[0] == tok {
                let cap = if n >= 5 { max_d } else { max_d.min(4) };
                v.truncate(cap);
                return Ok(v);
            }
        }
        let mut drafts = Vec::with_capacity(max_d);
        let mut cum = prob;
        if cum < self.draft_conf { return Ok(drafts); }
        drafts.push(tok);
        let mut pos = rows0[pick0].pos;
        let slot = rows0[pick0].slot;
        let mut prev_src = pick0;
        for step in 1..max_d {
            if pos + 3 >= self.maxpos { break; }
            // Gate deep steps (>=3, i.e. 4th..6th draft) to high-confidence runs to avoid wasted MoE expert bandwidth
            if step >= 3 && cum < 0.50 { break; }
            pos += 1;
            self.mtp_step(&[Row { slot, tok, pos }], true, &[prev_src])?;
            prev_src = 0;
            let (t2, p2) = self.draft_pick(0)?;
            cum *= p2;
            let min_cum = if step >= 3 { 0.45 } else { self.draft_conf };
            if cum < min_cum || (step >= 3 && p2 < 0.78) { break; }
            tok = t2;
            drafts.push(tok);
        }
        Ok(drafts)
    }

    /// Fused MTP catch-up (`rows0` from `hfin[src0]`, picking last row) + chained draft up to `draft_max` with `draft_conf`.
    pub fn draft_chain(&mut self, rows0: &[Row], src0: &[usize]) -> R<Vec<u32>> {
        let saved = self.ngram_on;
        self.ngram_on = false;
        let r = self.draft_hybrid(rows0, src0, &[]);
        self.ngram_on = saved;
        r
    }
}

/// CLI: flash-gen <weights dir> "<prompt>" [max_tokens]
pub fn cli_gen(dir: &str, prompt: &str, max_toks: usize) -> R<()> {
    let tok = crate::mistral::tok::Tekken::load(dir)?;
    let maxpos = env_usize("FLASH_MAXPOS", 16384);
    let mmax = env_usize("FLASH_MMAX", 64);
    let mut m = NemoFlash::load(dir, 1, maxpos, mmax)?;

    let mut ids: Vec<u32> = vec![tok.ctl.bos, tok.ctl.inst];
    ids.extend(tok.encode(prompt));
    ids.push(tok.ctl.inst_end);
    let n_prompt = ids.len();

    let tp0 = Instant::now();
    let last_idx = m.prefill_with_mtp(0, &ids)?;
    let mut next_tok = m.argmax_row(last_idx)?;
    let prefill_s = tp0.elapsed().as_secs_f64();
    eprintln!("flash-gen: prefill {n_prompt} tok in {prefill_s:.3}s ({:.1} tok/s)", n_prompt as f64 / prefill_s);

    let mut history = ids.clone();
    history.push(next_tok);
    let mut drafts = if m.has_mtp() || m.ngram_on {
        m.draft_hybrid(&[Row { slot: 0, tok: next_tok, pos: n_prompt - 1 }], &[last_idx], &history)?
    } else { vec![] };

    let td0 = Instant::now();
    let mut detok = crate::server::Detok::new();
    let emit_tok = |id: u32, detok: &mut crate::server::Detok| {
        if let Some(sp) = tok.special_name(id) { print!("{}{sp}", detok.flush()); }
        else { print!("{}", detok.push(tok.decode_bytes(id))); }
        let _ = std::io::Write::flush(&mut std::io::stdout());
    };
    emit_tok(next_tok, &mut detok);
    let mut gen = 1usize;
    let mut rounds = 0u64;
    let mut drafted = 0u64;
    let mut accepted = 0u64;

    while gen < max_toks && next_tok != tok.ctl.eos {
        let base = m.slots[0].len;
        let mut rows = Vec::with_capacity(1 + drafts.len());
        rows.push(Row { slot: 0, tok: next_tok, pos: base });
        for (k, &dt) in drafts.iter().enumerate() {
            rows.push(Row { slot: 0, tok: dt, pos: base + 1 + k });
        }
        let w = rows.len();
        rounds += 1;
        drafted += (w - 1) as u64;
        if w > 1 { m.forward_spec(&rows)?; } else { m.forward(&rows)?; }
        let preds = m.argmax_batch(0, w)?;
        let mut acc = 1usize;
        let mut stop = false;
        loop {
            let t = preds[acc - 1];
            emit_tok(t, &mut detok);
            history.push(t);
            gen += 1;
            let hit = acc < w && t == drafts[acc - 1];
            if hit { acc += 1; accepted += 1; }
            if t == tok.ctl.eos || gen >= max_toks { stop = true; next_tok = t; break; }
            if !hit { next_tok = t; break; }
        }
        if w > 1 { m.commit(0, acc, w)?; }
        if stop { break; }
        if m.has_mtp() || m.ngram_on {
            let mut mrows = Vec::with_capacity(acc);
            let mut msrc = Vec::with_capacity(acc);
            for k in 0..acc - 1 {
                mrows.push(Row { slot: 0, tok: drafts[k], pos: base + k });
                msrc.push(k);
            }
            mrows.push(Row { slot: 0, tok: next_tok, pos: base + acc - 1 });
            msrc.push(acc - 1);
            drafts = m.draft_hybrid(&mrows, &msrc, &history)?;
        }
    }
    print!("{}", detok.flush());
    println!();
    let decode_s = td0.elapsed().as_secs_f64();
    let n_dec = gen.saturating_sub(1);
    eprintln!(
        "flash-gen: {n_dec} tok in {decode_s:.2}s ({:.2} tok/s) | rounds={rounds} tok/rd={:.2} accepted={accepted}/{drafted}",
        n_dec as f64 / decode_s.max(1e-6), n_dec as f64 / rounds.max(1) as f64
    );
    Ok(())
}

/// CLI: flash-bench <weights dir> [steps]
pub fn cli_bench(dir: &str, steps: usize) -> R<()> {
    let maxpos = env_usize("FLASH_MAXPOS", 16384);
    let mmax = env_usize("FLASH_MMAX", 64);
    let mut m = NemoFlash::load(dir, 1, maxpos, mmax)?;
    if env_bool("FLASH_PARITY", false) {
        // Verify Tensor-Core prefill (M=32) vs scalar M=1 step-by-step on a realistic prompt!
        let tok = crate::mistral::tok::Tekken::load(dir)?;
        let mut ids: Vec<u32> = vec![tok.ctl.bos, tok.ctl.inst];
        ids.extend(tok.encode("Write a Python function to compute the shortest path in a weighted graph using Dijkstra's algorithm with a binary heap."));
        ids.push(tok.ctl.inst_end);
        let n = ids.len().min(mmax);
        let ids = &ids[..n];
        m.reset(0)?;
        for (p, &t) in ids.iter().enumerate() { m.forward(&[Row { slot: 0, tok: t, pos: p }])?; }
        let lg1 = m.logits_batch(0, 1)?;
        let top1 = m.argmax_row(0)?;
        m.reset(0)?;
        let rows: Vec<Row> = ids.iter().enumerate().map(|(p, &t)| Row { slot: 0, tok: t, pos: p }).collect();
        m.forward(&rows)?;
        let lgm = m.logits_batch(n - 1, 1)?;
        let topm = m.argmax_row(n - 1)?;
        let mut max_d = 0.0f32;
        let mut sum_d = 0.0f64;
        for (a, b) in lg1.iter().zip(lgm.iter()) {
            let d = (a - b).abs();
            if d > max_d { max_d = d; }
            sum_d += d as f64;
        }
        eprintln!(
            "flash-parity (M={n} TC vs M=1 scalar): top1={top1} topM={topm} match={} max_logit_diff={max_d:.4} mean_logit_diff={:.5}",
            top1 == topm, sum_d / lg1.len() as f64
        );
    }
    let sizes: Vec<usize> = if env_bool("FLASH_BENCH_SWEEP", false) {
        [128usize, 256, 384].into_iter().filter(|&s| s <= mmax).collect()
    } else {
        vec![env_usize("FLASH_BENCH_PREF", mmax).min(mmax)]
    };
    for &n_pref in &sizes {
        m.reset(0)?;
        let pref: Vec<Row> = (0..n_pref).map(|p| Row { slot: 0, tok: (1000 + (p * 17) % 32000) as u32, pos: p }).collect();
        m.prof_ms.borrow_mut().clear(); m.prof_nexp.set((0, 0));
        let tp0 = Instant::now();
        m.forward(&pref)?;
        let tp1 = Instant::now();
        eprintln!("flash-bench: prefill {n_pref} tok: {:.1} ms ({:.1} tok/s)", (tp1 - tp0).as_secs_f64() * 1000.0, n_pref as f64 / (tp1 - tp0).as_secs_f64());
        if m.prof_on {
            let pm = m.prof_ms.borrow();
            let (nl, ne) = m.prof_nexp.get();
            let mut items: Vec<(&&str, &f64)> = pm.iter().collect();
            items.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
            let sum_ms: f64 = items.iter().map(|x| *x.1).sum();
            eprintln!("  prefill M={n_pref} profile (distinct exp/layer = {:.1}):", ne as f64 / nl.max(1) as f64);
            for (k, v) in items { eprintln!("    {:16}: {:7.2} ms ({:4.1}%)", k, *v, 100.0 * *v / sum_ms.max(1e-6)); }
            eprintln!("    {:16}: {:7.2} ms", "SUM", sum_ms);
        }
    }
    if steps == 0 { return Ok(()); }
    let n_pref = *sizes.last().unwrap();
    let mut tok = m.argmax_row(n_pref - 1)?;
    let mut pos = n_pref;
    for _ in 0..3 { m.forward(&[Row { slot: 0, tok, pos }])?; tok = m.argmax_row(0)?; pos += 1; }
    let td0 = Instant::now();
    for _ in 0..steps { m.forward(&[Row { slot: 0, tok, pos }])?; tok = m.argmax_row(0)?; pos += 1; }
    let dt = td0.elapsed().as_secs_f64();
    eprintln!("flash-bench: decode {steps} tok in {dt:.3}s -> {:.2} tok/s ({:.2} ms/tok)", steps as f64 / dt, dt * 1000.0 / steps as f64);
    Ok(())
}

/// CLI: flash-spec-bench <weights dir>: A/B test M=1 vs MTP speculative decoding across Code, Math, Prose and routing configs!
pub fn cli_spec_bench(dir: &str) -> R<()> {
    let tok = crate::mistral::tok::Tekken::load(dir)?;
    let mut m = NemoFlash::load(dir, 1, 8192, 64)?;

    let prompts = [
        ("CODE ", "Write a clean Python function to compute the nth Fibonacci number in O(log n) time using matrix exponentiation. Be concise."),
        ("EDIT ", "Add Python type annotations and a `clear()` method to this class, keeping all existing logic and docstrings intact. Return only the updated code:\n```python\nclass LRUCache:\n    def __init__(self, capacity):\n        self.capacity = capacity\n        self.cache = {}\n        self.order = []\n\n    def get(self, key):\n        if key not in self.cache:\n            return -1\n        self.order.remove(key)\n        self.order.append(key)\n        return self.cache[key]\n\n    def put(self, key, value):\n        if key in self.cache:\n            self.order.remove(key)\n        elif len(self.cache) >= self.capacity:\n            oldest = self.order.pop(0)\n            del self.cache[oldest]\n        self.cache[key] = value\n        self.order.append(key)\n```"),
        ("MATH ", "A bakery makes 48 croissants in the morning and 36 in the afternoon. They sell them in boxes of 6 for $15 per box, and give away 12 croissants to staff. How much revenue do they make? Show brief steps and final answer."),
        ("PROSE", "Explain in one clear paragraph why Gated Delta Product linear attention combined with sparse full attention works well for long-context LLMs."),
    ];
    let max_toks = env_usize("FLASH_BENCH_TOKS", 160);

    // First verify bit-exact parity: 24 tokens greedy with Depth-6 MTP + N-gram vs plain M=1 at mass=1.0 (top-10)
    {
        let mut ids: Vec<u32> = vec![tok.ctl.bos, tok.ctl.inst];
        ids.extend(tok.encode(prompts[1].1));
        ids.push(tok.ctl.inst_end);
        m.route_topk = 10; m.route_min_k = 10; m.route_mass = 1.0; m.route_min_rel = 0.0;
        m.draft_max = SNAP; m.draft_conf = 0.20; m.ngram_on = true;
        m.clear_graphs();

        // Plain M=1 greedy 24 tokens
        m.reset(0)?;
        let last_idx = m.prefill_with_mtp(0, &ids)?;
        let mut t = m.argmax_row(last_idx)?;
        let mut plain = vec![t];
        for _ in 1..24 {
            let p = m.slots[0].len;
            m.forward(&[Row { slot: 0, tok: t, pos: p }])?;
            t = m.argmax_row(0)?;
            plain.push(t);
        }

        // Speculative Depth-6 MTP + N-gram greedy 24 tokens
        m.reset(0)?;
        let last_idx = m.prefill_with_mtp(0, &ids)?;
        let mut next = m.argmax_row(last_idx)?;
        let mut spec = vec![next];
        let mut hist = ids.clone();
        hist.push(next);
        let mut drafts = m.draft_hybrid(&[Row { slot: 0, tok: next, pos: ids.len() - 1 }], &[last_idx], &hist)?;
        while spec.len() < 24 {
            let base = m.slots[0].len;
            let mut rows = vec![Row { slot: 0, tok: next, pos: base }];
            for (k, &dt) in drafts.iter().enumerate() { rows.push(Row { slot: 0, tok: dt, pos: base + 1 + k }); }
            let w = rows.len();
            if w > 1 { m.forward_spec(&rows)?; } else { m.forward(&rows)?; }
            let preds = m.argmax_batch(0, w)?;
            let mut acc = 1usize;
            loop {
                let nt = preds[acc - 1];
                spec.push(nt);
                hist.push(nt);
                let hit = acc < w && nt == drafts[acc - 1];
                if hit { acc += 1; }
                if spec.len() >= 24 || !hit { next = nt; break; }
            }
            if w > 1 { m.commit(0, acc, w)?; }
            if spec.len() >= 24 { break; }
            let mut mrows = Vec::with_capacity(acc);
            let mut msrc = Vec::with_capacity(acc);
            for k in 0..acc - 1 { mrows.push(Row { slot: 0, tok: drafts[k], pos: base + k }); msrc.push(k); }
            mrows.push(Row { slot: 0, tok: next, pos: base + acc - 1 });
            msrc.push(acc - 1);
            drafts = m.draft_hybrid(&mrows, &msrc, &hist)?;
        }
        let matches = plain.iter().zip(spec.iter()).filter(|(a, b)| a == b).count();
        eprintln!("\n=== SPECULATIVE PARITY CHECK (Depth-6 MTP + N-Gram vs Plain M=1): {matches}/24 tokens bit-identical ===");
        if matches != 24 {
            eprintln!("  plain: {:?}", &plain[..12]);
            eprintln!("  spec : {:?}", &spec[..12]);
        }
    }

    // Now benchmark ALL realistic paths! (label, use_mtp, dmax, ngram, tk, mk, mc, dconf)
    let configs: &[(&str, bool, usize, bool, i32, i32, f32, f32)] = &[
        ("M=1   mass=0.85      ", false, 0, false, 10,  2, 0.85, 0.30),
        ("d3    mass=0.85      ", true,  3, false, 10,  2, 0.85, 0.25),
        ("d6+NG top-10 (exact) ", true,  6, true,  10, 10, 1.00, 0.25),
        ("d6+NG mass=0.85      ", true,  6, true,  10,  2, 0.85, 0.25),
        ("d6+NG mass=0.75      ", true,  6, true,  10,  2, 0.75, 0.25),
        ("d3    mass=0.75      ", true,  3, false, 10,  2, 0.75, 0.25),
    ];

    eprintln!("\n=== FLASH-422B REALISTIC PATHS A/B BENCHMARK ({max_toks} tok/prompt, greedy) ===");
    eprintln!("{:22} {:>9} {:>9} {:>9} {:>9} {:>7} {:>8} {:>10}", "Config", "CODE t/s", "EDIT t/s", "MATH t/s", "PROSE t/s", "tok/rd", "ms/rd", "MATH ans?");

    for &(label, use_mtp, dmax, use_ng, tk, mk, mc, dconf) in configs {
        m.route_topk = tk; m.route_min_k = mk; m.route_mass = mc; m.route_min_rel = 0.0;
        m.draft_max = dmax.min(SNAP); m.draft_conf = dconf; m.ngram_on = use_ng;
        m.clear_graphs();

        let mut speeds = [0.0f64; 4];
        let mut tot_toks = 0u64;
        let mut tot_rounds = 0u64;
        let mut tot_sec = 0.0f64;
        let mut math_ok = false;

        for (pi, &(_pname, ptxt)) in prompts.iter().enumerate() {
            let mut ids: Vec<u32> = vec![tok.ctl.bos, tok.ctl.inst];
            ids.extend(tok.encode(ptxt));
            ids.push(tok.ctl.inst_end);
            m.reset(0)?;
            let last_idx = if use_mtp && m.has_mtp() { m.prefill_with_mtp(0, &ids)? } else {
                let mut pos = 0; let mut li = 0;
                while pos < ids.len() {
                    let end = (pos + m.mmax).min(ids.len());
                    let rows: Vec<Row> = (pos..end).map(|p| Row { slot: 0, tok: ids[p], pos: p }).collect();
                    li = rows.len() - 1;
                    m.forward(&rows)?;
                    pos = end;
                }
                li
            };
            let mut next = m.argmax_row(last_idx)?;
            let mut out_ids = vec![next];
            let mut hist = ids.clone();
            hist.push(next);
            let mut drafts = if (use_mtp && m.has_mtp()) || use_ng {
                m.draft_hybrid(&[Row { slot: 0, tok: next, pos: ids.len() - 1 }], &[last_idx], &hist)?
            } else { vec![] };

            // Warmup 3 rounds before timing so CUDA graph captures aren't counted
            let mut td0 = Instant::now();
            let mut t_start_toks = 1usize;
            let mut rds = 0u64;
            let mut rds_timed = 0u64;

            while out_ids.len() < max_toks && next != tok.ctl.eos {
                let base = m.slots[0].len;
                let mut rows = Vec::with_capacity(1 + drafts.len());
                rows.push(Row { slot: 0, tok: next, pos: base });
                for (k, &dt) in drafts.iter().enumerate() { rows.push(Row { slot: 0, tok: dt, pos: base + 1 + k }); }
                let w = rows.len();
                if w > 1 { m.forward_spec(&rows)?; } else { m.forward(&rows)?; }
                let preds = m.argmax_batch(0, w)?;
                let mut acc = 1usize;
                let mut stop = false;
                loop {
                    let nt = preds[acc - 1];
                    out_ids.push(nt);
                    hist.push(nt);
                    let hit = acc < w && nt == drafts[acc - 1];
                    if hit { acc += 1; }
                    if nt == tok.ctl.eos || out_ids.len() >= max_toks { stop = true; next = nt; break; }
                    if !hit { next = nt; break; }
                }
                if w > 1 { m.commit(0, acc, w)?; }
                rds += 1;
                if rds == 3 { td0 = Instant::now(); t_start_toks = out_ids.len(); rds_timed = 0; }
                else if rds > 3 { rds_timed += 1; }
                if stop { break; }
                if (use_mtp && m.has_mtp()) || use_ng {
                    let mut mrows = Vec::with_capacity(acc);
                    let mut msrc = Vec::with_capacity(acc);
                    for k in 0..acc - 1 { mrows.push(Row { slot: 0, tok: drafts[k], pos: base + k }); msrc.push(k); }
                    mrows.push(Row { slot: 0, tok: next, pos: base + acc - 1 });
                    msrc.push(acc - 1);
                    drafts = m.draft_hybrid(&mrows, &msrc, &hist)?;
                }
            }
            let dt = td0.elapsed().as_secs_f64();
            let nt = out_ids.len().saturating_sub(t_start_toks);
            speeds[pi] = nt as f64 / dt.max(1e-6);
            tot_toks += nt as u64;
            tot_rounds += rds_timed;
            tot_sec += dt;
            if pi == 2 {
                let txt = tok.decode(&out_ids);
                math_ok = txt.contains("180");
            }
        }
        eprintln!(
            "{:22} {:9.2} {:9.2} {:9.2} {:9.2} {:7.2} {:8.2} {:>10}",
            label, speeds[0], speeds[1], speeds[2], speeds[3],
            tot_toks as f64 / tot_rounds.max(1) as f64,
            tot_sec * 1000.0 / tot_rounds.max(1) as f64,
            if math_ok { "PASS ($180)" } else { "FAIL" }
        );
    }
    Ok(())
}

/// CLI: flash-route-probe <weights dir>: profile per-stage latency (M=1 & M=4)
pub fn cli_route_probe(dir: &str) -> R<()> {
    let tok = crate::mistral::tok::Tekken::load(dir)?;
    let mut m = NemoFlash::load(dir, 1, 8192, 64)?;
    m.route_topk = 10; m.route_min_k = 10; m.route_mass = 1.0; m.route_min_rel = 0.0;
    let prompt = "Write a Python function to solve the 0/1 knapsack problem using dynamic programming.";
    let mut ids: Vec<u32> = vec![tok.ctl.bos, tok.ctl.inst];
    ids.extend(tok.encode(prompt));
    ids.push(tok.ctl.inst_end);
    let rows: Vec<Row> = ids.iter().enumerate().map(|(p, &t)| Row { slot: 0, tok: t, pos: p }).collect();
    m.reset(0)?; m.forward(&rows)?;
    let mut seq = vec![m.argmax_row(ids.len() - 1)?];
    for k in 1..16 {
        m.forward(&[Row { slot: 0, tok: *seq.last().unwrap(), pos: ids.len() + k - 1 }])?;
        seq.push(m.argmax_row(0)?);
    }
    m.prof_on = true;
    for batch_m in [1usize, 4usize] {
        m.reset(0)?; m.forward(&rows)?;
        m.prof_ms.borrow_mut().clear(); m.prof_nexp.set((0, 0));
        let n_it = if batch_m == 1 { 4 } else { 2 };
        let mut p0 = ids.len(); let mut lm_ms = 0.0;
        for it in 0..n_it {
            let br: Vec<Row> = (0..batch_m).map(|k| Row { slot: 0, tok: seq[(it * batch_m + k) % seq.len()], pos: p0 + k }).collect();
            m.forward(&br)?;
            let tl = Instant::now();
            let _ = m.argmax_batch(0, batch_m)?;
            lm_ms += tl.elapsed().as_secs_f64() * 1000.0;
            p0 += batch_m;
        }
        let pm = m.prof_ms.borrow();
        let (nl, ne) = m.prof_nexp.get();
        let mut items: Vec<(&&str, &f64)> = pm.iter().collect();
        items.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
        let sum_ms: f64 = items.iter().map(|x| *x.1).sum::<f64>() / n_it as f64;
        eprintln!("\n=== OPTIMIZED PROFILE M={batch_m} (top-10, distinct exp/layer = {:.2}) ===", ne as f64 / nl.max(1) as f64);
        for (k, v) in items { eprintln!("  {:16}: {:6.2} ms", k, *v / n_it as f64); }
        eprintln!("  {:16}: {:6.2} ms (all {batch_m} rows batched!)", "lm_head_batch", lm_ms / n_it as f64);
        eprintln!("  {:16}: {:6.2} ms total", "TOTAL", sum_ms + lm_ms / n_it as f64);
    }
    Ok(())
}

/// CLI: flash-score <weights dir> <ids file>
/// Exact decode-path cross-entropy loss (mean NLL, perplexity, Top-1 accuracy) over space-separated token IDs.
pub fn cli_score(dir: &str, ids_path: &str) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(ids_path)?
        .split_whitespace()
        .filter_map(|s| s.parse::<u32>().ok())
        .collect();
    if ids.len() < 2 { return Err("flash-score: need at least 2 token ids".into()); }
    let chunk = env_usize("FLASH_SCORE_CHUNK", 4).clamp(1, 384);
    let mut m = NemoFlash::load(dir, 1, ids.len().max(4096), chunk.max(8))?;
    m.reset(0)?;
    let (mut nll_sum, mut hit, mut cnt) = (0f64, 0usize, 0usize);
    let t0 = Instant::now();
    let mut pos = 0usize;
    while pos < ids.len() {
        let c = (ids.len() - pos).min(chunk);
        let rows: Vec<Row> = (0..c).map(|k| Row { slot: 0, tok: ids[pos + k], pos: pos + k }).collect();
        m.forward(&rows)?;
        let mut r0 = 0usize;
        while r0 < c {
            let w = (c - r0).min(SNAP + 1);
            let lg = m.logits_batch(r0, w)?;
            for k in 0..w {
                let q = pos + r0 + k;
                if q + 1 >= ids.len() { break; }
                let l = &lg[k * VOCAB..(k + 1) * VOCAB];
                let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                for (i, &x) in l.iter().enumerate() { if x > bv { bv = x; bi = i; } }
                let lse = bv as f64 + l.iter().map(|&x| ((x - bv) as f64).exp()).sum::<f64>().ln();
                let nll = lse - l[ids[q + 1] as usize] as f64;
                nll_sum += nll;
                cnt += 1;
                if bi == ids[q + 1] as usize { hit += 1; }
            }
            r0 += w;
        }
        pos += c;
    }
    let mean = nll_sum / cnt as f64;
    println!(
        "flash-score: tokens {cnt}  chunk {chunk}  mean NLL {mean:.5}  ppl {:.4}  top-1 {:.2}%  ({:.1} s)",
        mean.exp(), 100.0 * hit as f64 / cnt as f64, t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// CLI: flash-capture <weights dir> <seqs file> <out dir> [max_seqs] [seq_len]
/// Single-pass zero-extra-RAM capture of H16-rotated BF16 input activations for all 376 trunk LM3 matrices!
pub fn cli_capture(dir: &str, seqs_path: &str, out_dir: &str, max_seqs: usize, seq_len: usize) -> R<()> {
    std::env::set_var("FLASH_MTP", "0");
    if !env_bool("FLASH_CAPTURE_LM3", false) { std::env::set_var("FLASH_TRUNK_LM3", "0"); }
    std::env::set_var("FLASH_NGRAM", "0");
    let raw_lines: Vec<Vec<u32>> = std::fs::read_to_string(seqs_path)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().filter_map(|s| s.parse::<u32>().ok()).collect::<Vec<u32>>())
        .filter(|v| v.len() >= 64)
        .collect();
    let use_n = raw_lines.len().min(max_seqs);
    let chunk = 64usize;
    let mut m = NemoFlash::load(dir, 1, seq_len.max(4096), chunk)?;
    m.graphs_on = false;
    m.overlap = false;
    m.route_topk = 10; m.route_min_k = 10; m.route_mass = 1.0; m.route_min_rel = 0.0;

    std::fs::create_dir_all(out_dir)?;
    let mut files = HashMap::new();
    let mut aliases = Vec::new();
    let mut add_hook = |key: String, k: usize, names: &[String]| -> R<()> {
        let p = format!("{out_dir}/{key}.act");
        let f = std::fs::File::create(&p)?;
        files.insert(key.clone(), (std::io::BufWriter::with_capacity(65536, f), k, 0usize));
        for nm in names { aliases.push((nm.clone(), key.clone(), k)); }
        Ok(())
    };
    for blk in &m.blocks {
        let (mi, fi) = (blk.mi, blk.fi);
        match blk.mix {
            Mix::Gdp(_) => {
                add_hook(format!("l{mi}.gdp_in"), D, &[
                    format!("layers.{mi}.attention.wq.weight"),
                    format!("layers.{mi}.attention.wk.weight"),
                    format!("layers.{mi}.attention.wv.weight"),
                    format!("layers.{mi}.attention.wo_gate.weight"),
                ])?;
                add_hook(format!("l{mi}.gdp_wo"), GDP_G, &[format!("layers.{mi}.attention.wo.weight")])?;
            }
            Mix::Att(_) => {
                add_hook(format!("l{mi}.att_wq"), D, &[format!("layers.{mi}.attention.wq.weight")])?;
                add_hook(format!("l{mi}.att_wo"), ATT_Q, &[format!("layers.{mi}.attention.wo.weight")])?;
            }
        }
        match blk.ffn {
            Ffn::None => {}
            Ffn::Dense => {
                add_hook(format!("l{fi}.dense_w1"), D, &[format!("layers.{fi}.ffn.ffn.w1.weight")])?;
                add_hook(format!("l{fi}.dense_w2"), H_DENSE, &[format!("layers.{fi}.ffn.ffn.w2.weight")])?;
            }
            Ffn::Moe => {
                add_hook(format!("l{mi}.moe_down"), D, &[format!("layers.{mi}.routed_expert_down_proj.weight")])?;
                add_hook(format!("l{mi}.moe_up"), MOE_L, &[format!("layers.{mi}.routed_expert_up_proj.weight")])?;
                add_hook(format!("l{mi}.moe_sw1"), D, &[format!("layers.{mi}.shared_experts.w1.weight")])?;
                add_hook(format!("l{mi}.moe_sw2"), MOE_H, &[format!("layers.{mi}.shared_experts.w2.weight")])?;
            }
        }
    }
    eprintln!("flash-capture: {} unique hooks covering {} trunk matrices, running {use_n} seqs x <= {seq_len} tok...", files.len(), aliases.len());
    *m.cap.borrow_mut() = Some(CapState { files, aliases, buf: vec![0u8; chunk * H_DENSE * 2] });

    let t0 = Instant::now();
    let mut tot = 0usize;
    for (si, ids_full) in raw_lines.iter().take(use_n).enumerate() {
        let slen = (ids_full.len().min(seq_len) / chunk) * chunk;
        if slen == 0 { continue; }
        m.reset(0)?;
        for c0 in (0..slen).step_by(chunk) {
            let rows: Vec<Row> = (c0..c0 + chunk).map(|p| Row { slot: 0, tok: ids_full[p], pos: p }).collect();
            m.forward(&rows)?;
        }
        tot += slen;
        eprintln!("flash-capture: seq {:2}/{use_n}  tot={tot} tok  elapsed={:.1}s ({:.1} tok/s)", si + 1, t0.elapsed().as_secs_f64(), tot as f64 / t0.elapsed().as_secs_f64());
    }

    let mut cap = m.cap.borrow_mut().take().unwrap();
    let mut meta = String::new();
    for (nm, key, k) in &cap.aliases {
        let (w, _, rows) = cap.files.get_mut(key).unwrap();
        std::io::Write::flush(w)?;
        meta.push_str(&format!("{nm} {key} {k} {rows}\n"));
    }
    std::fs::write(format!("{out_dir}/meta.txt"), meta)?;
    eprintln!("flash-capture: DONE {tot} tokens -> {out_dir}/meta.txt ({} matrices) in {:.1}s", cap.aliases.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// flash-pfcheck <weights dir> <ids file> <settings> [tokens]: teacher-forced loss of the same text through several settings in one load, each
/// compared token by token with the first. settings = comma list of <FLASH_PF bits>:<rows per pass>
pub fn cli_pfcheck(dir: &str, ids_path: &str, sets: &str, ntok: usize) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(ids_path)?.split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).take(ntok).collect();
    let sets: Vec<(usize, usize)> = sets.split(',').map(|x| { let (a, b) = x.split_once(':').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) }).collect();
    let mut m = NemoFlash::load(dir, 1, (ids.len() + 64).max(4096), sets.iter().map(|x| x.1).max().unwrap().max(8))?;
    let mut base: Option<(Vec<f64>, Vec<u32>, u64)> = None;
    for (pf, chunk) in sets {
        m.pf = pf; m.reset(0)?;
        let (mut nll, mut top, mut hash, mut t_fwd, mut pos) = (vec![], vec![], 0xcbf29ce484222325u64, 0.0, 0);
        while pos < ids.len() {
            let c = (ids.len() - pos).min(chunk);
            let rows: Vec<Row> = (0..c).map(|k| Row { slot: 0, tok: ids[pos + k], pos: pos + k }).collect();
            let t0 = Instant::now(); m.forward(&rows)?; t_fwd += t0.elapsed().as_secs_f64();
            let raw: Vec<u16> = m.b.hfin.download(c * D)?;
            for x in &raw { hash = (hash ^ *x as u64).wrapping_mul(0x100000001b3); }
            let mut r0 = 0;
            while r0 < c {
                let w = (c - r0).min(SNAP + 1);
                let lg = m.logits_batch(r0, w)?;
                let res: Vec<Option<(f64, u32)>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..w).map(|k| { let (l, q, ids) = (&lg[k * VOCAB..(k + 1) * VOCAB], pos + r0 + k, &ids); sc.spawn(move || {
                        if q + 1 >= ids.len() { return None; }
                        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                        for (i, &x) in l.iter().enumerate() { if x > bv { bv = x; bi = i; } }
                        let lse = bv as f64 + l.iter().map(|&x| ((x - bv) as f64).exp()).sum::<f64>().ln();
                        Some((lse - l[ids[q + 1] as usize] as f64, bi as u32))
                    }) }).collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for x in res.into_iter().flatten() { nll.push(x.0); top.push(x.1); }
                r0 += w;
            }
            pos += c;
        }
        let cnt = nll.len() as f64;
        let hit = top.iter().zip(&ids[1..]).filter(|(a, b)| a == b).count() as f64 / cnt;
        print!("pf {pf:3} rows {chunk:4}: loss {:.5}  top-1 {:.2}%  states {hash:016x}  {:.0} tok/s", nll.iter().sum::<f64>() / cnt, 100.0 * hit, ids.len() as f64 / t_fwd);
        if let Some((b, t, h)) = &base {
            let d: Vec<f64> = nll.iter().zip(b).map(|(x, y)| x - y).collect();
            let md = d.iter().sum::<f64>() / cnt; let sd = (d.iter().map(|x| (x - md) * (x - md)).sum::<f64>() / cnt).sqrt();
            print!("  | vs first {:+.5} +- {:.5}, same top-1 {:.2}%{}", md, sd / cnt.sqrt(), 100.0 * top.iter().zip(t).filter(|(a, b)| a == b).count() as f64 / cnt, if *h == hash { ", BIT-IDENTICAL" } else { "" });
        } else { base = Some((nll, top, hash)); }
        println!();
    }
    Ok(())
}

/// flash-pfbench <weights dir> <ids file> <rows per pass> <prompt lengths>: timed prompts as the server reads them (backbone + MTP cache)
pub fn cli_pfbench(dir: &str, ids_path: &str, chunk: usize, lens: &[usize]) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(ids_path)?.split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).collect();
    let mut m = NemoFlash::load(dir, 1, env_usize("FLASH_MAXPOS", lens.iter().max().unwrap() + 64), chunk)?;
    let warm: Vec<u32> = ids[..chunk.min(ids.len())].to_vec();
    m.reset(0)?; m.prefill_with_mtp(0, &warm)?;
    for &n in lens {
        m.reset(0)?; m.prof_ms.borrow_mut().clear(); m.kms.borrow_mut().clear();
        let t0 = Instant::now(); m.prefill_with_mtp(0, &ids[..n])?; let dt = t0.elapsed().as_secs_f64();
        println!("prompt {n:6} tokens, {chunk} rows per pass: {:.1} ms = {:.0} tok/s", dt * 1e3, n as f64 / dt);
        if m.kprof {
            let mut v: Vec<_> = m.kms.borrow().iter().map(|(k, x)| (k.clone(), x.0, x.1)).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (k, x, c) in v.iter().take(24) { println!("    {k:18} {x:9.1} ms  x{c}"); }
        }
        if m.prof_on {
            let mut v: Vec<_> = m.prof_ms.borrow().iter().map(|(k, x)| (*k, *x)).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (k, x) in v { println!("    {k:16} {x:9.1} ms"); }
        }
    }
    Ok(())
}
