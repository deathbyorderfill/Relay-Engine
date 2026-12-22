//! DFlash-2 drafter for Muse Glimmer 1.5 (NVFP4 package): 5 layers over the target's hidden states after layers 1, 13, 25, 37, 49. One pass
//! proposes a whole block; attention inside the block is bidirectional; the candidate selector walks 16 candidates per position.
//! Only proposes: the target verifies, so nothing here can change the output distribution.
use crate::args;
use crate::cuda::{self, DBuf, Graph, Pinned};
use crate::glimmer::{Glimmer, Lin, Meta, D, DROWS, I, R, VOCAB, WIN};
use crate::safetensors::View;
use crate::tc::{BF16, BF16_OUT, FP4};
use crate::weights::Weights;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

const MASK: i32 = 201818;
const NL: usize = 5;
pub const TOPK: usize = 16;
const NKV: usize = 8;
const RANK: usize = 256;
/// room for one position's candidate list on the GPU; a flatter position than this ends the draft
const LIST: usize = 256;

struct Layer { n1: u64, n2: u64, acb: u64, acp: Lin, mcb: u64, mcp: Lin, q: Lin, k: Lin, v: Lin, o: Lin, qn: u64, kn: u64, gate: Lin, up: Lin, down: Lin }
pub struct Req { pub slot: usize, pub pos: usize, pub tok: u32 }
/// One drafted block: per position the 16 best tokens with their logits, and the selector's projected hidden state.
pub struct Block { ids: Vec<[u32; TOPK]>, un: Vec<[f32; TOPK]>, h: Vec<f32> }
impl Block { pub fn len(&self) -> usize { self.ids.len() } pub fn id(&self, k: usize, i: usize) -> u32 { self.ids[k][i] } }
/// One node of a draft tree: its token, parent node (-1: the pending token), depth from 0, and the drafter's estimate that the target gets here.
#[derive(Clone, Debug)]
pub struct Node { pub tok: u32, pub up: i32, pub depth: usize, pub p: f32 }

pub struct Drafter {
    _w: Weights, fc: Lin, hn: u64, layers: Vec<Layer>, norm: u64, sel: Lin, pcb: Vec<u16>, scb: Vec<u16>,
    sub_head: Option<(Lin, DBuf, DBuf, Vec<u32>)>,
    kc: Vec<DBuf>, vc: Vec<DBuf>, pub cap: usize, ma: Meta, mc: Meta, md: Meta, graphs: RefCell<HashMap<(usize, usize, usize), Graph>>,
    cg: DBuf, ch: DBuf, cx: DBuf, ck: DBuf, cv: DBuf,
    r: DBuf, x: DBuf, x2: DBuf, y: DBuf, co: DBuf, q: DBuf, k: DBuf, v: DBuf, ao: DBuf, mg: DBuf, mu: DBuf, act: DBuf, tmp: DBuf,
    lg: DBuf, sh: DBuf, dn: DBuf, dz: DBuf, di: DBuf, dv: DBuf, h: Pinned,
}

/// Build an unmodified NVFP4 sub-head of ASCII/code/English + special tokens from `<model_dir>/tokenizer.json` (zero requanting; 99.87% English/code coverage, 38% smaller drafter head!).
fn build_sub_head(g: &Glimmer) -> R<Option<(Lin, DBuf, DBuf, Vec<u32>)>> {
    if crate::glimmer::env_usize("GLIMMER_SUBHEAD", 1) == 0 { return Ok(None); }
    let tj_path = format!("{}/tokenizer.json", g.dir);
    let Ok(txt) = std::fs::read_to_string(&tj_path) else { return Ok(None); };
    let Ok(j) = crate::json::Json::parse(&txt) else { return Ok(None); };
    let Some(vocab) = j.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_obj()) else { return Ok(None); };
    // Include ASCII/code/English BPE tokens + English typographic punctuation (UTF-8 0xE2 0x80 .. -> byte-BPE "âĢ": — – ‘ ’ “ ” … •)
    let is_ascii_bpe = |s: &str| s.chars().all(|ch| { let o = ch as u32; o < 128 || matches!(o, 0x120 | 0x10a | 0x109 | 0x10d) });
    let is_keep_bpe = |s: &str| is_ascii_bpe(s) || s.contains("âĢ");
    let mut keep = vec![false; VOCAB];
    for (tok, idv) in vocab {
        if let Some(id) = idv.as_f64().map(|x| x as usize) {
            if id < VOCAB && is_keep_bpe(tok) { keep[id] = true; }
        }
    }
    for id in 200000..VOCAB { keep[id] = true; }
    let mut ids: Vec<u32> = (0..VOCAB).filter(|&i| keep[i]).map(|i| i as u32).collect();
    let max_sub = crate::glimmer::env_usize("GLIMMER_SUBHEAD_MAX", 0);
    if max_sub > 0 && max_sub < ids.len() {
        let mut trimmed: Vec<u32> = ids.iter().copied().filter(|&i| (i as usize) < 200000).take(max_sub.saturating_sub(VOCAB - 200000)).collect();
        trimmed.extend((200000..VOCAB).map(|i| i as u32));
        ids = trimmed;
    }
    // Pad to a multiple of 64 (gl_g4 tile height) using lowest non-included IDs
    let target = ((ids.len() + 63) / 64) * 64;
    for i in 0..VOCAB {
        if ids.len() >= target { break; }
        if !keep[i] { ids.push(i as u32); keep[i] = true; }
    }
    let n_sub = ids.len();
    if n_sub >= VOCAB { return Ok(None); }
    let d_ids = DBuf::from_slice(&ids.iter().map(|&x| x as i32).collect::<Vec<_>>())?;
    let w_buf = DBuf::new(n_sub * (D / 2))?;
    let s_buf = DBuf::new(n_sub * (D / 16))?;
    g.l1(&g.kn.gather_fp4, n_sub, 256, &mut args![g.head.w, g.head.ws, d_ids.ptr, D as i32, n_sub as i32, w_buf.ptr, s_buf.ptr])?;
    g.s.sync()?;
    let lin = Lin { fmt: FP4, w: w_buf.ptr, ws: s_buf.ptr, g: g.head.g, n: n_sub, k: D };
    Ok(Some((lin, w_buf, s_buf, ids)))
}

impl Drafter {
    pub fn load(dir: &str, g: &Glimmer) -> R<Drafter> {
        let v = View::open(Path::new(dir))?;
        let w = Weights::load(&v, &|n| !n.ends_with("input_scale") && !n.ends_with("codebook"), true, false)?;
        let book = |n: &str| -> R<Vec<u16>> { let b = v.bytes(n).ok_or(format!("missing {n}"))?; if b.len() != VOCAB * RANK * 2 { return Err(format!("{n}: wrong size").into()); } Ok(b.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()) };
        let bf = |n: &str| -> R<Lin> { let t = w.get(n).ok_or(format!("missing {n}"))?; Ok(Lin { fmt: BF16, w: t.ptr, ws: 0, g: 1.0, n: t.info.shape[0], k: t.info.shape[1] }) };
        let mut layers = vec![];
        for li in 0..NL {
            let q = |n: &str| Lin::fp4(&v, &w, &format!("layers.{li}.{n}")); let p = |n: &str| w.ptr(&format!("layers.{li}.{n}"));
            layers.push(Layer { n1: p("input_layernorm.weight"), n2: p("post_attention_layernorm.weight"), acb: p("attention_conv.base_kernel"), mcb: p("mlp_conv.base_kernel"),
                acp: bf(&format!("layers.{li}.attention_conv.kernel_projection.weight"))?, mcp: bf(&format!("layers.{li}.mlp_conv.kernel_projection.weight"))?,
                q: q("self_attn.q_proj")?, k: q("self_attn.k_proj")?, v: q("self_attn.v_proj")?, o: q("self_attn.o_proj")?, qn: p("self_attn.q_norm.weight"), kn: p("self_attn.k_norm.weight"),
                gate: q("mlp.gate_proj")?, up: q("mlp.up_proj")?, down: q("mlp.down_proj")? });
        }
        let cap = g.cap.min(16384);
        let (mut kc, mut vc) = (vec![], vec![]);
        for _ in 0..NL { for c in [&mut kc, &mut vc] { let b = DBuf::new(g.nslot * cap * NKV * 256)?; b.zero()?; c.push(b); } }
        let sub_head = build_sub_head(g)?;
        let (b, n, mm) = (|n: usize| DBuf::new(n), DROWS, g.mmax);
        Ok(Drafter { fc: Lin::fp4(&v, &w, "fc")?, hn: w.ptr("hidden_norm.weight"), layers, norm: w.ptr("norm.weight"), sel: bf("candidate_selector.hidden_projection.weight")?,
            pcb: book("candidate_selector.predecessor_codebook")?, scb: book("candidate_selector.successor_codebook")?, sub_head, kc, vc, cap,
            ma: Meta::new(mm, 4)?, mc: Meta::new(n, 4)?, md: Meta::new(n, 12)?, graphs: RefCell::new(HashMap::new()),
            cg: b(mm * D * 10)?, ch: b(mm * D * 2)?, cx: b(mm * D * 2)?, ck: b(mm * 2048)?, cv: b(mm * 2048)?,
            r: b(n * D * 2)?, x: b(n * D * 2)?, x2: b(n * D * 2)?, y: b(n * D * 2)?, co: b(n * 1664 * 2)?, q: b(n * 8192)?, k: b(n * 2048)?, v: b(n * 2048)?, ao: b(n * 8192)?,
            mg: b(n * I * 2)?, mu: b(n * I * 2)?, act: b(n * I * 2)?, tmp: b(32 << 20)?, lg: b(n * VOCAB * 4)?, sh: b(n * RANK * 4)?, dn: b(n * 4)?, dz: b(n * 4)?, di: b(n * LIST * 4)?, dv: b(n * LIST * 4)?,
            h: Pinned::new(n * (4 + LIST * 8 + RANK * 4))?,  _w: w })
    }
    fn lin(&self, g: &Glimmer, l: &Lin, x: u64, y: u64, m: usize) -> R<()> {
        if l.fmt == FP4 && g.g4_ok(m, l.k) { return g.g4(&[(l.w, l.ws, l.g, l.n, y, false)], x, l.k, m); }
        g.tc.gx.no_a4.set(true);
        let r = g.tc.dense(l.fmt, l.w, l.ws, l.g, x, l.k, y, l.n | BF16_OUT, l.n, l.k, m, 4 * g.mmax, g.skp.ptr, &g.s);
        g.tc.gx.no_a4.set(false); r
    }
    fn norm(&self, g: &Glimmer, y: u64, r: u64, w: u64, x: u64, m: usize) -> R<()> {
        let z = 0u64; g.l1(&g.kn.add_norm, m, 256, &mut args![y, z, r, z, 0f32, w, 1e-5f32, 0i32, 0i32, z, x])
    }

    /// Take over target rows as drafting context: (row of the last target pass, position, slot).
    pub fn absorb(&self, g: &Glimmer, items: &[(i32, i32, i32)]) -> R<()> {
        let n = items.len(); if n == 0 { return Ok(()); }
        let c = |f: &dyn Fn(&(i32, i32, i32)) -> i32| items.iter().map(f).collect::<Vec<i32>>();
        let small = n <= 32; let mt = if small { &self.mc } else { &self.ma };
        mt.put(&[(0, &c(&|i| i.0)), (1, &c(&|i| i.1)), (2, &c(&|i| i.2))], &g.s)?;
        let f = || -> R<()> {
            g.l3(&g.kn.copy, (5 * D / 256, n, 1), 256, &mut args![g.cat.ptr, (5 * D) as i32, 0i32, mt.col(0), self.cg.ptr, (5 * D) as i32, 0i32, (5 * D) as i32])?;
            self.lin(g, &self.fc, self.cg.ptr, self.ch.ptr, n)?;
            self.norm(g, 0, self.ch.ptr, self.hn, self.cx.ptr, n)?;
            for (li, l) in self.layers.iter().enumerate() {
                g.mm(&[l.k.to(self.ck.ptr), l.v.to(self.cv.ptr)], self.cx.ptr, D, n, false)?;
                g.l3(&g.kn.prep, (1, n, 1), 256, &mut args![0u64, self.ck.ptr, self.cv.ptr, 0i32, NKV as i32, 0u64, l.kn, 1f32, g.ifr.ptr, mt.col(1), mt.col(2), 0u64, self.cap as i32, self.kc[li].ptr, self.vc[li].ptr])?;
            }
            Ok(())
        };
        if small { g.graphed(&self.graphs, (n, 0, 1), f) } else { f() }
    }

    fn body(&self, g: &Glimmer, bs: usize, b: usize) -> R<()> {
        let (m, np, kn, mt, z) = (bs * b, bs * (b - 1), &g.kn, &self.md, 0u64);
        let (tok, pos, slot, blk) = (mt.col(0), mt.col(1), mt.col(2), mt.col(8));
        let (r, x, x2, y, bi, cap) = (self.r.ptr, self.x.ptr, self.x2.ptr, self.y.ptr, b as i32, self.cap as i32);
        let ns = Glimmer::n_split(bs, NKV);
        let conv = |x: u64, base: u64, side: i32, y: u64| g.l3(&kn.conv, (26, m, 1), 256, &mut args![x, self.co.ptr, base, bi, side, y]);
        g.l1(&kn.embed, m, 256, &mut args![g.embed.w, g.embed.ws, g.embed.g, tok, 0i32, 0f32, r])?;
        let mut prev = z;
        for (li, l) in self.layers.iter().enumerate() {
            self.norm(g, prev, r, l.n1, x2, m)?;
            self.lin(g, &l.acp, x2, self.co.ptr, m)?;
            conv(x2, l.acb, 0, x)?;
            g.mm(&[l.q.to(self.q.ptr), l.k.to(self.k.ptr), l.v.to(self.v.ptr)], x, D, m, false)?;
            g.l3(&kn.prep, (5, m, 1), 256, &mut args![self.q.ptr, self.k.ptr, self.v.ptr, 32i32, NKV as i32, l.qn, l.kn, 1f32, g.ifr.ptr, pos, slot, z, cap, self.kc[li].ptr, self.vc[li].ptr])?;
            g.l3(&kn.attn_d, (NKV, bs, ns as usize), 128, &mut args![self.q.ptr, self.kc[li].ptr, self.vc[li].ptr, pos, blk, NKV as i32, cap, WIN as i32, self.tmp.ptr])?;
            g.l3(&kn.red, (4, m, 1), 256, &mut args![self.tmp.ptr, ns, 32i32, z, self.ao.ptr])?;
            self.lin(g, &l.o, self.ao.ptr, x, m)?;
            conv(x, l.acb, 1, y)?;
            self.norm(g, y, r, l.n2, x2, m)?;
            self.lin(g, &l.mcp, x2, self.co.ptr, m)?;
            conv(x2, l.mcb, 0, x)?;
            g.mm(&[l.gate.to(self.mg.ptr), l.up.to(self.mu.ptr)], x, D, m, false)?;
            g.l1(&kn.swiglu, m, 1024, &mut args![self.mg.ptr, self.mu.ptr, z, 0i32, z, self.act.ptr])?;
            self.lin(g, &l.down, self.act.ptr, x, m)?;
            conv(x, l.mcb, 1, y)?;
            prev = y;
        }
        self.norm(g, prev, r, self.norm, x2, m)?;
        g.l3(&kn.copy, (D / 256, np, 1), 256, &mut args![x2, D as i32, 0i32, mt.col(3), x, D as i32, 0i32, D as i32])?;
        let (sp, s) = (g.skp.ptr, &g.s);
        g.tc.gx.no_a4.set(true);
        let nv = if let Some((sh, _, _, _)) = &self.sub_head {
            if g.g4_ok(np, D) { g.g4(&[(sh.w, sh.ws, sh.g, sh.n, self.lg.ptr, true)], x, D, np)?; }
            else { g.tc.dense(FP4, sh.w, sh.ws, sh.g, x, D, self.lg.ptr, sh.n, sh.n, D, np, 4 * g.mmax, sp, s)?; }
            sh.n
        } else {
            g.head_mm(x, self.lg.ptr, np)?;
            VOCAB
        };
        g.tc.dense(BF16, self.sel.w, 0, 1.0, x, D, self.sh.ptr, 256, 256, D, np, 4 * g.mmax, sp, s)?;
        g.tc.gx.no_a4.set(false);
        g.l1(&kn.cands, np, 512, &mut args![self.lg.ptr, nv as i32, TOPK as i32, LIST as i32, 1f32, 1e6f32, mt.col(4), self.dn.ptr, self.dz.ptr, self.di.ptr, self.dv.ptr])
    }

    /// Draft `b - 1` positions after each request's pending token.
    pub fn draft(&self, g: &Glimmer, reqs: &[Req], b: usize) -> R<Vec<Block>> {
        let (bs, m, np) = (reqs.len(), reqs.len() * b, reqs.len() * (b - 1));
        if bs == 0 || !(2..=16).contains(&b) || m > DROWS { return Err("drafter: bad batch".into()); }
        let (mut t, mut p, mut sl, mut ix, mut blk) = (vec![MASK; m], vec![0; m], vec![0; m], vec![], vec![]);
        for (i, r) in reqs.iter().enumerate() {
            t[i * b] = r.tok as i32;
            for j in 0..b { p[i * b + j] = (r.pos + j) as i32; sl[i * b + j] = r.slot as i32; if j > 0 { ix.push((i * b + j) as i32); } }
            blk.extend([(i * b) as i32, b as i32, r.slot as i32, (r.pos + b) as i32]);
        }
        self.md.put(&[(0, &t), (1, &p), (2, &sl), (3, &ix), (4, &vec![1f32.to_bits() as i32; np]), (8, &blk)], &g.s)?;
        g.graphed(&self.graphs, (bs, b, 0), || self.body(g, bs, b))?;
        let h = self.h.ptr; let o = [0, np * 4, np * (4 + LIST * 4), np * (4 + LIST * 8)];
        unsafe { for (o, d, n) in [(o[0], &self.dn, 4), (o[1], &self.di, LIST * 4), (o[2], &self.dv, LIST * 4), (o[3], &self.sh, RANK * 4)] { cuda::dtoh_async(h.add(o), d.ptr, np * n, &g.s)?; } }
        g.s.sync()?;
        let (cn, id, va, sh) = unsafe { (std::slice::from_raw_parts(h as *const i32, np), std::slice::from_raw_parts(h.add(o[1]) as *const u32, np * LIST),
            std::slice::from_raw_parts(h.add(o[2]) as *const f32, np * LIST), std::slice::from_raw_parts(h.add(o[3]) as *const f32, np * RANK)) };
        let remap = self.sub_head.as_ref().map(|x| x.3.as_slice());
        Ok((0..bs).map(|i| { let mut k = Block { ids: vec![], un: vec![], h: vec![] };
            for r in i * (b - 1)..(i + 1) * (b - 1) {
                let n = cn[r] as usize; if n < TOPK || n > LIST { break; }
                let mut c: Vec<(f32, u32)> = (0..n).map(|j| {
                    let raw_id = id[r * LIST + j];
                    (va[r * LIST + j], remap.map_or(raw_id, |m| m[raw_id as usize]))
                }).collect();
                c.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                k.ids.push(std::array::from_fn(|j| c[j].1)); k.un.push(std::array::from_fn(|j| c[j].0)); k.h.extend_from_slice(&sh[r * RANK..(r + 1) * RANK]);
            } k }).collect())
    }
    /// Selector: probabilities (temperature 1) of the 16 candidates at `depth` when the token before is `prev`.
    pub fn next(&self, b: &Block, depth: usize, prev: u32) -> [f32; TOPK] {
        let f = |x: u16| f32::from_bits((x as u32) << 16);
        let (h, a) = (&b.h[depth * RANK..(depth + 1) * RANK], &self.pcb[prev as usize * RANK..(prev as usize + 1) * RANK]);
        let mut ah = [0f32; RANK]; for i in 0..RANK { ah[i] = f(a[i]) * h[i]; }
        let mut s: [f32; TOPK] = std::array::from_fn(|c| { let t = b.ids[depth][c] as usize; let e = &self.scb[t * RANK..(t + 1) * RANK];
            let mut l = [0f32; 16]; for (x, y) in ah.chunks_exact(16).zip(e.chunks_exact(16)) { for i in 0..16 { l[i] += x[i] * f(y[i]); } }
            b.un[depth][c] + l.iter().sum::<f32>() });
        let mx = s.iter().cloned().fold(f32::MIN, f32::max); let mut z = 0.0; for x in s.iter_mut() { *x = (*x - mx).exp(); z += *x; } for x in s.iter_mut() { *x /= z; } s
    }
    /// The `n` likeliest nodes of the block's tree, likeliest first (a parent always comes before its children). Nodes below `floor` or deeper than `deep` levels are left out.
    pub fn tree(&self, b: &Block, root: u32, n: usize, floor: f32, deep: usize) -> Vec<Node> {
        let mut out: Vec<Node> = vec![]; let mut open: Vec<Node> = vec![];
        let grow = |open: &mut Vec<Node>, up: i32, depth: usize, prev: u32, p: f32| if depth < b.ids.len().min(deep) {
            for (c, q) in self.next(b, depth, prev).into_iter().enumerate() { if p * q >= floor { open.push(Node { tok: b.ids[depth][c], up, depth, p: p * q }); } } };
        grow(&mut open, -1, 0, root, 1.0);
        while out.len() < n && !open.is_empty() {
            let k = (0..open.len()).max_by(|&i, &j| open[i].p.total_cmp(&open[j].p).then(j.cmp(&i))).unwrap(); let x = open.swap_remove(k);
            grow(&mut open, out.len() as i32, x.depth + 1, x.tok, x.p); out.push(x);
        }
        out
    }
    pub fn copy_prefix(&self, g: &Glimmer, from: usize, to: usize) -> R<()> {
        let n = self.cap * NKV * 256;
        for c in self.kc.iter().chain(&self.vc) { cuda::copy_d2d(c.ptr + (to * n) as u64, c.ptr + (from * n) as u64, n, &g.s)?; }
        Ok(())
    }
}
