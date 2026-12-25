//! Muse Glimmer 1.5 30B (text) on the NVFP4 package: 52 dense layers, three of four with a 2048-token window, every fourth global without
//! positions; all matrices W4A16 (Meta trained the MLP as W4A4; 4-bit inputs cost loss, see README). The DFlash-2 drafter lives in glimmer_draft.rs.
use crate::args;
use crate::cuda::{self, DBuf, Func, Graph, Module, Pinned, Stream};
use crate::safetensors::View;
use crate::tc::{BF16, FP4};
use crate::weights::Weights;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;

pub type R<T> = Result<T, Box<dyn std::error::Error>>;
pub const D: usize = 6656;
pub const I: usize = 19968;
pub const NL: usize = 52;
pub const VOCAB: usize = 202048;
pub const WIN: usize = 2048;
pub const MUL: f32 = 0.19611613513818404;
pub const CAP: f32 = 20.0;
pub const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
/// candidates kept per row for sampling
pub const NC: usize = 1024;
/// rows of a decode (graphed) pass
pub const DROWS: usize = 128;
const RING: usize = 8;
/// Rows from which a pass runs on the prompt kernels (GLIMMER_BIG): below this the 128-token tiles of the prompt kernels are too empty to pay off (measured crossover: 192-256 rows)
const PF_MIN: usize = 224;

pub fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
pub fn soft(x: f32) -> f32 { CAP * (x * MUL / CAP).tanh() }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row { pub slot: usize, pub tok: u32, pub pos: usize }

#[derive(Clone, Copy)]
pub struct Lin { pub fmt: usize, pub w: u64, pub ws: u64, pub g: f32, pub n: usize, pub k: usize,
    /// regrouped weights (kernels/glimmer_t32.cu): address, weight rows per group (256, or 128 when two matrices share the groups), first tile in the group; 0 = not regrouped. lo: smallest scale byte, -1 = scales kept as bytes
    pub t: u64, pub rb: usize, pub t0: usize, pub lo: i32 }
impl Lin {
    pub fn fp4(v: &View, w: &Weights, name: &str) -> R<Lin> {
        let t = w.get(&format!("{name}.weight")).ok_or(format!("missing {name}.weight"))?;
        Ok(Lin { fmt: FP4, w: t.ptr, ws: w.ptr(&format!("{name}.weight_scale")), g: v.f32_scalar(&format!("{name}.weight_scale_2")).ok_or("no weight_scale_2")?,
                 n: t.info.shape[0], k: t.info.shape[1] * 2, t: 0, rb: 0, t0: 0, lo: -1 })
    }
}

/// Attention of a decode pass in one launch per layer (kernels/glimmer_att.cu). The keys of a head are always cut into NS parts whose sums are added in a
/// fixed order: a row's result does not depend on the pass it is in.
const NS: usize = 4;
pub struct Att { _m: Module, rope: Func, att: Func, tab: DBuf }
#[repr(C)] #[derive(Clone, Copy)] struct AttArgs { q: u64, k: u64, v: u64, kc: u64, vc: u64, rpos: u64, blk: u64, own: u64, path: u64, tab: u64, tmp: u64, cap: i32, win: i32, rope: i32, qs: f32, used: u64, dead: u64, dn: i32 }
impl Att {
    fn load() -> R<Att> { let m = Module::load_wide(cuda::cubin("glimmer_att"))?;
        Ok(Att { rope: m.func("gl_rope")?, att: m.func("gl_att")?, tab: DBuf::new(DROWS * 64 * 8)?, _m: m }) }
}
/// Most rows of a decode pass of the tile kernels
pub const TROWS: usize = 64;
/// The tile kernels: weights regrouped at load time (same codes and scales, other order), one launch for several matrices with one input.
pub struct Tk { _m: Module, pack: Func, span: Func, dec: [[Func; 8]; 2], mlp: [[Func; 8]; 2], prompt: [Func; 6], wide: [Func; 4], round: Cell<usize>, b16: [Func; 3], b16_pack: Func, part: DBuf, cnt: DBuf, pub count: Cell<u64>, pub dead: Cell<(u64, usize)> }
/// A helper block that comes late leaves out what the kernel at work asks for itself: this many lines after the last counted one
const LEAD: u32 = (2600 << 10) / 128;
/// Most rows of a pass with a helper beside it: the kernels for more rows take all registers of an SM, so that they and the helper would wait for each other.
pub const AROWS: usize = 56;
/// Streams the weights and the stored keys and values of a pass into L2 ahead of its kernels (kernels/glimmer_ahead.cu)
pub struct Ahead { _m: Module, f: Func, s: std::rc::Rc<Stream>, ops: DBuf, nops: i32, weights: u32, cap: i32, kv: bool, used: std::rc::Rc<DBuf>, base: std::rc::Rc<Cell<u32>>, dist: u32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Strm { p: u64, q: u64, n: i32, runs: i32, bytes: i32, kind: i32, window: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Slots { n: i32, cap: i32, s: [[i32; 2]; 16] }
impl Ahead {
    /// `cap`: positions per slot of the K/V streams, 0 = none among them. `like`: another one to share the stream (so that only one runs at a time)
    /// and the counter with.
    pub fn new(r: Reads, cap: usize, like: Option<&Ahead>) -> R<Ahead> {
        let (s, used, base) = match like { Some(a) => (a.s.clone(), a.used.clone(), a.base.clone()), None => (Stream::new()?.into(), DBuf::from_slice(&[0u32])?.into(), Cell::new(0).into()) };
        let m = Module::load_wide(cuda::cubin("glimmer_ahead"))?;
        Ok(Ahead { f: m.func("gl_ahead")?, _m: m, s, nops: r.v.len() as i32, ops: DBuf::from_slice(&r.v)?, weights: r.lines, cap: cap as i32, kv: cap > 0, used, base, dist: (env_usize("GLIMMER_AHEAD", 12) << 20) as u32 / 128 })
    }
    /// where the kernels of the pass count what they have read (Tk::count)
    pub fn counter(&self) -> u64 { self.used.ptr }
    /// Call right before a counted pass, with its slots and the positions of their pending tokens
    pub fn go(&self, at: &[(usize, usize)]) -> R<()> {
        let mut sl = Slots { n: at.len() as i32, cap: self.cap, s: [[0; 2]; 16] }; if at.len() > 16 { return Err("glimmer: more than 16 slots in a pass".into()); } for (i, a) in at.iter().enumerate() { sl.s[i] = [a.0 as i32, a.1 as i32]; }
        unsafe { self.f.launch((48, 1, 1), (32, 1, 1), 0, self.s.s, &mut args![self.ops.ptr, self.nops, sl, self.used.ptr, self.base.get(), self.dist, LEAD])?; }
        // what the pass will count: every weight once, and the tiles of 32 positions that attention reads, up to the one of the pending token
        let kv: usize = at.iter().map(|a| { let (t, w) = (a.1 / 32, (a.1 + 1).saturating_sub(WIN) / 32); (0..NL).map(|i| 256 * (t + 1 - if i % 4 == 3 { 0 } else { w })).sum::<usize>() }).sum();
        self.base.set(self.base.get().wrapping_add(self.weights).wrapping_add(if self.kv { kv as u32 } else { 0 })); Ok(())
    }
}
const WSM: i32 = 2 * (128 * 272 + 4 * 2304);
const PSM: i32 = 2 * (4 * 2304 + 128 * 272);
#[repr(C)] #[derive(Clone, Copy, Default)] struct TMat { w: u64, y: u64, g: f32, n: i32, b0: i32, f32_: i32, lo: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TArgs { m: [TMat; 4], nm: i32, n: i32, used: u64, part: u64, cnt: u64, dead: u64, dn: i32, pad: i32 }
/// rows, columns and bytes of one group of a matrix (glimmer_t32.cu: Q4, B16), and its number of row blocks; runs that `n` groups are cut into (one per SM)
fn unit(l: &Lin) -> (usize, usize, usize) { if l.fmt == BF16 { (128, 64, 16384) } else { (l.rb, 128, if l.lo >= 0 { 8 * 2240 } else { 8 * 2304 }) } }
fn rblocks(l: &Lin) -> usize { let r = unit(l).0; (l.n + r - 1) / r }
fn runs(n: usize) -> usize { n.min(48) }
/// The weights that a pass reads, launch by launch, for Ahead
pub struct Reads { v: Vec<Strm>, lines: u32 }
impl Reads {
    /// everything of another list after this one's
    pub fn then(&mut self, r: &Reads) { self.v.extend(&r.v); self.lines += r.lines; }
    pub fn new() -> Reads { Reads { v: vec![], lines: 0 } }
    /// one launch: matrices that follow each other in memory (of an MLP pair only the first)
    pub fn add(&mut self, l: &[&Lin]) { let (_, c, b) = unit(l[0]); let n: usize = l.iter().map(|x| rblocks(x)).sum::<usize>() * (l[0].k / c); self.v.push(Strm { p: l[0].t, n: n as i32, runs: runs(n) as i32, bytes: b as i32, ..Strm::default() }); self.lines += (n * b / 128) as u32; }
    fn kv(&mut self, k: u64, v: u64, window: usize) { self.v.push(Strm { p: k, q: v, kind: 1, window: window as i32, ..Strm::default() }); }
}
/// Kernel for m rows. The compiler squeezes some variants into 128 registers, which slows their loads: those rows use the next larger one.
fn ct(m: usize, s6: usize, mlp: bool) -> usize { let c = (m - 1) / 8; if (2..4).contains(&c) { if s6 == 1 && !mlp { 4 } else { 3 } } else { c } }
impl Tk {
    fn load() -> R<Tk> {
        let m = Module::load_wide(cuda::cubin("glimmer_t32"))?; let f = |p: &str| -> R<[Func; 8]> { let v: Vec<Func> = (1..9).map(|i| m.func(&format!("gl_{p}_c{}", if i == 3 { 4 } else { i }))).collect::<Result<_, _>>()?; Ok(std::array::from_fn(|i| v[i])) };
        let prompt = [m.func("gl_t32_prompt")?, m.func("gl_t32s_prompt")?, m.func("gl_t32_prompt_r2")?, m.func("gl_t32s_prompt_r2")?, m.func("gl_t32_prompt_r3")?, m.func("gl_t32s_prompt_r3")?]; for p in &prompt { p.set_max_dyn_smem(PSM)?; }
        let wide = [m.func("gl_t32_wide")?, m.func("gl_t32s_wide")?, m.func("gl_t32m_wide")?, m.func("gl_t32ms_wide")?]; for w in &wide { w.set_max_dyn_smem(WSM)?; }
        let (dec, mlp) = ([f("t32e")?, f("t32se")?], [f("t32me")?, f("t32mse")?]); for k in dec.iter().chain(&mlp).flatten() { k.set_max_dyn_smem(8 * 6144 + 16400)?; }
        Ok(Tk { pack: m.func("gl_t32_pack")?, span: m.func("gl_t32_span")?, dec, mlp, prompt, wide,
            b16: { let k = [m.func("gl_b16_c2")?, m.func("gl_b16_c4")?, m.func("gl_b16_c8")?]; for k in &k { k.set_max_dyn_smem(8 * 3072 + 8208)?; } k }, b16_pack: m.func("gl_b16_pack")?,
            part: DBuf::new(96 * 2 * 8 * 4096)?, cnt: { let c = DBuf::new(4096)?; c.zero()?; c }, count: Cell::new(0), round: Cell::new(0), dead: Cell::new((0, 0)), _m: m })
    }
    /// Regroup matrices that run in one launch: one after the other in one buffer, all with the same scale format. `pair`: gate and up of an MLP, which share their groups.
    pub fn regroup(&self, l: &mut [&mut Lin], pair: bool, s: &Stream) -> R<Vec<DBuf>> {
        let mut lo = vec![];
        for x in l.iter() { assert!(x.w != 0 && x.k % 128 == 0); let o = DBuf::from_slice(&[255u32, 0])?; unsafe { self.span.launch((512, 1, 1), (256, 1, 1), 0, s.s, &mut args![x.ws, (x.n * x.k / 16) as u64, o.ptr])?; } s.sync()?; let v = o.download::<u32>(2)?; if v[1] > 126 { return Err("unexpected scale".into()); } lo.push((v[0] as i32, v[1] as i32)); }
        let s6 = lo.iter().all(|x| x.1 - x.0 < 64); let tb = if s6 { 2240 } else { 2304 };
        let blocks = |x: &Lin| if pair { (x.n + 127) / 128 } else { (x.n + 255) / 256 }; let (buf, mut at) = (DBuf::new(if pair { blocks(l[0]) } else { l.iter().map(|x| blocks(x)).sum() } * (l[0].k / 128) * 8 * tb)?, 0);
        for (i, x) in l.iter_mut().enumerate() {
            let (rb, t0) = if pair { (128, i * 4) } else { (256, 0) };
            (x.t, x.rb, x.t0, x.lo) = (buf.ptr + at as u64, rb, t0, if s6 { lo[i].0 } else { -1 }); if !pair { at += blocks(x) * (x.k / 128) * 8 * tb; }
            unsafe { self.pack.launch((((x.n + rb - 1) / rb * rb / 32 * (x.k / 128)) as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x.w, x.ws, x.n as i32, x.k as i32, rb as i32, t0 as i32, x.lo, x.t])?; }
        }
        s.sync()?; Ok(vec![buf])
    }
    /// The same for bf16 matrices: groups of 128 rows x 64 columns
    pub fn regroup16(&self, l: &mut [&mut Lin], s: &Stream) -> R<DBuf> {
        let nk = l[0].k / 64; let (buf, mut at) = (DBuf::new(l.iter().map(|x| rblocks(x)).sum::<usize>() * nk * 16384)?, 0);
        for x in l.iter_mut() { assert!(x.fmt == BF16 && x.w != 0 && x.k == nk * 64); (x.t, x.rb, x.t0, x.lo) = (buf.ptr + at as u64, 128, 0, -1); let n = rblocks(x) * nk; at += n * 16384;
            unsafe { self.b16_pack.launch((n as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x.w, x.n as i32, x.k as i32, x.t])?; } }
        s.sync()?; Ok(buf)
    }
    /// Y = X W^T for up to 4 matrices: (matrix, output [m][n], f32 output). Rows go through in passes of at most 64, or through the prompt kernel (bf16 output) when `big`.
    pub fn mm(&self, mats: &[(&Lin, u64, bool)], x: u64, m: usize, big: bool, s: &Stream) -> R<()> {
        let (k, s6) = (mats[0].0.k, (mats[0].0.lo >= 0) as usize);
        if big { for (l, y, f) in mats { assert!(!f && l.t != 0);
            unsafe { self.prompt[(l.lo >= 0) as usize + 2 * self.round.get()].launch((((m + 127) / 128) as u32, ((l.n + 127) / 128) as u32, 1), (256, 1, 1), PSM as u32, s.s, &mut args![l.t, l.rb as i32, l.t0 as i32, l.lo, l.g, x, *y, l.n as i32, k as i32, m as i32])?; } } return Ok(()); }
        let ((rows, cols, bytes), b16) = (unit(mats[0].0), mats[0].0.fmt == BF16);
        for m0 in (0..m).step_by(TROWS) { let mm = (m - m0).min(TROWS);
            let (mut a, mut b0) = (TArgs { m: [TMat::default(); 4], nm: mats.len() as i32, n: (mats.iter().map(|q| rblocks(q.0)).sum::<usize>() * (k / cols)) as i32, used: self.count.get(), part: self.part.ptr, cnt: self.cnt.ptr, dead: self.dead.get().0, dn: self.dead.get().1 as i32, pad: 0 }, 0);
            for (i, (l, y, f)) in mats.iter().enumerate() { assert!(l.t != 0 && l.rb == rows && rows + b16 as usize * 128 == 256 && l.k == k && (l.lo >= 0) as usize == s6); a.m[i] = TMat { lo: l.lo.max(0), pad: 0, w: l.t, y: y + (m0 * l.n * if *f { 4 } else { 2 }) as u64, g: l.g, n: l.n as i32, b0: b0 as i32, f32_: *f as i32 }; b0 += rblocks(l); }
            let arg = |f: &Func, g: usize, sm: usize| unsafe { f.launch((g as u32, 1, 1), (256, 1, 1), sm as u32, s.s, &mut args![a, x + (m0 * k * 2) as u64, k as i32, mm as i32]) };
            // the groups of all matrices of a launch follow each other in memory
            assert!(b0 <= self.cnt.bytes / 4 && (0..mats.len()).all(|i| a.m[i].w == a.m[0].w + (a.m[i].b0 as usize * (k / cols) * bytes) as u64));
            if b16 { let c = if mm <= 16 { 0 } else if mm <= 32 { 1 } else { 2 }; arg(&self.b16[c], runs(a.n as usize), (2 << c) * 3072 + 8208)?; }
            else { let c = ct(mm, s6, false); arg(&self.dec[s6][c], runs(a.n as usize), (c + 1) * 6144 + 16400)?; } }
        Ok(())
    }
    /// Prompt passes of any length: up to 4 matrices in one launch (bf16 output), or gate and up of an MLP, whose outputs are both `act`
    pub fn wide(&self, mats: &[(&Lin, u64)], mlp: bool, x: u64, m: usize, s: &Stream) -> R<()> {
        let (k, s6) = (mats[0].0.k, mats[0].0.lo >= 0); let (mut a, mut b0) = (TArgs { m: [TMat::default(); 4], nm: mats.len() as i32, n: 0, used: 0, part: 0, cnt: 0, dead: 0, dn: 0, pad: 0 }, 0);
        for (i, (l, y)) in mats.iter().enumerate() { assert!(l.t != 0 && l.k == k && (l.lo >= 0) == s6 && l.rb == if mlp { 128 } else { 256 }); a.m[i] = TMat { w: l.t, y: *y, g: l.g, n: l.n as i32, b0, f32_: 0, lo: l.lo.max(0), pad: 0 }; if !mlp { b0 += 2 * rblocks(l) as i32; } }
        if mlp { assert!(mats.len() == 2 && mats[0].0.t == mats[1].0.t && mats[1].0.t0 == 4); b0 = 2 * rblocks(mats[0].0) as i32; }
        unsafe { self.wide[s6 as usize + 2 * mlp as usize].launch((m.div_ceil(128) as u32, b0 as u32, 1), (288, 1, 1), WSM as u32, s.s, &mut args![a, x, k as i32, m as i32])?; } Ok(())
    }
    /// act = silu(gate x) * (up x) of two matrices that share their groups, at most 64 rows
    pub fn mlp(&self, gate: &Lin, up: &Lin, x: u64, act: u64, m: usize, s: &Stream) -> R<()> {
        assert!(gate.t == up.t && gate.rb == 128 && up.t0 == 4 && m <= TROWS && (gate.lo >= 0) == (up.lo >= 0)); let (n, k) = (gate.n, gate.k);
        let mut a = TArgs { m: [TMat::default(); 4], nm: 2, n: (n / 128 * (k / 128)) as i32, used: self.count.get(), part: self.part.ptr, cnt: self.cnt.ptr, dead: self.dead.get().0, dn: self.dead.get().1 as i32, pad: 0 }; for (i, l) in [gate, up].iter().enumerate() { a.m[i] = TMat { lo: l.lo.max(0), pad: 0, w: l.t, y: act, g: l.g, n: n as i32, b0: 0, f32_: 0 }; }
        let c = ct(m, 1, true);
        unsafe { self.mlp[(gate.lo >= 0) as usize][c].launch((runs(a.n as usize) as u32, 1, 1), (256, 1, 1), ((c + 1) * 6144 + 16400) as u32, s.s, &mut args![a, x, k as i32, m as i32])?; } Ok(())
    }
}

/// Host -> device row lists at fixed device addresses (captured graphs read them), staged through a ring of pinned slots. used[i]: the stream's count
/// of waits when slot i was filled, plus 1; the slot may still be waiting for its copy as long as that count stands.
pub struct Meta { cap: usize, stride: usize, d: DBuf, h: Pinned, at: Cell<usize>, used: [Cell<u64>; RING] }
impl Meta {
    /// `cols` columns of `cap` 4-byte words
    pub fn new(cap: usize, cols: usize) -> R<Meta> { let stride = (cap * cols * 4 + 255) & !255; Ok(Meta { cap, stride, d: DBuf::new(stride)?, h: Pinned::new(stride * RING)?, at: Cell::new(0), used: Default::default() }) }
    /// arrays of 4-byte words, each at column i * cap (a 4-wide one may take the last four columns)
    pub fn put(&self, cols: &[(usize, &[i32])], s: &Stream) -> R<()> {
        let i = self.at.get(); self.at.set((i + 1) % RING); if self.used[i].get() == s.waits() + 1 { s.sync()?; } self.used[i].set(s.waits() + 1);
        let mut end = 0;
        unsafe {
            let p = self.h.ptr.add(i * self.stride) as *mut i32;
            for &(c, v) in cols { assert!(c * self.cap + v.len() <= self.stride / 4); std::ptr::copy_nonoverlapping(v.as_ptr(), p.add(c * self.cap), v.len()); end = end.max(c * self.cap + v.len()); }
            cuda::htod_async(self.d.ptr, p as *const u8, end * 4, s)?;
        }
        Ok(())
    }
    pub fn col(&self, c: usize) -> u64 { self.d.ptr + (c * self.cap * 4) as u64 }
}

pub struct K { _m: Module, pub embed: Func, pub add_norm: Func, pub swiglu: Func, pub prep: Func, pub attn_t: Func, attn_t16: Func, pub attn_d: Func, compact: Func, pub red: Func, pub cands: Func, pub copy: Func, pub conv: Func, pub gather_fp4: Func }
struct Layer { n_in: u64, n_pa: u64, n_pf: u64, n_po: u64, q: Lin, k: Lin, v: Lin, g: Lin, o: Lin, gate: Lin, up: Lin, down: Lin }

/// `rows` attention blocks: runs of consecutive rows of one slot, at most `max` each: (first row, rows, slot, noncausal end)
pub fn blocks(rows: &[Row], max: usize) -> Vec<i32> {
    let mut b = vec![]; let mut i = 0;
    while i < rows.len() {
        let mut j = i + 1;
        while j < rows.len() && j - i < max && rows[j].slot == rows[i].slot && rows[j].pos == rows[j - 1].pos + 1 { j += 1; }
        b.extend([i as i32, (j - i) as i32, rows[i].slot as i32, 0]); i = j;
    }
    b
}

/// layers loaded at a time
const LOAD: usize = 8;
pub struct Glimmer {
    pub dir: String,
    w: RefCell<Weights>, _tiles: Vec<DBuf>, pub ahead: Option<Ahead>, pub tk: Tk, att: Att, pub kn: K, pub s: Stream, layers: Vec<Layer>, pub embed: Lin, pub head: Lin, norm: u64, pub ifr: DBuf,
    kc: Vec<DBuf>, vc: Vec<DBuf>, pub cap: usize, pub mmax: usize, pub nslot: usize,
    pub x: DBuf, r: DBuf, y: DBuf, q: DBuf, k: DBuf, v: DBuf, g: DBuf, ao: DBuf, pub tmp: DBuf, mg: DBuf, mu: DBuf, act: DBuf,
    pub cat: DBuf, hx: DBuf, pub logits: DBuf, lrows: usize, c_cnt: DBuf, c_z: DBuf, c_ids: DBuf, c_val: DBuf, h_c: Pinned,
    mp: Meta, md: Meta, mm: Meta, bufs: DBuf, graphs: RefCell<HashMap<(usize, usize, usize), Graph>>, pub use_graph: bool,
    /// debug: residual after each half layer, host copies
    pub trace: RefCell<Option<Vec<Vec<u16>>>>,
    /// passes of at least this many rows run on the prompt kernels
    pub big_min: usize, pub test: usize, rs: DBuf,
    /// GLIMMER_KPROF=1: time of every kernel of a prompt pass on its own, by name
    pub kprof: bool, pub kms: RefCell<HashMap<&'static str, (f64, usize)>>,
}

pub const TREE_NODES: usize = 64;
/// Deepest level of a draft tree
pub const DEEP: usize = 64;
/// One row of a tree pass: node -1 is the slot's pending token at position `base`, whose ancestors are the committed positions before it.
/// path[d] = the node this row has at position base + 1 + d, itself included; 255 = none.
#[derive(Clone, Copy, Debug)]
pub struct TreeRow { pub slot: usize, pub tok: u32, pub pos: usize, pub base: usize, pub node: i32, pub path: [u8; DEEP] }

/// Sampling candidates of one row: (id, raw logit) best first, and z = sum over the vocabulary of exp((f(x) - f(max)) / T).
/// `full` = the list is every token (the row overflowed the candidate buffer).
pub struct Cands { pub c: Vec<(u32, f32)>, pub z: f32, pub full: bool }

impl Glimmer {
    pub fn load(dir: &str, nslot: usize, ctx: usize, mmax: usize) -> R<Glimmer> {
        let cap = ctx.next_power_of_two().max(4096);
        let need = 20.0 + (nslot * cap * 1024 * NL) as f64 / (1u64 << 30) as f64 + 3.0;
        let avail = crate::mem_available_gib();
        if avail < need + 4.0 { return Err(format!("glimmer needs about {need:.0} GiB, only {avail:.0} GiB are free").into()); }
        let v = View::open(Path::new(dir))?;
        // the matrices get regrouped (kernels/glimmer_t32.cu), a few layers at a time, so that only those are in memory twice
        let mat = |n: &str| (n.contains(".self_attn.") || n.contains(".mlp.")) && (n.ends_with("_proj.weight") || n.ends_with("_proj.weight_scale"));
        let w = Weights::load_split(&v, &|n| (n.starts_with("model.language_model.") || n.starts_with("lm_head.")) && !n.ends_with("input_scale") && !mat(n), &|n| n == "lm_head.weight" || n == "lm_head.weight_scale", true, false)?;
        let m = Module::load_wide(cuda::cubin("glimmer"))?;
        let f = |n: &str| m.func(n);
        let kn = K { embed: f("gl_embed")?, add_norm: f("gl_add_norm")?, swiglu: f("gl_swiglu")?, prep: f("gl_attn_prep")?, attn_t: f("gl_attn_t8")?, attn_t16: f("gl_attn_t16")?, attn_d: f("gl_attn_d16")?, compact: f("gl_compact")?,
                     red: f("gl_attn_red")?, cands: f("gl_cands")?, copy: f("gl_copy")?, conv: f("gl_conv")?, gather_fp4: f("gl_gather_fp4")?, _m: m };
        let p = "model.language_model.";
        let (tk, s0, mut tiles, t0) = (Tk::load()?, Stream::new()?, vec![], std::time::Instant::now());
        let mut layers: Vec<Layer> = vec![];
        for g in (0..NL).step_by(LOAD) {
          let mw = Weights::load(&v, &|n| mat(n) && n.strip_prefix(p).and_then(|n| n.strip_prefix("layers.")).and_then(|n| n.split('.').next()?.parse::<usize>().ok()).map_or(false, |i| (g..g + LOAD).contains(&i)), true, false)?;
          for li in g..(g + LOAD).min(NL) {
            let l = format!("{p}layers.{li}.");
            let lin = |n: &str| Lin::fp4(&v, &mw, &format!("{l}{n}"));
            let nw = |n: &str| w.ptr(&format!("{l}{n}.weight"));
            layers.push(Layer { n_in: nw("input_layernorm"), n_pa: nw("post_attention_layernorm"), n_pf: nw("pre_feedforward_layernorm"), n_po: nw("post_feedforward_layernorm"),
                q: lin("self_attn.q_proj")?, k: lin("self_attn.k_proj")?, v: lin("self_attn.v_proj")?, g: lin("self_attn.gate_proj")?, o: lin("self_attn.o_proj")?,
                gate: lin("mlp.gate_proj")?, up: lin("mlp.up_proj")?, down: lin("mlp.down_proj")? });
            let Layer { q, k, v, g, o, gate, up, down, .. } = layers.last_mut().unwrap();
            for (set, pair) in [(vec![&mut *q, &mut *k, &mut *v, &mut *g], false), (vec![&mut *o], false), (vec![&mut *gate, &mut *up], true), (vec![&mut *down], false)].iter_mut() { tiles.extend(tk.regroup(set, *pair, &s0)?); }
            for x in [q, k, v, g, o, gate, up, down] { x.w = 0; x.ws = 0; }
          }
        }
        eprintln!("weights: {NL} layers loaded and regrouped in {:.1} s", t0.elapsed().as_secs_f64());
        let (embed, mut head, norm) = (Lin::fp4(&v, &w, &format!("{p}embed_tokens"))?, Lin::fp4(&v, &w, "lm_head")?, w.ptr(&format!("{p}norm.weight")));
        tiles.extend(tk.regroup(&mut [&mut head], false, &s0)?);
        eprintln!("weights: regrouped to {:.2} GiB", tiles.iter().map(|t: &DBuf| t.bytes).sum::<usize>() as f64 / (1u64 << 30) as f64);
        let ifr = DBuf::from_slice(&(0..64).map(|i| (5e5f64).powf(-(i as f64) / 64.0) as f32).collect::<Vec<_>>())?;
        let (mut kc, mut vc) = (vec![], vec![]);
        for _ in 0..NL { for c in [&mut kc, &mut vc] { let b = DBuf::new(nslot * cap * 512)?; b.zero()?; c.push(b); } }
        let bufs = DBuf::from_slice(&kc.iter().chain(&vc).map(|c: &DBuf| c.ptr).collect::<Vec<u64>>())?;
        let b = |n: usize| DBuf::new(n);
        let lrows = DROWS; let ahead = if env_usize("GLIMMER_AHEAD", 12) > 0 { let mut r = Reads::new(); let kv = env_usize("GLIMMER_AHEAD_KV", 1) != 0;
            for (i, l) in layers.iter().enumerate() { r.add(&[&l.q, &l.k, &l.v, &l.g]); if kv { r.kv(kc[i].ptr, vc[i].ptr, if i % 4 == 3 { 0 } else { WIN }); } r.add(&[&l.o]); r.add(&[&l.gate]); r.add(&[&l.down]); }
            r.add(&[&head]); Some(Ahead::new(r, if kv { cap } else { 0 }, None)?) } else { None };
        Ok(Glimmer { ahead, dir: dir.to_string(), s: Stream::new()?, kn, layers, embed, head, norm, ifr, kc, vc, cap, mmax, nslot,
            x: b((mmax + 127) / 128 * D * 272)?, r: b(mmax * D * 2)?, y: b(mmax * D * 2)?, q: b(mmax * 8192)?, k: b(mmax * 512)?, v: b(mmax * 512)?, g: b(mmax * 8192)?, ao: b((mmax + 127) / 128 * 4096 * 272)?,
            tmp: b((64 << 20).max(mmax * 32 * 528 * 2))?, mg: b(mmax * I * 2)?, mu: b(mmax * I * 2)?, act: b((mmax + 127) / 128 * I * 272)?, cat: b(mmax * D * 10)?,
            hx: b(lrows * D * 2)?, logits: b(lrows * VOCAB * 4)?, lrows, c_cnt: b(lrows * 4)?, c_z: b(lrows * 4)?, c_ids: b(lrows * NC * 4)?, c_val: b(lrows * NC * 4)?,
            h_c: Pinned::new(lrows * (8 + NC * 8))?, mp: Meta::new(mmax, 8)?, md: Meta::new(DROWS, 22)?, mm: Meta::new(16, 4 + DEEP)?, bufs, graphs: RefCell::new(HashMap::new()),
            use_graph: env_usize("FERRITE_GRAPH", 1) != 0, trace: RefCell::new(None), big_min: env_usize("GLIMMER_BIG", PF_MIN), test: 0, rs: b(131072)?, kprof: env_usize("GLIMMER_KPROF", 0) != 0, kms: Default::default(), w: RefCell::new(w), _tiles: tiles, tk, att: Att::load()? })
    }

    pub fn l1(&self, f: &Func, g: usize, b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> { self.l3(f, (g, 1, 1), b, a) }
    pub fn l3(&self, f: &Func, g: (usize, usize, usize), b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        unsafe { f.launch((g.0 as u32, g.1 as u32, g.2 as u32), (b, 1, 1), 0, self.s.s, a)?; } Ok(())
    }
    pub fn kp<F: FnOnce() -> R<()>>(&self, name: &'static str, f: F) -> R<()> {
        if !self.kprof { return f(); }
        self.s.sync()?; let t0 = std::time::Instant::now(); f()?; self.s.sync()?;
        let mut m = self.kms.borrow_mut(); let e = m.entry(name).or_insert((0.0, 0)); e.0 += t0.elapsed().as_secs_f64() * 1e3; e.1 += 1; Ok(())
    }
    pub fn head_mm(&self, x: u64, y: u64, n: usize) -> R<()> { self.tk.mm(&[(&self.head, y, true)], x, n, false, &self.s) }
    /// Free the head in its original order (the drafter copies rows of it before this).
    pub fn drop_originals(&mut self) { self.w.borrow_mut().drop_temp(); self.head.w = 0; self.head.ws = 0; }
    /// Parts of the keys per head in the attention of longer prompt passes and of the drafter
    pub fn n_split(nblk: usize, nkv: usize) -> i32 { (96 / (nblk * nkv)).clamp(1, 48) as i32 }
    fn big(&self, m: usize) -> bool { m >= self.big_min }
    pub fn tm(&self, mats: &[(&Lin, u64, bool)], x: u64, m: usize) -> R<()> { self.tk.mm(mats, x, m, self.big(m), &self.s) }
    fn tr(&self, m: usize) -> R<()> { if let Some(t) = self.trace.borrow_mut().as_mut() { self.s.sync()?; t.push(self.r.download::<u16>(m * D)?); } Ok(()) }

    fn body(&self, m: usize, nblk: usize, mt: &Meta, tree: bool) -> R<()> {
        let (tok, pos, slot, blk) = (mt.col(0), mt.col(1), mt.col(2), mt.col(4));
        let (kn, cap, z) = (&self.kn, self.cap as i32, 0u64);
        let wide = self.big(m);
        let (x, r, y) = (self.x.ptr, self.r.ptr, self.y.ptr);
        self.kp("embed", || self.l1(&kn.embed, m, 256, &mut args![self.embed.w, self.embed.ws, self.embed.g, tok, 1i32, 1e-5f32, r]))?;
        if tree { self.kp("rope", || self.l1(&self.att.rope, m, 64, &mut args![pos, self.ifr.ptr, self.att.tab.ptr]))?; }
        let mut prev = (0u64, 0u64);             // y, its post norm
        // quality tests of prompt passes: 1 = MLP inputs in FP8, 2 = MLP inputs and weights, 3 = the same in all matrices, 4 = MLP inputs in NVFP4
        let test = if wide { self.test } else { 0 }; let (snap, rs1, rs2) = if test == 4 { (1i32, self.rs.ptr, self.rs.ptr + 65536) } else { (0, z, z) };
        let (rmlp, rall) = match test { 1 => (1, 0), 2 => (2, 0), 3 => (2, 2), _ => (0, 0) }; self.tk.round.set(rall);
        let new = wide && test == 0; let snap = if new { 2 } else { snap };           // the inputs of the matrices in blocks
        let dead = if tree { (self.act.ptr, self.ao.ptr) } else { (z, z) };     // inputs of down and o: done with once the next norm runs
        for (li, l) in self.layers.iter().enumerate() {
            self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![prev.0, if li > 0 { rs2 } else { z }, r, prev.1, 1e-8f32, l.n_in, 1e-5f32, 1i32, if new { 2i32 } else { 0 }, z, x, if li > 0 { dead.0 } else { z }, (I * 2) as i32]))?;
            if li > 0 { self.tr(m)?; self.tap(li - 1, m)?; }
            self.kp("gemm qkvg", || if new { self.tk.wide(&[(&l.q, self.q.ptr), (&l.k, self.k.ptr), (&l.v, self.v.ptr), (&l.g, self.g.ptr)], false, x, m, &self.s) } else { self.tm(&[(&l.q, self.q.ptr, false), (&l.k, self.k.ptr, false), (&l.v, self.v.ptr, false), (&l.g, self.g.ptr, false)], x, m) })?;
            // (short prompt passes: one count for all of them)
            let glob = li % 4 == 3; let ns = if tree { NS as i32 } else if nblk <= 8 { if glob { 24 } else { 8 } } else { Self::n_split(nblk, 2) };
            let (ifr, win, name) = if glob { (0u64, 0i32, "attn global") } else { (self.ifr.ptr, WIN as i32, "attn window") };
            if tree {
                let a = AttArgs { q: self.q.ptr, k: self.k.ptr, v: self.v.ptr, kc: self.kc[li].ptr, vc: self.vc[li].ptr, rpos: pos, blk, own: mt.col(5), path: mt.col(6), tab: self.att.tab.ptr, tmp: self.tmp.ptr, cap, win, rope: !glob as i32, qs: 3.87, used: if self.ahead.as_ref().map_or(false, |a| a.kv) { self.tk.count.get() } else { 0 }, dead: x, dn: (m * D * 2 / 128) as i32 };
                self.kp(name, || self.l3(&self.att.att, (2, nblk, NS), 256, &mut args![a]))?;
            } else {
                self.kp("prep", || self.l3(&kn.prep, (5, m, 1), 256, &mut args![self.q.ptr, self.k.ptr, self.v.ptr, 32i32, 2i32, z, z, 3.87f32, ifr, pos, slot, cap, self.kc[li].ptr, self.vc[li].ptr]))?;
                self.kp(name, || self.l3(if wide { &kn.attn_t16 } else { &kn.attn_t }, (2, nblk, ns as usize), if wide { 512 } else { 256 }, &mut args![self.q.ptr, self.kc[li].ptr, self.vc[li].ptr, pos, blk, 2i32, cap, win, self.tmp.ptr]))?;
            }
            self.kp("red", || self.l3(&kn.red, (4, m, 1), 256, &mut args![self.tmp.ptr, ns, 32i32, self.g.ptr, self.ao.ptr, if tree { self.q.ptr } else { 0 }, new as i32]))?;
            self.kp("gemm o", || if new { self.tk.wide(&[(&l.o, y)], false, self.ao.ptr, m, &self.s) } else { self.tm(&[(&l.o, y, false)], self.ao.ptr, m) })?;
            self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![y, z, r, l.n_pa, 1e-8f32, l.n_pf, 1e-5f32, 1i32, snap, rs1, x, dead.1, 8192i32]))?;
            self.tr(m)?;
            self.tk.round.set(rmlp);
            if new { self.kp("mlp", || self.tk.wide(&[(&l.gate, self.act.ptr), (&l.up, self.act.ptr)], true, x, m, &self.s))?; }
            else if self.big(m) {
                self.kp("gemm gate+up", || self.tm(&[(&l.gate, self.mg.ptr, false), (&l.up, self.mu.ptr, false)], x, m))?;
                self.kp("swiglu", || self.l1(&kn.swiglu, m, 1024, &mut args![self.mg.ptr, self.mu.ptr, rs1, snap, rs2, self.act.ptr]))?;
            } else { self.kp("mlp", || { for a in (0..m).step_by(TROWS) { self.tk.mlp(&l.gate, &l.up, x + (a * D * 2) as u64, self.act.ptr + (a * I * 2) as u64, (m - a).min(TROWS), &self.s)?; } Ok(()) })?; }
            if tree { self.tk.dead.set((x, m * D * 2 / 128)); } let d = self.kp("gemm down", || if new { self.tk.wide(&[(&l.down, y)], false, self.act.ptr, m, &self.s) } else { self.tm(&[(&l.down, y, false)], self.act.ptr, m) }); self.tk.dead.set((0, 0)); self.tk.round.set(rall); d?;
            prev = (y, l.n_po);
        }
        self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![prev.0, rs2, r, prev.1, 1e-8f32, self.norm, 1e-5f32, 0i32, 0i32, z, x, dead.0, (I * 2) as i32]))?;
        self.tr(m)
    }
    fn tap(&self, li: usize, m: usize) -> R<()> {
        if let Some(t) = TAPS.iter().position(|&x| x == li) {
            self.l3(&self.kn.copy, (D / 256, m, 1), 256, &mut args![self.r.ptr, D as i32, 0i32, 0u64, self.cat.ptr, (5 * D) as i32, (t * D) as i32, D as i32])?;
        }
        Ok(())
    }
    fn head_pass(&self, hx: u64, n: usize, temp: u64) -> R<()> {
        self.kp("gemm head", || self.head_mm(hx, self.logits.ptr, n))?;
        self.kp("cands", || self.l1(&self.kn.cands, n, 512, &mut args![self.logits.ptr, VOCAB as i32, 80i32, 0i32, NC as i32, MUL, CAP, temp, self.c_cnt.ptr, self.c_z.ptr, self.c_ids.ptr, self.c_val.ptr]))
    }
    /// replay (or capture, then replay) a sequence of launches
    pub fn graphed(&self, g: &RefCell<HashMap<(usize, usize, usize), Graph>>, key: (usize, usize, usize), f: impl Fn() -> R<()>) -> R<()> {
        if !self.use_graph || self.kprof || self.trace.borrow().is_some() { return f(); }
        if !g.borrow().contains_key(&key) {
            if g.borrow().len() >= 256 { self.s.sync()?; g.borrow_mut().clear(); }
            self.s.begin_capture()?; let r = f(); let gr = self.s.end_capture(); r?; g.borrow_mut().insert(key, gr?);
        }
        self.s.launch_graph(&g.borrow()[&key])?; Ok(())
    }

    /// Run `rows` (consecutive positions per slot). K/V are written at their positions; a caller that drops rows just reuses the positions.
    /// `heads`: rows that get logits and sampling candidates, with their temperatures. All rows = one graphed decode pass.
    pub fn forward(&self, rows: &[Row], heads: &[(usize, f32)]) -> R<()> {
        let (m, nh) = (rows.len(), heads.len());
        if m == 0 || m > self.mmax || nh > self.lrows { return Err(format!("glimmer: {m} rows, {nh} heads").into()); }
        if let Some(r) = rows.iter().find(|r| r.pos >= self.cap || r.slot >= self.nslot || r.tok as usize >= VOCAB) { return Err(format!("glimmer: bad row {r:?}").into()); }
        let blk = blocks(rows, if self.big(m) { 16 } else { 8 }); let nblk = blk.len() / 4;
        let col = |f: &dyn Fn(&Row) -> i32| rows.iter().map(f).collect::<Vec<i32>>();
        let (t, p, sl) = (col(&|r| r.tok as i32), col(&|r| r.pos as i32), col(&|r| r.slot as i32));
        let te: Vec<i32> = heads.iter().map(|h| (if h.1 > 0.0 { h.1 } else { 1.0 }).to_bits() as i32).collect();
        let all = nh == m && heads.iter().enumerate().all(|(i, h)| h.0 == i);
        if all && m <= DROWS {
            self.md.put(&[(0, &t), (1, &p), (2, &sl), (3, &te), (4, &blk)], &self.s)?;
            return self.graphed(&self.graphs, (m, nblk, 0), || { self.body(m, nblk, &self.md, false)?; self.head_pass(self.x.ptr, m, self.md.col(3)) });
        }
        self.mp.put(&[(0, &t), (1, &p), (2, &sl), (4, &blk)], &self.s)?;
        self.body(m, nblk, &self.mp, false)?;
        if nh > 0 {
            let ix: Vec<i32> = heads.iter().map(|h| h.0 as i32).collect();
            self.md.put(&[(0, &ix), (3, &te)], &self.s)?;
            self.l3(&self.kn.copy, (D / 256, nh, 1), 256, &mut args![self.x.ptr, D as i32, 0i32, self.md.col(0), self.hx.ptr, D as i32, 0i32, D as i32])?;
            self.head_pass(self.hx.ptr, nh, self.md.col(3))?;
        }
        Ok(())
    }
    /// Run draft trees, one per slot: every row gets logits and candidates. K/V of node n of a slot go to place base + 1 + n.
    pub fn forward_tree(&self, rows: &[TreeRow], temps: &[f32]) -> R<()> {
        let m = rows.len();
        if m == 0 || m > DROWS || temps.len() != m { return Err(format!("glimmer: {m} tree rows").into()); }
        if rows.iter().any(|r| r.base + 1 + TREE_NODES >= self.cap || r.slot >= self.nslot || r.node >= TREE_NODES as i32) { return Err("glimmer: bad tree row".into()); }
        let mut blk: Vec<i32> = vec![]; let mut i = 0;
        while i < m { let mut j = i + 1; while j < m && j - i < 8 && rows[j].slot == rows[i].slot { j += 1; } blk.extend([i as i32, (j - i) as i32, rows[i].slot as i32, rows[i].base as i32]); i = j; }
        let nblk = blk.len() / 4; if nblk * 4 > DROWS { return Err("glimmer: too many tree blocks".into()); }
        let col = |f: &dyn Fn(&TreeRow) -> i32| rows.iter().map(f).collect::<Vec<i32>>();
        let te: Vec<i32> = temps.iter().map(|&t| (if t > 0.0 { t } else { 1.0 }).to_bits() as i32).collect();
        let paths: Vec<i32> = rows.iter().flat_map(|r| r.path.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
        let own: Vec<i32> = blk.chunks_exact(4).flat_map(|b| { let a = rows.iter().position(|r| r.slot == b[2] as usize).unwrap(); [a as i32, rows.iter().filter(|r| r.slot == b[2] as usize).count() as i32] }).collect();
        self.md.put(&[(0, &col(&|r| r.tok as i32)), (1, &col(&|r| r.pos as i32)), (2, &col(&|r| r.slot as i32)), (3, &te), (4, &blk), (5, &own), (6, &paths)], &self.s)?;
        let a = self.ahead.as_ref().filter(|_| m <= AROWS); if let Some(a) = a { let mut at: Vec<(usize, usize)> = vec![]; for r in rows { if !at.iter().any(|x| x.0 == r.slot) { at.push((r.slot, r.base)); } } a.go(&at)?; }
        self.graphed(&self.graphs, (m, nblk, 2), || { self.tk.count.set(a.map_or(0, |a| a.counter())); let r = self.body(m, nblk, &self.md, true).and_then(|_| self.head_pass(self.x.ptr, m, self.md.col(3))); self.tk.count.set(0); r })
    }
    /// After a tree pass: make the accepted nodes' K/V consecutive. (slot, base, nodes from the root down) per slot.
    pub fn compact(&self, v: &[(usize, usize, Vec<i32>)]) -> R<()> {
        let v: Vec<_> = v.iter().filter(|x| x.2.iter().enumerate().any(|(i, &n)| i as i32 != n)).collect(); if v.is_empty() { return Ok(()); }
        let e: Vec<i32> = v.iter().flat_map(|x| [x.0 as i32, x.1 as i32 + 1, x.2.len() as i32, 0]).collect();
        let mut src = vec![0i32; v.len() * DEEP]; for (i, x) in v.iter().enumerate() { src[i * DEEP..i * DEEP + x.2.len()].copy_from_slice(&x.2); }
        self.mm.put(&[(0, &e), (4, &src)], &self.s)?;
        self.l3(&self.kn.compact, (NL * 4, v.len(), 1), 1024, &mut args![self.bufs.ptr, self.mm.col(0), self.mm.col(4), self.cap as i32, 2i32])
    }
    /// Copy the K/V of positions 0..n from one slot to another.
    pub fn copy_prefix(&self, from: usize, to: usize, n: usize) -> R<()> {
        for c in self.kc.iter().chain(&self.vc) { cuda::copy_d2d(c.ptr + (to * self.cap * 512) as u64, c.ptr + (from * self.cap * 512) as u64, n * 512, &self.s)?; }
        Ok(())
    }
    /// After a prompt pass: (loss, top-1 hit) of rows a.. against `next`, a slice of at most DROWS tokens
    pub fn pass_loss(&self, a: usize, next: &[u32]) -> R<Vec<(f64, bool)>> {
        let n = next.len(); let ix: Vec<i32> = (a..a + n).map(|i| i as i32).collect();
        self.md.put(&[(0, &ix), (3, &vec![1f32.to_bits() as i32; n])], &self.s)?;
        self.l3(&self.kn.copy, (D / 256, n, 1), 256, &mut args![self.x.ptr, D as i32, 0i32, self.md.col(0), self.hx.ptr, D as i32, 0i32, D as i32])?;
        self.head_pass(self.hx.ptr, n, self.md.col(3))?;
        let mut o = vec![];
        for (r, c) in self.cands(n)?.iter().enumerate() {
            let t = next[r]; let x = match c.c.iter().find(|x| x.0 == t) { Some(x) => x.1, None => self.logits.download_at::<f32>(r * VOCAB + t as usize, 1)?[0] };
            o.push((-((soft(x) - soft(c.c[0].1)) as f64) + (c.z as f64).ln(), c.c[0].0 == t));
        }
        Ok(o)
    }
    pub fn full_row(&self, r: usize) -> R<Vec<f32>> { self.s.sync()?; Ok(self.logits.download_at::<f32>(r * VOCAB, VOCAB)?) }
    /// The first `n` head rows' candidates (waits for the pass).
    pub fn cands(&self, n: usize) -> R<Vec<Cands>> {
        let p = self.h_c.ptr; let o = [0, n * 4, n * 8, n * 8 + n * NC * 4];
        unsafe {
            for (b, (off, len)) in [(&self.c_cnt, (o[0], n * 4)), (&self.c_z, (o[1], n * 4)), (&self.c_ids, (o[2], n * NC * 4)), (&self.c_val, (o[3], n * NC * 4))] { cuda::dtoh_async(p.add(off), b.ptr, len, &self.s)?; }
        }
        self.s.sync()?;
        let mut out = vec![];
        for r in 0..n {
            let (cnt, z) = unsafe { (*(p.add(r * 4) as *const i32), *(p.add(o[1] + r * 4) as *const f32)) };
            let full = cnt as usize > NC;
            let mut c: Vec<(u32, f32)> = if full { self.logits.download_at::<f32>(r * VOCAB, VOCAB)?.into_iter().enumerate().map(|(i, v)| (i as u32, v)).collect() } else {
                (0..cnt as usize).map(|i| unsafe { (*(p.add(o[2] + (r * NC + i) * 4) as *const u32), *(p.add(o[3] + (r * NC + i) * 4) as *const f32)) }).collect() };
            if c.is_empty() || !z.is_finite() { return Err("glimmer: non-finite logits".into()); }
            c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            out.push(Cands { c, z, full });
        }
        Ok(out)
    }
}

/// `glimmer-exact <model> <ids> [context]`: a row of a draft tree must give the same bits as plain decoding of its path, whatever shares the pass.
/// Random trees over 1..4 slots of different lengths; every fifth row's logits against one-row passes.
pub fn cli_exact(dir: &str, ids: &str, ctx: usize) -> R<()> {
    let _d = crate::cuda::Device::open(0)?; let all = read_ids(ids)?; let g = Glimmer::load(dir, 4, 8192, 1024)?;
    let ctx = ctx.min(all.len() - 200); let mut seed = 12345u64; let mut rnd = |n: usize| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) as usize) % n };
    let mut a = 0; while a < ctx { let e = (a + 1024).min(ctx); g.forward(&(a..e).map(|p| Row { slot: 0, tok: all[p], pos: p }).collect::<Vec<_>>(), &[])?; a = e; }
    for s in 1..4 { g.copy_prefix(0, s, ctx)?; } g.s.sync()?;
    let hash = |m: usize| -> R<Vec<u64>> { g.s.sync()?; let l = g.logits.download::<u32>(m * VOCAB)?; Ok(l.chunks_exact(VOCAB).map(|r| r.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))).collect()) };
    let (mut seen, mut bad) = (0, 0);
    for t in 0..8 {
        let ns = 1 + t % 4; let base: Vec<usize> = (0..ns).map(|s| ctx - [0, 37, 500, 1311][s] % ctx.max(1)).collect();
        let mut rows: Vec<TreeRow> = vec![]; let per = [63, 40, 24, 20][ns - 1];
        for s in 0..ns { let a = rows.len(); rows.push(TreeRow { slot: s, tok: all[base[s]], pos: base[s], base: base[s], node: -1, path: [255; DEEP] });
            for k in 0..rnd(per) + 1 { let up = if rnd(3) > 0 { rows.len() - 1 } else { a + rnd(rows.len() - a) }; let mut r = rows[up]; let d = r.pos - r.base; r.path[d] = k as u8; r.node = k as i32; r.pos += 1; r.tok = if rnd(2) == 0 { all[base[s] + 1 + d] } else { rnd(150000) as u32 }; rows.push(r); } }
        let m = rows.len(); let te = vec![1.0f32; m];
        g.forward_tree(&rows, &te)?; let new = hash(m)?;
        for i in (0..m).filter(|i| i % 5 == t % 5 || *i == m - 1) { let r = rows[i]; let sl = r.slot; let root = rows.iter().position(|x| x.slot == sl).unwrap();
            let mut toks = vec![rows[root].tok]; toks.extend(r.path[..r.pos - r.base].iter().map(|&k| rows[root + 1 + k as usize].tok));
            for (j, &tk) in toks.iter().enumerate() { let p = r.base + j; g.forward_tree(&[TreeRow { slot: sl, tok: tk, pos: p, base: p, node: -1, path: [255; DEEP] }], &[1.0])?; }
            seen += 1; if hash(1)?[0] != new[i] { bad += 1; let one = g.logits.download::<f32>(VOCAB)?; g.forward_tree(&rows, &te)?; g.s.sync()?; let all = g.logits.download_at::<f32>(i * VOCAB, VOCAB)?;
                let (n, mx) = one.iter().zip(&all).fold((0, 0f32), |(n, mx), (a, b)| ((n + (a != b) as usize), mx.max((a - b).abs()))); println!("  row {i} of {m} (slot {sl}, node {}, depth {}, position {}): {n} logits differ, at most {mx}", r.node, r.pos - r.base, r.pos); } }
        println!("tree {t:2}: {ns} slots, {m} rows, deepest {}: {bad} of {seen} rows differ from plain decoding so far", rows.iter().map(|r| r.pos - r.base).max().unwrap());
    }
    if bad > 0 { return Err("tree rows differ from plain decoding".into()); } Ok(())
}
/// `glimmer-ref <model> <ref.npz.bin dir>`: compare with the NumPy reference, prefill and step by step.
pub fn cli_ref(dir: &str, refdir: &str) -> R<()> {
    let _d = cuda::Device::open(0)?;
    let ids: Vec<u32> = std::fs::read_to_string(format!("{refdir}/ids.txt"))?.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let rd = |n: &str| -> R<Vec<f32>> { Ok(std::fs::read(format!("{refdir}/{n}.f32"))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()) };
    let n = ids.len();
    let g = Glimmer::load(dir, 2, 8192, 1024)?;
    let bf = |v: &[u16]| v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect::<Vec<f32>>();
    let rel = |a: &[f32], b: &[f32]| { let (mut e, mut t) = (0f64, 0f64); for (x, y) in a.iter().zip(b) { e += ((x - y) as f64).powi(2); t += (*y as f64).powi(2); } (e / t).sqrt() };
    let rows: Vec<Row> = ids.iter().enumerate().map(|(i, &t)| Row { slot: 0, tok: t, pos: i }).collect();
    let heads: Vec<(usize, f32)> = (0..n.min(DROWS)).map(|i| (n - n.min(DROWS) + i, 1.0)).collect();
    let nh = heads.len();
    *g.trace.borrow_mut() = Some(vec![]);
    g.forward(&rows, &heads)?;
    let tr = g.trace.borrow_mut().take().unwrap();
    for li in 0..NL { if li < 4 || li % 8 == 7 || li == 51 {
        println!("layer {li:2}: attn residual err {:.5}, out err {:.5}", rel(&bf(&tr[2 * li]), &rd(&format!("attn{li}"))?), rel(&bf(&tr[2 * li + 1]), &rd(&format!("l{li}"))?)); } }
    let rl = rd("logits")?;
    let cmp = |name: &str, lg: &[f32], first: usize| {
        let k = lg.len() / VOCAB; let (mut top, mut kl, mut mx) = (0, 0f64, 0f64);
        let sm = |v: &[f32]| { let m = v.iter().cloned().fold(f32::MIN, f32::max); let e: Vec<f64> = v.iter().map(|x| ((x - m) as f64).exp()).collect(); let t: f64 = e.iter().sum(); e.into_iter().map(|x| x / t).collect::<Vec<f64>>() };
        for i in 0..k {
            let a: Vec<f32> = lg[i * VOCAB..(i + 1) * VOCAB].iter().map(|&x| soft(x)).collect(); let b = &rl[(first + i) * VOCAB..(first + i + 1) * VOCAB];
            let am = |v: &[f32]| (0..VOCAB).max_by(|&x, &y| v[x].total_cmp(&v[y])).unwrap(); top += (am(&a) == am(b)) as usize;
            let (p, q) = (sm(b), sm(&a)); let d: f64 = p.iter().zip(&q).map(|(p, q)| if *p > 0.0 { p * (p / q.max(1e-300)).ln() } else { 0.0 }).sum(); kl += d; mx = mx.max(d);
        }
        println!("{name}: top-1 {top}/{k}, KL mean {:.2e} max {mx:.2e}", kl / k as f64);
    };
    let full = g.logits.download::<f32>(nh * VOCAB)?;
    cmp("prefill", &full, n - nh);
    for &w in &[1usize, 5, 16] {
        let mut got = vec![0f32; 0]; let mut i = 0;
        while i < n { let e = (i + w).min(n); let rr: Vec<Row> = (i..e).map(|p| Row { slot: 1, tok: ids[p], pos: p }).collect(); let h: Vec<_> = (0..e - i).map(|k| (k, 1.0)).collect(); g.forward(&rr, &h)?; let c = g.cands(e - i)?;
            let l = g.logits.download::<f32>((e - i) * VOCAB)?;
            for (k, c) in c.iter().enumerate() { let row = &l[k * VOCAB..(k + 1) * VOCAB]; let mut o: Vec<usize> = (0..VOCAB).collect(); o.select_nth_unstable_by(79, |&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b))); o.truncate(80); o.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                let mx = soft(row[o[0]]); let z: f64 = row.iter().map(|&x| ((soft(x) - mx) as f64).exp()).sum();
                if (0..80).any(|j| if j < c.c.len() { c.c[j].0 != o[j] as u32 } else { row[o[0]] - row[o[j]] < 127.0 }) || ((c.z as f64 - z) / z).abs() > 1e-3 { println!("  candidates differ at {} (z {} vs {z}, n {})", i + k, c.z, c.c.len()); } }
            got.extend(l); i = e; }
        cmp(&format!("steps of {w}"), &got[(n - nh) * VOCAB..], n - nh);
    }
    Ok(())
}

/// `glimmer-pass <model> <rows,rows,..> [context] [kernels]`: time of one decode pass by row count; `kernels`: also kernel by kernel, each waited for
pub fn cli_pass(dir: &str, ms: &str, ctx: usize, prof: bool) -> R<()> {
    let _d = cuda::Device::open(0)?; let mut g = Glimmer::load(dir, 1, (ctx + 256).max(4096), 1024)?; let tok = |i: usize| (i * 7919 % 199000) as u32;
    let mut p = 0; while p < ctx { let n = (ctx - p).min(1024); let rows: Vec<Row> = (0..n).map(|i| Row { slot: 0, tok: tok(p + i), pos: p + i }).collect(); g.forward(&rows, &[])?; g.s.sync()?; p += n; }
    for m in ms.split(',').map(|x| x.parse::<usize>().unwrap()) {
        // a chain of up to 16 tokens and its alternatives at the end
        let tr: Vec<TreeRow> = (0..m).map(|i| { let d = i.min(16); let mut path = [255u8; DEEP]; for j in 0..d { path[j] = (d - 1 - j) as u8; } TreeRow { slot: 0, tok: tok(i + 5), pos: ctx + d, base: ctx, node: i as i32 - 1, path } }).collect(); let te = vec![1.0; m];
        let mut t = vec![]; for i in 0..23 { g.s.sync()?; let t0 = std::time::Instant::now(); g.forward_tree(&tr, &te)?; g.s.sync()?; if i > 1 { t.push(t0.elapsed().as_secs_f64() * 1e3); } } t.sort_by(|a, b| a.total_cmp(b)); println!("rows {m:3}: {:6.2} ms", t[10]);
        if prof { g.kprof = true; g.kms.borrow_mut().clear(); for _ in 0..5 { g.forward_tree(&tr, &te)?; g.s.sync()?; } g.kprof = false;
            let mut v: Vec<_> = g.kms.borrow().iter().map(|(k, x)| (*k, x.0 / 5.0, x.1 / 5)).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1)); for (k, x, c) in v { println!("    {k:14} {x:7.2} ms  x{c}  {:6.1} us each", x * 1e3 / c as f64); } }
    }
    Ok(())
}
/// `glimmer-gemm <model> <rows,..>`: read rate (GB/s of weights) of each kind of matrix launch in decode passes, over all layers so that nothing is in the cache
pub fn cli_gemm(dir: &str, ms: &str) -> R<()> {
    let _d = cuda::Device::open(0)?; let g = Glimmer::load(dir, 1, 4096, 1024)?;
    let ones: Vec<u16> = (0..TROWS * I).map(|i| half_bits(((i * 37 % 101) as f32 - 50.0) / 50.0)).collect(); g.act.upload(&ones)?; let x = g.act.ptr; let by = |l: &Lin| { let (r, c, b) = unit(l); (l.n * l.k) as f64 / (r * c) as f64 * b as f64 };
    for m in ms.split(',').map(|x| x.parse::<usize>().unwrap()) { let mut o = format!("rows {m:2}:");
        for name in ["qkvg", "o", "gate+up", "down", "head"] { let mut best = f64::MAX; let mut b = 0.0;
            for _ in 0..4 { g.s.sync()?; b = 0.0; let t0 = std::time::Instant::now();
                for l in &g.layers { match name {
                    "qkvg" => { g.tm(&[(&l.q, g.q.ptr, false), (&l.k, g.k.ptr, false), (&l.v, g.v.ptr, false), (&l.g, g.g.ptr, false)], x, m)?; b += by(&l.q) + by(&l.k) + by(&l.v) + by(&l.g); }
                    "o" => { g.tm(&[(&l.o, g.y.ptr, false)], x, m)?; b += by(&l.o); }
                    "gate+up" => { g.tk.mlp(&l.gate, &l.up, x, g.mg.ptr, m, &g.s)?; b += by(&l.up); }
                    "down" => { g.tm(&[(&l.down, g.y.ptr, false)], x, m)?; b += by(&l.down); }
                    _ => { if b > 4e9 { break; } g.head_mm(x, g.logits.ptr, m)?; b += by(&g.head); } } }
                g.s.sync()?; best = best.min(t0.elapsed().as_secs_f64()); }
            o += &format!("  {name} {:.0} ({:.1} ms)", b / best / 1e9, best * 1e3); }
        println!("{o}"); }
    Ok(())
}
fn half_bits(x: f32) -> u16 { (x.to_bits() >> 16) as u16 }

fn read_ids(p: &str) -> R<Vec<u32>> { Ok(std::fs::read_to_string(p)?.split_whitespace().map(|x| x.parse().unwrap()).collect()) }

/// `glimmer-pfbench <model> <ids> <rows per pass> <prompt lengths,..>`: prompt speed without the drafter (the ids repeat if too short)
pub fn cli_pfbench(dir: &str, ids: &str, mmax: usize, lens: &[usize]) -> R<()> {
    let _d = cuda::Device::open(0)?; let ids = read_ids(ids)?;
    let g = Glimmer::load(dir, 1, lens.iter().max().unwrap() + 64, mmax)?;
    for (k, &n) in std::iter::once(&512).chain(lens).enumerate() {
        g.kms.borrow_mut().clear(); let t0 = std::time::Instant::now(); let mut p = 0;
        while p < n { let e = (p + mmax).min(n); let rows: Vec<Row> = (p..e).map(|i| Row { slot: 0, tok: ids[i % ids.len()], pos: i }).collect(); g.forward(&rows, &if e == n { vec![(e - p - 1, 1.0)] } else { vec![] })?; g.s.sync()?; p = e; }
        if k == 0 { continue; }                                         // the first run warms up
        let ms = t0.elapsed().as_secs_f64() * 1e3; println!("prompt {n:6} tokens, {mmax} rows per pass: {ms:9.1} ms = {:.0} tok/s", n as f64 * 1e3 / ms);
        let mut v: Vec<_> = g.kms.borrow().iter().map(|(k, x)| (*k, x.0, x.1)).collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, x, c) in v { println!("    {k:14} {x:9.1} ms  x{c}"); }
    }
    Ok(())
}
/// `glimmer-pfcheck <model> <ids> <least:rows,..> [tokens]`: loss, K/V hash and speed of prompt passes of so many rows, where passes of at least `least` rows run on the
/// prompt kernels; differences are paired with the first
pub fn cli_pfcheck(dir: &str, ids: &str, sets: &str, tokens: usize) -> R<()> {
    let _d = cuda::Device::open(0)?; let mut ids = read_ids(ids)?; ids.truncate(tokens); let n = ids.len();
    let sets: Vec<(usize, usize, usize)> = sets.split(',').map(|x| { let v: Vec<usize> = x.split(':').map(|y| y.parse().unwrap()).collect(); (v[0], v[1], v.get(2).copied().unwrap_or(0)) }).collect();
    let mut g = Glimmer::load(dir, 1, n + 64, sets.iter().map(|x| x.1).max().unwrap())?; let mut base: Option<Vec<(f64, bool)>> = None;
    for (least, rows, test) in sets {
        g.big_min = least; g.test = test; let (mut o, mut t, mut p): (Vec<(f64, bool)>, f64, usize) = (vec![], 0.0, 0);
        while p < n { let e = (p + rows).min(n); let r: Vec<Row> = (p..e).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect();
            g.s.sync()?; let t0 = std::time::Instant::now(); g.forward(&r, &[])?; g.s.sync()?; t += t0.elapsed().as_secs_f64();
            let last = e.min(n - 1); let mut a = p; while a < last { let b = (a + DROWS).min(last); o.extend(g.pass_loss(a - p, &ids[a + 1..b + 1])?); a = b; } p = e; }
        let mut h = 0xcbf29ce484222325u64; for c in g.kc.iter().chain(&g.vc) { for x in c.download_at::<u64>(0, n * 64)? { h = (h ^ x).wrapping_mul(0x100000001b3); } }
        let m = |v: &[(f64, bool)]| (v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64, 100.0 * v.iter().filter(|x| x.1).count() as f64 / v.len() as f64);
        let (l, top) = m(&o); print!("from {least:4} rows {rows:4} test {test}: loss {l:.5}  top-1 {top:.2}%  K/V {h:016x}  {:.0} tok/s", n as f64 / t);
        match &base { None => { println!(); base = Some(o); }
            Some(b) => { let d: Vec<f64> = o.iter().zip(b).map(|(x, y)| x.0 - y.0).collect(); let mu = d.iter().sum::<f64>() / d.len() as f64; let se = (d.iter().map(|x| (x - mu).powi(2)).sum::<f64>()).sqrt() / d.len() as f64;
                println!("  | vs first {mu:+.5} +- {se:.5}"); } }
    }
    Ok(())
}

/// `glimmer-pfexact <model> <ids>`: error of the decode and the prompt matrix kernels against f64 products of the checkpoint's own numbers, on real activations
pub fn cli_pfexact(dir: &str, ids: &str) -> R<()> {
    let _d = cuda::Device::open(0)?; let ids = read_ids(ids)?; let m = 1024; let g = Glimmer::load(dir, 1, 4096, m)?; let v = View::open(Path::new(dir))?;
    let f = |x: u16| f32::from_bits((x as u32) << 16) as f64; const V: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]; let mut tot = [[0f64; 2]; 2];           // [kernel][signed relative error, squared relative error]
    let rows: Vec<Row> = (0..m).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect(); g.forward(&rows, &[])?; g.s.sync()?;     // buffers now hold the last layer's activations
    for li in [0usize, 9, 21, 33, 45, 51] { for name in ["up", "down"] {
        let (lin, x) = if name == "up" { (g.layers[li].up, g.x.ptr) } else { (g.layers[li].down, g.act.ptr) }; let (n, k) = (lin.n, lin.k); let xb = DBuf::new(m * k * 2)?; cuda::copy_d2d(xb.ptr, x, m * k * 2, &g.s)?; g.s.sync()?; let xh = xb.download::<u16>(m * k)?;
        let p = format!("model.language_model.layers.{li}.mlp.{name}_proj"); let get = |x: &str| v.bytes(&format!("{p}.{x}")).ok_or(format!("missing {p}.{x}")); let (w, sc) = (get("weight")?, get("weight_scale")?); let nr = 32;
        let mut r = vec![0f64; 32 * nr]; for t in 0..32 { for j in 0..nr { let mut a = 0.0; for c in 0..k { let q = (w[j * k / 2 + c / 2] >> ((c & 1) * 4)) & 15; let v = V[(q & 7) as usize] * if q & 8 != 0 { -1.0 } else { 1.0 }; a += v * crate::glimmer_look::e4m3(sc[j * k / 16 + c / 16] as usize) as f64 * f(xh[t * 31 * k + c]); } r[t * nr + j] = a * lin.g as f64; } }
        let mut o = format!("layer {li:2} {name:4}"); let y = DBuf::new(m * I * 2)?;
        for big in [false, true] {
            // the decode kernel of an MLP input gives silu(gate) * up: `up` as a gate and up pair is only checked on the prompt kernel
            if !big && name == "up" { continue; } g.tk.mm(&[(&lin, y.ptr, false)], xb.ptr, m, big, &g.s)?; g.s.sync()?; let yh = y.download::<u16>(m * n)?; let (mut e, mut e2, mut ss) = (0.0, 0.0, 0.0);
            for t in 0..32 { for j in 0..nr { let (a, b) = (f(yh[t * 31 * n + j]), r[t * nr + j]); e += (a - b) * b.signum(); e2 += (a - b) * (a - b); ss += b * b; } }
            tot[big as usize][0] += 1.0; tot[big as usize][1] += e2 / ss; o += &format!("   {}: relative error {:.3e}, bias {:+.1e}", if big { "prompt" } else { "decode" }, (e2 / ss).sqrt(), e / ss.sqrt() / 32.0); }
        println!("{o}");
    } }
    println!("all: decode {:.4e}   prompt {:.4e}   (bf16 output rounding alone is about 2.1e-3)", (tot[0][1] / tot[0][0]).sqrt(), (tot[1][1] / tot[1][0]).sqrt());
    Ok(())
}
/// `glimmer-gemm8 <model> [rows]`: speed of the prompt matrices of the MLP: today's kernel (real weights) against the engine's FP8 and NVFP4 prompt kernels (stand-in codes: speed only)
pub fn cli_gemm8(dir: &str, m: usize) -> R<()> {
    #[repr(C)] #[derive(Clone, Copy, Default)] struct GMat { w: u64, s: u64, y: u64, ws2: f32, n: i32, ldy: i32, b0: i32 } #[repr(C)] #[derive(Clone, Copy)] struct GArgs { m: [GMat; 4], nmat: i32, pad: i32 }
    let _d = cuda::Device::open(0)?; let g = Glimmer::load(dir, 1, 4096, m)?; let md = Module::load(cuda::cubin("gemmx"))?;
    let act: Vec<u16> = (0..m * I).map(|i| half_bits(((i * 37 % 101) as f32 - 50.0) / 50.0)).collect(); g.act.upload(&act)?; g.x.upload(&act[..m * D])?;
    let time = |name: &str, gf: f64, f: &dyn Fn() -> R<()>| -> R<f64> { let mut t = vec![]; for _ in 0..12 { g.s.sync()?; let t0 = std::time::Instant::now(); for _ in 0..4 { f()?; } g.s.sync()?; t.push(t0.elapsed().as_secs_f64() / 4.0); } t.sort_by(|a, b| a.total_cmp(b)); println!("{name:44} {:7.3} ms  {:5.0} TFLOPS", t[6] * 1e3, gf / t[6] / 1e12); Ok(t[6]) };
    let fl = |n: usize, k: usize| 2.0 * (n * k * m) as f64; let (nl, l) = (Cell::new(0usize), &g.layers); let next = || { nl.set((nl.get() + 1) % NL); &l[nl.get()] };
    time("now: gate + up (one kernel each)", 2.0 * fl(I, D), &|| { let l = next(); g.tk.mm(&[(&l.gate, g.mg.ptr, false), (&l.up, g.mu.ptr, false)], g.x.ptr, m, true, &g.s) })?;
    time("now: down", fl(D, I), &|| { let l = next(); g.tk.mm(&[(&l.down, g.y.ptr, false)], g.act.ptr, m, true, &g.s) })?;
    let mt = Module::load_wide(cuda::cubin("glimmer_t32"))?;
    println!("down matrices with byte scales: {} of {NL}", l.iter().filter(|x| x.down.lo < 0).count());
    for (a, what) in [(1, "no copies"), (2, "no decoding"), (3, "neither"), (4, "one barrier"), (5, "one barrier, no copies"), (6, "one barrier, no decoding"), (7, "one barrier, neither"), (8, "no activation copies"), (16, "no weight copies"), (32, "copies from the same place")] { let f = mt.func(&format!("gl_t32_prompt_a{a}"))?; f.set_max_dyn_smem(PSM)?;
        time(&format!("down, {what}"), fl(D, I), &|| { let l = loop { let l = &next().down; if l.lo < 0 { break l; } }; unsafe { f.launch((m.div_ceil(128) as u32, l.n.div_ceil(128) as u32, 1), (256, 1, 1), PSM as u32, g.s.s, &mut args![l.t, l.rb as i32, l.t0 as i32, l.lo, l.g, g.act.ptr, g.y.ptr, l.n as i32, l.k as i32, m as i32])?; } Ok(()) })?; }
    time("wide: gate, up and silu(gate) * up", 2.0 * fl(I, D), &|| { let l = next(); g.tk.wide(&[(&l.gate, g.mg.ptr), (&l.up, g.mg.ptr)], true, g.x.ptr, m, &g.s) })?;
    time("wide: down", fl(D, I), &|| { let l = next(); g.tk.wide(&[(&l.down, g.y.ptr)], false, g.act.ptr, m, &g.s) })?;
    let qn = l[0].q.n * 2 + l[0].k.n * 2; time("now: q, k, v, g", fl(qn, D), &|| { let l = next(); g.tk.mm(&[(&l.q, g.q.ptr, false), (&l.k, g.k.ptr, false), (&l.v, g.v.ptr, false), (&l.g, g.g.ptr, false)], g.x.ptr, m, true, &g.s) })?;
    time("wide: q, k, v, g", fl(qn, D), &|| { let l = next(); g.tk.wide(&[(&l.q, g.q.ptr), (&l.k, g.k.ptr), (&l.v, g.v.ptr), (&l.g, g.g.ptr)], false, g.x.ptr, m, &g.s) })?;
    if env_usize("GLIMMER_GEMM8", 0) == 0 { return Ok(()); }
    let fill = |bytes: usize, v: &[u8]| -> R<DBuf> { let b = DBuf::new(bytes)?; let c: Vec<u8> = (0..bytes).map(|i| v[(i * 7 + i / 131) % v.len()]).collect(); b.upload(&c)?; Ok(b) };
    let (xq, xs) = (DBuf::new(m * I)?, DBuf::new(m * I / 16)?); let pack = md.func("gx_pack_mx8")?;
    for (k, x) in [(D, g.x.ptr), (I, g.act.ptr)] { time(&format!("FP8: inputs, {k} columns"), 0.0, &|| unsafe { Ok(pack.launch(((m * k / 32 + 255) as u32 / 256, 1, 1), (256, 1, 1), 0, g.s.s, &mut args![x, k as i32, k as i32, m as i32, xq.ptr, xs.ptr])?) })?; }
    for fmt in [3usize, 1] { let (w8, s8) = if fmt == 3 { (fill(2 * I * D, &[0x38, 0xb4, 0x2a, 0x31, 0xbc])?, fill(2 * I * D / 32, &[127, 126, 128])?) } else { (fill(I * D, &[0x12, 0xa3, 0x71, 0x29])?, fill(2 * I * D / 16, &[0x38, 0x3a, 0x35])?) };
        if fmt == 1 { let q = fill(m * I / 2, &[0x12, 0xa3, 0x71, 0x29])?; cuda::copy_d2d(xq.ptr, q.ptr, m * I / 2, &g.s)?; let q = fill(m * I / 16, &[0x38, 0x3a, 0x35])?; cuda::copy_d2d(xs.ptr, q.ptr, m * I / 16, &g.s)?; g.s.sync()?; }
        for (nr, nt, ct, wt) in [(4usize, 2usize, 8usize, 2usize), (8, 2, 8, 1)] { let f = md.func(&format!("gx_dense_f{fmt}_r{nr}_t{nt}_c{ct}_w{wt}_s2"))?; let (tn, tm) = (16 * nr * wt, 8 * ct * nt); let sm = (2 * ((tn + tm) * 144 + (tn + tm) * if fmt == 3 { 4 } else { 16 })).max(tm * tn * 4); f.set_max_dyn_smem(sm as i32)?;
            let go = |mats: &[(usize, u64, usize)], k: usize| -> R<()> { let mut a = GArgs { m: [GMat::default(); 4], nmat: mats.len() as i32, pad: 0 }; let mut b0 = 0; for (i, x) in mats.iter().enumerate() { let e = (x.2 * I * D) as u64; a.m[i] = GMat { w: w8.ptr + if fmt == 3 { e } else { e / 2 }, s: s8.ptr + e / if fmt == 3 { 32 } else { 16 }, y: x.1, ws2: 1.0, n: x.0 as i32, ldy: -(x.0 as i32), b0: b0 as i32 }; b0 += x.0.div_ceil(tn); }
                unsafe { f.launch((m.div_ceil(tm) as u32, b0 as u32, 1), ((32 * nr * nt) as u32, 1, 1), sm as u32, g.s.s, &mut args![a, xq.ptr, xs.ptr, k as i32, m as i32, 8i32 << 8])?; } Ok(()) };
            let n = if fmt == 3 { "FP8" } else { "NVFP4" }; time(&format!("{n}: gate + up, tiles {nr}x{nt}x{ct}x{wt}"), 2.0 * fl(I, D), &|| go(&[(I, g.mg.ptr, 0), (I, g.mu.ptr, 1)], D))?; time(&format!("{n}: down"), fl(D, I), &|| go(&[(D, g.y.ptr, 0)], I))?; } }
    Ok(())
}
