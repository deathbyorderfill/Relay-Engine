//! Muse Glimmer 1.5 30B (text) on the NVFP4 package: 52 dense layers, three of four with a 2048-token window, every fourth global without
//! positions; MLP W4A4 as trained, attention and head W4A16. The DFlash-2 drafter lives in glimmer_draft.rs.
use crate::args;
use crate::cuda::{self, DBuf, Func, Graph, Module, Pinned, Stream};
use crate::safetensors::View;
use crate::tc::{Tc, BF16_OUT, FP4};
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
/// GLIMMER_PF bits: the prompt kernels, for passes of at least PF_MIN rows (0 = the decode kernels)
pub const PF_GEMM: usize = 1;
pub const PF_ATT: usize = 2;
/// below this the 128-token tiles of the prompt kernels are too empty to pay off (measured crossover: 192-256 rows)
const PF_MIN: usize = 224;
const T4_SM: usize = 2 * 128 * (80 + 272);

pub fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
pub fn soft(x: f32) -> f32 { CAP * (x * MUL / CAP).tanh() }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row { pub slot: usize, pub tok: u32, pub pos: usize }

#[derive(Clone, Copy)]
pub struct Lin { pub fmt: usize, pub w: u64, pub ws: u64, pub g: f32, pub n: usize, pub k: usize }
impl Lin {
    pub fn fp4(v: &View, w: &Weights, name: &str) -> R<Lin> {
        let t = w.get(&format!("{name}.weight")).ok_or(format!("missing {name}.weight"))?;
        Ok(Lin { fmt: FP4, w: t.ptr, ws: w.ptr(&format!("{name}.weight_scale")), g: v.f32_scalar(&format!("{name}.weight_scale_2")).ok_or("no weight_scale_2")?,
                 n: t.info.shape[0], k: t.info.shape[1] * 2 })
    }
    /// (w, ws, g, n, y, ldy) with bf16 output, for Tc::multi
    pub fn to(&self, y: u64) -> (u64, u64, f32, usize, u64, usize) { (self.w, self.ws, self.g, self.n, y, self.n | BF16_OUT) }
}

/// Host -> device row lists at fixed device addresses (captured graphs read them), staged through a ring of pinned slots.
pub struct Meta { cap: usize, stride: usize, d: DBuf, h: Pinned, at: Cell<usize> }
impl Meta {
    /// `cols` columns of `cap` 4-byte words
    pub fn new(cap: usize, cols: usize) -> R<Meta> { let stride = (cap * cols * 4 + 255) & !255; Ok(Meta { cap, stride, d: DBuf::new(stride)?, h: Pinned::new(stride * RING)?, at: Cell::new(0) }) }
    /// arrays of 4-byte words, each at column i * cap (a 4-wide one may take the last four columns)
    pub fn put(&self, cols: &[(usize, &[i32])], s: &Stream) -> R<()> {
        let i = self.at.get(); self.at.set((i + 1) % RING);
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

pub struct K { _m: Module, pub embed: Func, pub add_norm: Func, pub swiglu: Func, pub prep: Func, pub attn_t: Func, attn_t16: Func, pub attn_d: Func, attn_tree: Func, compact: Func, pub red: Func, pub cands: Func, pub copy: Func, pub conv: Func, g4: [Func; 4], g4x: [Func; 4], g4_sum: Func, w4_check: Func, pub gather_fp4: Func }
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

pub struct Glimmer {
    pub dir: String,
    _w: Weights, pub kn: K, pub tc: Tc, pub s: Stream, layers: Vec<Layer>, pub embed: Lin, pub head: Lin, norm: u64, pub ifr: DBuf,
    kc: Vec<DBuf>, vc: Vec<DBuf>, pub cap: usize, pub mmax: usize, pub nslot: usize,
    pub skp: DBuf, x: DBuf, r: DBuf, y: DBuf, q: DBuf, k: DBuf, v: DBuf, g: DBuf, ao: DBuf, pub tmp: DBuf, mg: DBuf, mu: DBuf, act: DBuf, rs1: DBuf, rs2: DBuf,
    pub cat: DBuf, hx: DBuf, pub logits: DBuf, lrows: usize, c_cnt: DBuf, c_z: DBuf, c_ids: DBuf, c_val: DBuf, h_c: Pinned,
    mp: Meta, md: Meta, mm: Meta, bufs: DBuf, graphs: RefCell<HashMap<(usize, usize, usize), Graph>>, pub use_graph: bool, pub a4: bool, pub taps_on: bool,
    /// pick the small-M GEMM kernels by row count (measured with glimmer-pass / glimmer-gemm)
    pub auto_cls: bool,
    pub g4_min: usize, g4_xs: bool, g4_ks: (usize, usize),
    /// debug: residual after each half layer, host copies
    pub trace: RefCell<Option<Vec<Vec<u16>>>>,
    _mpf: Module, pf_gemm: Func, pub pf: usize,
    /// GLIMMER_KPROF=1: time of every kernel of a prompt pass on its own, by name
    kprof: bool, pub kms: RefCell<HashMap<&'static str, (f64, usize)>>,
}

pub const TREE_NODES: usize = 32;
/// One row of a tree pass: node -1 is the slot's pending token at position `base`, whose ancestors are the committed positions before it.
/// path[d] = the node this row has at position base + 1 + d, itself included; 255 = none.
#[derive(Clone, Copy, Debug)]
pub struct TreeRow { pub slot: usize, pub tok: u32, pub pos: usize, pub base: usize, pub node: i32, pub path: [u8; 16] }

/// Sampling candidates of one row: (id, raw logit) best first, and z = sum over the vocabulary of exp((f(x) - f(max)) / T).
/// `full` = the list is every token (the row overflowed the candidate buffer).
pub struct Cands { pub c: Vec<(u32, f32)>, pub z: f32, pub full: bool }

impl Glimmer {
    pub fn load(dir: &str, nslot: usize, ctx: usize, mmax: usize) -> R<Glimmer> {
        let cap = ctx.next_power_of_two().max(4096);
        let need = 17.0 + (nslot * cap * 1024 * NL) as f64 / (1u64 << 30) as f64 + 3.0;
        let avail = crate::mem_available_gib();
        if avail < need + 4.0 { return Err(format!("glimmer needs about {need:.0} GiB, only {avail:.0} GiB are free").into()); }
        let v = View::open(Path::new(dir))?;
        let w = Weights::load(&v, &|n| (n.starts_with("model.language_model.") || n.starts_with("lm_head.")) && !n.ends_with("input_scale"), true, true)?;
        let m = Module::load(cuda::cubin("glimmer"))?;
        let f = |n: &str| m.func(n);
        let kn = K { embed: f("gl_embed")?, add_norm: f("gl_add_norm")?, swiglu: f("gl_swiglu")?, prep: f("gl_attn_prep")?, attn_t: f("gl_attn_t8")?, attn_t16: f("gl_attn_t16")?, attn_d: f("gl_attn_d16")?, attn_tree: f("gl_attn_tree")?, compact: f("gl_compact")?,
                     red: f("gl_attn_red")?, cands: f("gl_cands")?, copy: f("gl_copy")?, conv: f("gl_conv")?, g4: [f("gl_g4_c1")?, f("gl_g4_c2")?, f("gl_g4_c3")?, f("gl_g4_c4")?], g4x: [f("gl_g4x_c1")?, f("gl_g4x_c2")?, f("gl_g4x_c3")?, f("gl_g4x_c4")?], g4_sum: f("gl_g4_sum")?, w4_check: f("gl_w4_check")?, gather_fp4: f("gl_gather_fp4")?, _m: m };
        let mpf = Module::load(cuda::cubin("glimmer_pf"))?;
        let pf_gemm = mpf.func("glp_gemm")?; pf_gemm.set_max_dyn_smem(T4_SM as i32)?;
        let p = "model.language_model.";
        let mut layers = vec![];
        for li in 0..NL {
            let l = format!("{p}layers.{li}.");
            let lin = |n: &str| Lin::fp4(&v, &w, &format!("{l}{n}"));
            let nw = |n: &str| w.ptr(&format!("{l}{n}.weight"));
            layers.push(Layer { n_in: nw("input_layernorm"), n_pa: nw("post_attention_layernorm"), n_pf: nw("pre_feedforward_layernorm"), n_po: nw("post_feedforward_layernorm"),
                q: lin("self_attn.q_proj")?, k: lin("self_attn.k_proj")?, v: lin("self_attn.v_proj")?, g: lin("self_attn.gate_proj")?, o: lin("self_attn.o_proj")?,
                gate: lin("mlp.gate_proj")?, up: lin("mlp.up_proj")?, down: lin("mlp.down_proj")? });
        }
        let (embed, head, norm) = (Lin::fp4(&v, &w, &format!("{p}embed_tokens"))?, Lin::fp4(&v, &w, "lm_head")?, w.ptr(&format!("{p}norm.weight")));
        let ifr = DBuf::from_slice(&(0..64).map(|i| (5e5f64).powf(-(i as f64) / 64.0) as f32).collect::<Vec<_>>())?;
        let (mut kc, mut vc) = (vec![], vec![]);
        for _ in 0..NL { for c in [&mut kc, &mut vc] { let b = DBuf::new(nslot * cap * 512)?; b.zero()?; c.push(b); } }
        let bufs = DBuf::from_slice(&kc.iter().chain(&vc).map(|c: &DBuf| c.ptr).collect::<Vec<u64>>())?;
        let b = |n: usize| DBuf::new(n);
        let lrows = DROWS;
        Ok(Glimmer { dir: dir.to_string(), tc: Tc::load()?, s: Stream::new()?, kn, layers, embed, head, norm, ifr, kc, vc, cap, mmax, nslot,
            skp: b(16 << 20)?, x: b(mmax * D * 2)?, r: b(mmax * D * 2)?, y: b(mmax * D * 2)?, q: b(mmax * 8192)?, k: b(mmax * 512)?, v: b(mmax * 512)?, g: b(mmax * 8192)?, ao: b(mmax * 8192)?,
            tmp: b((32 << 20).max(mmax * 32 * 528 * 2))?, mg: b(mmax * I * 2)?, mu: b(mmax * I * 2)?, act: b(mmax * I * 2)?, rs1: b(mmax * 4)?, rs2: b(mmax * 4)?, cat: b(mmax * D * 10)?,
            hx: b(lrows * D * 2)?, logits: b(lrows * VOCAB * 4)?, lrows, c_cnt: b(lrows * 4)?, c_z: b(lrows * 4)?, c_ids: b(lrows * NC * 4)?, c_val: b(lrows * NC * 4)?,
            h_c: Pinned::new(lrows * (8 + NC * 8))?, mp: Meta::new(mmax, 8)?, md: Meta::new(DROWS, 10)?, mm: Meta::new(16, 20)?, bufs, graphs: RefCell::new(HashMap::new()),
            use_graph: env_usize("FERRITE_GRAPH", 1) != 0, a4: env_usize("GLIMMER_A4", 0) != 0, taps_on: true, auto_cls: true, g4_min: env_usize("GLIMMER_G4_MIN", 1), g4_xs: env_usize("GLIMMER_G4_XS", 1) != 0, g4_ks: (env_usize("GLIMMER_G4_KSD", 3), env_usize("GLIMMER_G4_KSO", 2)), trace: RefCell::new(None), _mpf: mpf, pf_gemm, pf: env_usize("GLIMMER_PF", 0xFFFF), kprof: env_usize("GLIMMER_KPROF", 0) != 0, kms: Default::default(), _w: w })
    }

    pub fn l1(&self, f: &Func, g: usize, b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> { self.l3(f, (g, 1, 1), b, a) }
    pub fn l3(&self, f: &Func, g: (usize, usize, usize), b: u32, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        unsafe { f.launch((g.0 as u32, g.1 as u32, g.2 as u32), (b, 1, 1), 0, self.s.s, a)?; } Ok(())
    }
    fn kp<F: FnOnce() -> R<()>>(&self, name: &'static str, f: F) -> R<()> {
        if !self.kprof { return f(); }
        self.s.sync()?; let t0 = std::time::Instant::now(); f()?; self.s.sync()?;
        let mut m = self.kms.borrow_mut(); let e = m.entry(name).or_insert((0.0, 0)); e.0 += t0.elapsed().as_secs_f64() * 1e3; e.1 += 1; Ok(())
    }
    /// y = (ys *) x W^T for bf16 rows, bf16 out. a4 = the rows are already NVFP4-snapped (exact on the native 4-bit kernels)
    pub fn mm(&self, mats: &[(u64, u64, f32, usize, u64, usize)], x: u64, k: usize, m: usize, a4: bool) -> R<()> {
        if self.g4_ok(m, k) { return self.g4(&mats.iter().map(|q| (q.0, q.1, q.2, q.3, q.4, false)).collect::<Vec<_>>(), x, k, m); }
        if self.pf & PF_GEMM != 0 && m >= PF_MIN && !a4 {
            for &(w, ws, g, n, y, ldy) in mats {
                let (x_, ldy_) = (x, (ldy & !BF16_OUT) as i32);
                unsafe { self.pf_gemm.launch((((m + 127) / 128) as u32, ((n + 127) / 128) as u32, 1), (256, 1, 1), T4_SM as u32, self.s.s, &mut args![w, ws, g, x_, k as i32, y, ldy_, n as i32, k as i32, m as i32])?; }
            }
            return Ok(());
        }
        self.tc.gx.no_a4.set(!a4);
        let r = self.tc.multi(FP4, mats, x, k, k, m, 4 * self.mmax, self.skp.ptr, &self.s);
        self.tc.gx.no_a4.set(false); r
    }
    /// The decode-size NVFP4 kernel (gl_g4) takes passes of g4_min..=32 rows.
    pub fn g4_ok(&self, m: usize, k: usize) -> bool { m >= self.g4_min && m <= 32 && k % 128 == 0 }
    /// mats: (codes, scales, global scale, n, y [m][n], f32 output?)
    pub fn g4(&self, mats: &[(u64, u64, f32, usize, u64, bool)], x: u64, k: usize, m: usize) -> R<()> {
        #[repr(C)] #[derive(Clone, Copy, Default)] struct M { w: u64, s: u64, y: u64, g: f32, n: i32, b0: i32, f32_: i32 }
        #[repr(C)] #[derive(Clone, Copy)] struct A { m: [M; 4], nm: i32, ks: i32 }
        let rows = 64; let (mut a, mut b0) = (A { m: [M::default(); 4], nm: mats.len() as i32, ks: 1 }, 0);
        for (i, &(w, s, g, n, y, f)) in mats.iter().enumerate() { a.m[i] = M { w, s, y, g, n: n as i32, b0: b0 as i32, f32_: f as i32 }; b0 += (n + rows - 1) / rows; }
        let xs_min = env_usize("GLIMMER_G4_XSMIN", D);
        let f = if k >= xs_min && self.g4_xs { &self.kn.g4x[(m - 1) / 8] } else { &self.kn.g4[(m - 1) / 8] };
        // a wide input that does not fit L1 (down), or too few blocks to fill the GPU (o): split the columns
        let ks = if mats.len() > 1 || mats[0].5 { 1 } else if k == I { self.g4_ks.0 } else if k == 4096 { self.g4_ks.1 } else { 1 };
        if ks == 1 { return self.l1(f, b0, 128, &mut args![a, x, k as i32, m as i32]); }
        let (y, n) = (mats[0].4, mats[0].3); a.ks = ks as i32; a.m[0].y = self.tmp.ptr; a.m[0].f32_ = 1;
        self.l3(f, (b0, ks, 1), 128, &mut args![a, x, k as i32, m as i32])?;
        self.l1(&self.kn.g4_sum, (m * n + 255) / 256, 256, &mut args![self.tmp.ptr, ks as i32, m as i32, n as i32, y])
    }
    pub fn head_mm(&self, x: u64, y: u64, n: usize) -> R<()> {
        let h = &self.head;
        if self.g4_ok(n, D) { return self.g4(&[(h.w, h.ws, h.g, VOCAB, y, true)], x, D, n); }
        self.tc.gx.no_a4.set(true);
        let r = self.tc.dense(FP4, h.w, h.ws, h.g, x, D, y, VOCAB, VOCAB, D, n, 4 * self.mmax, self.skp.ptr, &self.s);
        self.tc.gx.no_a4.set(false); r
    }
    /// one count for every decode-sized pass, so that a token's result does not depend on the pass it is in
    pub fn n_split(nblk: usize, nkv: usize) -> i32 { if nblk <= 8 && nkv == 2 { env_usize("GLIMMER_NS_GLOB", 24) as i32 } else { (96 / (nblk * nkv)).clamp(1, 48) as i32 } }
    pub fn n_split_swa(nblk: usize, nkv: usize) -> i32 { if nblk <= 8 && nkv == 2 { env_usize("GLIMMER_NS_SWA", 8) as i32 } else { Self::n_split(nblk, nkv) } }
    fn tr(&self, m: usize) -> R<()> { if let Some(t) = self.trace.borrow_mut().as_mut() { self.s.sync()?; t.push(self.r.download::<u16>(m * D)?); } Ok(()) }

    /// a prompt pass that uses the 16-row attention blocks
    fn wide(&self, m: usize) -> bool { self.pf & PF_ATT != 0 && m >= PF_MIN }
    fn body(&self, m: usize, nblk: usize, mt: &Meta, tree: bool) -> R<()> {
        let (tok, pos, slot, blk) = (mt.col(0), mt.col(1), mt.col(2), mt.col(4));
        let (kn, cap, z) = (&self.kn, self.cap as i32, 0u64);
        let wide = self.wide(m); let ns = Self::n_split(nblk, 2);
        let (x, r, y) = (self.x.ptr, self.r.ptr, self.y.ptr);
        let snap = self.a4 as i32;
        self.kp("embed", || self.l1(&kn.embed, m, 256, &mut args![self.embed.w, self.embed.ws, self.embed.g, tok, 1i32, 1e-5f32, r]))?;
        let mut prev = (0u64, 0u64, 0u64);      // y, its row scales, its post norm
        let ys2 = if self.a4 { self.rs2.ptr } else { 0 };
        for (li, l) in self.layers.iter().enumerate() {
            self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![prev.0, prev.1, r, prev.2, 1e-8f32, l.n_in, 1e-5f32, 1i32, 0i32, z, x]))?;
            if li > 0 { self.tr(m)?; self.tap(li - 1, m)?; }
            self.kp("gemm qkvg", || self.mm(&[l.q.to(self.q.ptr), l.k.to(self.k.ptr), l.v.to(self.v.ptr), l.g.to(self.g.ptr)], x, D, m, false))?;
            let glob = li % 4 == 3;
            let (ifr, win, lns) = if glob { (0u64, 0i32, ns) } else { (self.ifr.ptr, WIN as i32, Self::n_split_swa(nblk, 2)) };
            self.kp("prep", || self.l3(&kn.prep, (5, m, 1), 256, &mut args![self.q.ptr, self.k.ptr, self.v.ptr, 32i32, 2i32, z, z, 3.87f32, ifr, pos, slot, if tree { mt.col(5) } else { 0 }, cap, self.kc[li].ptr, self.vc[li].ptr]))?;
            if tree { self.l3(&kn.attn_tree, (2, nblk, lns as usize), 256, &mut args![self.q.ptr, self.kc[li].ptr, self.vc[li].ptr, pos, blk, mt.col(6), 2i32, cap, win, self.tmp.ptr])?; }
            else { self.kp(if glob { "attn global" } else { "attn window" }, || self.l3(if wide { &kn.attn_t16 } else { &kn.attn_t }, (2, nblk, lns as usize), if wide { 512 } else { 256 }, &mut args![self.q.ptr, self.kc[li].ptr, self.vc[li].ptr, pos, blk, 2i32, cap, win, self.tmp.ptr]))?; }
            self.kp("red", || self.l3(&kn.red, (4, m, 1), 256, &mut args![self.tmp.ptr, lns, 32i32, self.g.ptr, self.ao.ptr]))?;
            self.kp("gemm o", || self.mm(&[l.o.to(y)], self.ao.ptr, 4096, m, false))?;
            self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![y, z, r, l.n_pa, 1e-8f32, l.n_pf, 1e-5f32, 1i32, snap, self.rs1.ptr, x]))?;
            self.tr(m)?;
            self.kp("gemm gate+up", || self.mm(&[l.gate.to(self.mg.ptr), l.up.to(self.mu.ptr)], x, D, m, self.a4))?;
            let gs = if self.a4 { self.rs1.ptr } else { 0 };
            self.kp("swiglu", || self.l1(&kn.swiglu, m, 1024, &mut args![self.mg.ptr, self.mu.ptr, gs, snap, self.rs2.ptr, self.act.ptr]))?;
            self.kp("gemm down", || self.mm(&[l.down.to(y)], self.act.ptr, I, m, self.a4))?;
            prev = (y, ys2, l.n_po);
        }
        self.kp("add_norm", || self.l1(&kn.add_norm, m, 256, &mut args![prev.0, prev.1, r, prev.2, 1e-8f32, self.norm, 1e-5f32, 0i32, 0i32, z, x]))?;
        self.tr(m)
    }
    fn tap(&self, li: usize, m: usize) -> R<()> {
        if !self.taps_on { return Ok(()); }
        if let Some(t) = TAPS.iter().position(|&x| x == li) {
            self.l3(&self.kn.copy, (D / 256, m, 1), 256, &mut args![self.r.ptr, D as i32, 0i32, 0u64, self.cat.ptr, (5 * D) as i32, (t * D) as i32, D as i32])?;
        }
        Ok(())
    }
    fn head_pass(&self, hx: u64, n: usize, temp: u64) -> R<()> {
        self.head_mm(hx, self.logits.ptr, n)?;
        self.l1(&self.kn.cands, n, 512, &mut args![self.logits.ptr, VOCAB as i32, 80i32, NC as i32, MUL, CAP, temp, self.c_cnt.ptr, self.c_z.ptr, self.c_ids.ptr, self.c_val.ptr])
    }
    /// replay (or capture, then replay) a sequence of launches
    pub fn graphed(&self, g: &RefCell<HashMap<(usize, usize, usize), Graph>>, key: (usize, usize, usize), f: impl Fn() -> R<()>) -> R<()> {
        if !self.use_graph || self.trace.borrow().is_some() { return f(); }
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
        if self.auto_cls { self.tc.cls.set(if m <= 4 { 1 } else { 2 }); self.tc.coal_max.set(8); }
        let blk = blocks(rows, if self.wide(m) { 16 } else { 8 }); let nblk = blk.len() / 4;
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
        if self.auto_cls { self.tc.cls.set(if m <= 4 { 1 } else { 2 }); self.tc.coal_max.set(8); }
        let mut blk: Vec<i32> = vec![]; let mut i = 0;
        while i < m { let mut j = i + 1; while j < m && j - i < 8 && rows[j].slot == rows[i].slot { j += 1; } blk.extend([i as i32, (j - i) as i32, rows[i].slot as i32, rows[i].base as i32]); i = j; }
        let nblk = blk.len() / 4; if nblk * 4 > DROWS { return Err("glimmer: too many tree blocks".into()); }
        let col = |f: &dyn Fn(&TreeRow) -> i32| rows.iter().map(f).collect::<Vec<i32>>();
        let te: Vec<i32> = temps.iter().map(|&t| (if t > 0.0 { t } else { 1.0 }).to_bits() as i32).collect();
        let path: Vec<i32> = rows.iter().flat_map(|r| r.path.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>()).collect();
        self.md.put(&[(0, &col(&|r| r.tok as i32)), (1, &col(&|r| r.pos as i32)), (2, &col(&|r| r.slot as i32)), (3, &te), (4, &blk), (5, &col(&|r| r.base as i32 + 1 + r.node)), (6, &path)], &self.s)?;
        self.graphed(&self.graphs, (m, nblk, 2), || { self.body(m, nblk, &self.md, true)?; self.head_pass(self.x.ptr, m, self.md.col(3)) })
    }
    /// After a tree pass: make the accepted nodes' K/V consecutive. (slot, base, nodes from the root down) per slot.
    pub fn compact(&self, v: &[(usize, usize, Vec<i32>)]) -> R<()> {
        let v: Vec<_> = v.iter().filter(|x| x.2.iter().enumerate().any(|(i, &n)| i as i32 != n)).collect(); if v.is_empty() { return Ok(()); }
        let e: Vec<i32> = v.iter().flat_map(|x| [x.0 as i32, x.1 as i32 + 1, x.2.len() as i32, 0]).collect();
        let mut src = vec![0i32; v.len() * 16]; for (i, x) in v.iter().enumerate() { src[i * 16..i * 16 + x.2.len()].copy_from_slice(&x.2); }
        self.mm.put(&[(0, &e), (4, &src)], &self.s)?;
        self.l3(&self.kn.compact, (NL * 4, v.len(), 1), 256, &mut args![self.bufs.ptr, self.mm.col(0), self.mm.col(4), self.cap as i32, 2i32])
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

/// `glimmer-pass <model> <rows,rows,..> [context]`: time of one decode pass by row count, for each small-M GEMM class of tc.rs.
pub fn cli_pass(dir: &str, ms: &str, ctx: usize) -> R<()> {
    let _d = cuda::Device::open(0)?;
    let mut g = Glimmer::load(dir, 1, (ctx + 256).max(4096), 1024)?;
    let mut p = 0; while p < ctx { let n = (ctx - p).min(1024); let rows: Vec<Row> = (0..n).map(|i| Row { slot: 0, tok: ((p + i) * 7919 % 199000) as u32, pos: p + i }).collect(); g.forward(&rows, &[])?; g.s.sync()?; p += n; }
    let classes: Vec<u8> = std::env::var("GLIMMER_CLS").unwrap_or("9".into()).split(',').map(|x| x.parse().unwrap()).collect();
    for m in ms.split(',').map(|x| x.parse::<usize>().unwrap()) {
        let mut o = format!("rows {m:3}:");
        for &c in &classes {
            g.auto_cls = c == 9; if c != 9 { g.tc.cls.set(c); } g.graphs.borrow_mut().clear();
            let rows: Vec<Row> = (0..m).map(|i| Row { slot: 0, tok: ((i * 7919 + 5) % 199000) as u32, pos: ctx + i }).collect(); let h: Vec<_> = (0..m).map(|i| (i, 1.0)).collect();
            let mut t = vec![]; for i in 0..7 { g.s.sync()?; let t0 = std::time::Instant::now(); g.forward(&rows, &h)?; g.s.sync()?; if i > 1 { t.push(t0.elapsed().as_secs_f64() * 1e3); } }
            t.sort_by(|a, b| a.total_cmp(b)); o += &format!("  class {c} {:6.1} ms", t[2]);
        }
        println!("{o}");
    }
    Ok(())
}

/// `glimmer-gemm <model> <rows,..>`: read rate (GB/s of weight bytes) of each decode GEMM shape, walking all layers so nothing is cached.
pub fn cli_gemm(dir: &str, ms: &str) -> R<()> {
    let _d = cuda::Device::open(0)?;
    let g = Glimmer::load(dir, 1, 4096, 1024)?;
    let bad = DBuf::new(4)?; bad.zero()?; g.l1(&g.kn.w4_check, 128, 256, &mut args![bad.ptr])?; g.s.sync()?; println!("fast 4-bit decode: {} mismatches over all codes and scales", bad.download::<i32>(1)?[0]);
    let ones: Vec<u16> = (0..64 * I).map(|i| half_bits(((i * 37 % 101) as f32 - 50.0) / 50.0)).collect(); g.act.upload(&ones)?;
    let x = g.act.ptr;
    let by = |l: &Lin| (l.n * l.k * 9 / 16) as f64;
    for m in ms.split(',').map(|x| x.parse::<usize>().unwrap()) { for c in [1u8, 2] { if c == 1 && m > 8 { continue; }
        g.tc.cls.set(c); g.tc.coal_max.set(8); let mut o = format!("rows {m:2} class {c}:");
        for (name, f) in [("qkvg", 0), ("o", 1), ("gate+up", 2), ("down", 3), ("head", 4)] {
            let mut best = f64::MAX; let mut b = 0.0;
            for _ in 0..4 { g.s.sync()?; b = 0.0; let t0 = std::time::Instant::now();
                for l in &g.layers { match f {
                    0 => { g.mm(&[l.q.to(g.q.ptr), l.k.to(g.k.ptr), l.v.to(g.v.ptr), l.g.to(g.g.ptr)], x, D, m, false)?; b += by(&l.q) + by(&l.k) + by(&l.v) + by(&l.g); }
                    1 => { g.mm(&[l.o.to(g.y.ptr)], x, 4096, m, false)?; b += by(&l.o); }
                    2 => { g.mm(&[l.gate.to(g.mg.ptr), l.up.to(g.mu.ptr)], x, D, m, false)?; b += 2.0 * by(&l.up); }
                    3 => { g.mm(&[l.down.to(g.y.ptr)], x, I, m, false)?; b += by(&l.down); }
                    _ => { if b > 4e9 { break; } let h = &g.head; g.head_mm(x, g.logits.ptr, m)?; b += by(h); } } }
                g.s.sync()?; best = best.min(t0.elapsed().as_secs_f64()); }
            o += &format!("  {name} {:.0} ({:.1} ms)", b / best / 1e9, best * 1e3 / if f == 4 { b / by(&g.head) } else { 1.0 });
        }
        println!("{o}"); } }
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
/// `glimmer-pfcheck <model> <ids> <bits:rows,..> [tokens]`: loss, K/V hash and speed of prompt passes per GLIMMER_PF setting, paired with the first
pub fn cli_pfcheck(dir: &str, ids: &str, sets: &str, tokens: usize) -> R<()> {
    let _d = cuda::Device::open(0)?; let mut ids = read_ids(ids)?; ids.truncate(tokens); let n = ids.len();
    let sets: Vec<(usize, usize)> = sets.split(',').map(|x| { let (a, b) = x.split_once(':').unwrap(); (a.parse().unwrap(), b.parse().unwrap()) }).collect();
    let mut g = Glimmer::load(dir, 1, n + 64, sets.iter().map(|x| x.1).max().unwrap())?; let mut base: Option<Vec<(f64, bool)>> = None;
    for (bits, rows) in sets {
        g.pf = bits; let (mut o, mut t, mut p): (Vec<(f64, bool)>, f64, usize) = (vec![], 0.0, 0);
        while p < n { let e = (p + rows).min(n); let r: Vec<Row> = (p..e).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect();
            g.s.sync()?; let t0 = std::time::Instant::now(); g.forward(&r, &[])?; g.s.sync()?; t += t0.elapsed().as_secs_f64();
            let last = e.min(n - 1); let mut a = p; while a < last { let b = (a + DROWS).min(last); o.extend(g.pass_loss(a - p, &ids[a + 1..b + 1])?); a = b; } p = e; }
        let mut h = 0xcbf29ce484222325u64; for c in g.kc.iter().chain(&g.vc) { for x in c.download_at::<u64>(0, n * 64)? { h = (h ^ x).wrapping_mul(0x100000001b3); } }
        let m = |v: &[(f64, bool)]| (v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64, 100.0 * v.iter().filter(|x| x.1).count() as f64 / v.len() as f64);
        let (l, top) = m(&o); print!("pf {bits:3} rows {rows:4}: loss {l:.5}  top-1 {top:.2}%  K/V {h:016x}  {:.0} tok/s", n as f64 / t);
        match &base { None => { println!(); base = Some(o); }
            Some(b) => { let d: Vec<f64> = o.iter().zip(b).map(|(x, y)| x.0 - y.0).collect(); let mu = d.iter().sum::<f64>() / d.len() as f64; let se = (d.iter().map(|x| (x - mu).powi(2)).sum::<f64>()).sqrt() / d.len() as f64;
                println!("  | vs first {mu:+.5} +- {se:.5}"); } }
    }
    Ok(())
}

/// `glimmer-pfexact <model> <ids>`: error of the prompt GEMMs (GLIMMER_PF 0 and 1) against f64 products, on real weights and activations
pub fn cli_pfexact(dir: &str, ids: &str) -> R<()> {
    let _d = cuda::Device::open(0)?; let ids = read_ids(ids)?; let m = 1024; let mut g = Glimmer::load(dir, 1, 4096, m)?;
    let f = |x: u16| f32::from_bits((x as u32) << 16) as f64;
    let e4m3 = |b: u8| { let (e, q) = ((b >> 3) & 15, (b & 7) as f64); (if e == 0 { q / 8.0 * 2f64.powi(-6) } else { (1.0 + q / 8.0) * 2f64.powi(e as i32 - 7) }) * if b & 128 != 0 { -1.0 } else { 1.0 } };
    const V: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut tot = [[0f64; 2]; 2];           // [path][signed relative error, squared relative error]
    for li in [0usize, 9, 21, 33, 45, 51] {
        g.pf = 1; let rows: Vec<Row> = (0..m).map(|i| Row { slot: 0, tok: ids[i], pos: i }).collect(); g.forward(&rows, &[])?; g.s.sync()?;     // buffers now hold the last layer's activations
        for (name, lin, x) in [("up", g.layers[li].up, g.x.ptr), ("down", g.layers[li].down, g.act.ptr)] {
            let (n, k) = (lin.n, lin.k); let xb = DBuf::new(m * k * 2)?; cuda::copy_d2d(xb.ptr, x, m * k * 2, &g.s)?; g.s.sync()?;
            let xh = xb.download::<u16>(m * k)?; let y = DBuf::new(m * n * 2)?;
            let raw = |ptr: u64, len: usize| -> R<Vec<u8>> { let t = DBuf::new(len)?; cuda::copy_d2d(t.ptr, ptr, len, &g.s)?; g.s.sync()?; Ok(t.download::<u8>(len)?) };
            let nr = 32; let (w, sc) = (raw(lin.w, nr * k / 2)?, raw(lin.ws, nr * k / 16)?);
            let mut r = vec![0f64; 32 * nr];
            for t in 0..32 { for j in 0..nr { let mut a = 0.0; for c in 0..k { let q = (w[j * k / 2 + c / 2] >> ((c & 1) * 4)) & 15; let v = V[(q & 7) as usize] * if q & 8 != 0 { -1.0 } else { 1.0 }; a += v * e4m3(sc[j * k / 16 + c / 16]) * f(xh[t * 31 * k + c]); } r[t * nr + j] = a * lin.g as f64; } }
            let mut o = format!("layer {li:2} {name:4}");
            for pf in 0..2 { g.pf = pf; g.mm(&[lin.to(y.ptr)], xb.ptr, k, m, false)?; g.s.sync()?; let yh = y.download::<u16>(m * n)?; let (mut e, mut e2, mut ss) = (0.0, 0.0, 0.0);
                for t in 0..32 { for j in 0..nr { let (a, b) = (f(yh[t * 31 * n + j]), r[t * nr + j]); e += (a - b) * b.signum(); e2 += (a - b) * (a - b); ss += b * b; } }
                let rel = (e2 / ss).sqrt(); tot[pf][0] += e / ss.sqrt(); tot[pf][1] += e2 / ss; o += &format!("   pf {pf}: relative error {rel:.3e}, bias {:+.1e}", e / ss.sqrt() / 32.0); }
            println!("{o}");
        }
    }
    println!("all: pf 0 {:.4e}   pf 1 {:.4e}   (bf16 output rounding alone is about 2.1e-3)", (tot[0][1] / 12.0).sqrt(), (tot[1][1] / 12.0).sqrt());
    Ok(())
}
