//! NemoChonk Nano: the matrices of the main body in trellis codes (NEMO_BODY=<dir> with a file <tensor name>.bq each): reader and launches of kernels/nemo_fq.cu.
//! File: u32 [8] = "NBQ1", outputs n, inputs k, code, block of the input rotation, 0, 0, 0; signs of the inputs (k bits); scale of every output (f32 [n]); tiles [k / 16][n / 16][words].
use crate::args;
use crate::cuda::{self, DBuf, Func, Module, Stream};
use std::collections::HashMap;
use std::io::Read;
type R<T> = Result<T, Box<dyn std::error::Error>>;

/// code number in the kernels -> 32-bit words a thread holds of a group, centre of the codebook
fn lane_words(c: usize) -> usize { [12, 14, 16, 20, 24, 8, 10, 12, 18, 22, 24, 32][c] }
fn centre(c: usize) -> (f32, i32) { match c { 1 => (0.0, 21), 2 | 8 => (0.5, 28), 3 => (0.5, 114), 5 | 6 => (0.5, 22), 7 => (0.0, 19), 10 => (0.0, 120), _ => (0.0, 0) } }
const CODES: [usize; 8] = [1, 2, 3, 5, 6, 7, 8, 10];
const CTS: [usize; 5] = [1, 2, 4, 6, 8];
const XTILE: usize = 128 * 144;
const ROWS: usize = 64;
const RUNS: usize = 48;

/// runs a launch, with its GPU time taken under a name when the engine profiles
pub type Prof<'a> = &'a dyn Fn(&str, &mut dyn FnMut() -> R<()>) -> R<()>;
#[derive(Clone, Copy)] pub struct Lin { pub w: u64, rs: u64, si: u64, pub n: usize, pub k: usize, pub code: usize, rin: i32 }
impl Lin { fn blocks(&self) -> usize { self.n.div_ceil(256) } fn group(&self) -> usize { lane_words(self.code) * 1024 } fn bytes(&self) -> usize { self.blocks() * (self.k / 128) * self.group() } }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Mat { w: u64, y: u64, rs: u64, n: i32, b0: i32, f32_: i32, had: i32, cf: f32, ci: i32, ldy: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Args { m: [Mat; 4], nm: i32, n: i32, used: u64, part: u64, cnt: u64, q: u64, t: u64 }
struct Scratch { flat: DBuf, a8: DBuf, q: DBuf, t: DBuf, part: DBuf, cnt: DBuf }
pub struct Body { _m: Vec<Module>, input: Func, act: Func, wr: Func, wr2: Func, rec_norm: Func, /* matrix whose input rows are already in the scratch of a stream */ ready: [std::cell::Cell<u64>; 2], dec: HashMap<usize, Vec<Func>>, bulk: HashMap<usize, Func>, bulk2: HashMap<usize, Func>, unpack: HashMap<usize, Func>, flat: Func, /* from this many rows on a matrix is taken apart once per pass (NEMO_NB_UNPACK, 0 = never) */ flat_from: usize, panel: i32, wide2: usize, tmp: [Scratch; 2], pub mats: HashMap<u64, Lin>, pub names: HashMap<String, u64>, _w: Vec<DBuf>, pub bytes: usize }
fn bsm2(c: usize) -> usize { 2 * (128 * 144 + 2 * lane_words(c) * 512) }
fn bsm(c: usize) -> usize { 2 * (64 * 144 + 2 * lane_words(c) * 512) }

/// nb_d: shared memory, and the largest launch it is used for, a byte per weight (12,288 x 3,072)
const FLAT_SM: usize = 2 * 128 * 144 + 3 * 16384;
const FLAT_MAX: usize = 12288 * 3072 + (1 << 21);

impl Body {
    /// `names`: in the order in which one launch would like to read them (matrices of one input next to each other)
    pub fn load(dir: &str, names: &[String], mmax: usize, s: &Stream) -> R<Body> {
        let (m, m2) = (Module::load(cuda::cubin("nemo_fq"))?, Module::load(cuda::cubin("nemo_fq2"))?);
        let input = m.func("nb_in")?; let (act, wr, wr2, rec_norm) = (m.func("nb_act")?, m.func("nb_wr")?, m.func("nb_wr2")?, m.func("nb_rec_norm")?); let pack = m.func("nb_pack")?;
        let (mut dec, mut bulk, mut bulk2, mut unpack) = (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new());
        let flat = m.func("nb_d")?; flat.set_max_dyn_smem(FLAT_SM as i32)?;
        let num = |k: &str, d: usize| std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d); let flat_from = num("NEMO_NB_UNPACK", 4096); let use_flat = flat_from != 0 && mmax >= flat_from;
        for c in CODES { let md = if c < 4 { &m } else { &m2 };
            let mut v = vec![]; for ct in CTS { let f = md.func(&format!("nb_{c}_c{ct}"))?; f.set_max_dyn_smem((8 * 3264 + 16400) as i32)?; v.push(f); } dec.insert(c, v);
            let f = md.func(&format!("nb_b{c}"))?; f.set_max_dyn_smem(bsm(c) as i32)?; bulk.insert(c, f);
            let f = md.func(&format!("nb_w{c}"))?; f.set_max_dyn_smem(bsm2(c) as i32)?; bulk2.insert(c, f); unpack.insert(c, md.func(&format!("nb_u{c}"))?); }
        let mut head = vec![]; let (mut kmax, mut total) = (0, 0);
        for nm in names {
            let mut f = std::fs::File::open(format!("{dir}/{nm}.bq"))?; let mut h = [0u8; 32]; f.read_exact(&mut h)?;
            let u: Vec<usize> = h.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
            if &h[..4] != b"NBQ1" || !CODES.contains(&u[3]) || u[1] % 16 != 0 || u[2] % 128 != 0 { return Err(format!("{nm}.bq: not a matrix this engine knows").into()); }
            let l = Lin { w: 0, rs: 0, si: 0, n: u[1], k: u[2], code: u[3], rin: u[4] as i32 };
            if f.metadata()?.len() as usize != 32 + l.k / 8 + l.n * 4 + (l.k / 16) * (l.n / 16) * lane_words(l.code) * 8 { return Err(format!("{nm}.bq: wrong size").into()); }
            kmax = kmax.max(l.k); total += l.bytes(); input.set_max_dyn_smem((4 * kmax + 1024) as i32)?; head.push((f, l));
        }
        let mm = mmax.max(128);
        let scratch = || -> R<Scratch> { Ok(Scratch { flat: DBuf::new(if use_flat { FLAT_MAX } else { 16 })?, a8: DBuf::new(mm.div_ceil(128) * kmax / 128 * XTILE)?, q: DBuf::new(mm.div_ceil(64) * kmax / 128 * 512)?, t: DBuf::new(mm * 4)?, part: DBuf::new(2 * RUNS * 2 * 8 * 4096)?, cnt: { let c = DBuf::new(8192)?; c.zero()?; c } }) };
        let w = DBuf::new(total)?; let (mut mats, mut nms, mut bufs, mut at) = (HashMap::new(), HashMap::new(), vec![], w.ptr);
        for (nm, (mut f, mut l)) in names.iter().zip(head) {
            let mut b = vec![]; f.read_to_end(&mut b)?; let (sb, sr) = (l.k / 8, l.k / 8 + l.n * 4);
            let mut rs = b[sb..sr].to_vec(); rs.resize(l.n.div_ceil(256) * 256 * 4, 0);
            let (si, rs, src) = (DBuf::from_slice(&b[..sb])?, DBuf::from_slice(&rs)?, DBuf::from_slice(&b[sr..])?);
            cuda::ctx_sync()?;
            l.w = at; l.rs = rs.ptr; l.si = si.ptr; at += l.bytes() as u64;
            unsafe { pack.launch(((l.blocks() * 8 * (l.k / 128)) as u32, 1, 1), (32, 1, 1), 0, s.s, &mut args![src.ptr, l.code as i32, l.n as i32, l.k as i32, 256i32, 0i32, l.group() as i32, l.w])?; }
            s.sync()?; bufs.push(si); bufs.push(rs); mats.insert(l.w, l); nms.insert(nm.clone(), l.w);
        }
        bufs.push(w);
        Ok(Body { _m: vec![m, m2], input, act, wr, wr2, rec_norm, ready: Default::default(), dec, bulk, bulk2, unpack, flat, flat_from: if use_flat { flat_from } else { usize::MAX }, panel: num("NEMO_NB_PANEL", 16).max(1) as i32, wide2: std::env::var("NEMO_NB_WIDE").ok().and_then(|x| x.parse().ok()).unwrap_or(1), tmp: [scratch()?, scratch()?], mats, names: nms, _w: bufs, bytes: total })
    }
    /// can the step before this matrix make its input rows (long passes)?
    pub fn direct(&self, w: u64) -> bool { self.mats.get(&w).map_or(false, |l| l.rin == 128 && l.k <= 4096) }
    /// activation of X -> input rows of matrix w, whose next mm() on this side leaves X alone
    pub fn from_act(&self, w: u64, x: u64, m: usize, side: bool, s: &Stream) -> R<()> {
        let (t, l) = (&self.tmp[side as usize], &self.mats[&w]); self.ready[side as usize].set(w);
        unsafe { self.act.launch((m as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![x, l.si, l.k as i32, t.a8.ptr, t.t.ptr, t.q.ptr])?; } Ok(())
    }
    /// residual streams R += U, one read of them -> input rows of matrix w
    pub fn from_write(&self, w: u64, r: u64, u: u64, wr: [f32; 3], ret: [f32; 3], gain: u64, rd: [f32; 3], m: usize, side: bool, s: &Stream) -> R<()> {
        let (t, l) = (&self.tmp[side as usize], &self.mats[&w]); self.ready[side as usize].set(w); assert!(l.k == 3072);
        unsafe { self.wr.launch((m as u32, 1, 1), (1024, 1, 1), 0, s.s, &mut args![r, u, wr[0], wr[1], wr[2], ret[0], ret[1], ret[2], gain, rd[0], rd[1], rd[2], l.si, t.a8.ptr, t.t.ptr, t.q.ptr])?; } Ok(())
    }
    /// residual streams R += U (+ U2), one read of them -> input rows of the matrices whose first one in memory is w; r1 = a second read (gain, factors, to)
    pub fn from_write2(&self, w: u64, r: u64, u: u64, u2: u64, wr: [f32; 3], ret: [f32; 3], gain: u64, rd: [f32; 3], r1: Option<(u64, [f32; 3], u64)>, m: usize, side: bool, s: &Stream) -> R<()> {
        let (t, l) = (&self.tmp[side as usize], &self.mats[&w]); self.ready[side as usize].set(w); assert!(l.k == 3072);
        let (g1, q1, y1) = r1.unwrap_or((0, [0.0; 3], 0));
        unsafe { self.wr2.launch((m as u32, 1, 1), (1024, 1, 1), 0, s.s, &mut args![r, u, u2, wr[0], wr[1], wr[2], ret[0], ret[1], ret[2], gain, rd[0], rd[1], rd[2], g1, q1[0], q1[1], q1[2], y1, l.si, t.a8.ptr, t.t.ptr, t.q.ptr])?; } Ok(())
    }
    /// sums of the state layers, normalised per head -> input rows of their output matrix w
    pub fn from_rec_norm(&self, w: u64, yb: u64, onw: u64, m: usize, side: bool, s: &Stream) -> R<()> {
        let (t, l) = (&self.tmp[side as usize], &self.mats[&w]); self.ready[side as usize].set(w); assert!(l.k == 1536);
        unsafe { self.rec_norm.launch((m as u32, 1, 1), (384, 1, 1), 0, s.s, &mut args![yb, onw, l.si, t.a8.ptr, t.t.ptr, t.q.ptr])?; } Ok(())
    }
    /// Y_i = X W_i^T for matrices of one input: (key, y, stride of y, bf16 out). `side`: which scratch, one per stream
    pub fn mm(&self, mats: &[(u64, u64, usize, bool)], x: u64, m: usize, wide: bool, side: bool, s: &Stream, pr: Prof) -> R<()> {
        let mut mats = mats.to_vec(); mats.sort_by_key(|q| q.0);
        let (t, l): (_, Vec<Lin>) = (&self.tmp[side as usize], mats.iter().map(|q| self.mats[&q.0]).collect()); let k = l[0].k;
        if l.iter().any(|q| q.k != k || q.rin != l[0].rin) { return Err("body matrices of one input that differ in it".into()); }
        let in_sm = if l[0].rin == 128 && (!wide || k <= 4096) { 0u32 } else { (4 * k + 1024) as u32 };
        let rd = self.ready[side as usize].replace(0); if rd != 0 && !(wide && mats[0].0 == rd) { return Err("input rows were made for another matrix".into()); }
        if rd == 0 { pr("nb_in", &mut || { unsafe { self.input.launch((m as u32, 1, 1), (256, 1, 1), in_sm, s.s, &mut args![x, l[0].si, k as i32, l[0].rin, t.a8.ptr, t.t.ptr, 0u64, t.q.ptr, if wide { 1i32 } else { 2i32 }])?; } Ok(()) })?; }
        let mut a = 0;
        while a < l.len() {                                     // neighbours in memory with the same code share a launch, up to four
            let mut b = a + 1; while b < l.len() && b < a + 4 && l[b].code == l[a].code && l[b].w == l[b - 1].w + l[b - 1].bytes() as u64 { b += 1; }
            let code = l[a].code; let (cf, ci) = centre(code);
            for m0 in (0..if wide { 1 } else { m }).step_by(ROWS) {
                let mut g = Args { m: [Mat::default(); 4], nm: (b - a) as i32, n: 0, used: 0, part: t.part.ptr, cnt: t.cnt.ptr, q: t.q.ptr + (m0 / 64 * (k / 128) * 512) as u64, t: t.t.ptr + m0 as u64 * 4 }; let mut b0 = 0;
                for i in a..b { let (_, y, ldy, bf) = mats[i]; g.m[i - a] = Mat { w: l[i].w, y: y + (m0 * ldy * if bf { 2 } else { 4 }) as u64, rs: l[i].rs, n: l[i].n as i32, b0: b0 as i32, f32_: !bf as i32, had: 0, cf, ci, ldy: ldy as i32, pad: 0 }; b0 += l[i].blocks(); }
                g.n = (b0 * (k / 128)) as i32; if b0 > 2048 { return Err("too many outputs in one launch".into()); }
                let out: usize = l[a..b].iter().map(|q| q.n).sum(); let groups = b0 * (k / 128);
                if wide && m >= self.flat_from && groups * 32768 <= FLAT_MAX && mats[a..b].iter().all(|q| q.3) {
                    pr("nb unpack", &mut || { unsafe { self.unpack[&code].launch((groups as u32, 1, 1), (256, 1, 1), 0, s.s, &mut args![l[a].w, t.flat.ptr])?; } Ok(()) })?;
                    pr(&format!("nb_d {out}x{k}"), &mut || { unsafe { self.flat.launch((m.div_ceil(128) as u32, b0 as u32, 1), (544, 1, 1), FLAT_SM as u32, s.s, &mut args![g, t.flat.ptr, t.a8.ptr, k as i32, m as i32, self.panel])?; } Ok(()) })?;
                    continue;
                }
                pr(&format!("nb {out}x{k} code {code}"), &mut || {
                if wide && self.wide2 != 0 && m > 64 && mats[a..b].iter().all(|q| q.3) { unsafe { self.bulk2[&code].launch((m.div_ceil(128) as u32, b0 as u32, 1), (544, 1, 1), bsm2(code) as u32, s.s, &mut args![g, t.a8.ptr, k as i32, m as i32])?; } }
                else if wide { unsafe { self.bulk[&code].launch((m.div_ceil(64) as u32, b0 as u32, 1), (288, 1, 1), bsm(code) as u32, s.s, &mut args![g, t.a8.ptr, k as i32, m as i32])?; } }
                else { let mm = (m - m0).min(ROWS); let c = CTS.iter().position(|c| c * 8 >= mm).unwrap();
                    unsafe { self.dec[&code][c].launch(((g.n as usize).min(RUNS) as u32, 1, 1), (256, 1, 1), (CTS[c] * 3264 + 16400) as u32, s.s, &mut args![g, t.a8.ptr + (m0 * k) as u64, k as i32, mm as i32])?; } } Ok(()) })?;
            }
            a = b;
        }
        Ok(())
    }
}
