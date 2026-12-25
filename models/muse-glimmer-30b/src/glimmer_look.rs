//! A cheap first look at the drafter's output matrix. The matrix W (tokens x D) is most of what a draft pass reads after its layers, to find a few
//! dozen tokens. For the rows x that the drafter produces, W x is close to (W B) (P x) with P and B of a few hundred directions, so: score all
//! tokens with A = W B (4 bits per number, the leading columns twice: value and remainder), keep the best few hundred of each position, and
//! score those with their own rows of W. The drafter only proposes, so a token that the first look misses costs a little speed and nothing else.
//! P and B come from rows that the drafter produced on sample texts (`glimmer-look`); they are kept in a file next to the drafter's weights.
use crate::args;
use crate::cuda::{self, DBuf, Func, Module};
use crate::glimmer::{env_usize, Glimmer, Lin, D, DROWS, R, TROWS};
use crate::tc::{BF16, FP4};

pub const FILE: &str = "first_look.bin";
pub const MAGIC: u32 = 0x4b4f_4f4c;
const PARTS: usize = 3;

pub struct Look { pub p: Lin, pub a: Lin, w: Lin, y: DBuf, keep: usize, cnt: DBuf, ids: DBuf, val: DBuf, done: DBuf, look: Func, exact: Func, _b: Vec<DBuf>, _m: Module }

/// E4M3 numbers by byte (no infinities, sign bit not looked at)
pub fn e4m3(b: usize) -> f32 { let (e, m) = ((b >> 3 & 15) as i32, (b & 7) as f32 / 8.0); if e == 0 { m * 2f32.powi(-6) } else { (1.0 + m) * 2f32.powi(e - 7) } }
/// NVFP4's numbers by code; code 8 + i is minus code i
pub const CODE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// 16 numbers -> their scale byte and codes for the scale unit `g`; `x` keeps the remainder
fn quant(x: &mut [f32], g: f32, codes: &mut [u8]) -> u8 {
    let s = x.iter().fold(0f32, |a, b| a.max(b.abs())) / 6.0 / g; let b = (8..127).min_by(|&a, &b| (e4m3(a) - s).abs().total_cmp(&(e4m3(b) - s).abs())).unwrap(); let u = e4m3(b) * g;
    for (i, x) in x.iter_mut().enumerate() { let v = x.abs() / u; let c = (0..8).min_by(|&a, &b| (CODE[a] - v).abs().total_cmp(&(CODE[b] - v).abs())).unwrap(); let neg = *x < 0.0; *x -= CODE[c] * u * if neg { -1.0 } else { 1.0 }; codes[i / 2] |= ((c | if neg { 8 } else { 0 }) << (4 * (i % 2))) as u8; }
    b as u8
}

impl Look {
    /// `w`: the output matrix, regrouped, with its codes and scales in the checkpoint's order as well; `sel`: another bf16 matrix that reads the same rows.
    /// Regroups it together with P (one launch reads both).
    pub fn load(path: &str, g: &Glimmer, w: &Lin, sel: &mut Lin) -> R<Option<Look>> {
        let Ok(f) = std::fs::read(path) else { return Ok(None) }; let h: Vec<u32> = f[..16.min(f.len())].chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        if h.len() < 4 || h[0] != MAGIC || h[3] as usize != D || f.len() != 16 + 4 * h[2] as usize * D { return Err(format!("{path}: not a first-look file for this model").into()); }
        let (k, r, n) = (h[1] as usize, h[2] as usize, w.n); let twice = k - r; if k % 128 != 0 || twice % 16 != 0 || twice > r { return Err(format!("{path}: {k} columns of {r}").into()); }
        let m: Vec<u16> = f[16..].chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect(); let (p, b) = m.split_at(r * D);
        // A = W B, computed by the matrix's own kernels: B's columns take the place of activations
        let (out, mut a) = (DBuf::new(TROWS * n * 4)?, vec![0f32; n * k]);
        for c in (0..r).step_by(TROWS) { let q = (r - c).min(TROWS); let x = DBuf::from_slice(&b[c * D..(c + q) * D])?; g.tk.mm(&[(w, out.ptr, true)], x.ptr, q, false, &g.s)?; g.s.sync()?; let v = out.download::<f32>(q * n)?; for (t, a) in a.chunks_exact_mut(k).enumerate() { for j in 0..q { a[c + j] = v[j * n + t]; } } }
        let top = a.iter().fold(0f32, |x, y| x.max(y.abs())); let u = top / 6.0 / e4m3(126); let (mut codes, mut scales) = (vec![0u8; n * k / 2], vec![0u8; n * k / 16]);
        let part = n.div_ceil(16); std::thread::scope(|s| { for ((a, c), z) in a.chunks_mut(part * k).zip(codes.chunks_mut(part * k / 2)).zip(scales.chunks_mut(part * k / 16)) { s.spawn(move || for ((a, c), z) in a.chunks_exact_mut(k).zip(c.chunks_exact_mut(k / 2)).zip(z.chunks_exact_mut(k / 16)) {
            for i in 0..k / 16 { if i * 16 == r { let (x, y) = a.split_at_mut(r); y.copy_from_slice(&x[..twice]); } z[i] = quant(&mut a[i * 16..i * 16 + 16], u, &mut c[i * 8..i * 8 + 8]); } }); } });
        let (cb, sb) = (DBuf::from_slice(&codes)?, DBuf::from_slice(&scales)?); let mut al = Lin { fmt: FP4, w: cb.ptr, ws: sb.ptr, g: u, n, k, t: 0, rb: 0, t0: 0, lo: -1 }; let mut bufs = g.tk.regroup(&mut [&mut al], false, &g.s)?;
        let pb = DBuf::from_slice(&[p, &p[..twice * D]].concat())?; let mut pl = Lin { fmt: BF16, w: pb.ptr, ws: 0, g: 1.0, n: k, k: D, t: 0, rb: 0, t0: 0, lo: -1 }; bufs.push(g.tk.regroup16(&mut [sel, &mut pl], &g.s)?);
        let md = Module::load_wide(cuda::cubin("glimmer_look"))?; let keep = env_usize("GLIMMER_LOOK_KEEP", 512).clamp(64, 512); let z = |n: usize| -> R<DBuf> { let b = DBuf::new(n)?; b.zero()?; Ok(b) };
        Ok(Some(Look { p: pl, a: al, w: *w, y: z(DROWS * k * 2)?, keep, cnt: z(DROWS * 4)?, ids: z(DROWS * keep * 4)?, val: z(DROWS * keep * 4)?, done: z(DROWS * 4)?, look: md.func("gl_look")?, exact: md.func("gl_exact")?, _b: bufs, _m: md }))
    }
    /// The candidates of `np` rows `x`, as gl_cands gives them: counts, ids, scores; `sel` times the rows on the way. `lg`: room for np x tokens x 2 bytes
    pub fn run(&self, g: &Glimmer, sel: (&Lin, u64), x: u64, np: usize, lg: u64, (want, least, cap): (usize, usize, usize), (cnt, ids, val): (u64, u64, u64)) -> R<()> {
        let s = &g.s;
        g.kp("selector + directions", || g.tk.mm(&[(sel.0, sel.1, true), (&self.p, self.y.ptr, false)], x, np, false, s))?;
        g.kp("first look", || g.tk.mm(&[(&self.a, lg, false)], self.y.ptr, np, false, s))?;
        g.kp("shortlist", || Ok(unsafe { self.look.launch((np as u32, 1, 1), (512, 1, 1), 0, s.s, &mut args![lg, self.a.n as i32, self.keep as i32, self.cnt.ptr, self.ids.ptr])? }))?;
        g.kp("rescoring", || Ok(unsafe { self.exact.launch((PARTS as u32, np as u32, 1), (256, 1, 1), 0, s.s, &mut args![x, self.w.w, self.w.ws, self.w.g, self.cnt.ptr, self.ids.ptr, self.keep as i32, self.val.ptr, self.done.ptr, want as i32, least as i32, cap as i32, cnt, ids, val])? }))
    }
}
