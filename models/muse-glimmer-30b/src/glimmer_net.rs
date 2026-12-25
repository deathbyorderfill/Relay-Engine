//! The arithmetic behind the draft chooser (glimmer_tree.rs): small networks, softmax, logarithms, sampling noise and the drafter's pair scores, on the
//! CPU. The GPU waits while a tree is built, so everything here is laid out to stay in vector registers.

/// Width of the vectors that the drafter's selector compares.
pub const RANK: usize = 256;

/// Four numbers in one register.
#[cfg(target_arch = "aarch64")] mod v4 {
    use std::arch::aarch64::*;
    #[derive(Clone, Copy)] pub struct V(float32x4_t);
    impl V {
        #[inline(always)] pub fn of(x: &[f32; 4]) -> V { V(unsafe { vld1q_f32(x.as_ptr()) }) }
        #[inline(always)] pub fn add(self, o: V) -> V { V(unsafe { vaddq_f32(self.0, o.0) }) }
        #[inline(always)] pub fn mul(self, o: V) -> V { V(unsafe { vmulq_f32(self.0, o.0) }) }
        /// self + a b
        #[inline(always)] pub fn fma(self, a: V, b: V) -> V { V(unsafe { vfmaq_f32(self.0, a.0, b.0) }) }
        /// self + m x
        #[inline(always)] pub fn plus(self, m: V, x: f32) -> V { V(unsafe { vfmaq_n_f32(self.0, m.0, x) }) }
        /// self + the four rows of m, each times its number in h
        #[inline(always)] pub fn rows(self, m: &[V; 4], h: V) -> V { unsafe { V(vfmaq_laneq_f32::<3>(vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<0>(self.0, m[0].0, h.0), m[1].0, h.0), m[2].0, h.0), m[3].0, h.0)) } }
        #[inline(always)] pub fn leaky(self) -> V { V(unsafe { vmaxq_f32(self.0, vmulq_n_f32(self.0, 0.1)) }) }
        #[inline(always)] pub fn sum(self) -> f32 { unsafe { vaddvq_f32(self.0) } }
    }
}
#[cfg(not(target_arch = "aarch64"))] mod v4 {
    #[derive(Clone, Copy)] pub struct V([f32; 4]);
    impl V {
        #[inline(always)] pub fn of(x: &[f32; 4]) -> V { V(*x) }
        #[inline(always)] pub fn add(self, o: V) -> V { V(std::array::from_fn(|i| self.0[i] + o.0[i])) }
        #[inline(always)] pub fn mul(self, o: V) -> V { V(std::array::from_fn(|i| self.0[i] * o.0[i])) }
        #[inline(always)] pub fn fma(self, a: V, b: V) -> V { V(std::array::from_fn(|i| self.0[i] + a.0[i] * b.0[i])) }
        #[inline(always)] pub fn plus(self, m: V, x: f32) -> V { V(std::array::from_fn(|i| self.0[i] + m.0[i] * x)) }
        #[inline(always)] pub fn rows(self, m: &[V; 4], h: V) -> V { (0..4).fold(self, |s, i| s.plus(m[i], h.0[i])) }
        #[inline(always)] pub fn leaky(self) -> V { V(self.0.map(super::leaky)) }
        #[inline(always)] pub fn sum(self) -> f32 { self.0.iter().sum() }
    }
}
pub use v4::V;
fn four<const G: usize>(f: impl Fn(usize) -> f32) -> [V; G] { std::array::from_fn(|g| V::of(&std::array::from_fn(|i| f(4 * g + i)))) }
/// a b + c
#[inline(always)] pub fn ma(a: f32, b: f32, c: f32) -> f32 { if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c } }

pub fn leaky(x: f32) -> f32 { if x > 0.0 { x } else { 0.1 * x } }
/// A small network: I inputs -> H units -> P units -> 1.
#[derive(Clone)]
pub struct Net<const I: usize, const H: usize, const P: usize> { pub a: [[f32; I]; H], pub a0: [f32; H], pub b: [[f32; H]; P], pub b0: [f32; P], pub c: [f32; P], pub c0: f32 }
impl<const I: usize, const H: usize, const P: usize> Net<I, H, P> {
    /// The units of both layers before their activation, and the output.
    pub fn run(&self, x: &[f32; I]) -> ([f32; H], [f32; P], f32) {
        let u: [f32; H] = std::array::from_fn(|j| self.a0[j] + self.a[j].iter().zip(x).map(|(a, x)| a * x).sum::<f32>());
        let v: [f32; P] = std::array::from_fn(|j| self.b0[j] + self.b[j].iter().zip(&u).map(|(b, x)| b * leaky(*x)).sum::<f32>());
        (u, v, self.c0 + self.c.iter().zip(&v).map(|(c, x)| c * leaky(*x)).sum::<f32>())
    }
}
/// The same network laid out for speed: the weights of four units side by side, so that no sum leaves its register (H = 4 G, P = 4 Q). The first F inputs
/// come as numbers; the others, most of them 0 or the same for many calls, are added to the first layer one by one beforehand.
pub struct Fast<const I: usize, const F: usize, const H: usize, const G: usize, const P: usize, const Q: usize> { a: [[V; F]; G], r: [[V; G]; I], pub a0: [V; G], b: [[[V; 4]; G]; Q], b0: [V; Q], c: [V; Q], c0: f32 }
impl<const I: usize, const F: usize, const H: usize, const G: usize, const P: usize, const Q: usize> Fast<I, F, H, G, P, Q> {
    pub fn new(n: &Net<I, H, P>) -> Self {
        const { assert!(H == 4 * G && P == 4 * Q && F <= I) };
        Fast { a: std::array::from_fn(|g| std::array::from_fn(|k| V::of(&std::array::from_fn(|i| n.a[4 * g + i][k])))), r: std::array::from_fn(|k| four(|j| n.a[j][k])), a0: four(|j| n.a0[j]),
            b: std::array::from_fn(|q| std::array::from_fn(|g| std::array::from_fn(|k| V::of(&std::array::from_fn(|i| n.b[4 * q + i][4 * g + k]))))), b0: four(|j| n.b0[j]), c: four(|j| n.c[j]), c0: n.c0 }
    }
    /// Input number k has the value x.
    #[inline(always)] pub fn add(&self, h: &mut [V; G], k: usize, x: f32) { for (h, r) in h.iter_mut().zip(&self.r[k]) { *h = h.plus(*r, x); } }
    /// The output for a first layer with the other inputs already in it.
    #[inline(always)] pub fn run(&self, h: &[V; G], x: &[f32; F]) -> f32 {
        let zero = V::of(&[0.0; 4]); let (mut h, mut o) = (*h, zero);
        // (two sums each, of the even and the odd inputs: the next one need not wait for the last)
        for (h, m) in h.iter_mut().zip(&self.a) { let (mut s, mut t, mut k) = (*h, zero, 0); while k + 1 < F { s = s.plus(m[k], x[k]); t = t.plus(m[k + 1], x[k + 1]); k += 2; } if k < F { s = s.plus(m[k], x[k]); } *h = s.add(t).leaky(); }
        for ((m, b0), c) in self.b.iter().zip(&self.b0).zip(&self.c) { let (mut s, mut t, mut g) = (*b0, zero, 0); while g + 1 < G { s = s.rows(&m[g], h[g]); t = t.rows(&m[g + 1], h[g + 1]); g += 2; } if g < G { s = s.rows(&m[g], h[g]); } o = o.fma(s.add(t).leaky(), *c); }
        self.c0 + o.sum()
    }
}

/// bf16
pub fn wide(x: u16) -> f32 { f32::from_bits((x as u32) << 16) }
/// o[j] = v . rows[j]
pub fn dots(rows: &[f32], v: &[f32; RANK], o: &mut [f32]) {
    let v: [V; RANK / 4] = four(|i| v[i]); let zero = V::of(&[0.0; 4]); let (mut r, mut o) = (rows.chunks_exact(4 * RANK), o.chunks_exact_mut(4));
    let at = |r: &[f32], i: usize| V::of(r[4 * i..4 * i + 4].try_into().unwrap());
    // four rows at a time, each in four partial sums
    for (r, o) in (&mut r).zip(&mut o) {
        let mut s = [[zero; 4]; 4]; for i in (0..RANK / 4).step_by(4) { for (j, s) in s.iter_mut().enumerate() { for (k, s) in s.iter_mut().enumerate() { *s = s.fma(v[i + k], at(r, j * RANK / 4 + i + k)); } } }
        for (o, s) in o.iter_mut().zip(&s) { *o = s[0].add(s[1]).add(s[2].add(s[3])).sum(); }
    }
    for (r, o) in r.remainder().chunks_exact(RANK).zip(o.into_remainder()) { let mut s = zero; for i in 0..RANK / 4 { s = s.fma(v[i], at(r, i)); } *o = s.sum(); }
}
/// v . r for a row in bf16
pub fn dot16(v: &[f32; RANK], r: &[u16]) -> f32 { let mut l = [0f32; 16]; for (v, r) in v.chunks_exact(16).zip(r.chunks_exact(16)) { for i in 0..16 { l[i] = ma(v[i], wide(r[i]), l[i]); } } l.iter().sum() }
pub fn largest(v: &[f32]) -> f32 { let mut l = [f32::MIN; 8]; let c = v.chunks_exact(8); let r = c.remainder(); for x in c { for i in 0..8 { l[i] = if x[i] > l[i] { x[i] } else { l[i] }; } } l.iter().chain(r).cloned().fold(f32::MIN, f32::max) }

/// e^x for x <= 0 or little above, to about 2e-7 (relative); far below it gives 0
#[inline(always)] fn exp1(x: f32) -> f32 {
    let x = if x < -87.0 { -87.0 } else { x }; let n = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0; let r = ma(n, -1.428_606_8e-6, ma(n, -0.693_145_75, x));
    let p = ma(ma(ma(ma(ma(1.0 / 720.0, r, 1.0 / 120.0), r, 1.0 / 24.0), r, 1.0 / 6.0), r, 0.5), r, 1.0); let p = ma(p, r, 1.0); p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}
/// Every x becomes e^x; returns the sum.
pub fn exps(v: &mut [f32]) -> f32 { let mut l = [0f32; 8]; let mut c = v.chunks_exact_mut(8); for x in &mut c { for i in 0..8 { x[i] = exp1(x[i]); l[i] += x[i]; } } let mut z: f32 = l.iter().sum(); for x in c.into_remainder() { *x = exp1(*x); z += *x; } z }

/// x = 2^e m with m around 1
#[inline(always)] fn split(x: f32) -> (f32, f32) { let b = x.to_bits().wrapping_sub(0x3f35_04f3); (((b as i32) >> 23) as f32, f32::from_bits((b & 0x007f_ffff) + 0x3f35_04f3)) }
/// e ln 2 + ln(1 + d) for d from -0.3 to 0.42
#[inline(always)] fn ln1(e: f32, d: f32) -> f32 { let t = d / (d + 2.0); let q = t * t; ma(e, std::f32::consts::LN_2, 2.0 * t * ma(ma(ma(ma(1.0 / 9.0, q, 1.0 / 7.0), q, 1.0 / 5.0), q, 1.0 / 3.0), q, 1.0)) }
/// Every x > 0 becomes ln x, to about 1e-6.
pub fn lns(v: &mut [f32]) { for x in v.iter_mut() { let (e, m) = split(*x); *x = ln1(e, m - 1.0); } }
/// Sampling noise in bulk: appends -t ln(-ln u) for u = z / 2^53 and the `n` random numbers z < 2^53 that `next` gives, to about 1e-6.
pub fn gumbel(n: usize, t: f32, next: impl Fn(usize) -> u64, o: &mut Vec<f32>) {
    const ONE: u64 = 1 << 53; const K: usize = 8;
    for i in (0..n).step_by(K) {
        let k = (n - i).min(K); let mut z = [ONE / 2; K]; for (j, z) in z[..k].iter_mut().enumerate() { *z = next(i + j); }
        let (mut u, mut w) = ([0f32; K], [0f32; K]); for j in 0..K { u[j] = (z[j] as f64 * (1.0 / ONE as f64)) as f32; } for j in 0..K { w[j] = ((ONE - z[j]) as f64 * (1.0 / ONE as f64)) as f32; }
        // (next to 1 it is the distance from 1 that counts: w has it exactly)
        for j in 0..K { let (e, m) = split(u[j]); u[j] = -ln1(e, if e == 0.0 { -w[j] } else { m - 1.0 }); }
        lns(&mut u); o.extend(u[..k].iter().map(|x| -x * t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rnd(s: &mut u64) -> f32 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0 }
    #[test]
    fn vector_arithmetic() {
        let mut s = 1; let v: [f32; RANK] = std::array::from_fn(|_| rnd(&mut s)); let m: Vec<f32> = (0..11 * RANK).map(|_| wide((rnd(&mut s).to_bits() >> 16) as u16)).collect(); let mut o = [0f32; 11]; dots(&m, &v, &mut o);
        for (r, x) in m.chunks(RANK).zip(o) { let y: f64 = r.iter().zip(&v).map(|(a, b)| *a as f64 * *b as f64).sum(); assert!((x as f64 - y).abs() < 1e-4); let h: Vec<u16> = r.iter().map(|x| (x.to_bits() >> 16) as u16).collect(); assert!((dot16(&v, &h) as f64 - y).abs() < 1e-4); }
        let mut e: Vec<f32> = (0..1003).map(|i| -(i as f32) * 0.1).collect(); let w = e.clone(); let z = exps(&mut e); assert!((z - e.iter().sum::<f32>()).abs() < 1e-3); for (x, y) in w.iter().zip(&e) { let t = (*x as f64).exp(); assert!((*y as f64 - t).abs() <= 1e-6 * t + 1e-37, "{x} {y} {t}"); }
        let mut l: Vec<f32> = (1..2000).map(|i| (i as f32 * 0.01).powi(3) * 1e-4).collect(); let w = l.clone(); lns(&mut l); for (x, y) in w.iter().zip(&l) { let t = (*x as f64).ln(); assert!((*y as f64 - t).abs() < 3e-6 * (1.0 + t.abs()), "{x} {y} {t}"); }
        assert_eq!(largest(&w[..13]), w[12]);
    }
    #[test]
    fn noise_in_bulk() {
        let z = |i: usize| { let mut x = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15); x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); match i { 0..=30 => (1 << 53) - (1 << i), 31..=60 => 1 << (i - 11), _ => (x ^ (x >> 31)) >> 11 } };
        for t in [0.3f32, 1.0] { let mut o = vec![]; gumbel(100_003, t, z, &mut o); assert_eq!(o.len(), 100_003); for (i, x) in o.iter().enumerate() { let u = -(z(i) as f64 / (1u64 << 53) as f64 - 1.0).ln_1p(); let y = -u.ln() * t as f64; assert!((*x as f64 - y).abs() < 3e-6 * (1.0 + y.abs()), "{i} {x} {y}"); } }
    }
    #[test]
    fn fast_network_is_the_network() {
        fn check<const I: usize, const F: usize, const H: usize, const G: usize, const P: usize, const Q: usize>(s: &mut u64) {
            let n = Net::<I, H, P> { a: std::array::from_fn(|_| std::array::from_fn(|_| rnd(s))), a0: std::array::from_fn(|_| rnd(s)), b: std::array::from_fn(|_| std::array::from_fn(|_| rnd(s))), b0: std::array::from_fn(|_| rnd(s)), c: std::array::from_fn(|_| rnd(s)), c0: rnd(s) }; let q = Fast::<I, F, H, G, P, Q>::new(&n);
            for _ in 0..100 { let x: [f32; I] = std::array::from_fn(|_| rnd(s) * 2.0); let mut h = q.a0; for k in F..I { q.add(&mut h, k, x[k]); } let (a, b) = (n.run(&x).2, q.run(&h, x[..F].try_into().unwrap())); assert!((a - b).abs() < 1e-4 * (1.0 + a.abs()), "{a} {b}"); }
        }
        let mut s = 5; check::<43, 8, 24, 6, 16, 4>(&mut s); check::<46, 21, 28, 7, 16, 4>(&mut s); check::<7, 3, 4, 1, 4, 1>(&mut s);
    }
}
