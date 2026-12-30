//! `relay glimmer-look <model> <drafter> [text files ..]`: makes the file for the drafter's first look (glimmer_look.rs), once, next to the drafter's
//! weights. The model answers a set of prompts (glimmer_samples.rs, or the texts given) with drafts as usual; the rows x that reach the drafter's output
//! matrix W on the way are kept. Wanted are P [r x D] and B [D x r] for which W B P x comes closest to W x over such rows. With C = their second
//! moments (plus a little of the identity, for rows unlike the samples) and G = W'W, the rows of P span the leading directions of G C, and
//! B = C P'. They are found by repeated multiplication, on the CPU. The last prompts are not used for that: they tell how much the first look misses.
use crate::glimmer::{D, R};
use crate::glimmer_chat::{load_tok, render, today};
use crate::glimmer_engine::{Core, Job};
use crate::glimmer_look::{e4m3, CODE, FILE, MAGIC};
use crate::glimmer_samples::{ASKS, TALKS, TOOLS};
use crate::glimmer_net::{ma, V};
use crate::json::Json;
use crate::safetensors::View;
use crate::server::GenRequest;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// numbers per token in the first look; directions (the leading COLS - DIRS are stored twice); directions carried along to find them
const COLS: usize = 1024;
const DIRS: usize = 992;
const WIDE: usize = 1056;
/// samples taken at a time
const N: usize = 1024;

fn threads() -> usize { std::thread::available_parallelism().map_or(8, |n| n.get()) }
/// The products of 4 rows with 4 rows
fn dots(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let n = a[0].len(); let (a, b) = (a.map(|x| &x[..n]), b.map(|x| &x[..n])); let mut s = [[V::of(&[0.0; 4]); 4]; 4];
    for k in (0..n / 4 * 4).step_by(4) { let at = |x: &[f32]| V::of(x[k..k + 4].try_into().unwrap()); let y = b.map(at); for i in 0..4 { let x = at(a[i]); for j in 0..4 { s[i][j] = s[i][j].fma(x, y[j]); } } }
    s.map(|r| r.map(|x| x.sum()))
}
fn four(x: &[f32], i: usize, n: usize) -> [&[f32]; 4] { std::array::from_fn(|k| &x[(i + k) * n..(i + k + 1) * n]) }
/// Every row of `a` times every row of `b` (rows of n numbers, their counts multiples of 4): [rows of a][rows of b]
fn mul(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let (p, q) = (a.len() / n, b.len() / n); let mut o = vec![0f32; p * q]; let next = AtomicUsize::new(0); let parts: Vec<Mutex<&mut [f32]>> = o.chunks_mut(4 * q).map(Mutex::new).collect();
    std::thread::scope(|s| for _ in 0..threads() { s.spawn(|| loop { let i = next.fetch_add(1, Ordering::Relaxed); if i >= parts.len() { break; } let mut o = parts[i].lock().unwrap(); let x = four(a, 4 * i, n);
        for j in (0..q).step_by(4) { let v = dots(x, four(b, j, n)); for k in 0..4 { o[k * q + j..k * q + j + 4].copy_from_slice(&v[k]); } } }); });
    drop(parts); o
}
fn turn(a: &[f32], n: usize) -> Vec<f32> { let p = a.len() / n; let mut o = vec![0f32; a.len()]; for i in 0..p { for j in 0..n { o[j * p + i] = a[i * n + j]; } } o }
/// The sum of x x' over all samples [D][D]; fill(b, out) writes block b of N samples as [D][N], out being zero before
fn moments(blocks: usize, fill: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Vec<f32> {
    const T: usize = 64; let next = AtomicUsize::new(0); let sum = Mutex::new(vec![0f32; D * D]);
    std::thread::scope(|s| for _ in 0..threads().min(blocks) { s.spawn(|| { let (mut g, mut x) = (vec![0f32; D * D], vec![0f32; D * N]);
        loop { let b = next.fetch_add(1, Ordering::Relaxed); if b >= blocks { break; } x.fill(0.0); fill(b, &mut x);
            for t in (0..D).step_by(T) { for j in (t..D).step_by(4) { for i in (t..t + T).step_by(4).take_while(|&i| i <= j) { let v = dots(four(&x, i, N), four(&x, j, N)); for a in 0..4 { for b in 0..4 { g[(i + a) * D + j + b] += v[a][b]; } } } } } }
        for (o, g) in sum.lock().unwrap().iter_mut().zip(&g) { *o += g; } }); });
    let mut g = sum.into_inner().unwrap(); for i in 0..D { for j in 0..i { g[i * D + j] = g[j * D + i]; } } g
}
/// L with L L' = s
fn cholesky(s: &[f32], r: usize) -> Vec<f32> {
    let mut l = vec![0f64; r * r];
    for i in 0..r { for j in 0..=i { let mut x = (s[i * r + j] as f64 + s[j * r + i] as f64) / 2.0; let (a, b) = (&l[i * r..i * r + j], &l[j * r..j * r + j]); let mut t = [0f64; 4]; for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) { for k in 0..4 { t[k] += a[k] * b[k]; } }
        x -= t.iter().sum::<f64>(); for k in j / 4 * 4..j { x -= a[k] * b[k]; } l[i * r + j] = if i == j { x.max(1e-30).sqrt() } else { x / l[j * r + j] }; } }
    l.into_iter().map(|x| x as f32).collect()
}
/// x <- x inv(L'), for the rows of x (r numbers each)
fn solve(l: &[f32], r: usize, x: &mut [f32]) {
    let part = (x.len() / r).div_ceil(threads()) * r;
    std::thread::scope(|s| for x in x.chunks_mut(part) { s.spawn(move || for x in x.chunks_exact_mut(r) { for a in 0..r { let (y, z) = x.split_at_mut(a); let w = &l[a * r..a * r + a]; let mut t = [0f32; 8];
        for (y, w) in y.chunks_exact(8).zip(w.chunks_exact(8)) { for k in 0..8 { t[k] = ma(y[k], w[k], t[k]); } } let mut v: f32 = t.iter().sum(); for k in a / 8 * 8..a { v += y[k] * w[k]; } z[0] = (z[0] - v) / l[a * r + a]; } }); });
}
fn bf16(x: f32) -> u16 { let b = x.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }
/// The rows of q made orthonormal under C: returns [D][k] q' and [D][k] C q'. Rows that were all but parallel (one multiplication by G C turns most of them
/// towards the leading direction) do not survive this in single precision in one go, so a little is added to the diagonal and the whole done three times.
fn orthonormal(c: &[f32], mut q: Vec<f32>) -> (Vec<f32>, Vec<f32>) {
    let k = q.len() / D;
    for pass in 0..3 {
        let mut cq = mul(c, &q, D); let mut s = mul(&q, &turn(&cq, k), D); let d: Vec<f32> = (0..k).map(|i| 1.0 / s[i * k + i].max(1e-30).sqrt()).collect();
        for i in 0..k { for j in 0..k { s[i * k + j] *= d[i] * d[j]; } } if pass < 2 { for i in 0..k { s[i * k + i] += 1e-4; } }
        let l = cholesky(&s, k); let mut qt = turn(&q, D); for x in qt.chunks_exact_mut(k).chain(cq.chunks_exact_mut(k)) { for (x, d) in x.iter_mut().zip(&d) { *x *= d; } }
        solve(&l, k, &mut qt); if pass == 2 { solve(&l, k, &mut cq); return (qt, cq); } q = turn(&qt, k);
    }
    unreachable!()
}
/// P [DIRS][D] and B [DIRS][D] from the second moments of the rows (c) and of the matrix (g), the direction that matters most first
fn directions(g: &[f32], c: &[f32], say: &dyn Fn(String)) -> R<(Vec<u16>, Vec<u16>)> {
    let mut z = 0x9e3779b97f4a7c15u64; let mut q: Vec<f32> = (0..WIDE * D).map(|_| { z ^= z << 13; z ^= z >> 7; z ^= z << 17; (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5 }).collect(); let (mut last, all) = (0f64, { let (mut t, mut i) = (0f64, 0); while i < D { t += g[i * D..(i + 1) * D].iter().zip(&c[i * D..(i + 1) * D]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>(); i += 1; } t });
    for step in 1.. {
        let (qt, cq) = orthonormal(c, q);
        // e: how much of |W x|^2 each direction explains, over all rows x
        let gq = mul(g, &turn(&cq, WIDE), D); let mut e = vec![0f64; WIDE]; for (a, b) in cq.chunks_exact(WIDE).zip(gq.chunks_exact(WIDE)) { for k in 0..WIDE { e[k] += a[k] as f64 * b[k] as f64; } }
        let mut by: Vec<usize> = (0..WIDE).collect(); by.sort_by(|&a, &b| e[b].total_cmp(&e[a])); by.truncate(DIRS); let now: f64 = by.iter().map(|&k| e[k]).sum(); if !now.is_finite() || now < last * 0.99 { return Err("the search for directions broke down".into()); }
        say(format!("step {step}: {DIRS} directions hold all but {:.4} % of the matrix's output, the first {} all but {:.2} %", 100.0 - 100.0 * now / all, COLS - DIRS, 100.0 - 100.0 * by[..COLS - DIRS].iter().map(|&k| e[k]).sum::<f64>() / all));
        if all - now > (all - last) * 0.98 || step == 40 {       // what is still missing hardly shrinks any more
            let (mut p, mut b) = (vec![0u16; DIRS * D], vec![0u16; DIRS * D]);
            for (i, &k) in by.iter().enumerate() { let s = (0..D).map(|d| (qt[d * WIDE + k] as f64).powi(2)).sum::<f64>().sqrt() as f32; for d in 0..D { p[i * D + d] = bf16(qt[d * WIDE + k] / s); b[i * D + d] = bf16(cq[d * WIDE + k] * s); } }
            return Ok((p, b)); }
        last = now; q = turn(&gq, WIDE);
    }
    unreachable!()
}

pub fn cli_make(dir: &str, draft: &str, texts: &[String]) -> R<()> {
    let _d = crate::cuda::Device::open(0)?; let t0 = std::time::Instant::now(); let say = |s: String| println!("[{:4.0} s] {s}", t0.elapsed().as_secs_f64()); let tok = load_tok(dir)?;
    let ask = |t: &str| Json::Obj(vec![("messages".into(), Json::Arr(vec![Json::Obj(vec![("role".into(), Json::Str("user".into())), ("content".into(), Json::Str(t.into()))])]))]);
    let mut asks: Vec<Json> = vec![]; for f in texts { asks.push(ask(&std::fs::read_to_string(f)?)); }
    if asks.is_empty() { for t in TALKS { asks.push(Json::parse(&format!("{{\"tools\":{TOOLS},\"messages\":{t}}}"))?); } asks.extend(ASKS.iter().map(|t| ask(t))); }
    if asks.len() < 4 { return Err("at least 4 texts are needed: some to learn from, some to check with".into()); }
    let ids = asks.iter().map(|b| Ok(tok.encode(&render(b, &today())?))).collect::<Result<Vec<Vec<u32>>, String>>()?;
    // every fifth prompt is kept for the check
    let part = |k: bool| -> Vec<&Vec<u32>> { ids.iter().enumerate().filter(|(i, _)| (i % 5 == 4 || (ids.len() < 5 && *i == 3)) == k).map(|x| x.1).collect() };
    std::env::set_var("GLIMMER_LOOK", "none"); let mut c = Core::load(dir, Some(draft), 4, 16384, 1024)?; let head = c.g.head;
    let rows = |c: &mut Core, list: Vec<&Vec<u32>>| -> R<Vec<u16>> {
        c.d.as_ref().unwrap().seen.replace(Some(vec![])); let mut next = list.iter().enumerate(); let mut left = list.len();
        while left > 0 || c.busy() > 0 {
            while c.busy() < 4 { let Some((i, p)) = next.next() else { break }; left -= 1; let r = GenRequest { prompt: p.to_vec(), max_tokens: 700, temperature: 1.0, stop_ids: vec![200001, 200008], top_p: 0.95, top_k: 64, seed: Some(i as u64), min_p: 0.0, think_end: None, salt: i as u64 + 1, images: vec![], client: None, must: None };
                c.admit(Job { r, out: std::sync::mpsc::channel().0, cancel: Arc::new(AtomicBool::new(false)), t0: std::time::Instant::now() })?; }
            c.step()?; }
        Ok(c.d.as_ref().unwrap().seen.take().unwrap()) };
    let y = rows(&mut c, part(false))?; let held = rows(&mut c, part(true))?; let held = &held[..held.len().min(6000 * D)]; let d = c.d.as_ref().unwrap(); let ids = d.sub_ids().ok_or("the drafter has no output matrix of its own")?.to_vec();
    let exact = d.lists(&c.g, held)?; say(format!("{} rows from {} prompts, {} from others for the check", y.len() / D, part(false).len(), held.len() / D)); drop(c);
    let v = View::open(std::path::Path::new(dir))?; let (codes, scales) = (v.bytes("lm_head.weight").ok_or("no lm_head.weight")?, v.bytes("lm_head.weight_scale").ok_or("no lm_head.weight_scale")?);
    let g = moments(ids.len().div_ceil(N), &|b, x| for (i, &t) in ids.iter().skip(b * N).take(N).enumerate() { let (w, s) = (&codes[t as usize * D / 2..], &scales[t as usize * D / 16..]);
        for k in 0..D { let q = (w[k / 2] >> (4 * (k % 2))) & 15; let a = CODE[(q & 7) as usize] * e4m3(s[k / 16] as usize) * head.g; x[k * N + i] = if q & 8 != 0 { -a } else { a }; } }); say("the matrix's moments".into());
    let n = y.len() / D; let mut m = moments(n.div_ceil(N), &|b, x| for (i, r) in y.chunks_exact(D).skip(b * N).take(N).enumerate() { for k in 0..D { x[k * N + i] = f32::from_bits((r[k] as u32) << 16); } });
    let more = 0.05 * (0..D).map(|i| m[i * D + i] as f64).sum::<f64>() / D as f64; for i in 0..D { m[i * D + i] += more as f32; } for x in m.iter_mut() { *x /= n as f32; } say("the rows' moments".into());
    if let Ok(f) = std::env::var("GLIMMER_DUMP") { for (n, x) in [("g", &g), ("m", &m)] { std::fs::write(format!("{f}.{n}"), x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?; } }
    let (p, b) = directions(&g, &m, &say)?; let (new, file) = (format!("{draft}/{FILE}.new"), format!("{draft}/{FILE}"));
    let mut o: Vec<u8> = [MAGIC, COLS as u32, DIRS as u32, D as u32].iter().flat_map(|x| x.to_le_bytes()).collect(); o.extend(p.iter().chain(&b).flat_map(|x| x.to_le_bytes())); std::fs::write(&new, o)?;
    // the check: the same rows again, now with the first look
    std::env::set_var("GLIMMER_LOOK", &new); let c = Core::load(dir, Some(draft), 1, 4096, 1024)?; let got = c.d.as_ref().unwrap().lists(&c.g, held)?;
    let (mut lost, mut best) = (0f64, 0usize);
    for ((a, s), (b, _)) in exact.iter().zip(&got) { let Some(top) = s.iter().cloned().reduce(f32::max) else { continue }; let z: f64 = s.iter().map(|x| ((x - top) as f64).exp()).sum(); let b: std::collections::HashSet<u32> = b.iter().cloned().collect();
        for (t, s) in a.iter().zip(s) { if !b.contains(t) { lost += ((s - top) as f64).exp() / z; best += (*s == top) as usize; } } }
    std::fs::rename(&new, &file)?; say(format!("{file}: misses {:.3} % of the drafter's probability, and its best token at {best} of {} places", 100.0 * lost / exact.len() as f64, exact.len())); Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_solver() {
        // L of a small matrix, and x inv(L') against the plain definition
        let r = 12; let a: Vec<f32> = (0..r * 16).map(|i| ((i * 7919 % 101) as f32 - 50.0) / 50.0).collect(); let mut s = mul(&a, &a, 16); for i in 0..r { s[i * r + i] += 0.5; }
        let l = cholesky(&s, r); for i in 0..r { for j in 0..r { let v: f32 = (0..r).map(|k| if k <= i && k <= j { l[i * r + k] * l[j * r + k] } else { 0.0 }).sum(); assert!((v - s[i * r + j]).abs() < 1e-4); } }
        let x: Vec<f32> = (0..3 * r).map(|i| (i as f32 * 0.7).sin()).collect(); let mut y = x.clone(); solve(&l, r, &mut y);
        for m in 0..3 { for j in 0..r { let v: f32 = (0..=j).map(|k| y[m * r + k] * l[j * r + k]).sum(); assert!((v - x[m * r + j]).abs() < 1e-4); } }
        assert_eq!(turn(&turn(&x, r), 3), x);
    }
}
