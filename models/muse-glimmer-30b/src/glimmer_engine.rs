//! Serving engine for Muse Glimmer 1.5: continuous batching over a few slots, prefix reuse, trees of DFlash-2 drafts, per-request telemetry. The target
//! draws every token itself, with random numbers that depend on the seed and the token's number only; drafts save passes and cannot change a token.
use crate::glimmer::{env_usize, soft, Cands, Glimmer, Row, TreeRow, DEEP, TREE_NODES, DROWS, R, VOCAB, WIN};
use crate::glimmer_draft::{Drafter, Req};
use crate::glimmer_net::gumbel;
use crate::glimmer_tree::{build, Ask, Block, Chooser, Node, Pass, Past, Said, Told, Work, SAID};
use crate::glimmer_tree_weights::W;
use crate::server::{Engine, GenRequest, GenStats};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub enum Ev { Tok(u32), Done(GenStats), Err(String) }
pub struct Job { pub r: GenRequest, pub out: Sender<Ev>, pub cancel: Arc<AtomicBool>, pub t0: Instant }
pub struct GlimmerEngine { tx: Mutex<Sender<Job>> }

/// Sampling noise of one request: a standard Gumbel value for every output index and token, computed from the seed. The token with the largest
/// log p + noise is an exact sample from p. The noise does not depend on the model, so a drafter that knows it can tell which of its likely
/// tokens the target will pick: sampled text becomes nearly as easy to draft as greedy text, and the output stays the target's own.
#[derive(Clone, Copy)]
pub struct Noise(pub u64);
fn mix(mut z: u64) -> u64 { z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); z ^ (z >> 31) }
impl Noise {
    pub fn at(self, i: u64, tok: u32) -> f64 {
        let z = mix(mix(self.0.wrapping_add(i.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15))) ^ (tok as u64 + 1).wrapping_mul(0xd6e8feb86659fd93));
        let u = ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64; -(-u.ln()).ln()
    }
    /// The same for many tokens, times t, to about 1e-6: good enough to choose drafts with.
    fn many(self, i: u64, t: f32, toks: &[u32], o: &mut Vec<f32>) {
        if t <= 0.0 { o.resize(o.len() + toks.len(), 0.0); return; } let b = mix(self.0.wrapping_add(i.wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15)));
        gumbel(toks.len(), t, |k| mix(b ^ (toks[k] as u64 + 1).wrapping_mul(0xd6e8feb86659fd93)) >> 11, o)
    }
}

/// The target's sampling distribution of one row: temperature, then top-k, top-p, min-p; best first, sums to 1.
/// Err(()) = the candidate list may not hold every token the settings allow: ask again with the full row.
pub fn target_dist(c: &Cands, r: &GenRequest) -> Result<Vec<(u32, f64)>, ()> {
    if r.temperature <= 0.0 { return Ok(vec![(c.c[0].0, 1.0)]); }
    let (m, t) = (soft(c.c[0].1) as f64, r.temperature as f64);
    let mut d: Vec<(u32, f64)> = c.c.iter().map(|&(i, x)| (i, ((soft(x) as f64 - m) / t).exp() / c.z as f64)).collect();
    let z: f64 = d.iter().map(|x| x.1).sum();
    let mut tot = 1.0;
    if r.top_k > 0 && r.top_k <= d.len() { d.truncate(r.top_k); tot = d.iter().map(|x| x.1).sum(); }
    // (tokens the list leaves out hold 1 - z of the mass; under 1e-5 they cannot matter)
    else if !c.full && z < 1.0 - 1e-5 && (r.top_k > 0 || z < r.top_p as f64 + 1e-5) && !(r.min_p > 0.0 && d.last().unwrap().1 < r.min_p as f64 * d[0].1) { return Err(()); }
    else if c.full { tot = z; }
    if r.top_p < 1.0 { let (mut a, mut k) = (0.0, d.len()); for (i, x) in d.iter().enumerate() { a += x.1; if a >= r.top_p as f64 * tot { k = i + 1; break; } } d.truncate(k); }
    if r.min_p > 0.0 { let lo = r.min_p as f64 * d[0].1; d.retain(|x| x.1 >= lo); }
    let z: f64 = d.iter().map(|x| x.1).sum(); for x in d.iter_mut() { x.1 /= z; }
    Ok(d)
}
/// Output token number `i` of a request, drawn from `d`.
pub fn pick(d: &[(u32, f64)], n: Noise, i: u64) -> u32 {
    if d.len() == 1 { return d[0].0; }
    d.iter().map(|x| (x.1.ln() + n.at(i, x.0), x.0)).max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1))).unwrap().1
}
struct Run { job: Job, pre: usize, next: u32, gen: usize, cached: usize, noise: Noise, t1: Instant, rounds: u64, drafted: u64, accepted: u64, hist: [u32; 17] }
/// `past` holds the tokens of the running request, the pending one included; `said` what the target expected after the rows of its last passes.
struct Slot { toks: Vec<u32>, salt: u64, used: u64, run: Option<Run>, past: Past, said: Said }

pub struct Core { pub g: Glimmer, pub d: Option<Drafter>, slots: Vec<Slot>, clock: u64, pub block: usize, pub rows: usize, pub floor: f32, work: Work, chooser: Chooser, hints: bool, pub t_draft: f64, pub t_verify: f64, pub t_absorb: f64, pub t_part: [f64; 4], pub split: bool, pub rounds: u64, pub fulls: std::cell::Cell<u64>,
    /// rows of the last target pass that the drafter has still to take over: it does so together with the next draft, or before the next prompt chunk
    take: Vec<(i32, i32, i32)>,
    /// GLIMMER_ROUNDS=<file>: every round, for fitting the chooser of the drafts (log_round)
    log: Option<std::io::BufWriter<std::fs::File>> }

impl Core {
    pub fn load(dir: &str, draft: Option<&str>, nslot: usize, ctx: usize, mmax: usize) -> R<Core> {
        let mut g = Glimmer::load(dir, nslot, ctx, mmax)?;
        let d = match draft { Some(p) => Some(Drafter::load(p, &g)?), None => None };
        g.drop_originals();
        Ok(Core { g, d, slots: (0..nslot).map(|_| Slot { toks: vec![], salt: 0, used: 0, run: None, past: Past::new(VOCAB), said: Said::default() }).collect(), clock: 0, block: env_usize("GLIMMER_BLOCK", 16).clamp(2, 16), rows: env_usize("GLIMMER_ROWS", 48).clamp(1, 64), work: Work::default(), chooser: Chooser::new(&W), hints: env_usize("GLIMMER_HINTS", 1) != 0,
                  floor: std::env::var("GLIMMER_FLOOR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.003), t_draft: 0.0, t_verify: 0.0, t_absorb: 0.0, t_part: [0.0; 4], split: env_usize("GLIMMER_SPLIT", 0) != 0, rounds: 0, fulls: Default::default(), take: vec![],
                  log: match std::env::var("GLIMMER_ROUNDS") { Ok(p) => Some(std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(p)?)), Err(_) => None } })
    }
    fn dist(&self, row: usize, c: &Cands, r: &GenRequest) -> R<Vec<(u32, f64)>> {
        if let Ok(d) = target_dist(c, r) { return Ok(d); }
        self.fulls.set(self.fulls.get() + 1);
        let mut v: Vec<(u32, f32)> = self.g.full_row(row)?.into_iter().enumerate().map(|(i, x)| (i as u32, x)).collect();
        v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        target_dist(&Cands { c: v, z: c.z, full: true }, r).map_err(|_| "sampling".into())
    }
    pub fn busy(&self) -> usize { self.slots.iter().filter(|s| s.run.is_some()).count() }
    /// Place a job: on the free slot sharing the longest prefix, or on the least recently used one with that prefix copied in.
    pub fn admit(&mut self, job: Job) -> R<()> {
        self.clock += 1;
        let (p, n) = (&job.r.prompt, job.r.prompt.len());
        let lcp: Vec<usize> = self.slots.iter().map(|s| if s.salt == job.r.salt { s.toks.iter().zip(p).take_while(|(a, b)| a == b).count().min(n - 1) } else { 0 }).collect();
        let best = (0..lcp.len()).max_by_key(|&i| (lcp[i], self.slots[i].run.is_none())).unwrap();
        let free = (0..lcp.len()).filter(|&i| self.slots[i].run.is_none()).min_by_key(|&i| self.slots[i].used).ok_or("no free slot")?;
        let keep = self.slots[best].run.is_some() || (lcp[best] * 2 < self.slots[best].toks.len() && best != free);
        let mut cached = lcp[best]; let sl = if keep { free } else { best };
        if keep && sl != best { if cached >= 256 { self.g.copy_prefix(best, sl, cached)?; if let Some(d) = &self.d { d.copy_prefix(&self.g, best, sl)?; } } else { cached = lcp[sl]; } }
        let s = &mut self.slots[sl];
        s.toks.truncate(0); s.toks.extend(&p[..cached]); s.salt = job.r.salt; s.used = self.clock;
        if self.d.is_some() { s.past.restart(p); } s.said.clear();
        let seed = job.r.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 ^ (self.clock << 48));
        s.run = Some(Run { pre: cached, next: 0, gen: 0, cached, noise: Noise(seed), t1: Instant::now(), rounds: 0, drafted: 0, accepted: 0, hist: [0; 17], job });
        Ok(())
    }
    fn emit(run: &mut Run, t: u32) -> bool {
        run.gen += 1; let _ = run.job.out.send(Ev::Tok(t));
        run.gen < run.job.r.max_tokens && !run.job.r.stop_ids.contains(&t)
    }
    fn finish(&mut self, i: usize) {
        let Some(r) = self.slots[i].run.take() else { return };
        if let Ok(p) = std::env::var("GLIMMER_REC") { record(&p, &r, &self.slots[i].toks); }
        if let Some(f) = &mut self.log { let s = &self.slots[i]; let n = r.job.r.prompt.len(); if s.toks.len() >= n && r.gen > 0 { let mut w = vec![0x474c5254u32, s.used as u32, n as u32, (s.toks.len() + 1) as u32]; w.extend(&s.toks); w.push(r.next); let _ = words(f, &w); let _ = std::io::Write::flush(f); } }
        let (pf, dc) = ((r.t1 - r.job.t0).as_secs_f64(), r.t1.elapsed().as_secs_f64());
        let h: Vec<String> = r.hist.iter().map(|x| x.to_string()).collect();
        eprintln!("glimmer-req: slot={i} prompt={} cached={} prefill={pf:.2}s | gen={} in {dc:.2}s ({:.1} tok/s) | rounds={} accepted={}/{} per-round=[{}] temp={:.2}",
            r.job.r.prompt.len(), r.cached, r.gen, (r.gen.max(1) - 1) as f64 / dc.max(1e-9), r.rounds, r.accepted, r.drafted, h.join(","), r.job.r.temperature);
        let _ = r.job.out.send(Ev::Done(GenStats { prefill_s: pf, decode_s: dc, rounds: r.rounds, drafted: r.drafted, accepted: r.accepted, cached: r.cached as u64 }));
    }
    pub fn fail_all(&mut self, e: &str) { for s in self.slots.iter_mut() { if let Some(r) = s.run.take() { let _ = r.job.out.send(Ev::Err(e.into())); } s.toks.clear(); } }

    /// One scheduling step: a prompt chunk for one waiting slot, then one draft-and-verify round for every generating slot.
    pub fn step(&mut self) -> R<()> {
        for i in 0..self.slots.len() { if self.slots[i].run.as_ref().map_or(false, |r| r.job.cancel.load(Ordering::Relaxed)) { self.finish(i); } }
        let gens = self.slots.iter().filter(|s| s.run.as_ref().map_or(false, |r| r.pre == r.job.r.prompt.len())).count();
        if let Some(i) = (0..self.slots.len()).filter(|&i| self.slots[i].run.as_ref().map_or(false, |r| r.pre < r.job.r.prompt.len())).min_by_key(|&i| self.slots[i].used) { self.prefill(i, if gens > 0 { 512.min(self.g.mmax) } else { self.g.mmax })?; }
        self.round()
    }
    fn settle(&mut self) -> R<()> { if let Some(d) = &self.d { d.absorb(&self.g, &self.take)?; } self.take.clear(); Ok(()) }
    fn prefill(&mut self, i: usize, chunk: usize) -> R<()> {
        self.settle()?;
        let s = &mut self.slots[i]; let run = s.run.as_mut().unwrap();
        let (n, a) = (run.job.r.prompt.len(), run.pre); let e = (a + chunk).min(n); let last = e == n;
        let rows: Vec<Row> = (a..e).map(|p| Row { slot: i, tok: run.job.r.prompt[p], pos: p }).collect();
        let heads = if last { vec![(e - a - 1, run.job.r.temperature)] } else { vec![] };
        self.g.forward(&rows, &heads)?;
        if let Some(d) = &self.d { let from = (n.saturating_sub(WIN + 1)).max(a); let it: Vec<_> = (from..e.max(from)).map(|p| ((p - a) as i32, p as i32, i as i32)).collect(); d.absorb(&self.g, &it)?; }
        s.toks.extend(rows.iter().map(|r| r.tok)); run.pre = e;
        if !last { self.g.s.sync()?; return Ok(()); }
        let c = self.g.cands(1)?; let r = self.slots[i].run.as_ref().unwrap().job.r.clone(); let d = self.dist(0, &c[0], &r)?;
        let run = self.slots[i].run.as_mut().unwrap();
        run.next = pick(&d, run.noise, run.gen as u64); run.t1 = Instant::now(); let t = run.next; let go = Self::emit(run, t);
        self.slots[i].past.push(t); if !go { self.finish(i); }
        Ok(())
    }
    fn round(&mut self) -> R<()> {
        let act: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].run.as_ref().map_or(false, |r| r.pre == r.job.r.prompt.len())).collect();
        if act.is_empty() { return Ok(()); }
        for &i in &act { if self.slots[i].toks.len() + TREE_NODES + 2 >= self.g.cap { self.finish(i); return Ok(()); } }
        let t0 = Instant::now();
        let mut props: Vec<Vec<Node>> = vec![vec![]; act.len()]; let mut kept = vec![];
        if let Some(d) = &self.d {
            let b = self.block.min(DROWS / act.len()).min(16);
            let rq: Vec<Req> = act.iter().map(|&i| { let s = &self.slots[i]; Req { slot: i, pos: s.toks.len(), tok: s.run.as_ref().unwrap().next } }).collect();
            // the likeliest nodes over all slots; a parent is never less likely than its child, so trees stay whole
            let room = self.rows.max(act.len() * 4) - act.len();
            let blocks = d.draft(&self.g, &self.take, &rq, b)?; self.take.clear(); let ta = Instant::now(); self.t_part[0] += (ta - t0).as_secs_f64();
            for (k, (b, &i)) in blocks.iter().zip(&act).enumerate() {
                let s = &self.slots[i]; let r = s.run.as_ref().unwrap(); let noise = |k: usize, toks: &[u32], o: &mut Vec<f32>| r.noise.many((r.gen + k) as u64, r.job.r.temperature, toks, o);
                if self.log.is_some() { kept.push(Block { ids: b.ids.clone(), un: b.un.clone(), h: b.h.clone() }); }
                props[k] = build(&Ask { block: b, books: &d.books, past: &s.past, said: &s.said, noise: &noise }, &self.chooser, &mut self.work, room, self.floor, (r.job.r.max_tokens - r.gen).min(DEEP - 1)); }
            let mut ps: Vec<f32> = props.iter().flatten().map(|n| n.p).collect();
            if ps.len() > room { ps.sort_unstable_by(|a, b| b.total_cmp(a)); let cut = ps[room]; for p in props.iter_mut() { let k = p.iter().position(|n| n.p <= cut).unwrap_or(p.len()); p.truncate(k); } }
        }
        let t1 = Instant::now(); if self.split { self.t_part[1] += (t1 - t0).as_secs_f64(); }
        let (mut rows, mut temps, mut at): (Vec<TreeRow>, Vec<f32>, Vec<usize>) = (vec![], vec![], vec![]);
        for (p, &i) in props.iter().zip(&act) {
            let s = &self.slots[i]; let r = s.run.as_ref().unwrap(); let (a, base) = (rows.len(), s.toks.len()); at.push(a);
            rows.push(TreeRow { slot: i, tok: r.next, pos: base, base, node: -1, path: [255; DEEP] });
            for (k, n) in p.iter().enumerate() { let mut path = rows[(a as i32 + 1 + n.up) as usize].path; path[n.depth] = k as u8; rows.push(TreeRow { slot: i, tok: n.tok, pos: base + 1 + n.depth, base, node: k as i32, path }); }
            temps.resize(rows.len(), r.job.r.temperature);
        }
        self.g.forward_tree(&rows, &temps)?;
        if self.split { let a = Instant::now(); self.g.s.sync()?; self.t_part[2] += (a - t1).as_secs_f64(); self.t_part[3] += a.elapsed().as_secs_f64(); }
        let c = self.g.cands(rows.len())?;
        if let Some(f) = &mut self.log { for (((b, p), &i), &a) in kept.iter().zip(&props).zip(&act).zip(&at) { let s = &self.slots[i]; let r = s.run.as_ref().unwrap(); log_round(f, s.used, s.toks.len(), r, b, p, &c[a..a + 1 + p.len()])?; } }
        if self.d.is_some() && self.hints { for ((p, &i), &a) in props.iter().zip(&act).zip(&at) { let s = &mut self.slots[i]; let t = s.run.as_ref().unwrap().job.r.temperature; let mut o = Pass::default();
            for (j, (r, c)) in rows[a..a + 1 + p.len()].iter().zip(&c[a..]).enumerate() { let (ids, l) = told(c, t); o.row(r.tok, if j == 0 { -1 } else { p[j - 1].up + 1 }, r.pos, Told::new(ids, l)); } s.said.add(o); } }
        let t2 = Instant::now();
        let (mut items, mut done, mut moves) = (vec![], vec![], vec![]);
        for ((p, &i), &a) in props.iter().zip(&act).zip(&at) {
            let r = self.slots[i].run.as_ref().unwrap().job.r.clone();
            // follow the target's own choices down the tree: the output is what plain decoding with the same random numbers gives
            let (mut node, mut go, base, mut took) = (-1i32, true, self.slots[i].toks.len(), vec![]);
            loop {
                let row = (a as i32 + 1 + node) as usize; let dist = self.dist(row, &c[row], &r)?;
                let s = &mut self.slots[i]; let run = s.run.as_mut().unwrap();
                s.toks.push(run.next); items.push((row as i32, (s.toks.len() - 1) as i32, i as i32));
                run.next = pick(&dist, run.noise, run.gen as u64); s.past.push(run.next);
                if !Self::emit(run, run.next) { go = false; break; }
                match p.iter().position(|n| n.up == node && n.tok == run.next) { Some(k) => { node = k as i32; took.push(node); run.accepted += 1; } None => break }
            }
            let j = took.len(); moves.push((i, base, took));
            let run = self.slots[i].run.as_mut().unwrap();
            run.rounds += 1; run.drafted += p.len() as u64; run.hist[j.min(16)] += 1;
            if !go { done.push(i); }
        }
        self.g.compact(&moves)?;
        if self.d.is_some() { self.take = items; if !done.is_empty() { self.settle()?; } }
        for i in done { self.finish(i); }
        self.rounds += 1; self.t_draft += (t1 - t0).as_secs_f64(); self.t_verify += (t2 - t1).as_secs_f64(); self.t_absorb += t2.elapsed().as_secs_f64();
        Ok(())
    }
}

/// GLIMMER_REC=<file>: append each finished request as 4-byte words: magic, prompt length, output length, temperature bits, tokens. For replaying
/// drafts offline (glimmer-replay). Off unless set.
fn record(path: &str, r: &Run, toks: &[u32]) {
    let n = r.job.r.prompt.len(); if toks.len() < n || r.gen == 0 { return; }
    let mut w = vec![0x474c5245u32, n as u32, (toks.len() - n + 1) as u32, r.job.r.temperature.to_bits()]; w.extend_from_slice(toks); w.push(r.next);
    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let f = std::fs::OpenOptions::new().create(true).append(true).open(path);
    if let Err(e) = f.and_then(|mut f| std::io::Write::write_all(&mut f, &b)) { eprintln!("glimmer: cannot record to {path}: {e}"); }
}

fn words(f: &mut impl std::io::Write, w: &[u32]) -> R<()> { let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect(); f.write_all(&b)?; Ok(()) }
/// The target's likeliest tokens after a row and their log-chances at temperature 1; `t` is the one that the row was sampled at.
fn told(c: &Cands, t: f32) -> ([u32; SAID], [f32; SAID]) {
    let m = soft(c.c[0].1); let z = if t == 1.0 { c.z } else { c.c.iter().map(|x| (soft(x.1) - m).exp()).sum() }.ln();
    let at = |i: usize| c.c.get(i).map_or((u32::MAX, -99.0), |x| (x.0, soft(x.1) - m - z)); (std::array::from_fn(|i| at(i).0), std::array::from_fn(|i| at(i).1))
}
/// One round as 4-byte words: magic, request, position of the pending token, output index, seed (2), temperature, nodes, drafted positions; tokens per
/// position; per node token and parent; per row (the pending token first) the target's likeliest tokens and their log-chances at temperature 1; the
/// drafter's tokens, scores, and rows. At the end of a request: magic, request, prompt length, tokens in all, tokens.
fn log_round(f: &mut impl std::io::Write, id: u64, base: usize, r: &Run, b: &Block, p: &[Node], c: &[Cands]) -> R<()> {
    let mut w = vec![0x474c5231u32, id as u32, base as u32, r.gen as u32, r.noise.0 as u32, (r.noise.0 >> 32) as u32, r.job.r.temperature.to_bits(), p.len() as u32, b.ids.len() as u32];
    w.extend(b.ids.iter().map(|x| x.len() as u32));
    for n in p { w.push(n.tok); w.push(n.up as u32); }
    for c in c { let (ids, l) = told(c, r.job.r.temperature); for (t, l) in ids.iter().zip(&l) { w.push(*t); w.push(l.to_bits()); } }
    for x in &b.ids { w.extend(x); } for x in &b.un { w.extend(x.iter().map(|y| y.to_bits())); }
    w.extend(b.h.iter().map(|x| x.to_bits())); words(f, &w)
}

/// Keep this thread (and the ones it starts) on the fastest cores: building a draft tree takes twice as long on the small ones.
fn fast_cores() {
    #[cfg(target_os = "linux")] {
        extern "C" { fn sched_setaffinity(pid: i32, n: usize, mask: *const u64) -> i32; }
        let cap: Vec<u64> = (0..1024).map_while(|i| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/cpu_capacity")).ok()?.trim().parse().ok()).collect();
        let top = cap.iter().max().copied().unwrap_or(0); if cap.iter().all(|&c| c * 10 >= top * 8) { return; }
        let mut m = [0u64; 16]; for (i, &c) in cap.iter().enumerate() { if c * 10 >= top * 8 { m[i / 64] |= 1 << (i % 64); } } unsafe { sched_setaffinity(0, 128, m.as_ptr()); }
    }
}
impl GlimmerEngine {
    pub fn start(dir: &str, draft: Option<String>) -> Result<GlimmerEngine, String> {
        let (tx, rx) = channel::<Job>(); let (rtx, rrx) = channel::<Result<(), String>>(); let dir = dir.to_string();
        std::thread::spawn(move || {
            fast_cores();
            let _dev = match crate::cuda::Device::open(0) { Ok(d) => d, Err(e) => { let _ = rtx.send(Err(e.to_string())); return; } };
            match Core::load(&dir, draft.as_deref(), env_usize("GLIMMER_SLOTS", 4).clamp(1, 16), env_usize("GLIMMER_CTX", 131072), env_usize("GLIMMER_MMAX", 1024)) {
                Ok(c) => { let _ = rtx.send(Ok(())); serve_loop(c, rx) }
                Err(e) => { let _ = rtx.send(Err(e.to_string())); }
            }
        });
        rrx.recv().map_err(|e| e.to_string())??;
        Ok(GlimmerEngine { tx: Mutex::new(tx) })
    }
}
fn serve_loop(mut c: Core, rx: Receiver<Job>) {
    let mut wait: std::collections::VecDeque<Job> = Default::default();
    loop {
        if c.busy() == 0 && wait.is_empty() { match rx.recv() { Ok(j) => wait.push_back(j), Err(_) => return } }
        loop { match rx.try_recv() { Ok(j) => wait.push_back(j), Err(TryRecvError::Empty) => break, Err(_) => return } }
        while c.busy() < c.g.nslot { let Some(j) = wait.pop_front() else { break };
            let n = j.r.prompt.len();
            if j.cancel.load(Ordering::Relaxed) || j.r.client_gone() { continue; }
            if n == 0 || n + 32 > c.g.cap || j.r.prompt.iter().any(|&t| t as usize >= VOCAB) { let _ = j.out.send(Ev::Err(format!("prompt of {n} tokens is over the context limit of {}", c.g.cap))); continue; }
            if let Err(e) = c.admit(j) { eprintln!("glimmer: {e}"); }
        }
        if let Err(e) = c.step() { eprintln!("glimmer: {e}"); c.fail_all(&e.to_string()); }
    }
}
impl Engine for GlimmerEngine {
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let (otx, orx) = channel(); let cancel = Arc::new(AtomicBool::new(false));
        self.tx.lock().unwrap().send(Job { r: r.clone(), out: otx, cancel: cancel.clone(), t0: Instant::now() }).map_err(|_| "engine stopped".to_string())?;
        let mut open = true;
        loop {
            match orx.recv_timeout(std::time::Duration::from_millis(250)) {
                Ok(Ev::Tok(t)) => if open && !emit(t) { open = false; cancel.store(true, Ordering::Relaxed); },
                Ok(Ev::Done(s)) => return Ok(s),
                Ok(Ev::Err(e)) => return Err(e),
                Err(RecvTimeoutError::Timeout) => if open && r.client_gone() { open = false; cancel.store(true, Ordering::Relaxed); },
                Err(RecvTimeoutError::Disconnected) => return Err("engine dropped the request".into()),
            }
        }
    }
}

/// `glimmer-bench <model> <drafter|-> <ids dir> [tokens]`: for every *.ids prompt, greedy without and with the drafter (same text expected) and sampled.
pub fn cli_bench(dir: &str, draft: &str, idsdir: &str, n: usize) -> R<()> {
    fast_cores(); let _d = crate::cuda::Device::open(0)?;
    let mut c = Core::load(dir, (draft != "-").then_some(draft), 2, env_usize("GLIMMER_CTX", 16384), 1024)?;
    let mut f: Vec<_> = std::fs::read_dir(idsdir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map_or(false, |x| x == "ids")).collect(); f.sort();
    let temps: Vec<f32> = std::env::var("GLIMMER_TEMPS").unwrap_or("0,1".into()).split(',').map(|x| x.parse().unwrap()).collect();
    // GLIMMER_KEEP=1: prompts share their beginnings (one slot kept), a seed per prompt, and a total at the end
    let keep = env_usize("GLIMMER_KEEP", 0) != 0; let seed = std::cell::Cell::new(7u64); let mut all = (0usize, 0f64, 0u64);
    let run = |c: &mut Core, p: &[u32], temp: f32| -> R<(Vec<u32>, f64, u64, f64, String)> {
        let (tx, rx) = channel(); (c.t_draft, c.t_verify, c.t_absorb, c.rounds) = (0.0, 0.0, 0.0, 0); c.t_part = [0.0; 4];
        if !keep { for s in c.slots.iter_mut() { s.toks.clear(); } }
        c.admit(Job { r: GenRequest { prompt: p.to_vec(), max_tokens: n, temperature: temp, stop_ids: vec![200001, 200008], top_p: 0.95, top_k: 64, seed: Some(seed.get()), min_p: 0.0, think_end: None, salt: 0, images: vec![], client: None, must: None },
            out: tx, cancel: Arc::new(AtomicBool::new(false)), t0: Instant::now() })?;
        while c.busy() > 0 { c.step()?; }
        let (mut o, mut st) = (vec![], GenStats::default());
        for e in rx { match e { Ev::Tok(t) => o.push(t), Ev::Done(s) => st = s, Ev::Err(e) => return Err(e.into()) } }
        let k = 1e3 / c.rounds.max(1) as f64;
        Ok((o, st.decode_s, st.accepted, st.prefill_s, format!("draft {:.1} verify {:.1} rest {:.1} ms, full rows {}", c.t_draft * k, c.t_verify * k, c.t_absorb * k, c.fulls.take()) + &if c.split { format!(" [drafter {:.2}, tree {:.2}, launch {:.2}, wait {:.2}, candidates {:.2}]", c.t_part[0] * k, (c.t_part[1] - c.t_part[0]) * k, c.t_part[2] * k, c.t_part[3] * k, (c.t_verify - c.t_part[2] - c.t_part[3]) * k) } else { String::new() }))
    };
    for p in &f {
        let ids: Vec<u32> = std::fs::read_to_string(p)?.split_whitespace().map(|x| x.parse().unwrap()).collect(); let name = p.file_stem().unwrap().to_string_lossy();
        if keep { seed.set(seed.get() + 1); }
        for &t in &temps {
            let d = c.d.take(); let base = if std::env::var("GLIMMER_NOBASE").is_err() || d.is_none() { let nn = run(&mut c, &ids, t)?; println!("{name:8} plain t={t}: {} tokens, {:.1} tok/s, prefill {} in {:.2}s", nn.0.len(), (nn.0.len() - 1) as f64 / nn.1, ids.len(), nn.3); Some(nn) } else { None }; c.d = d;
            if c.d.is_none() { continue; }
            let r = run(&mut c, &ids, t)?; let k = r.0.len();
            all.0 += k - 1; all.1 += r.1; all.2 += c.rounds;
            let same = if let Some(b) = &base { format!(" | same as plain for {}/{}", r.0.iter().zip(&b.0).take_while(|(a, b)| a == b).count(), b.0.len()) } else { String::new() };
            println!("{name:8} draft t={t}: {k} tokens, {:.1} tok/s, {:.2} tokens/round, {}{same}", (k - 1) as f64 / r.1, (k - 1) as f64 / c.rounds.max(1) as f64, r.4);
        }
    }
    if all.2 > 0 { println!("all: {} tokens in {:.1} s = {:.2} tok/s, {:.3} tokens/round, {:.2} ms/round", all.0, all.1, all.0 as f64 / all.1, all.0 as f64 / all.2 as f64, all.1 * 1e3 / all.2 as f64); }
    Ok(())
}
/// Requests recorded with GLIMMER_REC: (prompt length, all tokens)
pub fn read_rec(path: &str) -> R<Vec<(usize, Vec<u32>)>> {
    let w: Vec<u32> = std::fs::read(path)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(); let (mut o, mut i) = (vec![], 0);
    while i + 4 <= w.len() { if w[i] != 0x474c5245 { return Err(format!("{path}: bad record at word {i}").into()); } let (n, m) = (w[i + 1] as usize, w[i + 2] as usize); if i + 4 + n + m > w.len() { break; } o.push((n, w[i + 4..i + 4 + n + m].to_vec())); i += 4 + n + m; }
    Ok(o)
}
fn dump(b: &Block, o: &mut Vec<u8>) {
    for k in 0..15 { for i in 0..128 { o.extend_from_slice(&b.ids.get(k).and_then(|x| x.get(i)).copied().unwrap_or(u32::MAX).to_le_bytes()); } }
    for k in 0..15 { for i in 0..128 { o.extend_from_slice(&b.un.get(k).and_then(|x| x.get(i)).copied().unwrap_or(-100.0).to_le_bytes()); } }
    for k in 0..15 * 256 { let x = b.h.get(k).copied().unwrap_or(0.0); o.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes()); }
}
/// `glimmer-replay <model> <drafter> <recorded file> <out dir> [first request] [requests] [most output tokens]`: run recorded requests through the model and write what the drafter proposes
/// at every output position (blocks.bin, 23040 bytes each: ids [15][128], logits [15][128], the selector's hidden state [15][256] as bf16) and the token streams (streams.bin: prompt length, length, tokens).
/// Drafter `-`: write the target's own distributions instead (targets.bin: 64 ids, 64 capped logits best first, z; 516 bytes each).
pub fn cli_replay(dir: &str, draft: &str, rec: &str, out: &str, first: usize, count: usize, most: usize) -> R<()> {
    use std::io::Write;
    const B: usize = 8;
    let _d = crate::cuda::Device::open(0)?; let mut recs = read_rec(rec)?; std::fs::create_dir_all(out)?;
    recs.sort_by(|a, b| a.1.cmp(&b.1));        // requests of one conversation follow each other and share their prompt
    let g = { let mut g = Glimmer::load(dir, 1, 131072, 1024)?; let d = if draft == "-" { None } else { Some(Drafter::load_slots(draft, &g, B)?) }; g.drop_originals(); (g, d) }; let (g, d) = g;
    let (mut fb, mut fs) = (std::io::BufWriter::new(std::fs::File::create(format!("{out}/{}.bin", if d.is_some() { "blocks" } else { "targets" }))?), std::io::BufWriter::new(std::fs::File::create(format!("{out}/{}.bin", if d.is_some() { "streams" } else { "tstreams" }))?));
    let mut have: Vec<u32> = vec![]; let (mut total, t0) = (0usize, Instant::now());
    for (ri, (n, all)) in recs.iter().enumerate().skip(first).take(count) {
        let n = *n; let end = all.len().min(n + most); if n == 0 || end < n + 2 || end + 64 > g.cap { continue; }
        // the drafter needs the features of the window before the output, so at least that much of the prompt runs again
        let lcp = have.iter().zip(all).take_while(|(a, b)| a == b).count().min(n.saturating_sub(WIN + 1)); have.truncate(0); have.extend(&all[..end]);
        let mut a = lcp; while a < n { let e = (a + 1024).min(n); let rows: Vec<Row> = (a..e).map(|p| Row { slot: 0, tok: all[p], pos: p }).collect(); g.forward(&rows, &[])?;
            if let Some(d) = &d { let from = (n.saturating_sub(WIN + 1)).max(a); for c in (from..e.max(from)).collect::<Vec<_>>().chunks(64) { let it: Vec<_> = c.iter().flat_map(|&p| (0..B).map(move |s| ((p - a) as i32, p as i32, s as i32))).collect(); d.absorb(&g, &it)?; } } g.s.sync()?; a = e; }
        fs.write_all(&(n as u32).to_le_bytes())?; fs.write_all(&(end as u32).to_le_bytes())?; for t in &all[..end] { fs.write_all(&t.to_le_bytes())?; }
        for a in (n..end).step_by(DROWS) { let e = (a + DROWS).min(end); let rows: Vec<Row> = (a..e).map(|p| Row { slot: 0, tok: all[p], pos: p }).collect();
            let Some(d) = &d else { g.forward(&rows, &(0..rows.len()).map(|i| (i, 1.0)).collect::<Vec<_>>())?;
                let mut buf = vec![]; for c in g.cands(rows.len())? { for i in 0..64 { buf.extend_from_slice(&c.c.get(i).map_or(u32::MAX, |x| x.0).to_le_bytes()); } for i in 0..64 { buf.extend_from_slice(&c.c.get(i).map_or(-100.0, |x| soft(x.1)).to_le_bytes()); } buf.extend_from_slice(&c.z.to_le_bytes()); }
                fb.write_all(&buf)?; continue; };
            g.forward(&rows, &[])?;
            // slot s drafts at a + 8 k + s and has taken over every position before that
            let mut upto = vec![a; B];
            for p0 in (a..e).step_by(B) { let anchors: Vec<usize> = (p0..(p0 + B).min(e)).collect();
                let mut it = vec![]; for (s, &p) in anchors.iter().enumerate() { while upto[s] < p { it.push(((upto[s] - a) as i32, upto[s] as i32, s as i32)); upto[s] += 1; } } for c in it.chunks(64) { d.absorb(&g, c)?; }
                let rq: Vec<Req> = anchors.iter().enumerate().map(|(s, &p)| Req { slot: s, pos: p, tok: all[p] }).collect();
                let mut buf = Vec::with_capacity(B * 23040); for b in d.draft(&g, &[], &rq, 16)? { dump(&b, &mut buf); } fb.write_all(&buf)?; }
            let mut it = vec![]; for s in 0..B { while upto[s] < e { it.push(((upto[s] - a) as i32, upto[s] as i32, s as i32)); upto[s] += 1; } } for c in it.chunks(64) { d.absorb(&g, c)?; }
        }
        total += end - n; if ri % 10 == 0 { eprintln!("request {ri}: {total} positions, {:.0} s", t0.elapsed().as_secs_f64()); }
    }
    println!("{total} positions in {:.0} s", t0.elapsed().as_secs_f64()); Ok(())
}
/// `glimmer-score <model> <file.ids> [chunk]`: mean loss over consecutive windows, chunks of `chunk` tokens.
pub fn cli_score(dir: &str, ids: &str, win: usize) -> R<()> {
    let _d = crate::cuda::Device::open(0)?;
    let ids: Vec<u32> = std::fs::read_to_string(ids)?.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let g = Glimmer::load(dir, 1, 8192, 1024)?; let (mut nll, mut n, mut top) = (0f64, 0usize, 0usize);
    let t0 = Instant::now();
    for w in ids.chunks(win) { if w.len() < 2 { continue; }
        // the whole window as one prompt pass per 128-row head slice would repeat the body, so step in graphed 128-row passes
        for a in (0..w.len()).step_by(DROWS) { let e = (a + DROWS).min(w.len()); let rows: Vec<Row> = (a..e).map(|p| Row { slot: 0, tok: w[p], pos: p }).collect(); let h: Vec<_> = (0..e - a).map(|i| (i, 1.0)).collect();
            g.forward(&rows, &h)?; let c = g.cands(e - a)?; let mut full: Option<Vec<f32>> = None;
            for p in a..e { if p + 1 >= w.len() { continue; } let (t, c) = (w[p + 1], &c[p - a]);
                let x = c.c.iter().find(|x| x.0 == t).map(|x| x.1); let x = match x { Some(x) => x, None => { if full.is_none() { full = Some(g.logits.download::<f32>((e - a) * VOCAB)?); } full.as_ref().unwrap()[(p - a) * VOCAB + t as usize] } };
                nll -= (soft(x) - soft(c.c[0].1)) as f64 - (c.z as f64).ln(); n += 1; top += (c.c[0].0 == t) as usize; } } }
    println!("loss {:.4} over {n} tokens, top-1 {:.2}% ({:.0}s)", nll / n as f64, 100.0 * top as f64 / n as f64, t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// draws follow the distribution, and neither neighbouring output indices nor neighbouring seeds share noise
    #[test]
    fn pick_is_an_exact_sample() {
        let p = [(7u32, 0.5f64), (8, 0.25), (9, 0.15), (150000, 0.07), (3, 0.03)]; let n = 400_000u64;
        for seed in [0u64, 1, 2, 1 << 48, u64::MAX] {
            let mut c = [0f64; 5]; let mut pair = [[0f64; 5]; 5]; let mut last = 0; let ix = |t: u32| p.iter().position(|x| x.0 == t).unwrap();
            for i in 0..n { let k = ix(pick(&p, Noise(seed), i)); c[k] += 1.0; if i > 0 { pair[last][k] += 1.0; } last = k; }
            let chi: f64 = (0..5).map(|k| { let e = p[k].1 * n as f64; (c[k] - e).powi(2) / e }).sum(); assert!(chi < 23.5, "seed {seed}: chi2 {chi}");        // 4 degrees of freedom, p = 1e-4
            let chi2: f64 = (0..5).flat_map(|a| (0..5).map(move |b| (a, b))).map(|(a, b)| { let e = p[a].1 * p[b].1 * n as f64; (pair[a][b] - e).powi(2) / e }).sum(); assert!(chi2 < 62.0, "seed {seed}: pairs chi2 {chi2}");   // 24 degrees of freedom
        }
        let mut same = 0; for i in 0..100_000u64 { same += (pick(&p, Noise(11), i) == pick(&p, Noise(12), i)) as u32; } let e: f64 = p.iter().map(|x| x.1 * x.1).sum::<f64>() * 1e5; assert!((same as f64 - e).abs() < 800.0, "seeds 11 and 12 agree {same} times, {e} expected");
    }
}
