//! Serving engine for Muse Glimmer 1.5: continuous batching over a few slots, prefix reuse, DFlash-2 drafts verified by exact rejection
//! sampling (the output distribution is the target model's), per-request telemetry.
use crate::glimmer::{env_usize, soft, Cands, Glimmer, Row, TreeRow, TREE_NODES, DROWS, R, VOCAB, WIN};
use crate::glimmer_draft::{Drafter, Node, Req};
use crate::server::{Engine, GenRequest, GenStats};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub enum Ev { Tok(u32), Done(GenStats), Err(String) }
pub struct Job { pub r: GenRequest, pub out: Sender<Ev>, pub cancel: Arc<AtomicBool>, pub t0: Instant }
pub struct GlimmerEngine { tx: Mutex<Sender<Job>> }

pub struct Rng(pub u64);
impl Rng {
    pub fn unif(&mut self) -> f64 { self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15); let mut z = self.0; z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb); ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 }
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
pub fn pick(d: &[(u32, f64)], u: f64) -> u32 { let mut a = 0.0; for x in d { a += x.1; if u < a { return x.0; } } d.last().unwrap().0 }
/// The likeliest child of each node in turn: one path.
pub fn chain(t: Vec<Node>) -> Vec<Node> {
    let mut o: Vec<Node> = vec![]; let mut at = -1; for (i, n) in t.into_iter().enumerate() { if n.up == at { at = i as i32; o.push(Node { up: o.len() as i32 - 1, ..n }); } } o
}

struct Run { job: Job, pre: usize, next: u32, gen: usize, cached: usize, rng: Rng, t1: Instant, rounds: u64, drafted: u64, accepted: u64, hist: [u32; 17] }
#[derive(Default)]
struct Slot { toks: Vec<u32>, salt: u64, used: u64, run: Option<Run> }

pub struct Core { pub g: Glimmer, pub d: Option<Drafter>, slots: Vec<Slot>, clock: u64, pub block: usize, pub rows: usize, pub branch: bool, pub floor: f32, pub t_draft: f64, pub t_verify: f64, pub t_absorb: f64, pub rounds: u64, pub fulls: std::cell::Cell<u64> }

impl Core {
    pub fn load(dir: &str, draft: Option<&str>, nslot: usize, ctx: usize, mmax: usize) -> R<Core> {
        let g = Glimmer::load(dir, nslot, ctx, mmax)?;
        let d = match draft { Some(p) => Some(Drafter::load(p, &g)?), None => None };
        Ok(Core { g, d, slots: (0..nslot).map(|_| Slot::default()).collect(), clock: 0, block: env_usize("GLIMMER_BLOCK", 16).clamp(2, 16), rows: env_usize("GLIMMER_ROWS", 24).clamp(1, 64), branch: env_usize("GLIMMER_BRANCH", 1) != 0,
                  floor: std::env::var("GLIMMER_FLOOR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.01), t_draft: 0.0, t_verify: 0.0, t_absorb: 0.0, rounds: 0, fulls: Default::default() })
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
        let seed = job.r.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 ^ (self.clock << 48));
        s.run = Some(Run { pre: cached, next: 0, gen: 0, cached, rng: Rng(seed), t1: Instant::now(), rounds: 0, drafted: 0, accepted: 0, hist: [0; 17], job });
        Ok(())
    }
    fn emit(run: &mut Run, t: u32) -> bool {
        run.gen += 1; let _ = run.job.out.send(Ev::Tok(t));
        run.gen < run.job.r.max_tokens && !run.job.r.stop_ids.contains(&t)
    }
    fn finish(&mut self, i: usize) {
        let Some(r) = self.slots[i].run.take() else { return };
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
    fn prefill(&mut self, i: usize, chunk: usize) -> R<()> {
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
        run.next = pick(&d, run.rng.unif()); run.t1 = Instant::now(); let t = run.next;
        if !Self::emit(run, t) { self.finish(i); }
        Ok(())
    }
    fn round(&mut self) -> R<()> {
        let act: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].run.as_ref().map_or(false, |r| r.pre == r.job.r.prompt.len())).collect();
        if act.is_empty() { return Ok(()); }
        for &i in &act { if self.slots[i].toks.len() + TREE_NODES + 2 >= self.g.cap { self.finish(i); return Ok(()); } }
        let t0 = Instant::now();
        let mut props: Vec<Vec<Node>> = vec![vec![]; act.len()];
        if let Some(d) = &self.d {
            let b = self.block.min(DROWS / act.len()).min(16);
            let rq: Vec<Req> = act.iter().map(|&i| { let s = &self.slots[i]; Req { slot: i, pos: s.toks.len(), tok: s.run.as_ref().unwrap().next } }).collect();
            for (k, (b, &i)) in d.draft(&self.g, &rq, b)?.iter().zip(&act).enumerate() { let r = self.slots[i].run.as_ref().unwrap();
                props[k] = d.tree(b, r.next, TREE_NODES - 1, self.floor, r.job.r.max_tokens - r.gen); if !self.branch { props[k] = chain(std::mem::take(&mut props[k])); } }
            // the likeliest nodes over all slots; a parent is never less likely than its child, so trees stay whole
            let mut ps: Vec<f32> = props.iter().flatten().map(|n| n.p).collect(); let room = (if act.len() > 1 { self.rows.max(32) } else { self.rows }).max(act.len() * 4) - act.len();
            if ps.len() > room { ps.sort_unstable_by(|a, b| b.total_cmp(a)); let cut = ps[room]; for p in props.iter_mut() { let k = p.iter().position(|n| n.p <= cut).unwrap_or(p.len()); p.truncate(k); } }
        }
        let t1 = Instant::now();
        let (mut rows, mut temps, mut at): (Vec<TreeRow>, Vec<f32>, Vec<usize>) = (vec![], vec![], vec![]);
        for (p, &i) in props.iter().zip(&act) {
            let s = &self.slots[i]; let r = s.run.as_ref().unwrap(); let (a, base) = (rows.len(), s.toks.len()); at.push(a);
            rows.push(TreeRow { slot: i, tok: r.next, pos: base, base, node: -1, path: [255; 16] });
            for (k, n) in p.iter().enumerate() { let mut path = rows[(a as i32 + 1 + n.up) as usize].path; path[n.depth] = k as u8; rows.push(TreeRow { slot: i, tok: n.tok, pos: base + 1 + n.depth, base, node: k as i32, path }); }
            temps.resize(rows.len(), r.job.r.temperature);
        }
        self.g.forward_tree(&rows, &temps)?;
        let c = self.g.cands(rows.len())?;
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
                run.next = pick(&dist, run.rng.unif());
                if !Self::emit(run, run.next) { go = false; break; }
                match p.iter().position(|n| n.up == node && n.tok == run.next) { Some(k) => { node = k as i32; took.push(node); run.accepted += 1; } None => break }
            }
            let j = took.len(); moves.push((i, base, took));
            let run = self.slots[i].run.as_mut().unwrap();
            run.rounds += 1; run.drafted += p.len() as u64; run.hist[j.min(16)] += 1;
            if !go { done.push(i); }
        }
        self.g.compact(&moves)?;
        if let Some(d) = &self.d { d.absorb(&self.g, &items)?; }
        for i in done { self.finish(i); }
        self.rounds += 1; self.t_draft += (t1 - t0).as_secs_f64(); self.t_verify += (t2 - t1).as_secs_f64(); self.t_absorb += t2.elapsed().as_secs_f64();
        Ok(())
    }
}

impl GlimmerEngine {
    pub fn start(dir: &str, draft: Option<String>) -> Result<GlimmerEngine, String> {
        let (tx, rx) = channel::<Job>(); let (rtx, rrx) = channel::<Result<(), String>>(); let dir = dir.to_string();
        std::thread::spawn(move || {
            let _dev = match crate::cuda::Device::open(0) { Ok(d) => d, Err(e) => { let _ = rtx.send(Err(e.to_string())); return; } };
            match Core::load(&dir, draft.as_deref(), env_usize("GLIMMER_SLOTS", 4), env_usize("GLIMMER_CTX", 131072), env_usize("GLIMMER_MMAX", 1024)) {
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
    let _d = crate::cuda::Device::open(0)?;
    let mut c = Core::load(dir, (draft != "-").then_some(draft), 2, 16384, 1024)?;
    let mut f: Vec<_> = std::fs::read_dir(idsdir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map_or(false, |x| x == "ids")).collect(); f.sort();
    let temps: Vec<f32> = std::env::var("GLIMMER_TEMPS").unwrap_or("0,1".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let run = |c: &mut Core, p: &[u32], temp: f32| -> R<(Vec<u32>, f64, u64, f64, String)> {
        let (tx, rx) = channel(); (c.t_draft, c.t_verify, c.t_absorb, c.rounds) = (0.0, 0.0, 0.0, 0);
        for s in c.slots.iter_mut() { s.toks.clear(); }
        c.admit(Job { r: GenRequest { prompt: p.to_vec(), max_tokens: n, temperature: temp, stop_ids: vec![200001, 200008], top_p: 0.95, top_k: 64, seed: Some(7), min_p: 0.0, think_end: None, salt: 0, images: vec![], client: None },
            out: tx, cancel: Arc::new(AtomicBool::new(false)), t0: Instant::now() })?;
        while c.busy() > 0 { c.step()?; }
        let (mut o, mut st) = (vec![], GenStats::default());
        for e in rx { match e { Ev::Tok(t) => o.push(t), Ev::Done(s) => st = s, Ev::Err(e) => return Err(e.into()) } }
        let k = 1e3 / c.rounds.max(1) as f64;
        Ok((o, st.decode_s, st.accepted, st.prefill_s, format!("draft {:.1} verify {:.1} rest {:.1} ms, full rows {}", c.t_draft * k, c.t_verify * k, c.t_absorb * k, c.fulls.take())))
    };
    for p in &f {
        let ids: Vec<u32> = std::fs::read_to_string(p)?.split_whitespace().map(|x| x.parse().unwrap()).collect(); let name = p.file_stem().unwrap().to_string_lossy();
        for &t in &temps {
            let d = c.d.take(); let base = if std::env::var("GLIMMER_NOBASE").is_err() || d.is_none() { let nn = run(&mut c, &ids, t)?; println!("{name:8} plain t={t}: {} tokens, {:.1} tok/s, prefill {} in {:.2}s", nn.0.len(), (nn.0.len() - 1) as f64 / nn.1, ids.len(), nn.3); Some(nn) } else { None }; c.d = d;
            if c.d.is_none() { continue; }
            let r = run(&mut c, &ids, t)?; let k = r.0.len();
            let same = if let Some(b) = &base { format!(" | same as plain for {}/{}", r.0.iter().zip(&b.0).take_while(|(a, b)| a == b).count(), b.0.len()) } else { String::new() };
            println!("{name:8} draft t={t}: {k} tokens, {:.1} tok/s, {:.2} tokens/round, {}{same}", (k - 1) as f64 / r.1, (k - 1) as f64 / c.rounds.max(1) as f64, r.4);
        }
    }
    Ok(())
}
/// `glimmer-tree <model> <drafter> <dir of .ids> [tokens]`: draft at every position of the model's own continuations and report tokens per
/// round for each tree size. The token the target produces is looked up in the tree, so this is exact for greedy and for sampling.
pub fn cli_tree(dir: &str, draft: &str, idsdir: &str, n: usize) -> R<()> {
    let _d = crate::cuda::Device::open(0)?;
    let mut c = Core::load(dir, Some(draft), 2, 16384, 1024)?;
    let mut f: Vec<_> = std::fs::read_dir(idsdir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map_or(false, |x| x == "ids")).collect(); f.sort();
    const N: [usize; 8] = [15, 23, 31, 47, 63, 95, 127, 255];
    for p in &f { for temp in [0f32, 1.0] {
        let ids: Vec<u32> = std::fs::read_to_string(p)?.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let (tx, rx) = channel(); for s in c.slots.iter_mut() { s.toks.clear(); }
        c.admit(Job { r: GenRequest { prompt: ids.clone(), max_tokens: n, temperature: temp, stop_ids: vec![200001, 200008], top_p: 0.95, top_k: 64, seed: Some(7), min_p: 0.0, think_end: None, salt: 0, images: vec![], client: None },
            out: tx, cancel: Arc::new(AtomicBool::new(false)), t0: Instant::now() })?;
        while c.busy() > 0 { c.step()?; }
        let mut all = ids.clone(); for e in rx { if let Ev::Tok(t) = e { all.push(t); } }
        let (d, np) = (c.d.as_ref().unwrap(), ids.len()); let mut m = vec![vec![0usize; all.len()]; N.len() + 2]; let (mut rank, mut seen) = ([0usize; 4], 0usize);
        for a in (0..all.len()).step_by(DROWS) { let e = (a + DROWS).min(all.len()); let rows: Vec<Row> = (a..e).map(|p| Row { slot: 1, tok: all[p], pos: p }).collect(); let h: Vec<_> = (0..e - a).map(|i| (i, 1.0)).collect();
            c.g.forward(&rows, &h)?; if a < np { let z = np.min(e); d.absorb(&c.g, &(a..z).map(|p| ((p - a) as i32, p as i32, 1)).collect::<Vec<_>>())?; }
            for p in a.max(np)..e {      // p = the pending token, already chosen; tokens after it are what the target would produce
                let b = &d.draft(&c.g, &[Req { slot: 1, pos: p, tok: all[p] }], 16)?[0]; let rest = &all[p + 1..];
                let t = d.tree(b, all[p], 255, 0.0, 16);
                let walk = |t: &[Node]| { let (mut at, mut k) = (-1i32, 0); while k < rest.len() { match t.iter().position(|x| x.up == at && x.tok == rest[k]) { Some(i) => { at = i as i32; k += 1; } None => break } } k };
                m[0][p] = walk(&chain(t.clone())); for (i, &n) in N.iter().enumerate() { m[i + 1][p] = walk(&t[..n.min(t.len())]); }
                let mut k = 0; while k < rest.len().min(15) && b_has(b, k, rest[k]) { k += 1; } m[N.len() + 1][p] = k;
                if !rest.is_empty() { let q = d.next(b, 0, all[p]); let mut o: Vec<usize> = (0..16).collect(); o.sort_by(|&x, &y| q[y].total_cmp(&q[x])); seen += 1;
                    match o.iter().position(|&i| b.id(0, i) == rest[0]) { Some(0) => rank[0] += 1, Some(1..=3) => rank[1] += 1, Some(_) => rank[2] += 1, None => rank[3] += 1 } }
                d.absorb(&c.g, &[((p - a) as i32, p as i32, 1)])?;
            } }
        let tok = |v: &[usize]| { let (mut p, mut r) = (np, 0); while p < all.len() { p += v[p] + 1; r += 1; } (all.len() - np) as f64 / r as f64 };
        let o: Vec<String> = m.iter().enumerate().map(|(i, v)| format!("{} {:.2}", if i == 0 { "path".into() } else if i > N.len() { "any-of-16".into() } else { format!("{}", N[i - 1]) }, tok(v))).collect();
        println!("{:10} t={temp} {} tokens | per round: {} | first token: best {:.0}% 2-4th {:.0}% 5-16th {:.0}% missing {:.0}%", p.file_stem().unwrap().to_string_lossy(), all.len() - np, o.join("  "), rank[0] as f64 * 100.0 / seen as f64, rank[1] as f64 * 100.0 / seen as f64, rank[2] as f64 * 100.0 / seen as f64, rank[3] as f64 * 100.0 / seen as f64);
    } }
    Ok(())
}
fn b_has(b: &crate::glimmer_draft::Block, k: usize, t: u32) -> bool { k < b.len() && (0..16).any(|i| b.id(k, i) == t) }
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
    println!("loss {:.4} over {n} tokens, top-1 {:.2}%, a4={} ({:.0}s)", nll / n as f64, 100.0 * top as f64 / n as f64, g.a4, t0.elapsed().as_secs_f64());
    Ok(())
}
