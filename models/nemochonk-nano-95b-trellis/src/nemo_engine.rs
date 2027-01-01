//! Serving engine for NemoChonk on `nemo::Nemo`: request queue, sequence slots with prompt-prefix reuse, batched decode
//! with the model's own 3-token MTP drafts (speculative decoding with exact verification), sampling.
//! Scheduling: per pass either one prefill chunk of one sequence, or one verify step for every decoding sequence.
use crate::cuda::DBuf;
use super::nemo::{Nemo, Row, SNAP, VOCAB};
use crate::server::{Engine, GenRequest, GenStats};
use crate::telemetry::{self, Telemetry, Ticket, WorkerState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;
type R<T> = Result<T, Box<dyn std::error::Error>>;

enum Ev { Tok(u32), Done(GenStats), Err(String) }
struct Job { r: GenRequest, out: Sender<Ev>, cancel: Arc<AtomicBool>, ticket: Option<Ticket> }
pub struct NemoEngine { tx: Mutex<Sender<Job>>, telemetry: Option<Arc<Telemetry>>, worker: Arc<WorkerState>, slots: usize, context: usize }

fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x }
    fn unif(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

/// temperature -> softmax -> min_p -> top_k -> top_p -> sample over (token, logit) candidates.  temperature <= 0 is greedy.
/// The candidate list must hold every token within `cut_of` of the best one; anything else in it is ignored.
fn sample(c: &[(u32, f32)], temperature: f32, top_p: f32, top_k: usize, min_p: f32, rng: &mut Rng) -> u32 {
    let (mut bi, mut bv) = (0u32, f32::NEG_INFINITY);
    for &(i, v) in c { if v > bv || (v == bv && i < bi) { bv = v; bi = i; } }
    if temperature <= 0.0 { return bi; }
    let cut = (if min_p > 0.0 { min_p.max(1e-9) } else { 1e-9f32 }).ln() * temperature;
    let mut c: Vec<(u32, f64)> = c.iter().filter(|x| x.1 - bv >= cut).map(|&(i, v)| (i, (((v - bv) / temperature) as f64).exp())).collect();
    c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    if top_k > 0 { c.truncate(top_k); }
    if top_p < 1.0 {
        let tot: f64 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut keep) = (0.0, c.len());
        for (i, x) in c.iter().enumerate() { acc += x.1; if acc >= top_p as f64 * tot { keep = i + 1; break; } }
        c.truncate(keep);
    }
    let tot: f64 = c.iter().map(|x| x.1).sum();
    let mut u = rng.unif() * tot;
    for &(i, p) in &c { u -= p; if u <= 0.0 { return i; } }
    c.last().map(|x| x.0).unwrap_or(bi)
}
/// how far below the best logit a token can be and still be sampled; None = no bound (full distribution needed)
fn cut_of(r: &GenRequest) -> Option<f32> {
    if r.temperature <= 0.0 { Some(0.0) } else if r.min_p > 0.0 { Some(-(r.min_p.max(1e-9)).ln() * r.temperature) } else { None }
}
/// Next-token candidates with exact logits for rows [first, first + cuts.len()) of the last backbone pass: the screened
/// head when every row has a cut, else (or on candidate overflow) the full head.
fn dists(m: &Nemo, first: usize, cuts: &[Option<f32>]) -> R<Vec<Vec<(u32, f32)>>> {
    if cuts.iter().all(|c| c.is_some()) {
        if let Some(d) = m.candidates(first, &cuts.iter().map(|c| c.unwrap()).collect::<Vec<_>>())? { return Ok(d); }
    }
    let lg = m.logits(first, cuts.len())?;
    Ok((0..cuts.len()).map(|r| {
        let l = &lg[r * VOCAB..(r + 1) * VOCAB];
        let bv = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        // without a cut keep everything within 40 logits of the best (probability ratio below 1e-17 at temperature 1)
        l.iter().enumerate().filter(|(_, &v)| bv - v <= cuts[r].unwrap_or(40.0)).map(|(i, &v)| (i as u32, v)).collect()
    }).collect())
}

#[derive(Clone, Copy, Debug)]
struct DraftNode { tok: u32, parent: i32, prob: f32 }

struct Seq {
    job: Job, t0: Instant, slot: usize, fed: usize, gen: usize, rng: Rng, t_first: Option<Instant>, cached: usize,
    /// sampled, already sent, not yet run through the backbone; `drafts` (linear) or `tree` (branching) are the MTP guesses after it
    next: Option<u32>, /// times a shorter prompt was read first
    passed: u32, drafts: Vec<u32>, dprob: Vec<f32>, tree: Vec<DraftNode>, out: Vec<u32>, used_id: u64, look: Lookup,
    /// the prompt's `keys`, and where to leave save points while reading it
    key: Vec<u64>, marks: Vec<(usize, u8)>,
    /// resumed exactly at a save point: its last hidden state is row 0 of the backbone output until sampled
    at_ck: bool, rounds: u64, drafted: u64, accepted: u64,
    /// embeddings `[N_img_tokens, 3072]` BF16 on GPU of the pictures still to be read, and their `[IMG]` prompt positions
    img_embs: Option<DBuf>, img_pos: Vec<usize>,
}
/// prompt lookup: where the last three tokens occurred before in this request (prompt + output)
#[derive(Default)]
struct Lookup { ctx: Vec<u32>, idx: std::collections::HashMap<[u32; 3], u32>, done: usize }
impl Lookup {
    /// (length of the match that ends at the last token, up to `max` tokens that followed it last time)
    fn find(&mut self, max: usize) -> Option<(usize, &[u32])> {
        let n = self.ctx.len();
        for i in self.done.max(3)..n { self.idx.insert([self.ctx[i - 3], self.ctx[i - 2], self.ctx[i - 1]], i as u32); }     // the current end is not a source
        self.done = self.done.max(n);
        if n < 4 { return None; }
        let j = *self.idx.get(&[self.ctx[n - 3], self.ctx[n - 2], self.ctx[n - 1]])? as usize;
        let mut l = 3;
        while l < 16 && j > l && self.ctx[j - l - 1] == self.ctx[n - l - 1] { l += 1; }
        Some((l, &self.ctx[j..n.min(j + max)]))
    }
}
/// what a slot has read: one key per prompt token (`keys`), as far as its save points reach or further
#[derive(Default)]
struct Hist { key: Vec<u64>, busy: bool, salt: u64, used: u64 }

const IMG: u32 = 10;
/// Tokens a message of a user or of a tool begins with.  Text in a message never becomes one of these.
const STARTS: [u32; 2] = [3, 7];
/// Where a prompt is worth a save point while it is read (tokens read, `keep` of `Save`), ascending: the end of the
/// instructions, which the next new chat shares; where the last messages begin; and at growing distances from the end, so
/// that a different last sentence does not cost the whole text again.  `cut`: see `Place`.
fn marks(p: &[u32], cut: usize) -> Vec<(usize, u8)> {
    let n = p.len();
    let starts: Vec<usize> = (32..n).filter(|&i| STARTS.contains(&p[i])).collect();
    let mut v: Vec<(usize, u8)> = starts.iter().rev().take(3).map(|&i| (i, 0)).collect();
    if let Some(&i) = starts.first() { if i >= 256 { v.push((i, 2)); } }
    if cut > 0 { v.push((cut, 1)); }
    v.extend([64, 256, 1024, 4096].iter().filter(|&&b| n > b + b / 2).map(|&b| (n - b, 0)));
    // of marks closer than 32 tokens one is enough: the one to keep longest, else the earlier
    v.sort_by_key(|&(l, k)| (std::cmp::Reverse(k), l));
    let mut out: Vec<(usize, u8)> = vec![];
    for x in v { if out.iter().all(|y| y.0.abs_diff(x.0) >= 32) { out.push(x); } }
    out.sort();
    out
}
/// One key per prompt token to compare prompts by: the token, or for an `[IMG]` token the picture it belongs to. So two
/// prompts are the same up to where a picture differs, and a picture added later changes nothing before it.
fn keys(prompt: &[u32], images: &[(u64, usize)]) -> Vec<u64> {
    let mut im = images.iter().flat_map(|&(hash, n)| std::iter::repeat(hash | 1 << 63).take(n));
    prompt.iter().map(|&t| if t == IMG { im.next().unwrap_or(t as u64) } else { t as u64 }).collect()
}
/// Embeddings a picture has in the prompt.
fn img_len(im: &crate::server::ImageInput) -> usize { (im.hp / 2) * (im.wp / 2) }

/// Where a prompt goes: slot `to`, going on from `n` tokens that slot `from` has a save point for (0 = from the start).
/// `cut`: where the prompt leaves what some slot has read, if that is well past `n`: worth a save point of its own, for
/// what two prompts share (instructions and tools, a chat before an edited message) a third one may share too.
#[derive(Debug, PartialEq)]
struct Place { to: usize, from: usize, n: usize, cut: usize }
const CUT_MIN: usize = 512;
fn place(hist: &[Hist], saves: &[Vec<usize>], key: &[u64], salt: u64) -> Option<Place> {
    let same: Vec<usize> = hist.iter().map(|h| if h.salt == salt { common_prefix(&h.key, key) } else { 0 }).collect();
    let at: Vec<usize> = same.iter().zip(saves).map(|(&c, s)| s.iter().copied().filter(|&l| l <= c).max().unwrap_or(0)).collect();
    let n = *at.iter().max()?;
    let far = *same.iter().max()?;
    let cut = if far >= n + CUT_MIN && far < key.len() { far } else { 0 };
    let free = || (0..hist.len()).filter(|&i| !hist[i].busy);
    // The oldest free slot; an unused one before all others.
    let old = free().min_by_key(|&i| (!hist[i].key.is_empty(), hist[i].used))?;
    if n == 0 { return Some(Place { to: old, from: old, n, cut }); }
    // Going on in the same slot drops what it read after `n`. That is right for the next message of a chat and for a small
    // step back; a prompt that shares only the beginning gets a copy, and the other chat keeps its place.
    let lost = |i: usize| hist[i].key.len() - n;
    if let Some(i) = free().filter(|&i| at[i] == n && lost(i) * 4 <= hist[i].key.len()).min_by_key(|&i| (lost(i), hist[i].used)) { return Some(Place { to: i, from: i, n, cut }); }
    let from = if at[old] == n { old } else { (0..hist.len()).find(|&i| at[i] == n)? };
    Some(Place { to: old, from, n, cut })
}

impl NemoEngine {
    pub fn start(dir: &str) -> Result<NemoEngine, String> {
        let (tx, rx) = channel::<Job>();
        let (rtx, rrx) = channel::<Result<(), String>>();
        let dir = dir.to_string();
        let (nslot, maxpos, mmax) = (env_usize("NEMO_SLOTS", 4), env_usize("NEMO_MAXPOS", 131072), env_usize("NEMO_MMAX", 8192));
        let telemetry = telemetry::metrics_enabled().then(|| Telemetry::new(nslot, maxpos));
        let worker_telemetry = telemetry.clone();
        let worker = WorkerState::new();
        let thread_worker = worker.clone();
        std::thread::spawn(move || {
            let mut m = match Nemo::load(&dir, nslot, maxpos, mmax) { Ok(m) => m, Err(e) => { let _ = rtx.send(Err(e.to_string())); return; } };
            let _worker = thread_worker.started();
            let _ = rtx.send(Ok(()));
            if let Err(e) = run(&mut m, rx, worker_telemetry.as_deref()) { eprintln!("nemo: engine loop died: {e}"); }
        });
        rrx.recv().map_err(|e| e.to_string())??;
        Ok(NemoEngine { tx: Mutex::new(tx), telemetry, worker, slots: nslot, context: maxpos })
    }
}

impl Engine for NemoEngine {
    fn context(&self) -> Option<usize> { Some(self.context) }
    fn telemetry(&self) -> Option<&Arc<Telemetry>> { self.telemetry.as_ref() }
    fn worker_running(&self) -> Option<bool> { Some(self.worker.running()) }
    fn slots(&self) -> Option<usize> { Some(self.slots) }
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let (otx, orx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.tx.lock().unwrap().send(Job { r: r.clone(), out: otx, cancel: cancel.clone(), ticket: self.telemetry.as_ref().map(|t| t.enqueue()) }).map_err(|_| "engine stopped".to_string())?;
        let mut open = true;
        loop {
            match orx.recv_timeout(std::time::Duration::from_millis(250)) {
                Ok(Ev::Tok(t)) => { if open && !emit(t) { open = false; cancel.store(true, Ordering::Relaxed); } }
                Ok(Ev::Done(s)) => return Ok(s),
                Ok(Ev::Err(e)) => return Err(e),
                // no token for a while: still queued or reading the prompt; stop that when the client has left
                Err(RecvTimeoutError::Timeout) => if open && r.client_gone() { open = false; cancel.store(true, Ordering::Relaxed); },
                Err(RecvTimeoutError::Disconnected) => return Err("engine dropped the request".into()),
            }
        }
    }
}

/// NEMO_DLOG=<file>: record the drafter for offline policy replay. Every pass verifies one row, so each output position gets a
/// full draft chain; lines `d <seq> <position> <token>:<probability> ..` and, at the end, `t <seq> <temperature> <prompt len> <tokens>`.
fn dlog() -> Option<&'static Mutex<std::fs::File>> {
    static V: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("NEMO_DLOG").ok().and_then(|f| std::fs::OpenOptions::new().create(true).append(true).open(f).ok()).map(Mutex::new)).as_ref()
}
fn finish(s: Seq, hist: &mut [Hist]) {
    if let Some(f) = dlog() {
        use std::io::Write;
        let j = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ");
        let _ = writeln!(f.lock().unwrap(), "t {} {} {} {} {}", s.used_id, s.job.r.temperature, s.job.r.prompt.len(), j(&s.job.r.prompt), j(&s.out));
    }
    hist[s.slot].busy = false;
    let now = Instant::now();
    let tf = s.t_first.unwrap_or(now);
    let _ = s.job.out.send(Ev::Done(GenStats { prefill_s: (tf - s.t0).as_secs_f64(), decode_s: (now - tf).as_secs_f64(), rounds: s.rounds, drafted: s.drafted, accepted: s.accepted, cached: s.cached as u64 }));
}

/// Send token `t` of sequence `s`; false when the sequence must end here (stop token or token budget).
fn send(s: &mut Seq, t: u32) -> bool {
    if s.t_first.is_none() { s.t_first = Some(Instant::now()); if let Some(ticket) = &mut s.job.ticket { ticket.first_token(); } }
    let stop = s.job.r.stop_ids.contains(&t);
    if !stop { if let Some(ticket) = &mut s.job.ticket { ticket.generated(); } }
    s.gen += 1;
    if dlog().is_some() { s.out.push(t); }
    if s.look.ctx.is_empty() { s.look.ctx = s.job.r.prompt.clone(); }
    s.look.ctx.push(t);
    let _ = s.job.out.send(Ev::Tok(t));
    !(stop || s.gen >= s.job.r.max_tokens)
}
fn draw(s: &mut Seq, c: &[(u32, f32)]) -> u32 {
    let r = &mut s.job.r;
    let t = sample(c, r.temperature, r.top_p, r.top_k, r.min_p, &mut s.rng);
    match &mut r.must { Some(q) => q.pass(t), None => t }
}

/// Which drafts are worth verifying. One more row costs a pass about ROW_MS, one more draft step STEP_MS; a token is worth the
/// time the engine spends per token (a fixed estimate from the number of decoding sequences, so drafting never depends on
/// timing). A draft is kept while the probability that it and all before it are right pays for its row.
/// The probabilities are calibrated on 13,306 positions of 48 answers (work of 2026-12-22, same fit on both halves).
fn env_f32(k: &str, d: f32) -> f32 { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }
fn nq_policy() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("NEMO_NQ").is_ok() && env_usize("NEMO_NQ_POLICY", 1) != 0) }
fn row_ms() -> f32 { static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new(); *V.get_or_init(|| env_f32("NEMO_ROW_MS", if nq_policy() { 1.25 } else { 2.0 })) }
fn step_ms() -> f32 { static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new(); *V.get_or_init(|| env_f32("NEMO_STEP_MS", if nq_policy() { 0.62 } else { 0.75 })) }
fn pay(ns: usize) -> f32 {
    let (r, b, sl) = if nq_policy() { (row_ms(), env_f32("NEMO_BASE_MS", 12.2), env_f32("NEMO_SLOPE_MS", 3.0)) } else { (row_ms(), 13.6, 4.8) };
    1.1 * r * 1.95 * ns as f32 / (b + sl * ns as f32)
}
/// probability that a draft of MTP confidence `p` is right
fn calib(p: f32) -> f32 { let p = p.clamp(1e-4, 1.0 - 1e-4); 1.0 / (1.0 + (-(0.633 * (p / (1.0 - p)).ln() - 0.702)).exp()) }
/// probability that a looked-up token is right: match length, whether its first token is also the MTP head's first guess, depth
fn look_p(l: usize, agree: bool, d: usize) -> f32 {
    let c = match l { 0..=3 => 0, 4 => 1, 5..=7 => 2, 8..=15 => 3, _ => 4 };
    let t = match (agree, d) { (true, 0) => [0.92, 0.94, 0.97, 0.98, 0.99], (true, _) => [0.70, 0.83, 0.83, 0.86, 0.98], (false, 0) => [0.11, 0.14, 0.32, 0.43, 0.72], (false, _) => [0.67, 0.79, 0.85, 0.80, 0.97] };
    t[c]
}
/// what the next draft step is expected to add to the probability of the chain
const NEXT_P: f32 = 0.65;

/// which draft table fits the live sequences: whether the frequent tokens cover their last 64 tokens at least as well as the first ids
fn use_frequent(m: &Nemo, seqs: &[Seq], live: &[usize]) -> bool {
    let (mut f, mut g) = (0usize, 0usize);
    for &i in live { let c = &seqs[i].look.ctx; for &t in &c[c.len().saturating_sub(64)..] { f += m.frequent[t as usize] as usize; g += ((t as usize) < m.draft_vocab) as usize; } }
    f >= g
}
/// NEMO_TREE (default on when NEMO_DRAFT_RULE=1 and NEMO_DLOG is unset): adaptive best-first branching draft trees.
fn tree_on() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_TREE", 1) != 0 && draft_rule() && dlog().is_none()) }
fn tree_max_ns() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_TREE_MAX_NS", 2)) }
fn tree_scale() -> f32 { static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new(); *V.get_or_init(|| env_f32("NEMO_TREE_SCALE", 1.15)) }
fn tree_fan0() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_TREE_FAN0", 4).clamp(1, 4)) }
fn tree_fan1() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_TREE_FAN1", 2).clamp(1, 4)) }
fn tree_max(ns: usize) -> usize {
    match ns {
        1 => env_usize("NEMO_TREE_MAX1", 11),
        2 => env_usize("NEMO_TREE_MAX2", 7),
        _ => env_usize("NEMO_TREE_MAX4", 5),
    }.clamp(1, SNAP - 1)
}
/// Calibrated probabilities for top-4 MTP candidates at one node.
fn calib_top4(c: &[(u32, f32); 4]) -> [f32; 4] {
    let q0 = calib(c[0].1);
    let rem = (1.0 - q0).max(0.0);
    let denom = (1.0 - c[0].1).max(1e-4);
    let sc = tree_scale();
    let mut out = [q0, 0.0, 0.0, 0.0];
    let mut acc = q0;
    for r in 1..4 {
        let q = (rem * (c[r].1 / denom) * sc).min((0.98 - acc).max(0.0));
        out[r] = q;
        acc += q;
    }
    out
}
/// Reorder a sequence's BFS draft tree (parent 0 = root, 1.. = draft idx+1) into DFS pre-order (highest-prob child first)
/// so nm_gdp_rec_tree has zero reloads along the primary branch and commit_tree has zero KV moves when the primary branch hits.
fn dfs_order_tree(nodes: &[(u32, i32, f32)]) -> Vec<DraftNode> {
    let n = nodes.len();
    if n == 0 { return vec![]; }
    let mut children: Vec<Vec<usize>> = vec![vec![]; n + 1];
    for (idx, &(_, par, _)) in nodes.iter().enumerate() {
        children[par as usize].push(idx);
    }
    for ch in &mut children {
        ch.sort_by(|&a, &b| nodes[b].2.partial_cmp(&nodes[a].2).unwrap_or(std::cmp::Ordering::Equal));
    }
    let mut out = Vec::with_capacity(n);
    fn visit(old_node: usize, new_par: i32, nodes: &[(u32, i32, f32)], children: &[Vec<usize>], out: &mut Vec<DraftNode>) {
        for &ch in &children[old_node] {
            let new_idx = out.len() + 1;
            out.push(DraftNode { tok: nodes[ch].0, parent: new_par, prob: nodes[ch].2 });
            visit(ch + 1, new_idx as i32, nodes, children, out);
        }
    }
    visit(0, 0, nodes, &children, &mut out);
    out
}
/// Batched adaptive best-first MTP tree drafting for `live0` sequences.
fn draft_tree(m: &mut Nemo, seqs: &mut [Seq], rows0: Vec<Row>, src0: Vec<usize>, live0: Vec<usize>, pick0: Vec<usize>) -> R<()> {
    if !m.has_mtp() || live0.is_empty() { return Ok(()); }
    for &i in &live0 { seqs[i].drafts.clear(); seqs[i].dprob.clear(); seqs[i].tree.clear(); }
    let ns = live0.len();
    let thr = pay(ns);
    let dmax = draft_max();
    let per_cap = (m.lmax / ns).saturating_sub(1).min(SNAP - 1).min(tree_max(ns));
    if per_cap == 0 { return Ok(()); }
    let freq = use_frequent(m, seqs, &live0);
    // Step 0: catch-up + root MTP pass (same single pass as linear drafting)
    m.mtp_ex(&rows0, false, &src0, false)?;
    let top4 = m.draft_top4_at(&pick0, freq)?;
    // Per-sequence tree builder state (indexed by k in 0..ns)
    struct St {
        seq_i: usize, slot: usize, mtp_base: usize,
        nodes: Vec<(u32, i32, f32)>, // (tok, verify_parent 0=root / 1..=draft_idx+1, cum_prob)
        mtp_kv_used: usize,
    }
    let mut sts: Vec<St> = live0.iter().enumerate().map(|(k, &i)| {
        let sl = seqs[i].slot;
        St { seq_i: i, slot: sl, mtp_base: rows0[pick0[k]].pos + 1, nodes: Vec::with_capacity(per_cap), mtp_kv_used: 0 }
    }).collect();
    // Active frontier entries to expand at step 1..dmax-1
    struct Front { st_k: usize, verify_id: i32, tok: u32, cum: f32, src_hm: usize, par_mask: u32 }
    let mut front: Vec<Front> = vec![];
    let step_cost = thr * (step_ms() / row_ms());
    let (fan0, fan1) = (tree_fan0(), tree_fan1());
    for k in 0..ns {
        let i = sts[k].seq_i;
        // Prompt lookup check (identical rule to linear draft_chain)
        if let Some((l, cn)) = seqs[i].look.find(SNAP - 1) {
            let agree = !cn.is_empty() && cn[0] == top4[k][0].0;
            let (mut c, mut n, mut e) = (1f32, 0usize, 0f32);
            for q in 0..cn.len().min(per_cap) { c *= look_p(l, agree, q); if c < thr { break; } n += 1; e += c; }
            let em = calib(top4[k][0].1) * (1.0 + NEXT_P + NEXT_P * NEXT_P);
            if n > 0 && e - thr * n as f32 > em - thr * (3.0 + 2.0 * step_ms() / row_ms()) {
                seqs[i].drafts = cn[..n].to_vec();
                for (q, &tk) in cn[..n].iter().enumerate() { seqs[i].tree.push(DraftNode { tok: tk, parent: q as i32, prob: 1.0 }); }
                continue;
            }
        }
        let qs = calib_top4(&top4[k]);
        for r in 0..fan0 {
            let c = qs[r];
            if c < thr || sts[k].nodes.len() >= per_cap { break; }
            let tk = top4[k][r].0;
            let vid = (sts[k].nodes.len() + 1) as i32;
            sts[k].nodes.push((tk, 0, c));
            if dmax > 1 && c * NEXT_P >= thr && sts[k].nodes.len() < per_cap && sts[k].mtp_base + sts[k].mtp_kv_used + 2 < m.maxpos {
                front.push(Front { st_k: k, verify_id: vid, tok: tk, cum: c, src_hm: pick0[k], par_mask: 0 });
            }
        }
    }
    for step in 1..dmax {
        if front.is_empty() { break; }
        // Amortize the single batched MTP step cost across all profitable frontier branches!
        front.retain(|f| sts[f.st_k].nodes.len() < per_cap && f.cum * NEXT_P >= thr);
        if front.is_empty() { break; }
        front.sort_by(|a, b| b.cum.partial_cmp(&a.cum).unwrap_or(std::cmp::Ordering::Equal));
        let max_batch = env_usize("NEMO_TREE_BATCH", 8).clamp(1, 24);
        front.truncate(max_batch);
        let net_gain: f32 = front.iter().map(|f| f.cum * NEXT_P - thr).sum();
        if net_gain < step_cost { break; }
        let (mut nrows, mut nsrc, mut ntbase, mut ntmask, mut fmasks) = (vec![], vec![], vec![], vec![], vec![]);
        let mut kept: Vec<usize> = vec![];
        for (fi, f) in front.iter().enumerate() {
            let st = &mut sts[f.st_k];
            if st.nodes.len() >= per_cap || st.mtp_kv_used >= 30 || st.mtp_base + st.mtp_kv_used + 2 >= m.maxpos { continue; }
            let slot_idx = st.mtp_kv_used;
            st.mtp_kv_used += 1;
            let mask = f.par_mask | (1u32 << slot_idx);
            nrows.push(Row { slot: st.slot, tok: f.tok, pos: st.mtp_base + slot_idx });
            nsrc.push(f.src_hm);
            ntbase.push(st.mtp_base as i32);
            ntmask.push(mask);
            fmasks.push(mask);
            kept.push(fi);
        }
        if nrows.is_empty() { break; }
        m.mtp_ex_tree(&nrows, true, &nsrc, Some(&ntbase), Some(&ntmask), false)?;
        let pick: Vec<usize> = (0..nrows.len()).collect();
        let t4 = m.draft_top4_at(&pick, freq)?;
        // Collect candidate children per sequence, add best-first up to per_cap
        let fan = if step == 1 { fan1 } else { 1 };
        let mut per_seq_cand: Vec<Vec<(f32, u32, i32, usize, u32)>> = vec![vec![]; ns]; // (cum, tok, verify_par, hm_row, par_mask)
        for (bi, &fi) in kept.iter().enumerate() {
            let f = &front[fi];
            let qs = calib_top4(&t4[bi]);
            for r in 0..fan {
                let c = f.cum * qs[r];
                if c < thr { break; }
                per_seq_cand[f.st_k].push((c, t4[bi][r].0, f.verify_id, bi, fmasks[bi]));
            }
        }
        let mut next_front: Vec<Front> = vec![];
        for k in 0..ns {
            let cands = &mut per_seq_cand[k];
            cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for &(c, tk, vpar, hm_row, pmask) in cands.iter() {
                if sts[k].nodes.len() >= per_cap { break; }
                let vid = (sts[k].nodes.len() + 1) as i32;
                sts[k].nodes.push((tk, vpar, c));
                if step + 1 < dmax && c * NEXT_P >= thr && sts[k].nodes.len() < per_cap {
                    next_front.push(Front { st_k: k, verify_id: vid, tok: tk, cum: c, src_hm: hm_row, par_mask: pmask });
                }
            }
        }
        front = next_front;
    }
    for st in sts {
        let s = &mut seqs[st.seq_i];
        if !s.tree.is_empty() { continue; } // prompt lookup already filled it
        s.tree = dfs_order_tree(&st.nodes);
        // Also populate `drafts` if pure linear chain (fast path)
        if s.tree.iter().enumerate().all(|(k, nd)| nd.parent == k as i32) {
            s.drafts = s.tree.iter().map(|nd| nd.tok).collect();
            s.dprob = s.tree.iter().map(|nd| nd.prob).collect();
        }
    }
    Ok(())
}
/// MTP draft chain for `live` sequences: step 0 runs `rows0` (from backbone `hfin` at `src0`), which may include
/// catch-up positions before each sequence's latest position at `pick0[k]`. Subsequent steps chain from `b.hm`.
fn draft_chain(m: &mut Nemo, seqs: &mut [Seq], rows0: Vec<Row>, src0: Vec<usize>, live0: Vec<usize>, pick0: Vec<usize>) -> R<()> {
    if tree_on() && live0.len() <= tree_max_ns() { return draft_tree(m, seqs, rows0, src0, live0, pick0); }
    if !m.has_mtp() || live0.is_empty() { return Ok(()); }
    for &i in &live0 { seqs[i].drafts.clear(); seqs[i].dprob.clear(); seqs[i].tree.clear(); }
    let rule = draft_rule();
    let (conf, thr) = (draft_conf(), pay(live0.len()));
    let dmax = draft_max();
    let (mut rows, mut src, mut live, mut pick) = (rows0, src0, live0, pick0);
    let mut cum: Vec<f32> = vec![1.0; live.len()];
    let freq = use_frequent(m, seqs, &live);
    for step in 0..dmax {
        m.mtp_ex(&rows, step > 0, &src, false)?;
        let d = m.draft_tokens_at(&pick, freq)?;
        let (mut nrows, mut nsrc, mut nlive, mut ncum) = (vec![], vec![], vec![], vec![]);
        for (k, &i) in live.iter().enumerate() {
            if rule && step == 0 {
                // text that repeats: copy what followed last time when that is worth more than the MTP chain
                let s = &mut seqs[i];
                if let Some((l, cn)) = s.look.find(SNAP) {
                    let agree = !cn.is_empty() && cn[0] == d[k].0;
                    let (mut c, mut n, mut e) = (1f32, 0usize, 0f32);
                    for q in 0..cn.len() { c *= look_p(l, agree, q); if c < thr { break; } n += 1; e += c; }
                    let em = calib(d[k].1) * (1.0 + NEXT_P + NEXT_P * NEXT_P);
                    if n > 0 && e - thr * n as f32 > em - thr * (3.0 + 2.0 * step_ms() / row_ms()) { s.drafts = cn[..n].to_vec(); continue; }
                }
            }
            let c = cum[k] * if rule { calib(d[k].1) } else { d[k].1 };
            if c < if rule { thr } else { conf } { continue; }
            seqs[i].drafts.push(d[k].0); seqs[i].dprob.push(d[k].1);
            let r = rows[pick[k]];
            // another step only while the drafted position stays inside the context
            if step + 1 < dmax && r.pos + 2 + 1 < m.maxpos && !(rule && c * NEXT_P < thr * (1.0 + step_ms() / row_ms())) {
                nrows.push(Row { slot: r.slot, tok: d[k].0, pos: r.pos + 1 });
                nsrc.push(pick[k]); nlive.push(i); ncum.push(c);
            }
        }
        cum = ncum;
        if nrows.is_empty() { break; }
        pick = (0..nrows.len()).collect();
        rows = nrows; src = nsrc; live = nlive;
    }
    Ok(())
}
/// MTP draft chain for the sequences in `who` = (seq index, row of its last hidden state in the backbone output). Each has
/// `next` set. Also writes the MTP head's cache entry for that position. Fills `drafts` (as many as fit the context).
fn draft(m: &mut Nemo, seqs: &mut [Seq], who: &[(usize, usize)]) -> R<()> {
    if !m.has_mtp() || who.is_empty() { return Ok(()); }
    let rows: Vec<Row> = who.iter().map(|&(i, _)| Row { slot: seqs[i].slot, tok: seqs[i].next.unwrap(), pos: m.slots[seqs[i].slot].len - 1 }).collect();
    let src: Vec<usize> = who.iter().map(|&(_, r)| r).collect();
    let live: Vec<usize> = who.iter().map(|&(i, _)| i).collect();
    let pick: Vec<usize> = (0..who.len()).collect();
    draft_chain(m, seqs, rows, src, live, pick)
}

/// NEMO_DRAFT_MAX: longest MTP draft chain (<= SNAP)
fn draft_max() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_DRAFT_MAX", if draft_rule() { if nq_policy() && tree_on() { 6 } else { 5 } } else { 3 }).clamp(1, SNAP)) }
/// NEMO_DRAFT_RULE (default on): calibrated, cost-aware drafting with prompt lookup; 0, or setting NEMO_DRAFT_CONF, = the fixed threshold
fn draft_rule() -> bool { static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *V.get_or_init(|| env_usize("NEMO_DRAFT_RULE", 1) != 0 && std::env::var("NEMO_DRAFT_CONF").is_err()) }
/// NEMO_DRAFT_CONF: minimum cumulative draft probability for a draft token to be verified (0 = always draft all)
fn draft_conf() -> f32 { static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("NEMO_DRAFT_CONF").ok().and_then(|x| x.parse().ok()).unwrap_or(0.30)) }

/// NEMO_RTIME=1: average wall time of each phase of a verify step, printed every 200 steps (each phase ends synced)
fn rtime(rows: usize, t: [f64; 5]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("NEMO_RTIME").map(|x| x != "0").unwrap_or(false)) { return; }
    static ACC: Mutex<(u64, u64, [f64; 5])> = Mutex::new((0, 0, [0.0; 5]));
    let mut a = ACC.lock().unwrap();
    a.0 += 1; a.1 += rows as u64; for i in 0..5 { a.2[i] += t[i]; }
    if a.0 % 200 == 0 {
        let n = a.0 as f64; let tot: f64 = a.2.iter().sum();
        eprintln!("rtime over {} steps ({:.2} rows/step): forward {:.2} ms | head+candidates {:.2} | host sample+commit {:.2} | mtp catch-up {:.2} | draft chain {:.2} | total {:.2} ms",
            a.0, a.1 as f64 / n, 1e3 * a.2[0] / n, 1e3 * a.2[1] / n, 1e3 * a.2[2] / n, 1e3 * a.2[3] / n, 1e3 * a.2[4] / n, 1e3 * tot / n);
        *a = (0, 0, [0.0; 5]);
    }
}

fn common_prefix(a: &[u64], b: &[u64]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

fn run(mut m: &mut Nemo, rx: Receiver<Job>, telemetry: Option<&Telemetry>) -> R<()> {
    let nslot = m.slots.len();
    let mut hist: Vec<Hist> = (0..nslot).map(|_| Hist::default()).collect();
    let mut seqs: Vec<Seq> = vec![];
    let mut waiting: std::collections::VecDeque<Job> = Default::default();
    let mut clock = 0u64;
    let mut last_publish = telemetry.map(|_| Instant::now());
    let mut prefill_turn = true;
    let shared_chunk = env_usize("NEMO_SHARED_CHUNK", 1024);
    // NEMO_SHORT_FIRST=1: of several prompts still to be read, the one with the least left goes first, so a short question does not wait for a long document.
    // One that was passed over OVERTAKE times goes next.
    let short_first = env_usize("NEMO_SHORT_FIRST", 0) != 0;
    const OVERTAKE: u32 = 8;
    // a save point at least this often while a prompt is read
    let gap = env_usize("NEMO_SAVE_GAP", 8192).max(1);
    loop {
        if let (Some(t), Some(last)) = (telemetry, &mut last_publish) {
            if last.elapsed() >= std::time::Duration::from_millis(250) {
                t.publish_live(seqs.iter_mut().filter_map(|s| s.job.ticket.as_mut()));
                *last = Instant::now();
            }
        }
        // intake
        loop {
            let j = if seqs.is_empty() && waiting.is_empty() { match rx.recv() { Ok(j) => j, Err(_) => return Ok(()) } }
                    else { match rx.try_recv() { Ok(j) => j, Err(TryRecvError::Empty) => break, Err(TryRecvError::Disconnected) => return Ok(()) } };
            waiting.push_back(j);
        }
        // a sequence resumed at its checkpoint owns row 0 of the backbone output until it is handled: admit nothing meanwhile
        while !seqs.iter().any(|s| s.at_ck) {
            let Some(j) = waiting.front() else { break };
            if j.cancel.load(Ordering::Relaxed) { waiting.pop_front(); continue; }
            let p = &j.r.prompt;
            if p.is_empty() || p.len() + 2 > m.maxpos {
                let j = waiting.pop_front().unwrap();
                let _ = j.out.send(Ev::Err(format!("prompt of {} tokens does not fit the {}-token context", j.r.prompt.len(), m.maxpos)));
                continue;
            }
            let sizes: Vec<(u64, usize)> = j.r.images.iter().map(|im| (im.hash, img_len(im))).collect();
            let key = keys(p, &sizes);
            let saves: Vec<Vec<usize>> = m.slots.iter().map(|s| s.saves.iter().map(|x| x.len).collect()).collect();
            let Some(Place { to: si, from, n, cut }) = place(&hist, &saves, &key, j.r.salt) else { break };
            let mut j = waiting.pop_front().unwrap();
            if let Some(ticket) = &mut j.ticket { ticket.admit(); }
            let mut img_embs: Option<DBuf> = None;
            let mut img_pos: Vec<usize> = vec![];
            if !j.r.images.is_empty() {
                img_pos = j.r.prompt.iter().enumerate().filter_map(|(pi, &t)| if t == IMG { Some(pi) } else { None }).collect();
                // pictures that lie wholly in what the slot has read need no encoding
                let (mut skip, mut before) = (0usize, 0usize);
                for (_, c) in &sizes { if before + c <= img_pos.len() && (*c == 0 || img_pos[before + c - 1] < n) { skip += 1; before += c; } else { break; } }
                img_pos.drain(..before);
                if !img_pos.is_empty() && skip < j.r.images.len() {
                    match m.encode_images(&j.r.images[skip..]) {
                        Ok(buf) => img_embs = Some(buf),
                        Err(e) => { let _ = j.out.send(Ev::Err(format!("vision encode failed: {e}"))); continue; }
                    }
                }
            }
            if n == 0 { m.reset_slot(si)?; } else { m.fork(from, si, n)?; }
            let h = &mut hist[si];
            h.key.clear(); h.key.extend_from_slice(&key[..n]);
            let marks = marks(&j.r.prompt, cut);
            clock += 1; h.busy = true; h.salt = j.r.salt; h.used = clock;
            let seed = j.r.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) ^ clock.wrapping_mul(0x9E3779B97F4A7C15));
            seqs.push(Seq { job: j, t0: Instant::now(), slot: si, fed: n, gen: 0, rng: Rng(seed | 1), t_first: None, cached: n, next: None, passed: 0, drafts: vec![], dprob: vec![], tree: vec![], out: vec![], used_id: clock, look: Lookup::default(), key, marks,
                at_ck: n > 0, rounds: 0, drafted: 0, accepted: 0, img_embs, img_pos });
        }
        if seqs.is_empty() { continue; }
        let mut i = 0;
        while i < seqs.len() { if seqs[i].job.cancel.load(Ordering::Relaxed) { finish(seqs.swap_remove(i), &mut hist); } else { i += 1; } }
        if seqs.is_empty() { continue; }
        // resumed at a checkpoint: the saved hidden state of its last token is row 0
        if let Some(i) = seqs.iter().position(|s| s.at_ck) {
            seqs[i].at_ck = false;
            let (si, fed, plen) = (seqs[i].slot, seqs[i].fed, seqs[i].job.r.prompt.len());
            if fed < plen {
                // the prompt goes on: redo the MTP cache entry of the checkpoint's last token with its real successor
                if m.has_mtp() {
                    let row = [Row { slot: si, tok: seqs[i].job.r.prompt[fed], pos: fed - 1 }];
                    if let (Some(buf), Ok(idx)) = (&seqs[i].img_embs, seqs[i].img_pos.binary_search(&fed)) {
                        m.mtp_img(&row, false, &[0], buf.ptr, &[idx as i32], &[0])?;
                    } else {
                        m.mtp(&row, false, &[0])?;
                    }
                }
            } else {
                let d = dists(&m, 0, &[cut_of(&seqs[i].job.r)])?;
                let t = draw(&mut seqs[i], &d[0]);
                if send(&mut seqs[i], t) { seqs[i].next = Some(t); draft(&mut m, &mut seqs, &[(i, 0)])?; } else { finish(seqs.swap_remove(i), &mut hist); }
            }
            continue;
        }
        // choose the pass: alternate between a prefill chunk and a decode step when both are waiting
        let open = |s: &Seq| s.fed < s.job.r.prompt.len();
        let pf = if short_first {
            (0..seqs.len()).filter(|&i| open(&seqs[i])).min_by_key(|&i| (seqs[i].passed < OVERTAKE, seqs[i].job.r.prompt.len() - seqs[i].fed, seqs[i].used_id))
        } else { seqs.iter().position(open) };
        let dec: Vec<usize> = (0..seqs.len()).filter(|&i| seqs[i].next.is_some()).collect();
        let do_prefill = pf.is_some() && (dec.is_empty() || prefill_turn);
        prefill_turn = !prefill_turn;
        if do_prefill {
            let i = pf.unwrap();
            if short_first { for k in 0..seqs.len() { if k == i { seqs[k].passed = 0; } else if seqs[k].fed < seqs[k].job.r.prompt.len() { seqs[k].passed += 1; } } }
            let (si, fed, plen) = (seqs[i].slot, seqs[i].fed, seqs[i].job.r.prompt.len());
            // large chunks are faster; while other sequences are decoding, smaller ones keep their pauses short
            let n = (plen - fed).min(if dec.is_empty() { m.mmax } else { m.mmax.min(shared_chunk) });
            let rows: Vec<Row> = (0..n).map(|k| Row { slot: si, tok: seqs[i].job.r.prompt[fed + k], pos: fed + k }).collect();
            m.cuts_for(&rows, &seqs[i].marks)?;
            if let Some(buf) = &seqs[i].img_embs {
                let mut src_idx = vec![];
                let mut dst_row = vec![];
                let lo = seqs[i].img_pos.partition_point(|&p| p < fed);
                for idx in lo..seqs[i].img_pos.len() {
                    let p = seqs[i].img_pos[idx];
                    if p >= fed + n { break; }
                    src_idx.push(idx as i32);
                    dst_row.push((p - fed) as i32);
                }
                m.forward_img(&rows, buf.ptr, &src_idx, &dst_row)?;
            } else {
                m.forward(&rows)?;
            }
            if let Some(ticket) = &mut seqs[i].job.ticket { ticket.prefill(n); }
            m.cuts_done(si)?;
            seqs[i].fed += n;
            let done = seqs[i].fed == plen;
            // MTP cache for every position whose successor is a prompt token
            let nm = if done { n - 1 } else { n };
            if m.has_mtp() && nm > 0 {
                let mr: Vec<Row> = (0..nm).map(|k| Row { slot: si, tok: seqs[i].job.r.prompt[fed + k + 1], pos: fed + k }).collect();
                let msrc: Vec<usize> = (0..nm).collect();
                if let Some(buf) = &seqs[i].img_embs {
                    let mut src_idx = vec![];
                    let mut dst_row = vec![];
                    let lo = seqs[i].img_pos.partition_point(|&p| p < fed + 1);
                    for idx in lo..seqs[i].img_pos.len() {
                        let p = seqs[i].img_pos[idx];
                        if p >= fed + 1 + nm { break; }
                        src_idx.push(idx as i32);
                        dst_row.push((p - (fed + 1)) as i32);
                    }
                    m.mtp_img(&mr, false, &msrc, buf.ptr, &src_idx, &dst_row)?;
                } else {
                    m.mtp_cache(&mr, &msrc)?;
                }
            }
            hist[si].key.extend_from_slice(&seqs[i].key[fed..fed + n]);
            let last = m.slots[si].saves.last().map_or(0, |x| x.len);
            if done || fed + n - last >= gap { m.save(si, n - 1, 0)?; }
            if done {
                seqs[i].img_embs = None;
                seqs[i].img_pos.clear();
                let d = dists(&m, n - 1, &[cut_of(&seqs[i].job.r)])?;
                let t = draw(&mut seqs[i], &d[0]);
                if send(&mut seqs[i], t) { seqs[i].next = Some(t); draft(&mut m, &mut seqs, &[(i, n - 1)])?; } else { finish(seqs.swap_remove(i), &mut hist); }
            }
        } else if !dec.is_empty() {
            // Check whether any decoding sequence has a branching draft tree; if not, run the existing linear verify path.
            let any_branch = dec.iter().any(|&i| {
                let t = &seqs[i].tree;
                !t.is_empty() && t.iter().enumerate().any(|(k, nd)| nd.parent != k as i32)
            });
            if any_branch {
                let (mut rows, mut tpar, mut tbase, mut tmask, mut first, mut width) = (vec![], vec![], vec![], vec![], vec![], vec![]);
                for (g, &i) in dec.iter().enumerate() {
                    let s = &seqs[i];
                    let len = m.slots[s.slot].len;
                    let w = (1 + s.tree.len()).min(m.maxpos - len).min(SNAP).min(m.lmax - rows.len() - (dec.len() - g - 1));
                    first.push(rows.len()); width.push(w);
                    let mut masks = Vec::with_capacity(w);
                    for k in 0..w {
                        let (tok, par, msk) = if k == 0 {
                            (s.next.unwrap(), -1i32, 1u32)
                        } else {
                            let nd = s.tree[k - 1];
                            (nd.tok, nd.parent, masks[nd.parent as usize] | (1u32 << k))
                        };
                        masks.push(msk);
                        rows.push(Row { slot: s.slot, tok, pos: len + k });
                        tpar.push(par);
                        tbase.push(len as i32);
                        tmask.push(msk);
                    }
                }
                let t_a = Instant::now();
                m.forward_spec_tree(&rows, &tpar, &tbase, &tmask)?;
                let t_b = Instant::now();
                let cuts: Vec<Option<f32>> = dec.iter().zip(&width).flat_map(|(&i, &w)| std::iter::repeat(cut_of(&seqs[i].job.r)).take(w)).collect();
                let lg = dists(&m, 0, &cuts)?;
                let t_c = Instant::now();
                let mut mtp_rows: Vec<Row> = vec![];
                let mut mtp_src: Vec<usize> = vec![];
                let mut mtp_live: Vec<usize> = vec![];
                let mut mtp_pick: Vec<usize> = vec![];
                let mut ended: Vec<usize> = vec![];
                for (g, &i) in dec.iter().enumerate() {
                    let (f, w) = (first[g], width[g]);
                    let s = &mut seqs[i];
                    s.rounds += 1; s.drafted += (w - 1) as u64;
                    let mut path: Vec<usize> = vec![0];
                    let mut cur = 0usize;
                    let alive = loop {
                        let t = draw(s, &lg[f + cur]);
                        let alive = send(s, t);
                        let child = (cur + 1..w).find(|&k| s.tree[k - 1].parent == cur as i32 && s.tree[k - 1].tok == t);
                        if let Some(c) = child {
                            path.push(c);
                            cur = c;
                            s.accepted += 1;
                            if !alive { s.next = Some(t); break false; }
                        } else {
                            s.next = Some(t);
                            break alive;
                        }
                    };
                    let base = m.slots[s.slot].len;
                    m.commit_tree(s.slot, &path)?;
                    if !alive || m.slots[s.slot].len + 1 >= m.maxpos { ended.push(i); continue; }
                    if m.has_mtp() {
                        let acc = path.len();
                        for k in 0..acc - 1 {
                            mtp_rows.push(Row { slot: s.slot, tok: s.tree[path[k + 1] - 1].tok, pos: base + k });
                            mtp_src.push(f + path[k]);
                        }
                        mtp_rows.push(Row { slot: s.slot, tok: s.next.unwrap(), pos: base + acc - 1 });
                        mtp_src.push(f + path[acc - 1]);
                        mtp_live.push(i);
                        mtp_pick.push(mtp_rows.len() - 1);
                    }
                }
                let t_d = Instant::now();
                draft_chain(&mut m, &mut seqs, mtp_rows, mtp_src, mtp_live, mtp_pick)?;
                let t_e = Instant::now();
                rtime(rows.len(), [(t_b - t_a).as_secs_f64(), (t_c - t_b).as_secs_f64(), (t_d - t_c).as_secs_f64(), 0.0, (t_e - t_d).as_secs_f64()]);
                ended.sort_unstable_by(|a, b| b.cmp(a));
                for i in ended { finish(seqs.swap_remove(i), &mut hist); }
                continue;
            }
            // verify: per sequence the sampled token followed by its drafts
            let (mut rows, mut first, mut width) = (vec![], vec![], vec![]);
            for (g, &i) in dec.iter().enumerate() {
                let s = &seqs[i];
                let len = m.slots[s.slot].len;
                let mut w = (1 + s.drafts.len()).min(m.maxpos - len).min(SNAP + 1).min(m.lmax - rows.len() - (dec.len() - g - 1));   // leave a row for each later sequence
                if let Some(f) = dlog() {
                    use std::io::Write;
                    let _ = writeln!(f.lock().unwrap(), "d {} {} {}", s.used_id, s.out.len(), s.drafts.iter().zip(&s.dprob).map(|(t, p)| format!("{t}:{p:.5}")).collect::<Vec<_>>().join(" "));
                    w = 1;
                }
                first.push(rows.len()); width.push(w);
                for k in 0..w { rows.push(Row { slot: s.slot, tok: if k == 0 { s.next.unwrap() } else { s.drafts[k - 1] }, pos: len + k }); }
            }
            let t_a = Instant::now();
            m.forward_spec(&rows)?;
            let t_b = Instant::now();
            let cuts: Vec<Option<f32>> = dec.iter().zip(&width).flat_map(|(&i, &w)| std::iter::repeat(cut_of(&seqs[i].job.r)).take(w)).collect();
            let lg = dists(&m, 0, &cuts)?;
            let t_c = Instant::now();
            let mut mtp_rows: Vec<Row> = vec![];
            let mut mtp_src: Vec<usize> = vec![];
            let mut mtp_live: Vec<usize> = vec![];
            let mut mtp_pick: Vec<usize> = vec![];
            let mut ended: Vec<usize> = vec![];
            for (g, &i) in dec.iter().enumerate() {
                let (f, w) = (first[g], width[g]);
                let s = &mut seqs[i];
                s.rounds += 1; s.drafted += (w - 1) as u64;
                let mut acc = 1usize;
                let alive = loop {
                    let t = draw(s, &lg[f + acc - 1]);
                    let alive = send(s, t);
                    let hit = acc < w && t == s.drafts[acc - 1];
                    if hit { acc += 1; s.accepted += 1; }
                    if !alive || !hit { s.next = Some(t); break alive; }
                };
                m.commit(s.slot, acc, w)?;
                if !alive || m.slots[s.slot].len + 1 >= m.maxpos { ended.push(i); continue; }
                // Fuse MTP catch-up entries (0..acc-1) and step-0 draft entry (acc-1) into one batched MTP pass
                if m.has_mtp() {
                    let base = m.slots[s.slot].len - acc;
                    for k in 0..acc - 1 {
                        mtp_rows.push(Row { slot: s.slot, tok: s.drafts[k], pos: base + k });
                        mtp_src.push(f + k);
                    }
                    mtp_rows.push(Row { slot: s.slot, tok: s.next.unwrap(), pos: base + acc - 1 });
                    mtp_src.push(f + acc - 1);
                    mtp_live.push(i);
                    mtp_pick.push(mtp_rows.len() - 1);
                }
            }
            let t_d = Instant::now();
            draft_chain(&mut m, &mut seqs, mtp_rows, mtp_src, mtp_live, mtp_pick)?;
            let t_e = Instant::now();
            rtime(rows.len(), [(t_b - t_a).as_secs_f64(), (t_c - t_b).as_secs_f64(), (t_d - t_c).as_secs_f64(), 0.0, (t_e - t_d).as_secs_f64()]);
            ended.sort_unstable_by(|a, b| b.cmp(a));
            for i in ended { finish(seqs.swap_remove(i), &mut hist); }
        }
    }
}

#[cfg(test)]
mod place_tests {
    use super::*;
    #[test]
    fn worker_liveness_and_metadata_need_no_gpu() {
        let (tx, _rx) = channel();
        let worker = WorkerState::new();
        let engine = NemoEngine { tx: Mutex::new(tx), telemetry: None, worker: worker.clone(), slots: 3, context: 512 };
        assert_eq!(engine.worker_running(), Some(false));
        let guard = worker.started();
        assert_eq!((engine.worker_running(), engine.slots(), engine.context()), (Some(true), Some(3), Some(512)));
        assert!(engine.telemetry().is_none());
        drop(guard);
        assert_eq!(engine.worker_running(), Some(false));
    }
    #[test]
    fn live_output_excludes_unemitted_drafts_and_stop_tokens() {
        let telemetry = Telemetry::new(1, 100);
        let mut ticket = telemetry.enqueue(); ticket.admit();
        let (out, _rx) = channel();
        let request = GenRequest { prompt: vec![1, 2], max_tokens: 10, temperature: 0.0, stop_ids: vec![9],
            top_p: 1.0, top_k: 0, seed: None, min_p: 0.0, think_end: None, salt: 0, images: vec![], client: None, must: None };
        let job = Job { r: request, out, cancel: Arc::new(AtomicBool::new(false)), ticket: Some(ticket) };
        let mut seq = Seq { job, t0: Instant::now(), slot: 0, fed: 2, gen: 0, rng: Rng(1), t_first: None, cached: 1,
            next: None, passed: 0, drafts: vec![3, 4], dprob: vec![], tree: vec![], out: vec![], used_id: 0, look: Lookup::default(),
            key: vec![], marks: vec![], at_ck: false, rounds: 0, drafted: 2, accepted: 0, img_embs: None, img_pos: vec![] };
        assert!(send(&mut seq, 3));
        assert!(!send(&mut seq, 9));
        assert!(telemetry.render().contains("relay_requests_decoding 1\n"));
        drop(seq);
        let text = telemetry.render();
        assert!(text.contains("relay_live_generation_tokens_total 1\n"));
        assert!(text.contains("relay_requests_decoding 0\n"));
    }
    fn h(key: std::ops::Range<u64>, busy: bool, used: u64) -> Hist { Hist { key: key.collect(), busy, salt: 0, used } }
    fn k(shared: u64, own: u64, n: u64) -> Vec<u64> { (0..shared).chain((0..n).map(|x| 1_000_000 * own + x)).collect() }
    #[test]
    fn the_next_message_goes_on_in_its_slot() {
        let v = [h(0..100, false, 5), h(0..0, false, 0)];
        assert_eq!(place(&v, &[vec![60, 100], vec![]], &k(100, 1, 50), 0), Some(Place { to: 0, from: 0, n: 100, cut: 0 }));
        // The same prompt again: from its end.
        assert_eq!(place(&v, &[vec![60, 100], vec![]], &k(100, 1, 0), 0), Some(Place { to: 0, from: 0, n: 100, cut: 0 }));
    }
    #[test]
    fn a_chat_that_shares_the_beginning_does_not_take_the_slot() {
        let v = [h(0..10_000, false, 1), h(0..0, false, 0)];
        assert_eq!(place(&v, &[vec![3000, 10_000], vec![]], &k(3000, 1, 900), 0), Some(Place { to: 1, from: 0, n: 3000, cut: 0 }));
        // No save point there yet: read from the start, and leave one.
        assert_eq!(place(&v, &[vec![10_000], vec![]], &k(3000, 1, 900), 0), Some(Place { to: 1, from: 1, n: 0, cut: 3000 }));
        // Also from a slot at work.
        let v = [h(0..10_000, true, 1), h(0..0, false, 0)];
        assert_eq!(place(&v, &[vec![3000, 10_000], vec![]], &k(3000, 1, 900), 0), Some(Place { to: 1, from: 0, n: 3000, cut: 0 }));
        assert_eq!(place(&[h(0..10, true, 1)], &[vec![10]], &k(10, 1, 5), 0), None);
    }
    #[test]
    fn a_small_step_back_stays_and_the_oldest_makes_room() {
        let v = [h(0..10_000, false, 9), h(500_000..500_100, false, 3)];
        assert_eq!(place(&v, &[vec![8192, 10_000], vec![100]], &k(9000, 1, 90), 0), Some(Place { to: 0, from: 0, n: 8192, cut: 9000 }));
        assert_eq!(place(&v, &[vec![8192, 10_000], vec![100]], &k(0, 1, 90), 0), Some(Place { to: 1, from: 1, n: 0, cut: 0 }));
        let mut v = v; v[0].salt = 7;
        assert_eq!(place(&v, &[vec![8192, 10_000], vec![100]], &k(10_000, 1, 90), 0), Some(Place { to: 1, from: 1, n: 0, cut: 0 }), "another salt shares nothing");
    }
    #[test]
    fn marks_lie_where_prompts_part() {
        let mut p = vec![50u32; 7000]; p[0] = 1; p[1000] = 3; p[4000] = 3;
        assert_eq!(marks(&p, 0), [(1000, 2), (2904, 0), (4000, 0), (5976, 0), (6744, 0), (6936, 0)]);
        assert_eq!(marks(&p, 1010), [(1000, 2), (2904, 0), (4000, 0), (5976, 0), (6744, 0), (6936, 0)], "close to another one");
        assert_eq!(marks(&p, 3200)[2], (3200, 1));
        assert_eq!(marks(&[1, 3, 9, 4], 0), []);
        let many: Vec<u32> = (0..60_000).map(|i| if i % 500 == 499 { 7 } else { 50 }).collect();
        assert!(marks(&many, 30_000).len() <= super::super::nemo::CUTS);
    }
    #[test]
    fn pictures_count_where_they_stand() {
        let (a, b) = (keys(&[1, 10, 10, 13, 5], &[(77, 2)]), keys(&[1, 10, 10, 13, 5, 10, 13], &[(77, 2), (78, 1)]));
        assert_eq!(common_prefix(&a, &b), 5);
        assert_eq!(common_prefix(&a, &keys(&[1, 10, 10, 13, 5], &[(79, 2)])), 1);
        assert_ne!(keys(&[10], &[(10, 1)]), keys(&[10], &[]));
    }
}
