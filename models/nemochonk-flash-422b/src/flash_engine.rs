//! OpenAI-compatible serving engine for NemoChonk Flash 422B-A24B NVFP2+NVFP4 with built-in MTP speculative decoding.
use crate::flash::{NemoFlash, Row, VOCAB};
use crate::server::{Engine, GenRequest, GenStats};
use crate::telemetry::{self, Telemetry, Ticket, WorkerState};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

enum Ev { Tok(u32), Done(GenStats), Err(String) }
struct Job { r: GenRequest, out: Sender<Ev>, cancel: Arc<AtomicBool>, ticket: Option<Ticket> }
pub struct FlashEngine { tx: Mutex<Sender<Job>>, telemetry: Option<Arc<Telemetry>>, worker: Arc<WorkerState>, context: usize }

fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d) }

/// SplitMix64: seeds that lie close together (times, 1, 2, 3) still give unrelated numbers from the first draw on.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unif(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

fn sample_cands(cands: &[(u32, f32)], r: &GenRequest, rng: &mut Rng) -> u32 {
    let (mut bi, mut bv) = (0u32, f32::NEG_INFINITY);
    for &(i, v) in cands {
        if v > bv || (v == bv && i < bi) { bv = v; bi = i; }
    }
    if r.temperature <= 0.0 { return bi; }
    let cut = (if r.min_p > 0.0 { r.min_p.max(1e-9) } else { 1e-9f32 }).ln() * r.temperature;
    let mut c: Vec<(u32, f64)> = cands.iter()
        .filter(|&&(_, v)| v - bv >= cut)
        .map(|&(i, v)| (i, (((v - bv) / r.temperature) as f64).exp()))
        .collect();
    c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    if r.top_k > 0 { c.truncate(r.top_k); }
    if r.top_p < 1.0 {
        let tot: f64 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut keep) = (0.0, c.len());
        for (i, x) in c.iter().enumerate() {
            acc += x.1;
            if acc >= r.top_p as f64 * tot { keep = i + 1; break; }
        }
        c.truncate(keep);
    }
    let tot: f64 = c.iter().map(|x| x.1).sum();
    let mut u = rng.unif() * tot;
    for &(i, p) in &c { u -= p; if u <= 0.0 { return i; } }
    c.last().map(|x| x.0).unwrap_or(bi)
}

fn sample_batch(m: &NemoFlash, first: usize, w: usize, r: &GenRequest, rng: &mut Rng) -> Result<Vec<u32>, String> {
    if r.temperature <= 0.0 {
        return m.argmax_batch(first, w).map_err(|e| e.to_string());
    }
    // Fast GPU min_p candidate filter (~0.08 ms vs ~25 ms downloading full 7.3 MB logits!)
    let cut = if r.min_p > 0.0 { -(r.min_p.max(1e-9)).ln() * r.temperature + 1e-3 } else { 40.0 };
    if let Ok(Some(cands)) = m.candidates_batch(first, w, cut) {
        return Ok(cands.iter().map(|c| sample_cands(c, r, rng)).collect());
    }
    let lg = m.logits_batch(first, w).map_err(|e| e.to_string())?;
    Ok((0..w).map(|k| sample_logits(&lg[k * VOCAB..(k + 1) * VOCAB], r, rng)).collect())
}
fn sample_logits(lg: &[f32], r: &GenRequest, rng: &mut Rng) -> u32 {
    let (mut bi, mut bv) = (0u32, f32::NEG_INFINITY);
    for (i, &v) in lg.iter().enumerate() {
        if v > bv { bv = v; bi = i as u32; }
    }
    if r.temperature <= 0.0 { return bi; }
    let cut = (if r.min_p > 0.0 { r.min_p.max(1e-9) } else { 1e-9f32 }).ln() * r.temperature;
    let mut c: Vec<(u32, f64)> = lg.iter().enumerate()
        .filter(|(_, &v)| v - bv >= cut)
        .map(|(i, &v)| (i as u32, (((v - bv) / r.temperature) as f64).exp()))
        .collect();
    c.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    if r.top_k > 0 { c.truncate(r.top_k); }
    if r.top_p < 1.0 {
        let tot: f64 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut keep) = (0.0, c.len());
        for (i, x) in c.iter().enumerate() {
            acc += x.1;
            if acc >= r.top_p as f64 * tot { keep = i + 1; break; }
        }
        c.truncate(keep);
    }
    let tot: f64 = c.iter().map(|x| x.1).sum();
    let mut u = rng.unif() * tot;
    for &(i, p) in &c { u -= p; if u <= 0.0 { return i; } }
    c.last().map(|x| x.0).unwrap_or(bi)
}

impl FlashEngine {
    pub fn start(dir: &str) -> Result<FlashEngine, String> {
        let (tx, rx) = channel::<Job>();
        let (rtx, rrx) = channel::<Result<(), String>>();
        let dir = dir.to_string();
        let maxpos = env_usize("FLASH_MAXPOS", 262144);
        let mmax = env_usize("FLASH_MMAX", 256);
        let telemetry = telemetry::metrics_enabled().then(|| Telemetry::new(1, maxpos));
        let worker = WorkerState::new();
        let thread_worker = worker.clone();
        std::thread::spawn(move || {
            let inst_id = crate::mistral::tok::Tekken::load(&dir).ok().map(|t| t.ctl.inst);
            let m = match NemoFlash::load(&dir, 1, maxpos, mmax) {
                Ok(m) => m,
                Err(e) => { let _ = rtx.send(Err(e.to_string())); return; }
            };
            let _worker = thread_worker.started();
            let _ = rtx.send(Ok(()));
            run(m, rx, inst_id);
        });
        rrx.recv().map_err(|e| e.to_string())??;
        Ok(FlashEngine { tx: Mutex::new(tx), telemetry, worker, context: maxpos })
    }
}

impl Engine for FlashEngine {
    fn telemetry(&self) -> Option<&Arc<Telemetry>> { self.telemetry.as_ref() }
    fn worker_running(&self) -> Option<bool> { Some(self.worker.running()) }
    fn slots(&self) -> Option<usize> { Some(1) }
    fn metrics_context(&self) -> Option<usize> { Some(self.context) }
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

fn run(mut m: NemoFlash, rx: Receiver<Job>, inst_id: Option<u32>) {
    while let Ok(mut job) = rx.recv() {
        // The client left while this waited its turn: skip it before it touches the prefix cache.
        if job.cancel.load(Ordering::Relaxed) || job.r.client_gone() {
            eprintln!("flash-req: prompt={} dropped: the client left while it was queued", job.r.prompt.len());
            continue;
        }
        let t0 = Instant::now();
        let r = &job.r;
        if r.prompt.is_empty() || r.prompt.len() + 2 >= m.maxpos {
            let _ = job.out.send(Ev::Err(format!("prompt length {} out of range (maxpos={})", r.prompt.len(), m.maxpos)));
            continue;
        }
        if let Some(ticket) = &mut job.ticket { ticket.admit(); }
        let mut last_publish = job.ticket.as_ref().map(|_| Instant::now());
        // Detect system-prompt + tools prefix boundary (right after first [INST]) so new chats reuse it!
        let sys_split = inst_id.and_then(|iid| {
            r.prompt.iter().position(|&t| t == iid).and_then(|p| if p >= 128 && p + 1 < r.prompt.len() { Some(p + 1) } else { None })
        });
        let prefill = if let Some(ticket) = &mut job.ticket {
            m.prefill_cached_with_progress(0, &r.prompt, sys_split, Some(&job.cancel), Some(&mut |n| {
                ticket.prefill(n);
                if let Some(last) = &mut last_publish {
                    if last.elapsed() >= std::time::Duration::from_millis(250) { ticket.publish(); *last = Instant::now(); }
                }
            }))
        } else { m.prefill_cached_cancel(0, &r.prompt, sys_split, Some(&job.cancel)) };
        let (last_idx, cached) = match prefill {
            Ok(x) => x,
            Err(e) => { let _ = job.out.send(Ev::Err(e.to_string())); continue; }
        };
        if job.cancel.load(Ordering::Relaxed) {
            eprintln!("flash-req: prompt={} cached={} stopped after {:.2}s of prefill: the client left", r.prompt.len(), cached, t0.elapsed().as_secs_f64());
            let _ = job.out.send(Ev::Done(GenStats { prefill_s: t0.elapsed().as_secs_f64(), decode_s: 0.0, rounds: 0, drafted: 0, accepted: 0, cached: cached as u64 }));
            continue;
        }
        let mut rng = Rng(r.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)));
        let mut next_tok = match sample_batch(&m, last_idx, 1, r, &mut rng) {
            Ok(v) => v[0],
            Err(e) => { let _ = job.out.send(Ev::Err(e)); continue; }
        };
        let mut must = r.must.clone();
        if let Some(q) = &mut must { next_tok = q.pass(next_tok); }
        let t_first = Instant::now();
        let mut gen = 1usize;
        let mut rounds = 0u64;
        let mut drafted = 0u64;
        let mut accepted = 0u64;
        if let Some(ticket) = &mut job.ticket {
            ticket.first_token();
            if !r.stop_ids.contains(&next_tok) { ticket.generated(); }
        }
        let _ = job.out.send(Ev::Tok(next_tok));

        let mut history = r.prompt.clone();
        history.push(next_tok);
        let mut drafts = if (m.has_mtp() || m.ngram_on) && gen < r.max_tokens && !r.stop_ids.contains(&next_tok) {
            match m.draft_hybrid(&[Row { slot: 0, tok: next_tok, pos: r.prompt.len() - 1 }], &[last_idx], &history) {
                Ok(d) => d,
                Err(_) => vec![],
            }
        } else { vec![] };

        let mut err = None;
        let mut last_base = 0usize;
        let mut last_acc = 0usize;
        while gen < r.max_tokens && !r.stop_ids.contains(&next_tok) && !job.cancel.load(Ordering::Relaxed) {
            let base = m.slots[0].len;
            if base + 1 >= m.maxpos { break; }
            let mut rows = Vec::with_capacity(1 + drafts.len());
            rows.push(Row { slot: 0, tok: next_tok, pos: base });
            for (k, &dt) in drafts.iter().enumerate() {
                if base + 1 + k < m.maxpos { rows.push(Row { slot: 0, tok: dt, pos: base + 1 + k }); }
            }
            let w = rows.len();
            rounds += 1;
            drafted += (w - 1) as u64;
            let fwd = if w > 1 { m.forward_spec(&rows) } else { m.forward(&rows) };
            if let Err(e) = fwd { err = Some(e.to_string()); break; }

            let preds: Vec<u32> = match sample_batch(&m, 0, w, r, &mut rng) {
                Ok(v) => v,
                Err(e) => { err = Some(e); break; }
            };

            let mut acc = 1usize;
            let mut stop = false;
            loop {
                let t = match &mut must { Some(q) => q.pass(preds[acc - 1]), None => preds[acc - 1] };
                if !r.stop_ids.contains(&t) { if let Some(ticket) = &mut job.ticket { ticket.generated(); } }
                let _ = job.out.send(Ev::Tok(t));
                history.push(t);
                gen += 1;
                let hit = acc < w && t == drafts[acc - 1];
                if hit { acc += 1; accepted += 1; }
                if r.stop_ids.contains(&t) || gen >= r.max_tokens { stop = true; next_tok = t; break; }
                if !hit { next_tok = t; break; }
            }
            if w > 1 {
                if let Err(e) = m.commit(0, acc, w) { err = Some(e.to_string()); break; }
            }
            last_base = base;
            last_acc = acc;
            if let (Some(ticket), Some(last)) = (&mut job.ticket, &mut last_publish) {
                if last.elapsed() >= std::time::Duration::from_millis(250) { ticket.publish(); *last = Instant::now(); }
            }
            if stop || job.cancel.load(Ordering::Relaxed) || m.slots[0].len + 2 >= m.maxpos { break; }
            if m.has_mtp() || m.ngram_on {
                let mut mrows = Vec::with_capacity(acc);
                let mut msrc = Vec::with_capacity(acc);
                for k in 0..acc - 1 {
                    mrows.push(Row { slot: 0, tok: drafts[k], pos: base + k });
                    msrc.push(k);
                }
                mrows.push(Row { slot: 0, tok: next_tok, pos: base + acc - 1 });
                msrc.push(acc - 1);
                drafts = match m.draft_hybrid(&mrows, &msrc, &history) { Ok(d) => d, Err(e) => { err = Some(e.to_string()); break; } };
            }
        }
        // Save end-of-turn checkpoint (prompt + generated assistant tokens) so Turn 2 in Anvil is 100% cached!
        if err.is_none() && !job.cancel.load(Ordering::Relaxed) && last_acc > 0 && m.slots[0].len > r.prompt.len() && m.slots[0].len <= history.len() {
            if m.has_mtp() && last_acc > 1 {
                let mut mrows = Vec::with_capacity(last_acc - 1);
                let mut msrc = Vec::with_capacity(last_acc - 1);
                for k in 0..last_acc - 1 {
                    mrows.push(Row { slot: 0, tok: history[last_base + k + 1], pos: last_base + k });
                    msrc.push(k);
                }
                let _ = m.mtp_step(&mrows, false, &msrc);
            }
            let ck_len = m.slots[0].len;
            let _ = m.save_ck(0, last_acc - 1, history[..ck_len].to_vec());
        }
        if let Some(e) = err {
            let _ = job.out.send(Ev::Err(e));
        } else {
            let now = Instant::now();
            let pf_s = (t_first - t0).as_secs_f64();
            let dec_s = (now - t_first).as_secs_f64();
            eprintln!(
                "flash-req: prompt={} cached={} prefill={:.2}s | gen={} in {:.2}s ({:.1} tok/s) | rds={} acc={}/{} temp={:.2}",
                r.prompt.len(), cached, pf_s, gen, dec_s, gen as f64 / dec_s.max(1e-6), rounds, accepted, drafted, r.temperature
            );
            let _ = job.out.send(Ev::Done(GenStats {
                prefill_s: pf_s,
                decode_s: dec_s,
                rounds,
                drafted,
                accepted,
                cached: cached as u64,
            }));
        }
    }
}

#[cfg(test)]
mod client_gone_tests {
    use super::*;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        (c, l.accept().unwrap().0)
    }
    fn req(client: TcpStream, eof_is_disconnect: bool) -> GenRequest {
        let mut r = GenRequest { prompt: vec![1, 2, 3], max_tokens: 4, temperature: 0.0, stop_ids: vec![], top_p: 1.0, top_k: 0, seed: None, min_p: 0.0,
                     think_end: None, salt: 0, images: vec![], client: None, must: None };
        r.watch_client(&client, eof_is_disconnect);
        r
    }
    /// A stand-in for the GPU thread: "reads the prompt" for `ms` unless cancelled, then sends one token.
    fn engine(ms: u64) -> (FlashEngine, Receiver<bool>, Receiver<()>) {
        let (tx, rx) = channel::<Job>();
        let (seen_tx, seen_rx) = channel();
        let (started_tx, started_rx) = channel();
        std::thread::spawn(move || while let Ok(j) = rx.recv() {
            let _ = started_tx.send(());
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_millis(ms) && !j.cancel.load(Ordering::Relaxed) { std::thread::sleep(Duration::from_millis(10)); }
            let c = j.cancel.load(Ordering::Relaxed);
            let _ = seen_tx.send(c);
            if !c { let _ = j.out.send(Ev::Tok(7)); }
            let _ = j.out.send(Ev::Done(GenStats::default()));
        });
        (FlashEngine { tx: Mutex::new(tx), telemetry: None, worker: WorkerState::new(), context: 262144 }, seen_rx, started_rx)
    }

    #[test]
    fn flash_worker_liveness_and_metadata_need_no_gpu() {
        let (engine, _, _) = engine(1);
        assert_eq!(engine.worker_running(), Some(false));
        let guard = engine.worker.started();
        assert_eq!(engine.worker_running(), Some(true));
        assert_eq!(engine.slots(), Some(1));
        assert_eq!(engine.context(), None);
        assert_eq!(engine.metrics_context(), Some(262144));
        assert!(engine.telemetry().is_none());
        drop(guard);
        assert_eq!(engine.worker_running(), Some(false));
    }

    #[test]
    fn a_client_reset_during_prefill_stops_it() {
        let (mut c, s) = pair();
        let mut s2 = s.try_clone().unwrap(); s2.write_all(b"unread").unwrap(); std::thread::sleep(Duration::from_millis(50));  // unread data turns the close into a reset
        let (e, seen, _) = engine(10_000);
        let r = req(s, false);
        let t0 = Instant::now();
        let h = std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(400)); let _ = c.flush(); drop(c); });
        e.generate(&r, &mut |_| panic!("no token expected")).unwrap();
        h.join().unwrap();
        assert!(seen.recv().unwrap());
        assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
    }

    #[test]
    fn default_graceful_close_during_prefill_stops_it() {
        let (client, server) = pair();
        let (engine, seen, started) = engine(10_000);
        let r = req(server, !crate::mistral::serve::half_close_enabled(None));
        let generation = std::thread::spawn(move || {
            engine.generate(&r, &mut |_| panic!("no token expected")).unwrap();
        });
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        drop(client);
        assert!(seen.recv_timeout(Duration::from_secs(3)).unwrap());
        generation.join().unwrap();
    }

    #[test]
    fn a_waiting_client_is_kept_and_its_socket_still_blocks() {
        let (mut c, s) = pair();
        let (e, seen, _) = engine(1200);
        let r = req(s.try_clone().unwrap(), false);
        c.write_all(b"x").unwrap();                       // bytes waiting to be read are not a disconnect
        let mut got = vec![];
        e.generate(&r, &mut |t| { got.push(t); true }).unwrap();
        assert!(!seen.recv().unwrap());
        assert_eq!(got, vec![7]);
        let mut b = [0u8; 1];
        use std::io::Read;
        (&s).read_exact(&mut b).unwrap();                 // and they are still there
        assert_eq!(&b, b"x");
        let h = std::thread::spawn(move || (&s).read(&mut [0u8; 1]).map(|n| n));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!h.is_finished(), "the shared socket was left non-blocking");
        drop(c);
        assert_eq!(h.join().unwrap().unwrap(), 0);
    }
}

#[cfg(test)]
mod rng_tests {
    use super::Rng;
    /// The first draw decides how an answer opens. It must be even for seeds that differ by nanoseconds and for small seeds.
    #[test]
    fn first_draws_are_even_for_close_seeds() {
        for (start, step) in [(1u64, 1u64), (3_000_000, 977), (1_766_900_000_000_000_000, 1_000_003)] {
            let mut bins = [0usize; 10];
            for k in 0..10_000u64 { bins[(Rng(start + k * step).unif() * 10.0) as usize] += 1; }
            assert!(bins.iter().all(|&b| (850..1150).contains(&b)), "{start} {step}: {bins:?}");
        }
    }
}
