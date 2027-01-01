//! Process-local completed-request telemetry and scheduler occupancy.
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Default, Clone, Copy)]
struct Totals {
    requests: u64,
    cancelled: u64,
    cancelled_without_stats: u64,
    failed: u64,
    completed_without_stats: u64,
    prompt: u64,
    generated: u64,
    decode_tokens: u64,
    cached: u64,
    prefill_s: f64,
    decode_s: f64,
    stats_requests: u64,
    stats_cached: u64,
    stats_prefill_s: f64,
    stats_decode_s: f64,
    drafted: u64,
    accepted: u64,
}

pub struct ReturnedStats { pub cached: u64, pub drafted: u64, pub accepted: u64, pub prefill_s: f64, pub decode_s: f64 }
#[derive(Clone, Copy)]
pub enum Outcome { Completed, Cancelled, Failed, CompletedWithoutStats }

pub fn metrics_enabled_value(value: Option<&str>) -> bool { value == Some("1") }
pub fn metrics_enabled() -> bool { metrics_enabled_value(std::env::var("RELAY_METRICS").ok().as_deref()) }

pub struct WorkerState(AtomicBool);
impl WorkerState {
    pub fn new() -> Arc<Self> { Arc::new(Self(AtomicBool::new(false))) }
    pub fn started(self: &Arc<Self>) -> Worker { self.0.store(true, Ordering::Release); Worker(self.clone()) }
    pub fn running(&self) -> bool { self.0.load(Ordering::Acquire) }
}
pub struct Worker(Arc<WorkerState>);
impl Drop for Worker {
    fn drop(&mut self) { self.0.0.store(false, Ordering::Release); }
}

pub struct Telemetry {
    start: f64,
    instance: String,
    slots: usize,
    context: usize,
    waiting: AtomicU64,
    running: AtomicU64,
    prefilling: AtomicU64,
    decoding: AtomicU64,
    live_prefill: AtomicU64,
    live_generation: AtomicU64,
    totals: Mutex<Totals>,
}

impl Telemetry {
    pub fn new(slots: usize, context: usize) -> Arc<Self> {
        let duration = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let mut bytes = [0u8; 16];
        let instance = if std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).is_ok() {
            bytes.iter().map(|b| format!("{b:02x}")).collect()
        } else {
            format!("{:x}-{:x}", duration.as_nanos(), std::process::id())
        };
        Arc::new(Self {
            start: duration.as_secs_f64(), instance, slots, context,
            waiting: AtomicU64::new(0), running: AtomicU64::new(0),
            prefilling: AtomicU64::new(0), decoding: AtomicU64::new(0),
            live_prefill: AtomicU64::new(0), live_generation: AtomicU64::new(0),
            totals: Mutex::new(Totals::default()),
        })
    }

    pub fn health(&self) -> Health {
        Health {
            instance: self.instance.clone(), start: self.start, slots: self.slots, context: self.context,
            waiting: self.waiting.load(Ordering::Relaxed), running: self.running.load(Ordering::Relaxed),
        }
    }

    pub fn enqueue(self: &Arc<Self>) -> Ticket {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        Ticket { telemetry: self.clone(), phase: Phase::Waiting, pending_prefill: 0, pending_generation: 0 }
    }

    fn publish_counts(&self, prefill: u64, generation: u64) {
        if prefill != 0 { self.live_prefill.fetch_add(prefill, Ordering::Relaxed); }
        if generation != 0 { self.live_generation.fetch_add(generation, Ordering::Relaxed); }
    }

    pub fn publish_live<'a>(&self, tickets: impl Iterator<Item = &'a mut Ticket>) {
        let (mut prefill, mut generation) = (0, 0);
        for ticket in tickets {
            let (p, g) = ticket.take_pending();
            prefill += p;
            generation += g;
        }
        self.publish_counts(prefill, generation);
    }

    /// Account a completed generation once. A missing or invalid cache count is not a cache miss.
    pub fn complete(&self, prompt: usize, generated: usize, cached: u64, prefill_s: f64, decode_s: f64) {
        if cached > prompt as u64 || !prefill_s.is_finite() || prefill_s < 0.0 || !decode_s.is_finite() || decode_s < 0.0 {
            return;
        }
        let mut t = self.totals.lock().unwrap();
        t.requests += 1;
        t.prompt += prompt as u64;
        t.generated += generated as u64;
        t.decode_tokens += generated.saturating_sub(1) as u64;
        t.cached += cached;
        t.prefill_s += prefill_s;
        t.decode_s += decode_s;
    }

    pub fn record_result(&self, prompt: usize, generated: usize, stats: Option<ReturnedStats>, outcome: Outcome) {
        let valid = stats.filter(|s| s.cached <= prompt as u64 && s.prefill_s.is_finite() && s.prefill_s >= 0.0 && s.decode_s.is_finite() && s.decode_s >= 0.0);
        let mut t = self.totals.lock().unwrap();
        if let Some(s) = &valid {
            t.stats_requests += 1;
            t.stats_cached += s.cached;
            t.stats_prefill_s += s.prefill_s;
            t.stats_decode_s += s.decode_s;
            t.drafted += s.drafted;
            t.accepted += s.accepted;
        }
        match outcome {
            Outcome::Cancelled => { t.cancelled += 1; if valid.is_none() { t.cancelled_without_stats += 1; } }
            Outcome::Failed => t.failed += 1,
            Outcome::CompletedWithoutStats => t.completed_without_stats += 1,
            Outcome::Completed => if let Some(s) = valid {
                t.requests += 1;
                t.prompt += prompt as u64;
                t.generated += generated as u64;
                t.decode_tokens += generated.saturating_sub(1) as u64;
                t.cached += s.cached;
                t.prefill_s += s.prefill_s;
                t.decode_s += s.decode_s;
            } else { t.completed_without_stats += 1; },
        }
    }

    pub fn render(&self) -> String {
        let t = *self.totals.lock().unwrap();
        let mut out = String::new();
        macro_rules! metric {
            ($name:literal, $kind:literal, $help:literal, $value:expr) => {
                out.push_str(&format!("# HELP {} {}\n# TYPE {} {}\n{} {}\n", $name, $help, $name, $kind, $name, $value));
            };
        }
        metric!("relay_process_start_time_seconds", "gauge", "Telemetry instance creation time in Unix seconds.", self.start);
        metric!("relay_slots_total", "gauge", "Configured generation slots.", self.slots);
        metric!("relay_context_tokens", "gauge", "Configured context tokens per slot.", self.context);
        metric!("relay_requests_waiting", "gauge", "Jobs enqueued but not admitted to a slot.", self.waiting.load(Ordering::Relaxed));
        metric!("relay_requests_running", "gauge", "Jobs admitted to a slot and not yet released.", self.running.load(Ordering::Relaxed));
        metric!("relay_requests_prefilling", "gauge", "Admitted requests before their first sampled token.", self.prefilling.load(Ordering::Relaxed));
        metric!("relay_requests_decoding", "gauge", "Admitted requests after their first sampled token.", self.decoding.load(Ordering::Relaxed));
        metric!("relay_live_prefill_tokens_total", "counter", "Newly processed prompt tokens, including work on cancelled requests.", self.live_prefill.load(Ordering::Relaxed));
        metric!("relay_live_generation_tokens_total", "counter", "Scheduler-emitted non-stop tokens, including work on cancelled requests.", self.live_generation.load(Ordering::Relaxed));
        metric!("relay_requests_completed_total", "counter", "Successfully completed generation requests with usable statistics.", t.requests);
        metric!("relay_requests_completed_without_stats_total", "counter", "Successfully finished requests without usable engine statistics.", t.completed_without_stats);
        metric!("relay_requests_cancelled_total", "counter", "Requests cancelled by a disconnected client.", t.cancelled);
        metric!("relay_requests_cancelled_without_stats_total", "counter", "Cancelled requests without usable engine statistics.", t.cancelled_without_stats);
        metric!("relay_requests_failed_total", "counter", "Generation requests ending in an engine error.", t.failed);
        metric!("relay_stats_requests_total", "counter", "Requests with usable engine statistics, including cancelled requests.", t.stats_requests);
        metric!("relay_stats_cached_tokens_total", "counter", "Cached tokens in usable engine statistics.", t.stats_cached);
        metric!("relay_stats_prefill_seconds_total", "counter", "Prefill wall seconds in usable engine statistics.", t.stats_prefill_s);
        metric!("relay_stats_decode_seconds_total", "counter", "Decode wall seconds in usable engine statistics.", t.stats_decode_s);
        metric!("relay_drafted_tokens_total", "counter", "Drafted tokens in usable engine statistics.", t.drafted);
        metric!("relay_accepted_tokens_total", "counter", "Accepted draft tokens in usable engine statistics.", t.accepted);
        metric!("relay_prompt_tokens_total", "counter", "Prompt tokens in successfully completed generation requests.", t.prompt);
        metric!("relay_cached_prompt_tokens_total", "counter", "Prompt tokens restored from prefix cache in successfully completed generation requests.", t.cached);
        metric!("relay_prefill_tokens_total", "counter", "Prompt tokens not restored from prefix cache in successfully completed generation requests.", t.prompt - t.cached);
        metric!("relay_generation_tokens_total", "counter", "API completion tokens in successfully completed generation requests.", t.generated);
        metric!("relay_decode_tokens_total", "counter", "Completion tokens after the first in successfully completed generation requests.", t.decode_tokens);
        metric!("relay_prefill_seconds_total", "counter", "Sum of sequence-initialization-to-first-token wall times; includes scheduler contention.", t.prefill_s);
        metric!("relay_decode_seconds_total", "counter", "Sum of first-token-to-finish request wall times; includes scheduler contention.", t.decode_s);
        out
    }
}

pub struct Health {
    pub instance: String, pub start: f64, pub slots: usize, pub context: usize,
    pub waiting: u64, pub running: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase { Waiting, Prefill, Decode }
pub struct Ticket { telemetry: Arc<Telemetry>, phase: Phase, pending_prefill: u64, pending_generation: u64 }
impl Ticket {
    pub fn admit(&mut self) {
        if self.phase == Phase::Waiting {
            self.telemetry.waiting.fetch_sub(1, Ordering::Relaxed);
            self.telemetry.running.fetch_add(1, Ordering::Relaxed);
            self.telemetry.prefilling.fetch_add(1, Ordering::Relaxed);
            self.phase = Phase::Prefill;
        }
    }
    pub fn prefill(&mut self, n: usize) { self.pending_prefill += n as u64; }
    pub fn first_token(&mut self) {
        if self.phase == Phase::Prefill {
            self.telemetry.prefilling.fetch_sub(1, Ordering::Relaxed);
            self.telemetry.decoding.fetch_add(1, Ordering::Relaxed);
            self.phase = Phase::Decode;
        }
    }
    pub fn generated(&mut self) { self.pending_generation += 1; }
    pub fn publish(&mut self) {
        let (p, g) = self.take_pending();
        self.telemetry.publish_counts(p, g);
    }
    fn take_pending(&mut self) -> (u64, u64) {
        (std::mem::take(&mut self.pending_prefill), std::mem::take(&mut self.pending_generation))
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let (prefill, generation) = self.take_pending();
        self.telemetry.publish_counts(prefill, generation);
        match self.phase {
            Phase::Waiting => { self.telemetry.waiting.fetch_sub(1, Ordering::Relaxed); }
            Phase::Prefill => {
                self.telemetry.prefilling.fetch_sub(1, Ordering::Relaxed);
                self.telemetry.running.fetch_sub(1, Ordering::Relaxed);
            }
            Phase::Decode => {
                self.telemetry.decoding.fetch_sub(1, Ordering::Relaxed);
                self.telemetry.running.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn value(text: &str, name: &str) -> f64 {
        text.lines().find_map(|line| line.strip_prefix(&format!("{name} "))).unwrap().parse().unwrap()
    }
    #[test]
    fn tickets_cover_queue_admission_cancellation_and_drop() {
        let t = Telemetry::new(2, 1024);
        let mut a = t.enqueue();
        let b = t.enqueue();
        assert_eq!(value(&t.render(), "relay_requests_waiting"), 2.0);
        a.admit(); a.admit();
        assert_eq!(value(&t.render(), "relay_requests_running"), 1.0);
        drop(b);
        assert_eq!(value(&t.render(), "relay_requests_waiting"), 0.0);
        drop(a);
        assert_eq!(value(&t.render(), "relay_requests_running"), 0.0);
    }
    #[test]
    fn completed_totals_and_identity_are_consistent() {
        let t = Telemetry::new(4, 4096);
        t.complete(100, 8, 70, 2.0, 3.0);
        t.complete(10, 4, 11, 1.0, 1.0);
        let text = t.render();
        assert_eq!(value(&text, "relay_requests_completed_total"), 1.0);
        assert_eq!(value(&text, "relay_prompt_tokens_total"), 100.0);
        assert_eq!(value(&text, "relay_prefill_tokens_total"), 30.0);
        assert_eq!(value(&text, "relay_cached_prompt_tokens_total"), 70.0);
        assert_eq!(value(&text, "relay_generation_tokens_total"), 8.0);
        assert_ne!(t.instance, Telemetry::new(4, 4096).instance);
    }
    #[test]
    fn concurrent_completion_has_no_lost_updates() {
        let t = Telemetry::new(1, 100);
        let threads: Vec<_> = (0..4).map(|_| {
            let t = t.clone();
            std::thread::spawn(move || for _ in 0..100 { t.complete(3, 2, 1, 0.1, 0.2); })
        }).collect();
        for thread in threads { thread.join().unwrap(); }
        let text = t.render();
        assert_eq!(value(&text, "relay_requests_completed_total"), 400.0);
        assert_eq!(value(&text, "relay_prefill_tokens_total"), 800.0);
    }
    #[test]
    fn errors_and_disconnects_are_not_credited() {
        let t = Telemetry::new(1, 100);
        let stats = || ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: 0.1, decode_s: 0.2 };
        t.record_result(10, 4, Some(stats()), Outcome::Cancelled);
        t.record_result(10, 4, None, Outcome::Cancelled);
        t.record_result(10, 4, None, Outcome::Failed);
        t.record_result(10, 4, Some(stats()), Outcome::Completed);
        let text = t.render();
        assert_eq!(value(&text, "relay_requests_completed_total"), 1.0);
        assert_eq!(value(&text, "relay_decode_tokens_total"), 3.0);
        assert_eq!(value(&text, "relay_requests_cancelled_total"), 2.0);
        assert_eq!(value(&text, "relay_requests_cancelled_without_stats_total"), 1.0);
        assert_eq!(value(&text, "relay_requests_failed_total"), 1.0);
        assert_eq!(value(&text, "relay_drafted_tokens_total"), 14.0);
        assert_eq!(value(&text, "relay_accepted_tokens_total"), 8.0);
        assert_eq!(value(&text, "relay_stats_cached_tokens_total"), 6.0);
    }
    #[test]
    fn invalid_stats_on_cancellation_are_not_credited() {
        let cases = [
            ReturnedStats { cached: 11, drafted: 7, accepted: 4, prefill_s: 0.1, decode_s: 0.2 },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: f64::NAN, decode_s: 0.2 },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: f64::INFINITY, decode_s: 0.2 },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: -0.1, decode_s: 0.2 },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: 0.1, decode_s: f64::NAN },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: 0.1, decode_s: f64::INFINITY },
            ReturnedStats { cached: 3, drafted: 7, accepted: 4, prefill_s: 0.1, decode_s: -0.2 },
        ];
        for stats in cases {
            let t = Telemetry::new(1, 100);
            t.record_result(10, 4, Some(stats), Outcome::Cancelled);
            let text = t.render();
            assert_eq!(value(&text, "relay_requests_cancelled_total"), 1.0);
            assert_eq!(value(&text, "relay_requests_cancelled_without_stats_total"), 1.0);
            for name in [
                "relay_requests_completed_total", "relay_requests_completed_without_stats_total",
                "relay_requests_failed_total", "relay_stats_requests_total", "relay_stats_cached_tokens_total",
                "relay_stats_prefill_seconds_total", "relay_stats_decode_seconds_total",
                "relay_drafted_tokens_total", "relay_accepted_tokens_total", "relay_prompt_tokens_total",
                "relay_cached_prompt_tokens_total", "relay_prefill_tokens_total", "relay_generation_tokens_total",
                "relay_decode_tokens_total", "relay_prefill_seconds_total", "relay_decode_seconds_total",
            ] {
                assert_eq!(value(&text, name), 0.0, "{name}");
            }
        }
    }
    #[test]
    fn metrics_samples_are_unlabeled_numeric_values() {
        let t = Telemetry::new(1, 100);
        let text = t.render();
        for line in text.lines().filter(|line| !line.starts_with('#')) {
            let mut fields = line.split_whitespace();
            let name = fields.next().unwrap();
            assert!(name.starts_with("relay_"));
            assert!(name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'), "{name}");
            assert!(fields.next().unwrap().parse::<f64>().unwrap().is_finite());
            assert!(fields.next().is_none(), "{line}");
        }
        assert!(value(&text, "relay_process_start_time_seconds") > 0.0);
    }
    #[test]
    fn health_tracks_worker_and_scheduler() {
        let t = Telemetry::new(3, 512);
        let state = WorkerState::new();
        assert!(!state.running());
        let worker = state.started();
        let mut job = t.enqueue();
        assert_eq!(t.health().waiting, 1);
        job.admit();
        let h = t.health();
        assert!(state.running());
        assert_eq!((h.slots, h.context, h.running, h.waiting), (3, 512, 1, 0));
        drop(worker);
        assert!(!state.running());
    }
    #[test]
    fn metrics_are_only_enabled_by_exact_opt_in() {
        assert!(!metrics_enabled_value(None));
        assert!(!metrics_enabled_value(Some("0")));
        assert!(!metrics_enabled_value(Some("true")));
        assert!(metrics_enabled_value(Some("1")));
    }
    #[test]
    fn worker_panic_clears_liveness() {
        let state = WorkerState::new();
        let thread_state = state.clone();
        let handle = std::thread::spawn(move || {
            let _guard = thread_state.started();
            panic!("simulated worker failure");
        });
        assert!(handle.join().is_err());
        assert!(!state.running());
    }
    #[test]
    fn live_progress_aggregates_slots_and_flushes_on_cancel() {
        let t = Telemetry::new(2, 1024);
        let mut a = t.enqueue();
        let mut b = t.enqueue();
        a.admit(); b.admit();
        a.prefill(5); b.prefill(3);
        assert_eq!(value(&t.render(), "relay_requests_prefilling"), 2.0);
        t.publish_live([&mut a, &mut b].into_iter());
        t.publish_live([&mut a, &mut b].into_iter());
        assert_eq!(value(&t.render(), "relay_live_prefill_tokens_total"), 8.0);
        a.first_token(); a.first_token(); a.generated(); a.generated();
        b.prefill(4);
        let text = t.render();
        assert_eq!(value(&text, "relay_requests_prefilling"), 1.0);
        assert_eq!(value(&text, "relay_requests_decoding"), 1.0);
        drop(b);
        assert_eq!(value(&t.render(), "relay_live_prefill_tokens_total"), 12.0);
        t.publish_live([&mut a].into_iter());
        a.generated();
        drop(a);
        let text = t.render();
        assert_eq!(value(&text, "relay_live_generation_tokens_total"), 3.0);
        assert_eq!(value(&text, "relay_requests_prefilling"), 0.0);
        assert_eq!(value(&text, "relay_requests_decoding"), 0.0);
        assert_eq!(value(&text, "relay_requests_running"), 0.0);
        assert_eq!(value(&text, "relay_generation_tokens_total"), 0.0);
        let next = Telemetry::new(2, 1024);
        assert_eq!(value(&next.render(), "relay_live_prefill_tokens_total"), 0.0);
        assert_eq!(value(&next.render(), "relay_live_generation_tokens_total"), 0.0);
        assert_ne!(t.instance, next.instance);
    }
}
