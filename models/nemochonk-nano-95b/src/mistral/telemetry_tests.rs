use super::*;
use crate::telemetry::{Telemetry, WorkerState};
use std::io::{BufRead, Read};

fn reset_on_drop(stream: &TcpStream) {
    use std::os::fd::AsRawFd;
    #[repr(C)]
    struct Linger { on: i32, seconds: i32 }
    extern "C" { fn setsockopt(fd: i32, level: i32, name: i32, value: *const Linger, len: u32) -> i32; }
    let linger = Linger { on: 1, seconds: 0 };
    assert_eq!(unsafe { setsockopt(stream.as_raw_fd(), 1, 13, &linger, std::mem::size_of::<Linger>() as u32) }, 0);
}

struct FakeEngine { telemetry: Option<Arc<Telemetry>>, worker: Arc<WorkerState> }
impl Engine for FakeEngine {
    fn telemetry(&self) -> Option<&Arc<Telemetry>> { self.telemetry.as_ref() }
    fn worker_running(&self) -> Option<bool> { Some(self.worker.running()) }
    fn slots(&self) -> Option<usize> { Some(2) }
    fn context(&self) -> Option<usize> { Some(512) }
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let mut ticket = self.telemetry.as_ref().map(|t| t.enqueue());
        if let Some(ticket) = &mut ticket { ticket.admit(); }
        if r.max_tokens == 8 { return Err("engine failed".into()); }
        for t in [116, 117] { if !emit(t) { break; } }
        Ok(GenStats { cached: 1, drafted: 7, accepted: 4, prefill_s: 2.0, decode_s: 3.0, ..Default::default() })
    }
}

fn call(server: Arc<Server>, method: &str, path: &str, body: &str, stream: bool) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let worker = std::thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        let _ = server.conn(socket);
    });
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
    write!(socket, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut reader = BufReader::new(socket);
    let mut head = String::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line == "\r\n" { break; }
        assert!(!line.is_empty());
        head.push_str(&line);
    }
    let mut reply = String::new();
    if stream {
        reader.read_to_string(&mut reply).unwrap();
    } else {
        let len: usize = head.lines().find_map(|line| line.strip_prefix("Content-Length: ")).unwrap().trim().parse().unwrap();
        let mut bytes = vec![0; len];
        reader.read_exact(&mut bytes).unwrap();
        reply = String::from_utf8(bytes).unwrap();
    }
    drop(reader);
    worker.join().unwrap();
    format!("{head}\n{reply}")
}

#[test]
fn models_advertise_primary_and_deduplicated_json_safe_aliases() {
    let make_server = |aliases| Arc::new(Server {
        tok: Arc::new(Tekken::test_tokenizer()),
        engine: Arc::new(FakeEngine { telemetry: Some(Telemetry::new(2, 512)), worker: WorkerState::new() }),
        model: "nemochonk-nano".into(), aliases, allow_half_close: false,
    });
    let parse = |response: String| Json::parse(response.split_once("\r\n\n").unwrap().1).unwrap();
    let default = parse(call(make_server(model_aliases("nemochonk-nano", "")), "GET", "/v1/models", "", false));
    let default_models = default.get("data").unwrap().as_arr().unwrap();
    assert_eq!(default_models.len(), 1);
    assert_eq!(default_models[0].get("id").and_then(Json::as_str), Some("nemochonk-nano"));

    let aliases = model_aliases("nemochonk-nano", " , gx10-active, nemochonk-nano, gx10-active, quote\"slash\\x, ,");
    let server = make_server(aliases);
    let reply = call(server.clone(), "GET", "/v1/models", "", false);
    let json = parse(reply);
    let models = json.get("data").unwrap().as_arr().unwrap();
    assert_eq!(models.len(), 3);
    assert_eq!(models.iter().map(|m| m.get("id").unwrap().as_str().unwrap()).collect::<Vec<_>>(),
        vec!["nemochonk-nano", "gx10-active", "quote\"slash\\x"]);
    for model in models {
        for field in ["object", "created", "owned_by", "max_model_len", "context_length"] {
            assert_eq!(model.get(field), models[0].get(field));
        }
    }
    let request = r#"{"model":"gx10-active","prompt":[116,117],"max_tokens":5}"#;
    let response = parse(call(server, "POST", "/v1/completions", request, false));
    assert_eq!(response.get("model").and_then(Json::as_str), Some("nemochonk-nano"));
}

#[test]
fn http_health_metrics_and_duplicate_stream_usage() {
    let telemetry = Telemetry::new(2, 512);
    let state = WorkerState::new();
    let _worker = state.started();
    let server = Arc::new(Server { tok: Arc::new(Tekken::test_tokenizer()),
        engine: Arc::new(FakeEngine { telemetry: Some(telemetry.clone()), worker: state }), model: "test".into(), aliases: vec![], allow_half_close: false });
    let health = call(server.clone(), "GET", "/health", "", false);
    assert!(health.contains("HTTP/1.1 200 OK"));
    assert!(health.contains("\"engine_state\":\"running\""));
    assert!(health.contains("\"context_tokens\":512"));
    let body = r#"{"prompt":[116,117],"max_tokens":5,"stream":true,"stream_options":{"include_usage":true}}"#;
    let reply = call(server.clone(), "POST", "/v1/completions", body, true);
    assert_eq!(reply.matches("\"usage\"").count(), 2);
    let metrics = call(server.clone(), "GET", "/metrics", "", false);
    assert!(metrics.contains("Content-Type: text/plain; version=0.0.4"));
    assert!(metrics.contains("relay_requests_completed_total 1\n"));
    assert!(metrics.contains("relay_prompt_tokens_total 2\n"));
    assert!(metrics.contains("relay_cached_prompt_tokens_total 1\n"));
    assert!(metrics.contains("relay_prefill_tokens_total 1\n"));
    assert!(metrics.contains("relay_generation_tokens_total 2\n"));
    assert!(metrics.contains("relay_decode_tokens_total 1\n"));
    assert!(metrics.contains("relay_requests_running 0\n"));
    assert!(!metrics.contains("kv_cache"));
    let zero = r#"{"prompt":[116,117],"max_tokens":0}"#;
    assert!(call(server.clone(), "POST", "/v1/completions", zero, false).contains("HTTP/1.1 200 OK"));
    assert!(telemetry.render().contains("relay_requests_completed_total 1\n"));
    let failed = r#"{"prompt":[116,117],"max_tokens":8}"#;
    assert!(call(server.clone(), "POST", "/v1/completions", failed, false).contains("HTTP/1.1 500"));
    assert!(telemetry.render().contains("relay_requests_completed_total 1\n"));
    let plain = r#"{"prompt":[116,117],"max_tokens":5}"#;
    assert!(call(server.clone(), "POST", "/v1/completions", plain, false).contains("HTTP/1.1 200 OK"));
    let chat = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":5}"#;
    assert!(call(server.clone(), "POST", "/v1/chat/completions", chat, false).contains("HTTP/1.1 200 OK"));
    let metrics = telemetry.render();
    assert!(metrics.contains("relay_requests_completed_total 3\n"));
    assert!(metrics.contains("relay_generation_tokens_total 6\n"));
    assert!(metrics.contains("relay_drafted_tokens_total 21\n"));
    assert!(metrics.contains("relay_accepted_tokens_total 12\n"));
    assert!(metrics.contains("relay_requests_failed_total 1\n"));
    drop(_worker);
    assert!(call(server.clone(), "GET", "/health", "", false).contains("HTTP/1.1 503 Service Unavailable"));
    assert!(call(server, "GET", "/metrics", "", false).contains("HTTP/1.1 200 OK"));
}

#[test]
fn metrics_off_returns_404_health_tracks_worker() {
    let state = WorkerState::new();
    let worker = state.started();
    let server = Arc::new(Server { tok: Arc::new(Tekken::test_tokenizer()),
        engine: Arc::new(FakeEngine { telemetry: None, worker: state }), model: "test".into(), aliases: vec![], allow_half_close: false });
    assert!(call(server.clone(), "GET", "/metrics", "", false).contains("HTTP/1.1 404"));
    assert!(call(server.clone(), "GET", "/health", "", false).contains("HTTP/1.1 200"));
    drop(worker);
    let health = call(server, "GET", "/health", "", false);
    assert!(health.contains("HTTP/1.1 503 Service Unavailable"));
    assert!(health.contains("\"engine_state\":\"stopped\""));
}

#[test]
fn half_close_policy_requires_exact_opt_in() {
    assert!(!half_close_enabled(None));
    assert!(!half_close_enabled(Some("0")));
    assert!(!half_close_enabled(Some("true")));
    assert!(half_close_enabled(Some("1")));
}

#[test]
fn default_policy_cancels_graceful_closes_even_without_metrics() {
    struct WaitingEngine {
        telemetry: Option<Arc<Telemetry>>,
        entered: std::sync::mpsc::Sender<()>,
        cancelled: std::sync::mpsc::Sender<()>,
    }
    impl Engine for WaitingEngine {
        fn telemetry(&self) -> Option<&Arc<Telemetry>> { self.telemetry.as_ref() }
        fn generate(&self, r: &GenRequest, _: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
            let mut ticket = self.telemetry.as_ref().map(|t| t.enqueue());
            if r.max_tokens == 6 { if let Some(t) = &mut ticket { t.admit(); } }
            self.entered.send(()).unwrap();
            for _ in 0..500 {
                if r.client_gone() {
                    self.cancelled.send(()).unwrap();
                    return Err("client left".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err("timeout".into())
        }
    }
    for metrics in [false, true] {
        let telemetry = metrics.then(|| Telemetry::new(1, 512));
        let (entered, observed) = std::sync::mpsc::channel();
        let (cancelled, cancellations) = std::sync::mpsc::channel();
        let server = Arc::new(Server { tok: Arc::new(Tekken::test_tokenizer()),
            engine: Arc::new(WaitingEngine { telemetry: telemetry.clone(), entered, cancelled }),
            model: "test".into(), aliases: vec![], allow_half_close: false });
        for path in ["/v1/completions", "/v1/chat/completions"] {
            for max in [6, 7] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let server = server.clone();
                let worker = std::thread::spawn(move || {
                    let (socket, _) = listener.accept().unwrap();
                    let _ = server.conn(socket);
                });
                let mut client = TcpStream::connect(addr).unwrap();
                let body = if path == "/v1/completions" {
                    format!(r#"{{"prompt":[116,117],"max_tokens":{max}}}"#)
                } else {
                    format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":{max}}}"#)
                };
                write!(client, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                observed.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                drop(client);
                cancellations.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                worker.join().unwrap();
            }
        }
        if let Some(t) = telemetry {
            let text = t.render();
            assert!(text.contains("relay_requests_cancelled_total 4\n"));
            assert!(text.contains("relay_requests_cancelled_without_stats_total 4\n"));
            assert!(text.contains("relay_requests_failed_total 0\n"));
            assert!(text.contains("relay_requests_waiting 0\n"));
            assert!(text.contains("relay_requests_running 0\n"));
        }
    }
}

#[test]
fn half_closed_clients_receive_completions_and_get_credit() {
    struct WaitingEngine {
        telemetry: Arc<Telemetry>,
        entered: std::sync::mpsc::Sender<()>,
        proceed: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        check_disconnect: bool,
    }
    impl Engine for WaitingEngine {
        fn telemetry(&self) -> Option<&Arc<Telemetry>> { Some(&self.telemetry) }
        fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
            self.entered.send(()).unwrap();
            self.proceed.lock().unwrap().recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            if self.check_disconnect && r.client_gone() { return Err("client left".into()); }
            emit(116);
            Ok(GenStats { cached: 1, ..Default::default() })
        }
    }
    for allow_half_close in [true, false] {
        let telemetry = Telemetry::new(1, 512);
        let (entered, observed) = std::sync::mpsc::channel();
        let (proceed, ready) = std::sync::mpsc::channel();
        let server = Arc::new(Server { tok: Arc::new(Tekken::test_tokenizer()),
            engine: Arc::new(WaitingEngine { telemetry: telemetry.clone(), entered, proceed: std::sync::Mutex::new(ready), check_disconnect: allow_half_close }),
            model: "test".into(), aliases: vec![], allow_half_close });
        for path in ["/v1/completions", "/v1/chat/completions"] {
            for stream in [false, true] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let server = server.clone();
                let worker = std::thread::spawn(move || {
                    let (socket, _) = listener.accept().unwrap();
                    server.conn(socket).unwrap();
                });
                let mut client = TcpStream::connect(addr).unwrap();
                client.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let body = if path == "/v1/completions" {
                    format!(r#"{{"prompt":[116,117],"max_tokens":5,"stream":{stream}}}"#)
                } else {
                    format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],"max_tokens":5,"stream":{stream}}}"#)
                };
                write!(client, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                observed.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                client.shutdown(std::net::Shutdown::Write).unwrap();
                proceed.send(()).unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                worker.join().unwrap();
                assert!(response.contains("HTTP/1.1 200 OK"));
                assert!(response.contains("\"usage\""));
                if stream { assert!(response.contains("data: [DONE]")); }
            }
        }
        let text = telemetry.render();
        assert!(text.contains("relay_requests_completed_total 4\n"));
        assert!(text.contains("relay_requests_cancelled_total 0\n"));
        assert!(text.contains("relay_requests_failed_total 0\n"));
    }
}

#[test]
fn queued_and_running_disconnects_count_once_not_as_failures() {
    struct CancelEngine { telemetry: Arc<Telemetry>, entered: std::sync::mpsc::Sender<()> }
    impl Engine for CancelEngine {
        fn telemetry(&self) -> Option<&Arc<Telemetry>> { Some(&self.telemetry) }
        fn generate(&self, r: &GenRequest, _: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
            let mut ticket = self.telemetry.enqueue();
            if r.max_tokens != 7 { ticket.admit(); }
            self.entered.send(()).unwrap();
            for _ in 0..500 {
                if r.client_gone() {
                    return if r.max_tokens == 9 { Ok(GenStats::default()) } else { Err("client left".into()) };
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err("timeout".into())
        }
    }
    let telemetry = Telemetry::new(1, 512);
    let (entered, observed) = std::sync::mpsc::channel();
    let server = Arc::new(Server { tok: Arc::new(Tekken::test_tokenizer()),
        engine: Arc::new(CancelEngine { telemetry: telemetry.clone(), entered }), model: "test".into(), aliases: vec![], allow_half_close: false });
    for (max, gauge) in [(7, "relay_requests_waiting 1\n"), (6, "relay_requests_running 1\n"), (9, "relay_requests_running 1\n")] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = server.clone();
        let worker = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let _ = server.conn(socket);
        });
        let mut client = TcpStream::connect(addr).unwrap();
        let body = format!(r#"{{"prompt":[116,117],"max_tokens":{max}}}"#);
        write!(client, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        observed.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        assert!(telemetry.render().contains(gauge));
        reset_on_drop(&client);
        drop(client);
        worker.join().unwrap();
    }
    let text = telemetry.render();
    assert!(text.contains("relay_requests_cancelled_total 3\n"));
    assert!(text.contains("relay_requests_cancelled_without_stats_total 2\n"));
    assert!(text.contains("relay_stats_requests_total 1\n"));
    assert!(text.contains("relay_requests_completed_total 0\n"));
    assert!(text.contains("relay_requests_failed_total 0\n"));
    assert!(text.contains("relay_requests_running 0\n"));
    assert!(text.contains("relay_requests_waiting 0\n"));
}
