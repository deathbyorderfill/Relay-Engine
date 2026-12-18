//! Shared HTTP/serving pieces (std only): the `Engine` trait every model server drives, request/response types, an
//! incremental UTF-8 detokenizer, a streaming stop-string scanner and minimal HTTP/1.1 helpers. Each model folder builds its
//! own OpenAI-compatible endpoints on top of these.
#![allow(dead_code)]
use crate::json::Json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::AtomicU64;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone)]
pub struct GenRequest { pub prompt: Vec<u32>, pub max_tokens: usize, pub temperature: f32, pub stop_ids: Vec<u32>, pub top_p: f32, pub top_k: usize, pub seed: Option<u64>,
                       /// Drop tokens less likely than `min_p` times the most likely one (after temperature); 0 = off.
                       pub min_p: f32,
                       /// `</think>` id when generation starts inside a thinking block (enables the repetition guard there).
                       pub think_end: Option<u32>,
                       /// Prefix-cache namespace (hash of the request's `cache_salt`, 0 = none): requests only share cached
                       /// prefixes with requests of the same salt.
                       pub salt: u64 }
/// Exact scoring result of a prompt: per prompt position i >= 1, log P(prompt[i] | prompt[..i]) with the argmax token and
/// its log-probability at that position; then the generated tokens with the same three values.
#[derive(Default, Clone)]
pub struct ScoreOut { pub prompt: Vec<(f32, u32, f32)>, pub gen: Vec<(u32, f32, u32, f32)>, pub finish: &'static str, pub prefill_s: f64, pub decode_s: f64 }
#[derive(Default, Clone)]
pub struct GenStats { pub prefill_s: f64, pub decode_s: f64, pub rounds: u64, pub drafted: u64, pub accepted: u64, pub cached: u64 }
pub trait Engine: Send + Sync {
    /// Generate; call `emit(token)` per token, stop early when it returns false.
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String>;
    /// Exact prompt log-probabilities (full-vocab log-softmax, full-precision head), then up to `max_tokens` generated
    /// tokens with their log-probabilities. Not every engine can do it.
    fn score(&self, _r: &GenRequest) -> Result<ScoreOut, String> { Err("prompt scoring is not supported by this engine".into()) }
}

/// Incremental detokenizer: holds back an incomplete UTF-8 tail instead of emitting U+FFFD.
pub struct Detok { pend: Vec<u8> }
impl Detok {
    pub fn new() -> Detok { Detok { pend: vec![] } }
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pend.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pend) {
            Ok(s) => { let s = s.to_string(); self.pend.clear(); s }
            Err(e) => {
                let ok = e.valid_up_to();
                if e.error_len().is_none() { // incomplete tail: keep it
                    let s = String::from_utf8_lossy(&self.pend[..ok]).into_owned(); self.pend.drain(..ok); s
                } else { let s = String::from_utf8_lossy(&self.pend).into_owned(); self.pend.clear(); s }
            }
        }
    }
    pub fn flush(&mut self) -> String { let s = String::from_utf8_lossy(&self.pend).into_owned(); self.pend.clear(); s }
}

pub(crate) static REQ_ID: AtomicU64 = AtomicU64::new(1);
pub(crate) fn now() -> i64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 }
pub(crate) fn obj(v: Vec<(&str, Json)>) -> Json { Json::Obj(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }
pub(crate) fn s(x: &str) -> Json { Json::Str(x.to_string()) }

pub(crate) struct Req { pub method: String, pub path: String, pub headers: Vec<(String, String)>, pub body: Vec<u8> }

pub(crate) fn read_req(r: &mut BufReader<TcpStream>) -> std::io::Result<Option<Req>> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 { return Ok(None); }
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string());
    let mut headers = vec![]; let mut clen = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 { return Ok(None); }
        let h = h.trim_end();
        if h.is_empty() { break; }
        if let Some((k, v)) = h.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_string());
            if k == "content-length" { clen = v.parse().unwrap_or(0); }
            headers.push((k, v));
        }
    }
    if clen > 64 << 20 { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "body too large")); }
    let mut body = vec![0u8; clen];
    r.read_exact(&mut body)?;
    Ok(Some(Req { method, path, headers, body }))
}

pub(crate) fn respond(w: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let reason = match code { 200 => "OK", 400 => "Bad Request", 404 => "Not Found", _ => "Internal Server Error" };
    write!(w, "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len())?;
    w.flush()
}
pub(crate) fn err_body(msg: &str) -> String { obj(vec![("error", obj(vec![("message", s(msg)), ("type", s("invalid_request_error"))]))]).dump() }

/// Prefix-cache namespace of a request: FNV-1a of its `cache_salt` string (0 = no salt).
pub(crate) fn salt_of(body: &Json) -> u64 {
    match body.get("cache_salt").and_then(|x| x.as_str()) {
        Some(st) if !st.is_empty() => {
            let mut h = 0xcbf29ce484222325u64;
            for b in st.bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
            if h == 0 { 1 } else { h }
        }
        _ => 0,
    }
}

/// Stop-string scanner for streamed text: holds back a tail that could still grow into a stop string.
pub(crate) struct StopScan { stops: Vec<String>, text: String, sent: usize, pub hit: bool }
impl StopScan {
    pub fn new(stops: Vec<String>) -> StopScan { StopScan { stops, text: String::new(), sent: 0, hit: false } }
    /// Append `piece`; returns the text that is safe to emit now. After a stop string is found, `hit` is set and the text
    /// ends right before it.
    pub fn push(&mut self, piece: &str) -> String {
        let from = self.text.len().saturating_sub(self.stops.iter().map(|x| x.len()).max().unwrap_or(0));
        self.text.push_str(piece);
        if let Some(p) = self.stops.iter().filter(|x| !x.is_empty()).filter_map(|x| self.text[floor_cb(&self.text, from)..].find(x.as_str()).map(|i| i + floor_cb(&self.text, from))).min() {
            self.text.truncate(p); self.hit = true;
            return self.take(self.text.len());
        }
        let hold = self.stops.iter().map(|x| x.len().saturating_sub(1)).max().unwrap_or(0);
        let upto = floor_cb(&self.text, self.text.len().saturating_sub(hold)).max(self.sent);
        self.take(upto)
    }
    fn take(&mut self, upto: usize) -> String { let s = self.text[self.sent..upto].to_string(); self.sent = upto; s }
    pub fn flush(&mut self) -> String { let n = self.text.len(); self.take(n) }
}
fn floor_cb(s: &str, mut i: usize) -> usize { i = i.min(s.len()); while i > 0 && !s.is_char_boundary(i) { i -= 1; } i }
