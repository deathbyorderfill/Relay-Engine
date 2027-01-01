//! OpenAI-compatible HTTP API for a Mistral v15 chat model, on the generic pieces of `crate::server` (request
//! reader, SSE framing, `Engine`, `GenRequest`): /v1/chat/completions and /v1/completions (plain and streamed),
//! /v1/models, /tokenize, /health. The model sits behind `&dyn Engine`; `ScriptEngine` is a stand-in that needs none.
use super::chat;
use super::parse::{Ev, Parser};
use super::tok::Tekken;
use crate::json::{py_dumps, Json};
use crate::server::{err_body, too_long, now, obj, read_req, respond, respond_metrics, s, salt_of, Detok, Engine, GenRequest, GenStats, MustCall, StopScan, REQ_ID};
use crate::telemetry::{Outcome, ReturnedStats};
use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::Arc;

// Sampling defaults: the model card's recommendation. Most clients never send `min_p`, so it has to be a default.
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 1.0;
pub const DEFAULT_TOP_K: usize = 0;      // off
pub const DEFAULT_MIN_P: f32 = 0.005;
/// Chat replies that set no `max_tokens` (reasoning counts against it).
pub const DEFAULT_MAX_TOKENS: usize = 8192;

pub struct Server { pub tok: Arc<Tekken>, pub engine: Arc<dyn Engine>, pub model: String, pub aliases: Vec<String>, pub allow_half_close: bool }

pub fn half_close_enabled(value: Option<&str>) -> bool { value == Some("1") }

pub fn model_aliases(primary: &str, value: &str) -> Vec<String> {
    let mut aliases = Vec::new();
    for alias in value.split(',').map(str::trim).filter(|s| !s.is_empty() && *s != primary) {
        if !aliases.iter().any(|a| a == alias) { aliases.push(alias.to_string()); }
    }
    aliases
}

/// Load the tokenizer from `model_dir` and serve `engine` on `addr` under the model id `model_name`. Blocks.
pub fn serve(addr: &str, model_dir: &str, engine: Arc<dyn Engine>, model_name: &str) -> Result<(), Box<dyn std::error::Error>> {
    serve_with_aliases(addr, model_dir, engine, model_name, vec![])
}

pub fn serve_with_aliases(addr: &str, model_dir: &str, engine: Arc<dyn Engine>, model_name: &str, aliases: Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
    let tok = Arc::new(Tekken::load(model_dir)?);
    let allow_half_close = half_close_enabled(std::env::var("RELAY_ALLOW_TCP_HALF_CLOSE").ok().as_deref());
    Arc::new(Server { tok, engine, model: model_name.to_string(), aliases, allow_half_close }).serve(addr)?;
    Ok(())
}

/// Tokens that end a reply: `</s>`, plus the openers of turns that are never the assistant's (a safety net: the
/// model has no business emitting them, and anything after one would be a turn it invented).
pub fn stop_ids(tok: &Tekken) -> Vec<u32> {
    let c = &tok.ctl;
    vec![c.eos, c.inst, c.sys, c.results, c.tools, c.settings]
}

fn flag(body: &Json, k: &str) -> bool { body.get(k).and_then(|x| x.as_bool()).unwrap_or(false) }
fn sse_head(w: &mut TcpStream) -> std::io::Result<()> { write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n") }
fn sse(w: &mut TcpStream, j: &Json) -> std::io::Result<()> { write!(w, "data: {}\n\n", j.dump())?; w.flush() }
fn sse_end(w: &mut TcpStream) -> std::io::Result<()> { write!(w, "data: [DONE]\n\n")?; w.flush()?; let _ = w.shutdown(std::net::Shutdown::Both); Ok(()) }
fn stats(st: &GenStats) -> Json {
    obj(vec![("prefill_s", Json::Num(st.prefill_s)), ("decode_s", Json::Num(st.decode_s)), ("rounds", Json::Int(st.rounds as i64)),
             ("drafted", Json::Int(st.drafted as i64)), ("accepted", Json::Int(st.accepted as i64)), ("cached", Json::Int(st.cached as i64)), ("engine", s("ferrite"))])
}
fn usage(prompt: usize, completion: usize, cached: u64) -> Json {
    obj(vec![("prompt_tokens", Json::Int(prompt as i64)), ("completion_tokens", Json::Int(completion as i64)), ("total_tokens", Json::Int((prompt + completion) as i64)),
             ("prompt_tokens_details", obj(vec![("cached_tokens", Json::Int(cached as i64))]))])
}
fn id_list(ids: &[u32]) -> Json { Json::Arr(ids.iter().map(|&t| Json::Int(t as i64)).collect()) }

/// One streaming delta as an OpenAI `delta` object. Reasoning goes out under both field names in use
/// (`reasoning`: Mistral / vLLM; `reasoning_content`: our Qwen server and most OpenAI-style clients).
fn delta(ev: Ev) -> Json {
    let call = |index: usize, mut head: Vec<(&str, Json)>, function: Vec<(&str, Json)>| {
        head.insert(0, ("index", Json::Int(index as i64)));
        head.push(("function", obj(function)));
        obj(vec![("tool_calls", Json::Arr(vec![obj(head)]))])
    };
    match ev {
        Ev::Content(t) => obj(vec![("content", Json::Str(t))]),
        Ev::Reasoning(t) => obj(vec![("reasoning", s(&t)), ("reasoning_content", Json::Str(t))]),
        Ev::ToolStart { index, id, name } => call(index, vec![("id", Json::Str(id)), ("type", s("function"))], vec![("name", Json::Str(name)), ("arguments", s(""))]),
        Ev::ToolArgs { index, text } => call(index, vec![], vec![("arguments", Json::Str(text))]),
    }
}

impl Server {
    pub fn serve(self: Arc<Self>, addr: &str) -> std::io::Result<()> {
        let l = TcpListener::bind(addr)?;
        eprintln!("ferrite serving {} on {addr}", self.model);
        for c in l.incoming() {
            let Ok(c) = c else { continue };
            let me = self.clone();
            std::thread::spawn(move || { let _ = me.conn(c); });
        }
        Ok(())
    }

    fn conn(&self, c: TcpStream) -> std::io::Result<()> {
        c.set_nodelay(true)?;
        let mut r = BufReader::new(c.try_clone()?);
        let mut w = c;
        while let Some(req) = read_req(&mut r)? {
            let post = |w: &mut TcpStream, f: &dyn Fn(&mut TcpStream, &Json) -> std::io::Result<()>| match std::str::from_utf8(&req.body).map_err(|e| e.to_string()).and_then(Json::parse) {
                Ok(body) => f(w, &body),
                Err(e) => respond(w, 400, &err_body(&e)),
            };
            match (req.method.as_str(), req.path.split('?').next().unwrap_or("")) {
                ("GET", "/v1/models") => {
                    let created = now();
                    let context = self.engine.context();
                    let models = std::iter::once(&self.model).chain(self.aliases.iter()).map(|id| {
                        let mut v = vec![("id", s(id)), ("object", s("model")), ("created", Json::Int(created)), ("owned_by", s("ferrite"))];
                        if let Some(c) = context { v.push(("max_model_len", Json::Int(c as i64))); v.push(("context_length", Json::Int(c as i64))); }
                        obj(v)
                    }).collect();
                    respond(&mut w, 200, &obj(vec![("object", s("list")), ("data", Json::Arr(models))]).dump())?
                }
                ("GET", "/health") => {
                    let running = self.engine.worker_running();
                    let body = if let Some(alive) = running {
                        let mut v = vec![("status", s(if alive { "ok" } else { "error" })), ("engine", s("relay")),
                            ("engine_state", s(if alive { "running" } else { "stopped" }))];
                        if let Some(n) = self.engine.slots() { v.push(("slots_total", Json::Int(n as i64))); }
                        if let Some(n) = self.engine.metrics_context() { v.push(("context_tokens", Json::Int(n as i64))); }
                        if let Some(t) = self.engine.telemetry() {
                            let h = t.health();
                            v.extend([("requests_running", Json::Int(h.running as i64)), ("requests_waiting", Json::Int(h.waiting as i64)),
                                ("instance_id", s(&h.instance)), ("process_start_time_seconds", Json::Num(h.start))]);
                        }
                        obj(v).dump()
                    } else { "{}".to_string() };
                    respond(&mut w, if running == Some(false) { 503 } else { 200 }, &body)?;
                },
                ("GET", "/metrics") => match self.engine.telemetry() {
                    Some(t) => respond_metrics(&mut w, &t.render())?,
                    None => respond(&mut w, 404, &err_body("not found"))?,
                },
                ("POST", "/tokenize") => post(&mut w, &|w, b| self.tokenize(w, b))?,
                ("POST", "/v1/chat/completions") => post(&mut w, &|w, b| self.chat(w, b))?,
                ("POST", "/v1/completions") => post(&mut w, &|w, b| self.completions(w, b))?,
                _ => respond(&mut w, 404, &err_body("not found"))?,
            }
        }
        Ok(())
    }

    /// A raw prompt (`prompt`, or `text` for /tokenize) as ids: a string, or a list of token ids taken as they are.
    /// A string gets `<s>` in front unless `add_special_tokens` is false. Control-token strings in it are plain text
    /// unless the request sets `parse_special_tokens` (for hand-written prompts such as `[INST]hi[/INST]`).
    fn prompt_ids(&self, body: &Json) -> Result<Vec<u32>, String> {
        match body.get("prompt").or(body.get("text")) {
            Some(Json::Str(t)) => {
                let mut ids = if flag(body, "parse_special_tokens") { self.tok.encode_with_control(t) } else { self.tok.encode(t) };
                if body.get("add_special_tokens").and_then(|x| x.as_bool()).unwrap_or(true) && ids.first() != Some(&self.tok.ctl.bos) { ids.insert(0, self.tok.ctl.bos); }
                Ok(ids)
            }
            Some(Json::Arr(v)) => v.iter().map(|x| match x {
                Json::Int(i) if *i >= 0 && (*i as usize) < self.tok.vocab_size() => Ok(*i as u32),
                _ => Err("prompt must be a string or a list of token ids (one prompt per request)".to_string()),
            }).collect(),
            _ => Err("prompt must be a string or a list of token ids".into()),
        }
    }

    /// Sampling settings, limits and stop tokens of a request.
    fn gen_request(&self, body: &Json, prompt: Vec<u32>, default_max: usize) -> Result<GenRequest, String> {
        let num = |k: &str, default: f32, max: f32| match body.get(k) {
            None | Some(Json::Null) => Ok(default),
            Some(x) => x.as_f64().map(|v| v as f32).filter(|v| (0.0..=max).contains(v)).ok_or(format!("{k} must be a number between 0 and {max}")),
        };
        let int = |k: &str| match body.get(k) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Int(i)) => Ok(Some(*i)),
            Some(_) => Err(format!("{k} must be an integer")),
        };
        if int("n")?.unwrap_or(1) != 1 { return Err("only n = 1 is supported".into()); }
        Ok(GenRequest {
            prompt,
            max_tokens: int("max_tokens")?.or(int("max_completion_tokens")?).map(|x| x.max(0) as usize).unwrap_or(default_max),
            temperature: num("temperature", DEFAULT_TEMPERATURE, 100.0)?,
            top_p: num("top_p", DEFAULT_TOP_P, 1.0)?,
            top_k: int("top_k")?.map(|k| k.max(0) as usize).unwrap_or(DEFAULT_TOP_K),
            min_p: num("min_p", DEFAULT_MIN_P, 1.0)?,
            seed: int("seed")?.map(|x| x as u64),
            stop_ids: if flag(body, "ignore_eos") { vec![] } else { stop_ids(&self.tok) },
            think_end: None,     // the reply opens its own [THINK]; nothing starts inside one
            salt: salt_of(body),
            images: vec![],
            client: None,
            must: None,
        })
    }

    /// What `tool_choice` asks of the reply. With a single tool its name is settled as well.
    fn must(&self, body: &Json, in_think: bool) -> Result<Option<MustCall>, String> {
        let Some(want) = chat::must_call(body)? else { return Ok(None) };
        let (c, once) = (&self.tok.ctl, want.is_some());
        let only = match body.get("tools").and_then(|x| x.as_arr()) { Some([t]) => t.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()).map(String::from), _ => None };
        let mut call = vec![c.tool_calls];
        if let Some(name) = want.or(only) { self.tok.encode_into(&name, &mut call); call.push(c.args); }
        Ok(Some(MustCall::new(c.think, c.think_end, stop_ids(&self.tok), call, once, in_think)))
    }

    fn tokenize(&self, w: &mut TcpStream, body: &Json) -> std::io::Result<()> {
        let ids = if body.get("messages").is_some() { chat::render(&self.tok, body).map(|p| p.ids) } else { self.prompt_ids(body) };
        match ids {
            Ok(ids) => respond(w, 200, &obj(vec![("count", Json::Int(ids.len() as i64)), ("tokens", id_list(&ids))]).dump()),
            Err(e) => respond(w, 400, &err_body(&e)),
        }
    }

    fn chat(&self, w: &mut TcpStream, body: &Json) -> std::io::Result<()> {
        let (g, open_think) = match chat::render(&self.tok, body).and_then(|p| {
            let mut g = self.gen_request(body, p.ids, DEFAULT_MAX_TOKENS)?;
            g.images = p.images;
            g.watch_client(w, !self.allow_half_close);
            g.must = self.must(body, p.open_think)?;
            Ok((g, p.open_think))
        }) {
            Ok(x) => x,
            Err(e) => return respond(w, 400, &err_body(&e)),
        };
        if let Some(e) = too_long(g.prompt.len(), self.engine.context()) { return respond(w, 400, &e); }
        let stream = flag(body, "stream");
        let return_ids = flag(body, "return_token_ids");
        let id = format!("chatcmpl-ferrite{:016x}", REQ_ID.fetch_add(1, Ordering::Relaxed));
        let created = Json::Int(now());
        let chunk = |choices: Vec<Json>, extra: Vec<(&str, Json)>| {
            let mut v = vec![("id", s(&id)), ("object", s("chat.completion.chunk")), ("created", created.clone()), ("model", s(&self.model)), ("choices", Json::Arr(choices))];
            v.extend(extra);
            obj(v)
        };
        let choice = |delta: Json, fin: Json| obj(vec![("index", Json::Int(0)), ("delta", delta), ("finish_reason", fin)]);
        if stream {
            sse_head(w)?;
            sse(w, &chunk(vec![choice(obj(vec![("role", s("assistant")), ("content", s(""))]), Json::Null)], vec![]))?;
        }
        let mut parser = Parser::new(&self.tok.ctl, open_think);
        let (mut evs, mut out_ids, mut n, mut finish, mut io_err) = (vec![], vec![], 0usize, "length", None);
        let res = if g.max_tokens == 0 { Ok(GenStats::default()) } else { self.engine.generate(&g, &mut |t| {
            if g.stop_ids.contains(&t) { finish = "stop"; return false; }
            n += 1;
            if return_ids { out_ids.push(t); }
            parser.push(t, self.tok.decode_bytes(t), &mut evs);     // one token at a time, also when the engine drafts several
            for ev in evs.drain(..) {
                if !stream { continue; }                              // the plain reply is read from the parser at the end
                if let Err(e) = sse(w, &chunk(vec![choice(delta(ev), Json::Null)], vec![])) { io_err = Some(e); return false; }
            }
            n < g.max_tokens
        }) };
        let returned_stats = res.as_ref().ok().map(|st| ReturnedStats { cached: st.cached, drafted: st.drafted, accepted: st.accepted, prefill_s: st.prefill_s, decode_s: st.decode_s });
        let generated_ok = res.is_ok();
        let cancelled = self.engine.telemetry().is_some() && (io_err.is_some() || g.client_cancelled());
        let response = (|| {
            if let Some(e) = io_err { return Err(e); }
            let st = match res {
                Ok(st) => st,
                Err(e) if stream => { sse(w, &obj(vec![("error", obj(vec![("message", s(&e)), ("type", s("server_error"))]))]))?; return sse_end(w); }
                Err(e) => return respond(w, if e.contains("limit") { 400 } else { 500 }, &err_body(&e)),
            };
            parser.finish(&mut evs);
            // A reply cut by the length limit stays `length` even with calls in it: the last call's arguments may be incomplete.
            if finish == "stop" && !parser.calls.is_empty() { finish = "tool_calls"; }
            let usage = usage(g.prompt.len(), n, st.cached);
            if stream {
                for ev in evs { sse(w, &chunk(vec![choice(delta(ev), Json::Null)], vec![]))?; }
                sse(w, &chunk(vec![choice(obj(vec![]), s(finish))], vec![("usage", usage.clone()), ("tensorfold", stats(&st))]))?;
                if body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|x| x.as_bool()).unwrap_or(false) { sse(w, &chunk(vec![], vec![("usage", usage)]))?; }
                return sse_end(w);
            }
            let reasoning = if parser.reasoning.is_empty() { Json::Null } else { s(&parser.reasoning) };
            let mut msg = vec![("role", s("assistant")),
                               ("content", if parser.content.is_empty() && !parser.calls.is_empty() { Json::Null } else { s(&parser.content) }),
                               ("reasoning", reasoning.clone()), ("reasoning_content", reasoning)];
            if !parser.calls.is_empty() {
                msg.push(("tool_calls", Json::Arr(parser.calls.iter().map(|c| obj(vec![("id", s(&c.id)), ("type", s("function")),
                    ("function", obj(vec![("name", s(&c.name)), ("arguments", s(&c.args))]))])).collect())));
            }
            let mut ch0 = vec![("index", Json::Int(0)), ("message", obj(msg)), ("finish_reason", s(finish))];
            if return_ids { ch0.push(("token_ids", id_list(&out_ids))); }
            let mut resp = vec![("id", s(&id)), ("object", s("chat.completion")), ("created", created.clone()), ("model", s(&self.model)),
                                ("choices", Json::Arr(vec![obj(ch0)])), ("usage", usage), ("tensorfold", stats(&st))];
            if return_ids { resp.push(("prompt_token_ids", id_list(&g.prompt))); }
            respond(w, 200, &obj(resp).dump())
        })();
        if g.max_tokens != 0 {
            if let Some(t) = self.engine.telemetry() {
                let outcome = if cancelled || response.is_err() { Outcome::Cancelled } else if generated_ok { Outcome::Completed } else { Outcome::Failed };
                t.record_result(g.prompt.len(), n, returned_stats, outcome);
            }
        }
        response
    }

    /// Text completion of a raw prompt (see `prompt_ids`). Control tokens the model emits are left out of the text
    /// unless `skip_special_tokens` is false, which shows them by name (`[THINK]`, `[TOOL_CALLS]`, ...).
    fn completions(&self, w: &mut TcpStream, body: &Json) -> std::io::Result<()> {
        if ["logprobs", "prompt_logprobs", "echo", "suffix"].iter().any(|k| !matches!(body.get(k), None | Some(Json::Null | Json::Bool(false)))) {
            return respond(w, 400, &err_body("logprobs, prompt_logprobs, echo and suffix are not supported"));
        }
        let mut g = match self.prompt_ids(body).and_then(|ids| if ids.is_empty() { Err("prompt is empty".into()) } else { self.gen_request(body, ids, 16) }) {
            Ok(g) => g,
            Err(e) => return respond(w, 400, &err_body(&e)),
        };
        if let Some(e) = too_long(g.prompt.len(), self.engine.context()) { return respond(w, 400, &e); }
        g.watch_client(w, !self.allow_half_close);
        let stream = flag(body, "stream");
        let show_special = body.get("skip_special_tokens").and_then(|x| x.as_bool()) == Some(false);
        let stops: Vec<String> = match body.get("stop") {
            Some(Json::Str(x)) => vec![x.clone()],
            Some(Json::Arr(v)) => v.iter().filter_map(|x| x.as_str().map(|x| x.to_string())).collect(),
            _ => vec![],
        };
        let id = format!("cmpl-ferrite{:016x}", REQ_ID.fetch_add(1, Ordering::Relaxed));
        let created = Json::Int(now());
        let chunk = |choices: Vec<Json>, extra: Vec<(&str, Json)>| {
            let mut v = vec![("id", s(&id)), ("object", s("text_completion")), ("created", created.clone()), ("model", s(&self.model)), ("choices", Json::Arr(choices))];
            v.extend(extra);
            obj(v)
        };
        let choice = |text: &str, fin: Json| obj(vec![("index", Json::Int(0)), ("text", s(text)), ("logprobs", Json::Null), ("finish_reason", fin)]);
        if stream { sse_head(w)?; w.flush()?; }
        let (mut det, mut scan) = (Detok::new(), StopScan::new(stops.into_iter().filter(|x| !x.is_empty()).collect()));
        let (mut text, mut n, mut finish, mut io_err) = (String::new(), 0usize, "length", None);
        let res = if g.max_tokens == 0 { Ok(GenStats::default()) } else { self.engine.generate(&g, &mut |t| {
            if g.stop_ids.contains(&t) { finish = "stop"; return false; }
            n += 1;
            let bytes = match self.tok.special_name(t) { Some(name) if show_special => name.as_bytes(), _ => self.tok.decode_bytes(t) };
            let piece = scan.push(&det.push(bytes));
            if stream && !piece.is_empty() { if let Err(e) = sse(w, &chunk(vec![choice(&piece, Json::Null)], vec![])) { io_err = Some(e); return false; } }
            text += &piece;
            if scan.hit { finish = "stop"; return false; }
            n < g.max_tokens
        }) };
        let returned_stats = res.as_ref().ok().map(|st| ReturnedStats { cached: st.cached, drafted: st.drafted, accepted: st.accepted, prefill_s: st.prefill_s, decode_s: st.decode_s });
        let generated_ok = res.is_ok();
        let cancelled = self.engine.telemetry().is_some() && (io_err.is_some() || g.client_cancelled());
        let response = (|| {
            if let Some(e) = io_err { return Err(e); }
            let st = match res {
                Ok(st) => st,
                Err(_) if scan.hit => GenStats::default(),     // a stop string cancels the request; an engine may then return no stats
                Err(e) if stream => { sse(w, &obj(vec![("error", obj(vec![("message", s(&e)), ("type", s("server_error"))]))]))?; return sse_end(w); }
                Err(e) => return respond(w, if e.contains("limit") { 400 } else { 500 }, &err_body(&e)),
            };
            let tail = if scan.hit { String::new() } else { scan.push(&det.flush()) + &scan.flush() };
            if scan.hit { finish = "stop"; }
            text += &tail;
            let usage = usage(g.prompt.len(), n, st.cached);
            if stream {
                sse(w, &chunk(vec![choice(&tail, s(finish))], vec![("usage", usage.clone()), ("tensorfold", stats(&st))]))?;
                if body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|x| x.as_bool()).unwrap_or(false) { sse(w, &chunk(vec![], vec![("usage", usage)]))?; }
                return sse_end(w);
            }
            respond(w, 200, &chunk(vec![choice(&text, s(finish))], vec![("usage", usage), ("tensorfold", stats(&st))]).dump())
        })();
        if g.max_tokens != 0 {
            if let Some(t) = self.engine.telemetry() {
                let outcome = if cancelled || response.is_err() { Outcome::Cancelled } else if generated_ok { Outcome::Completed } else if scan.hit { Outcome::CompletedWithoutStats } else { Outcome::Failed };
                t.record_result(g.prompt.len(), n, returned_stats, outcome);
            }
        }
        response
    }
}

/// Stand-in engine for testing the API without a model: replays a scripted reply built from the prompt.
/// A prompt ending in a tool result is answered with plain content. Otherwise the reply is a `[THINK]` block and
/// then, when the prompt defines tools, a sentence and one call per tool (at most two); without tools, an echo of
/// the last user turn.
pub struct ScriptEngine { pub tok: Arc<Tekken> }
impl Engine for ScriptEngine {
    fn generate(&self, r: &GenRequest, emit: &mut dyn FnMut(u32) -> bool) -> Result<GenStats, String> {
        let t0 = std::time::Instant::now();
        let (tok, c) = (&self.tok, &self.tok.ctl);
        // Text of the last `open .. close` span of the prompt.
        let last = |open: u32, close: u32| {
            let a = r.prompt.iter().rposition(|&t| t == open).map(|i| i + 1).unwrap_or(r.prompt.len());
            tok.decode(&r.prompt[a..a + r.prompt[a..].iter().position(|&t| t == close).unwrap_or(0)])
        };
        let (user, mut ids) = (last(c.inst, c.inst_end), vec![]);
        if r.prompt.last() == Some(&c.results_end) {
            tok.encode_into(&format!("The tool returned: {}", last(c.results, c.results_end)), &mut ids);
        } else {
            ids.push(c.think);
            tok.encode_into(&format!("The user said: {user}\nI will answer briefly. "), &mut ids);
            ids.push(c.think_end);
            let tools = Json::parse(&last(c.tools, c.tools_end)).unwrap_or(Json::Null);
            let names: Vec<&str> = tools.as_arr().unwrap_or(&[]).iter().filter_map(|t| t.get("function")?.get("name")?.as_str()).take(2).collect();
            tok.encode_into(&if names.is_empty() { format!("Echo: {user}") } else { "Let me check.".to_string() }, &mut ids);
            for name in names {
                ids.push(c.tool_calls); tok.encode_into(name, &mut ids);
                ids.push(c.args); tok.encode_into(&py_dumps(&obj(vec![("input", s(&user))])), &mut ids);
            }

        }
        ids.push(c.eos);
        let mut must = r.must.clone();
        let n = ids.iter().take(r.max_tokens).take_while(|&&t| emit(match &mut must { Some(q) => q.pass(t), None => t })).count();
        Ok(GenStats { decode_s: t0.elapsed().as_secs_f64(), rounds: n as u64, ..Default::default() })
    }
}

#[cfg(test)]
#[path = "telemetry_tests.rs"]
mod telemetry_tests;
