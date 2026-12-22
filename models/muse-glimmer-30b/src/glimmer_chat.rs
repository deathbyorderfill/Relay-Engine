//! Muse Glimmer 1.5 text side: the case-aware pre-tokenizer, the chat template (chat_template.jinja of the package is the source of truth;
//! tok_check/check.py compares) and the reply parser (messages addressed to self / commentary / user / a tool).
use crate::json::{py_dumps, Json};
use crate::mistral::parse::{Call, Ev};
use crate::server::Detok;
use crate::tok::{in_ranges, is_l, is_m, is_n, is_ws, Tokenizer};
#[path = "glimmer_cats.rs"] mod cats;

pub const EOT: u32 = 200008;
pub const EOM: u32 = 200007;
pub const EOS: u32 = 200001;
const START: u32 = 200022;
const MESSAGE: u32 = 200023;

// [^\r\n\p{L}\p{N}]?[U X]*[W X]+(contraction)? | [^\r\n\p{L}\p{N}]?[U X]+[W X]*(contraction)? | \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// with U = Lu Lt, W = Ll, X = Lm Lo M
#[derive(Clone, Copy, PartialEq)]
enum C { U, W, X, O }
fn class(c: char) -> C {
    if c.is_ascii() { return if c.is_ascii_uppercase() { C::U } else if c.is_ascii_lowercase() { C::W } else { C::O }; }
    if in_ranges(cats::UP, c as u32) { C::U } else if in_ranges(cats::LO, c as u32) { C::W } else if is_l(c) || is_m(c) { C::X } else { C::O }
}
fn word(ch: &[char], i: usize) -> Option<usize> {
    let n = ch.len(); let c = ch[i];
    let run = |mut j: usize, a: C| { while j < n && (class(ch[j]) == a || class(ch[j]) == C::X) { j += 1; } j };
    let tail = |j: usize| { let l = |k: usize| ch.get(j + k).map_or('\0', |c| c.to_ascii_lowercase());
        if l(0) != '\'' { return j; }
        match (l(1), l(2)) { ('r', 'e') | ('v', 'e') | ('l', 'l') => j + 3, ('s' | 't' | 'm' | 'd', _) => j + 2, _ => j } };
    let pre = c != '\r' && c != '\n' && !is_l(c) && !is_n(c);
    let starts = [if pre { Some(i + 1) } else { None }, Some(i)];
    for s in starts.into_iter().flatten() {
        let e = run(s, C::U);
        if e < n && class(ch[e]) == C::W { return Some(tail(run(e, C::W))); }
        if let Some(p) = (s..e).rev().find(|&p| class(ch[p]) == C::X) { return Some(tail(p + 1)); }
    }
    for s in starts.into_iter().flatten() { let e = run(s, C::U); if e > s { return Some(tail(run(e, C::W))); } }
    None
}
fn match_at(ch: &[char], i: usize) -> usize {
    let n = ch.len(); let c = ch[i];
    if let Some(e) = word(ch, i) { return e - i; }
    if is_n(c) { let mut j = i; while j < n && j < i + 3 && is_n(ch[j]) { j += 1; } return j - i; }
    let punct = |c: char| !is_ws(c) && !is_l(c) && !is_n(c);
    let s = if c == ' ' { i + 1 } else { i };
    if s < n && punct(ch[s]) { let mut j = s; while j < n && punct(ch[j]) { j += 1; } while j < n && matches!(ch[j], '\r' | '\n' | '/') { j += 1; } return j - i; }
    let mut k = i; while k < n && is_ws(ch[k]) { k += 1; }
    if let Some(p) = (i..k).rev().find(|&p| ch[p] == '\r' || ch[p] == '\n') { return p + 1 - i; }
    if k == n { return k - i; }
    if k - i >= 2 { return k - 1 - i; }
    (k - i).max(1)
}
pub fn split(s: &str) -> Vec<String> {
    let ch: Vec<char> = s.chars().collect(); let (mut o, mut i) = (vec![], 0);
    while i < ch.len() { let l = match_at(&ch, i); o.push(ch[i..i + l].iter().collect()); i += l; } o
}
pub fn load_tok(dir: &str) -> Result<Tokenizer, String> {
    let mut t = Tokenizer::load(&std::path::Path::new(dir).join("tokenizer.json"))?;
    t.split = split; t.norm = false; t.whole = true;
    if t.id("<|eot|>") != Some(EOT) || t.id("<|message|>") != Some(MESSAGE) || t.id("<|start|>") != Some(START) { return Err("not a Glimmer tokenizer".into()); }
    Ok(t)
}

// ---------------- template ----------------
fn esc(s: &str) -> String { s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>") }
fn esc_header(s: &str) -> String { esc(s).replace(['\r', '\n'], " ") }
fn esc_attr(s: &str) -> String { esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;") }
fn st<'a>(j: &'a Json, k: &str) -> &'a str { j.get(k).and_then(|x| x.as_str()).unwrap_or("") }
fn some<'a>(j: &'a Json, k: &str) -> Option<&'a Json> { j.get(k).filter(|x| !matches!(x, Json::Null)) }
fn content(j: Option<&Json>) -> Result<String, String> {
    match j {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(esc(s)),
        Some(Json::Arr(v)) => { let mut o = String::new();
            for p in v { match st(p, "type") { "text" | "input_text" | "output_text" => o += &esc(st(p, "text")), "image" | "input_image" | "image_url" | "video" | "input_video" | "video_url" => return Err("this server reads text only: images and video are not supported yet".into()), _ => {} } } Ok(o) }
        _ => Err("message content must be a string or a list of parts".into()),
    }
}
fn atem(name: &str, args: &Json) -> Result<String, String> {
    let parsed; let args = match args { Json::Str(s) if s.trim().is_empty() => { parsed = Json::Obj(vec![]); &parsed } Json::Str(s) => { parsed = Json::parse(s).map_err(|e| format!("tool call arguments are not JSON: {e}"))?; &parsed } x => x };
    let mut o = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in args.as_obj().ok_or("tool call arguments must be a JSON object")? {
        o += &format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", esc_attr(k), match v { Json::Str(s) => esc(s), v => esc(&py_dumps(v)) });
    }
    Ok(o + "</atem:invoke>\n</atem:function_calls>")
}
const TOOLS_HEAD: &str = "In this environment you have access to a set of tools you can use to answer the user's question.\n\nYou can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\nString and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
const TOOLS_TAIL: &str = "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\nto=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nto=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";

pub fn functions(body: &Json) -> Vec<&Json> {
    if body.get("tool_choice").and_then(|x| x.as_str()) == Some("none") { return vec![]; }
    body.get("tools").and_then(|x| x.as_arr()).unwrap_or(&[]).iter().map(|t| t.get("function").unwrap_or(t)).collect()
}
/// The prompt text of a chat request, ending in the generation prompt.
pub fn render(body: &Json, date: &str) -> Result<String, String> {
    let kw = body.get("chat_template_kwargs");
    let effort = some(body, "reasoning_effort").or(kw.and_then(|k| some(k, "reasoning_effort"))).and_then(|x| x.as_str()).map(|s| s.to_string()).or(std::env::var("GLIMMER_EFFORT").ok()).unwrap_or("xhigh".into());
    let strength = match effort.as_str() { "none" | "minimal" | "low" => 8, "medium" => 32, "high" => 256, "xhigh" | "max" => 512, e => return Err(format!("unsupported reasoning_effort {e}: use low, medium, high or xhigh")) };
    let msgs = body.get("messages").and_then(|x| x.as_arr()).filter(|m| !m.is_empty()).ok_or("messages must be a non-empty list")?;
    let sys = |m: &Json| matches!(st(m, "role"), "system" | "developer");
    let mut rest = msgs; let mut ins = String::new();
    if sys(&msgs[0]) { ins = content(msgs[0].get("content"))?.replace("Reasoning effort", "Reasoning strength").replace("Reasoning Effort", "Reasoning Strength").replace("reasoning effort", "reasoning strength").replace("REASONING EFFORT", "REASONING STRENGTH"); rest = &msgs[1..]; }
    let mut parts = vec!["You are an open source large language model trained by Meta Superintelligence Labs".to_string(), "Knowledge cutoff: 2026-02-28.".into()];
    if !date.is_empty() { parts.push(format!("Current date: {date}.")); }
    if !ins.is_empty() { parts.push(ins.clone()); }
    let fns = functions(body);
    if body.get("tools").and_then(|x| x.as_arr()).map_or(false, |t| t.iter().any(|t| st(t, "type") == "namespace")) { return Err("namespace tools are not supported: send plain function tools".into()); }
    if !fns.is_empty() {
        let mut t = TOOLS_HEAD.to_string();
        for f in &fns {
            let js = |s: &str| esc(&py_dumps(&Json::Str(s.into())));
            let p = match some(f, "parameters") { None => String::new(), Some(p) => match p { Json::Obj(o) if o.is_empty() => String::new(), Json::Obj(o) if !o.iter().any(|x| x.0 == "additionalProperties") => { let d = py_dumps(p); format!("{}, \"additionalProperties\": false}}", &d[..d.len() - 1]) } p => py_dumps(p) } };
            let p = if p.is_empty() { "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string() } else { p };
            if st(f, "name").is_empty() { return Err("a tool has no function name".into()); }
            t += &format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", js(st(f, "name")), js(st(f, "description")), esc(&p));
        }
        parts.push(t + TOOLS_TAIL);
    }
    if let Some(rf) = some(body, "response_format") { if st(rf, "type") == "json_schema" { if let Some(s) = rf.get("json_schema").and_then(|x| x.get("schema")).filter(|s| s.as_obj().is_some()) {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}", esc(&py_dumps(s)))); } } }
    if !ins.to_lowercase().contains("reasoning strength:") { parts.push(format!("Reasoning strength: {strength}.")); }
    let mut v = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n".to_string();
    let mut names = vec!["\"self\"".to_string(), "\"commentary\"".into()];
    if !fns.is_empty() { names.push(format!("\"{}\"", esc_header(&format!("[func_name] (e.g., {})", st(fns[0], "name"))))); v += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"; }
    names.push("\"user\"".into());
    v += &format!("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: {}.", names.join(", "));
    parts.push(v);
    let mut o = format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", parts.join("\n\n"));
    for (i, m) in rest.iter().enumerate() {
        let role = st(m, "role");
        let end = if i + 1 < rest.len() && st(&rest[i + 1], "role") == role { "<|eom|>" } else { "<|eot|>" };
        match role {
            "system" | "developer" | "user" => o += &format!("<|start|>{role}<|message|>{}<|eot|>", content(m.get("content"))?),
            "tool" => {
                let id = st(m, "tool_call_id"); let mut name = st(m, "name").to_string();
                if name.is_empty() { name = id.to_string(); for a in msgs { for c in a.get("tool_calls").and_then(|x| x.as_arr()).unwrap_or(&[]) { if !id.is_empty() && st(c, "id") == id { name = c.get("function").map_or("", |f| st(f, "name")).to_string(); } } } }
                if name.is_empty() { return Err("tool message has no name and no matching tool_call_id".into()); }
                o += &format!("<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>", esc_header(&name), esc_attr(&name), content(m.get("content"))?);
            }
            "assistant" => {
                let think = [st(m, "reasoning_content"), st(m, "reasoning")].into_iter().find(|s| !s.is_empty()).unwrap_or("");
                if !think.is_empty() { o += &format!("<|start|>assistant to=self<|message|>{}<|eom|>", esc(think)); }
                let text = content(m.get("content"))?; let calls = m.get("tool_calls").and_then(|x| x.as_arr()).unwrap_or(&[]);
                if !calls.is_empty() {
                    if !text.is_empty() { o += &format!("<|start|>assistant to=commentary<|message|>{text}<|eom|>"); }
                    for (k, c) in calls.iter().enumerate() { let f = c.get("function").ok_or("tool call without a function")?; let n = st(f, "name");
                        o += &format!("<|start|>assistant to={}<|message|>{}{}", esc_header(n), atem(n, f.get("arguments").unwrap_or(&Json::Null))?, if k + 1 == calls.len() { end } else { "<|eom|>" }); }
                } else if !text.is_empty() || think.is_empty() { o += &format!("<|start|>assistant to=user<|message|>{text}<|eot|>"); }
            }
            r => return Err(format!("unknown role {r}")),
        }
    }
    Ok(o + "<|start|>assistant")
}
/// today's date (UTC) as YYYY-MM-DD
pub fn today() -> String {
    let d = crate::server::now() / 86400 + 719468; let e = d.div_euclid(146097); let doe = d.rem_euclid(146097); let y = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * y + y / 4 - y / 100); let mp = (5 * doy + 2) / 153; let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{m:02}-{:02}", y + e * 400 + (m <= 2) as i64, doy - (153 * mp + 2) / 5 + 1)
}

// ---------------- reply parser ----------------
#[derive(Clone, Copy, PartialEq, Debug)]
enum To { Header, Think, Text, Tool }
pub struct Parser { to: To, det: Detok, head: String, body: String, types: Vec<(String, Vec<(String, String)>)>, tag: u64, gap: bool, pub content: String, pub reasoning: String, pub calls: Vec<Call> }
impl Parser {
    /// The prompt ended with `<|start|>assistant`: the reply starts in a header.
    pub fn new(body: &Json) -> Parser {
        let types = functions(body).iter().map(|f| (st(f, "name").to_string(), f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.as_obj()).unwrap_or(&[]).iter()
            .map(|(k, v)| (k.clone(), match v.get("type") { Some(Json::Str(s)) => s.clone(), Some(Json::Arr(a)) if a.iter().any(|x| x.as_str() == Some("string")) => "string?".into(), _ => String::new() })).collect())).collect();
        Parser { to: To::Header, det: Detok::new(), head: String::new(), body: String::new(), types, tag: crate::server::REQ_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) ^ (crate::server::now() as u64) << 20, gap: false, content: String::new(), reasoning: String::new(), calls: vec![] }
    }
    pub fn push(&mut self, t: u32, bytes: &[u8], out: &mut Vec<Ev>) {
        match t {
            START => { self.close(out); self.to = To::Header; self.head.clear(); }
            MESSAGE if self.to == To::Header => {
                self.head += &self.det.flush();
                let to = self.head.split("to=").nth(1).map_or("user", |x| x.split_whitespace().next().unwrap_or("user")).to_string();
                self.to = match to.as_str() { "self" => To::Think, "user" | "commentary" => To::Text, _ => To::Tool };
                self.gap = match self.to { To::Think => !self.reasoning.is_empty(), To::Text => !self.content.is_empty(), _ => false };
                self.head = to; self.body.clear();
            }
            EOM | EOT | EOS => { self.close(out); self.to = To::Header; self.head.clear(); }
            _ => { let s = self.det.push(bytes); self.text(s, out); }
        }
    }
    fn text(&mut self, mut s: String, out: &mut Vec<Ev>) {
        if s.is_empty() { return; }
        match self.to {
            To::Header => self.head += &s,
            To::Tool => self.body += &s,
            k => { if self.gap { s.insert_str(0, "\n\n"); self.gap = false; }
                   if k == To::Think { self.reasoning += &s; out.push(Ev::Reasoning(s)); } else { self.content += &s; out.push(Ev::Content(s)); } }
        }
    }
    fn close(&mut self, out: &mut Vec<Ev>) {
        let s = self.det.flush(); self.text(s, out);
        if self.to != To::Tool { return; }
        self.to = To::Header; let body = std::mem::take(&mut self.body);
        let un = |s: &str| s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&");
        let mut found = false;
        for inv in body.split("<atem:invoke name=\"").skip(1) {
            let Some((name, mut r)) = inv.split_once("\">") else { continue }; let name = un(name);
            let ty = self.types.iter().find(|t| t.0 == name).map(|t| t.1.clone()).unwrap_or_default();
            let mut a = vec![];
            while let Some((_, x)) = r.split_once("<atem:parameter name=\"") {
                let Some((k, x)) = x.split_once("\">") else { break };
                // a value may itself quote the closing tag: it ends at the last one before the next parameter or the end of the call
                let stop = ["</atem:parameter>\n<atem:parameter name=\"", "</atem:parameter>\n</atem:invoke>"].iter().filter_map(|m| x.find(m)).min().or(x.find("</atem:parameter>"));
                let (v, x) = match stop { Some(e) => (&x[..e], &x[e..]), None => (x, "") };
                let k = un(k); let t = ty.iter().find(|t| t.0 == k).map_or("", |t| t.1.as_str());
                a.push((k, if t == "string" { Json::Str(v.into()) } else { match Json::parse(v.trim()) { Ok(j) if t != "string?" || matches!(j, Json::Null) => j, _ => Json::Str(v.into()) } })); r = x;
            }
            self.call(name, py_dumps(&Json::Obj(a)), out); found = true;
        }
        if !found { let n = self.head.clone(); self.call(n, body, out); }     // malformed: pass it on as it is so the client sees it
    }
    fn call(&mut self, name: String, args: String, out: &mut Vec<Ev>) {
        let index = self.calls.len(); let id = format!("call_{:016x}", self.tag.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(index as u64));
        out.push(Ev::ToolStart { index, id: id.clone(), name: name.clone() }); out.push(Ev::ToolArgs { index, text: args.clone() });
        self.calls.push(Call { id, name, args });
    }
    pub fn finish(&mut self, out: &mut Vec<Ev>) { self.close(out); }
}

/// `glimmer-text <model dir>`: one JSON request per line on stdin -> one JSON line (ids, text, or parsed reply); for tok_check/check.py
pub fn cli_text(dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tok = load_tok(dir)?; let mut l = String::new();
    while { l.clear(); std::io::stdin().read_line(&mut l)? > 0 } {
        let j = Json::parse(l.trim_end_matches('\n'))?; let ids = |v: Vec<u32>| Json::Arr(v.into_iter().map(|x| Json::Int(x as i64)).collect());
        let o = if let Some(t) = j.get("text").and_then(|x| x.as_str()) { ids(tok.encode(t)) }
        else if let Some(r) = j.get("reply").and_then(|x| x.as_str()) { let mut p = Parser::new(&j); let mut e = vec![]; for t in tok.encode(r) { p.push(t, &tok.decode_bytes(&[t]), &mut e); } p.finish(&mut e);
            Json::Obj(vec![("content".into(), Json::Str(p.content)), ("reasoning".into(), Json::Str(p.reasoning)), ("calls".into(), Json::Arr(p.calls.into_iter().map(|c| Json::Arr(vec![Json::Str(c.name), Json::Str(c.args)])).collect()))]) }
        else { match render(&j, st(&j, "date")) { Ok(s) => Json::Str(s), Err(e) => Json::Obj(vec![("error".into(), Json::Str(e))]) } };
        println!("{}", o.dump());
    }
    Ok(())
}
