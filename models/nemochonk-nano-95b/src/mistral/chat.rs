//! Mistral v15 chat prompt: OpenAI-style request -> token ids (normalisation and layout of mistral_common's
//! `InstructRequestNormalizerV15` / `InstructTokenizerV15`). Control tokens are placed by id and every text segment
//! is encoded on its own, so message content can never turn into a control token.
//!
//! Layout: `<s>` then the messages in order, no generation suffix. `[AVAILABLE_TOOLS]..` and `[MODEL_SETTINGS]..`
//! sit immediately before the `[INST]` of the first user message.
use super::tok::Tekken;
use crate::json::{py_dumps, Json};
use crate::server::ImageInput;

pub const DEFAULT_EFFORT: &str = "high";

/// The model's reasoning effort for a request value. The model knows `low`, `high`, `max`; the other spellings are
/// accepted for clients written against other APIs (the reference rejects them).
pub fn effort(v: Option<&Json>) -> Result<&'static str, String> {
    match v {
        None | Some(Json::Null) => Ok(DEFAULT_EFFORT),
        Some(Json::Str(e)) => match e.as_str() {
            "low" | "minimal" | "none" | "off" => Ok("low"),
            "high" | "medium" => Ok("high"),
            "max" | "xhigh" => Ok("max"),
            other => Err(format!("unsupported reasoning_effort: {other} (expected low, high or max)")),
        },
        Some(_) => Err("reasoning_effort must be a string".into()),
    }
}

enum Part { Text(String), Think { text: String, closed: bool }, Image(ImageInput) }
struct Call { id: String, name: String, args: String }
enum Msg {
    System(String),
    User(Vec<Part>),
    Assistant { parts: Vec<Part>, calls: Vec<Call>, prefix: bool },
    Tool { content: String, id: String },
}

/// Message content (string, or list of chunks) as parts. `think` says whether thinking chunks are allowed.
fn parts(c: Option<&Json>, role: &str, think: bool) -> Result<Vec<Part>, String> {
    let chunks = match c {
        None | Some(Json::Null) => return Ok(vec![]),
        Some(Json::Str(t)) => return Ok(vec![Part::Text(t.clone())]),
        Some(Json::Arr(v)) => v,
        Some(_) => return Err(format!("{role} message content must be a string or a list of content parts")),
    };
    let mut out = vec![];
    for p in chunks {
        let text = |k: &str| p.get(k).and_then(|x| x.as_str()).map(|x| x.to_string()).ok_or(format!("{role} message: content part without a string `{k}`"));
        match (p, p.get("type").and_then(|x| x.as_str())) {
            (Json::Str(t), _) => out.push(Part::Text(t.clone())),
            (_, Some("text")) => out.push(Part::Text(text("text")?)),
            (_, Some("thinking")) if think => {
                // `thinking` is a string (mistral_common) or a list of text chunks (Mistral API).
                let t = match p.get("thinking") {
                    Some(Json::Arr(_)) => parts(p.get("thinking"), role, false)?.into_iter().filter_map(|x| match x { Part::Text(t) | Part::Think { text: t, .. } => Some(t), Part::Image(_) => None }).collect(),
                    _ => text("thinking")?,
                };
                out.push(Part::Think { text: t, closed: p.get("closed").and_then(|x| x.as_bool()).unwrap_or(true) });
            }
            (_, Some("image_url")) if role == "user" => {
                let url = p.get("image_url")
                    .and_then(|u| u.get("url").and_then(|x| x.as_str()).or_else(|| u.as_str()))
                    .ok_or("user message: image_url part without a string `url`")?;
                let b64 = url.strip_prefix("data:")
                    .and_then(|rest| rest.split_once(";base64,"))
                    .map(|(_, data)| data)
                    .ok_or("user message: image_url must be a base64 data URI (data:image/...;base64,...)")?;
                let clean: String = b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
                let raw = crate::tok::b64_decode(&clean).map_err(|e| format!("user message: bad base64 image: {e}"))?;
                let img = crate::nemo_vision::preprocess_image(&raw)?;
                out.push(Part::Image(img));
            }
            (_, t) => return Err(format!("{role} message: unsupported content part type `{}` (this server takes text and user image_url)", t.unwrap_or("?"))),
        }
    }
    Ok(out)
}

/// Append one message's parts to those already merged for the turn: text of different messages is joined with a
/// blank line, text chunks of one message with nothing, empty text is skipped, thinking chunks stay separate.
fn append(dst: &mut Vec<Part>, src: Vec<Part>) {
    let mut sep = matches!(dst.last(), Some(Part::Text(_)));
    for p in src {
        match (p, dst.last_mut()) {
            (Part::Text(t), _) if t.is_empty() => {}
            (Part::Text(t), Some(Part::Text(d))) => { if sep { d.push_str("\n\n"); } d.push_str(&t); sep = false; }
            (p, _) => dst.push(p),
        }
    }
}
fn text_of(p: Vec<Part>) -> String { p.into_iter().filter_map(|x| match x { Part::Text(t) | Part::Think { text: t, .. } => Some(t), Part::Image(_) => None }).collect() }

/// Tool-call arguments as the canonical JSON text: a JSON string is parsed and re-serialised the way Python's
/// `json.dumps` does; nothing becomes `{}`; a string that is not JSON is kept, as a JSON string literal.
fn call_args(a: Option<&Json>) -> String {
    match a {
        None | Some(Json::Null) => "{}".into(),
        Some(Json::Str(t)) if t.is_empty() => "{}".into(),
        Some(Json::Str(t)) => py_dumps(&Json::parse(t).unwrap_or_else(|_| Json::Str(t.clone()))),
        Some(j) => py_dumps(j),
    }
}

fn valid_tool_name(n: &str) -> bool { (1..=64).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') }

/// The tool list as the model sees it: per tool `type` and `function{name, description, parameters}`, other keys dropped.
fn tools_json(tools: &[Json]) -> Result<String, String> {
    let mut out = vec![];
    for t in tools {
        let f = t.get("function").filter(|f| f.as_obj().is_some()).ok_or("each tool must be an object with a `function` object")?;
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
        if !valid_tool_name(name) { return Err(format!("invalid tool name `{name}`: must match [a-zA-Z0-9_-]{{1,64}}")); }
        let func = Json::Obj(vec![
            ("name".into(), Json::Str(name.into())),
            ("description".into(), Json::Str(f.get("description").and_then(|x| x.as_str()).unwrap_or("").into())),
            ("parameters".into(), match f.get("parameters") { None | Some(Json::Null) => Json::Obj(vec![]), Some(p) => p.clone() }),
        ]);
        out.push(Json::Obj(vec![("type".into(), Json::Str("function".into())), ("function".into(), func)]));
    }
    Ok(py_dumps(&Json::Arr(out)))
}

/// Does `tool_choice` oblige the reply to call a tool? `Some(None)`: any of them (`required`, or Mistral's `any`);
/// `Some(Some(name))`: this function. Errors are messages for a 400 response.
pub fn must_call(body: &Json) -> Result<Option<Option<String>>, String> {
    let names: Vec<&str> = body.get("tools").and_then(|x| x.as_arr()).unwrap_or(&[]).iter().filter_map(|t| t.get("function")?.get("name")?.as_str()).collect();
    match body.get("tool_choice") {
        Some(Json::Str(c)) if c == "required" || c == "any" => if names.is_empty() { Err(format!("tool_choice `{c}` needs at least one tool")) } else { Ok(Some(None)) },
        Some(c @ Json::Obj(_)) => match c.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()) {
            Some(n) if names.contains(&n) => Ok(Some(Some(n.to_string()))),
            Some(n) => Err(format!("tool_choice names `{n}`, which is not among the tools")),
            None => Ok(None),
        },
        _ => Ok(None),
    }
}

/// Parse, validate and merge the request's messages.
fn normalize(messages: &[Json], continue_final: bool) -> Result<Vec<Msg>, String> {
    if messages.is_empty() { return Err("messages must be a non-empty list".into()); }
    let mut out: Vec<Msg> = vec![];
    let mut prev_role = "";
    for (i, m) in messages.iter().enumerate() {
        let last = i + 1 == messages.len();
        let role = match m.get("role").and_then(|x| x.as_str()) {
            Some("developer") => "system",          // the reference rejects it; OpenAI clients send it as the system role
            Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
            Some(r) => return Err(format!("unsupported message role: {r}")),
            None => return Err("each message must be an object with a `role`".into()),
        };
        let allowed: &[&str] = match prev_role { "" => &["system", "user", "assistant", "tool"], "system" | "user" => &["system", "user", "assistant"], _ => &["assistant", "user", "tool"] };
        if !allowed.contains(&role) { return Err(format!("unexpected role `{role}` after role `{prev_role}`")); }
        prev_role = role;
        let content = m.get("content");
        match role {
            "system" => {
                if matches!(content, None | Some(Json::Null)) { return Err("system message content must not be null".into()); }
                out.push(Msg::System(text_of(parts(content, role, false)?)));
            }
            "user" => {
                let p = parts(content, role, false)?;
                match out.last_mut() { Some(Msg::User(d)) => append(d, p), _ => { let mut d = vec![]; append(&mut d, p); out.push(Msg::User(d)); } }
            }
            "tool" => out.push(Msg::Tool {
                content: text_of(parts(content, role, false)?),
                id: m.get("tool_call_id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            }),
            _ => {
                let mut p = parts(content, role, true)?;
                let reasoning = match (m.get("reasoning_content").and_then(|x| x.as_str()), m.get("reasoning").and_then(|x| x.as_str())) {
                    (Some(a), Some(b)) if a != b => return Err("assistant message: `reasoning_content` and `reasoning` differ".into()),
                    (a, b) => a.or(b),
                };
                if let Some(r) = reasoning {
                    if p.iter().any(|x| matches!(x, Part::Think { .. })) { return Err("assistant message has both thinking chunks and a `reasoning` field".into()); }
                    p.insert(0, Part::Think { text: r.to_string(), closed: true });
                }
                let listed: &[Json] = match m.get("tool_calls") { None | Some(Json::Null) => &[], Some(Json::Arr(v)) => v, Some(_) => return Err("tool_calls must be a list".into()) };
                let mut calls = vec![];
                for c in listed {
                    let f = c.get("function").ok_or("tool call without `function`")?;
                    // Names and ids of past calls are not validated: a malformed call the model made must not make the conversation unsendable.
                    calls.push(Call { id: c.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                      name: f.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(), args: call_args(f.get("arguments")) });
                }
                let prefix = m.get("prefix").and_then(|x| x.as_bool()).unwrap_or(false) || (last && continue_final);
                match out.last_mut() {
                    Some(Msg::Assistant { parts: d, calls: dc, prefix: dp }) => { append(d, p); dc.extend(calls); *dp |= prefix; }
                    _ => { let mut d = vec![]; append(&mut d, p); out.push(Msg::Assistant { parts: d, calls, prefix }); }
                }
            }
        }
    }
    match out.last() {
        Some(Msg::Assistant { prefix: false, .. }) => return Err("the last message must be a user or tool message, or an assistant message with `prefix: true`".into()),
        Some(Msg::Tool { .. }) if messages.len() == 1 => return Err("a conversation cannot start with a tool message".into()),
        _ => {}
    }
    // Tool results answer the preceding assistant turn in the order of its calls (matched by id; unknown ids last).
    let mut i = 0;
    while i < out.len() {
        let Msg::Assistant { calls, .. } = &out[i] else { i += 1; continue };
        let order: Vec<String> = calls.iter().map(|c| c.id.clone()).collect();
        let n = out[i + 1..].iter().take_while(|m| matches!(m, Msg::Tool { .. })).count();
        out[i + 1..i + 1 + n].sort_by_key(|m| match m { Msg::Tool { id, .. } => order.iter().position(|x| x == id).unwrap_or(usize::MAX), _ => usize::MAX });
        i += 1 + n;
    }
    Ok(out)
}

pub struct Prompt {
    pub ids: Vec<u32>,
    /// The effort written into the settings block.
    pub effort: &'static str,
    /// The prompt ends inside an unclosed `[THINK]` (assistant prefix): the reply continues the reasoning.
    pub open_think: bool,
    /// Preprocessed images in prompt order, matching `[IMG]` spans in `ids`.
    pub images: Vec<ImageInput>,
}

/// Render an OpenAI-style chat request body (`messages`, `tools`, `tool_choice`, `reasoning_effort`,
/// `continue_final_message`) to prompt token ids. Errors are messages for a 400 response.
pub fn render(tok: &Tekken, body: &Json) -> Result<Prompt, String> {
    let c = &tok.ctl;
    let kw = body.get("chat_template_kwargs");
    let effort = effort(body.get("reasoning_effort").or(kw.and_then(|k| k.get("reasoning_effort"))))?;
    let flag = |k: &str| body.get(k).and_then(|x| x.as_bool()).unwrap_or(false);
    let msgs = normalize(body.get("messages").and_then(|x| x.as_arr()).ok_or("messages must be a non-empty list")?, flag("continue_final_message"))?;
    // Without a grammar engine the only way to honour `tool_choice: "none"` is not to show the tools.
    let tools = match body.get("tools") {
        None | Some(Json::Null) => String::new(),
        Some(Json::Arr(v)) if v.is_empty() || body.get("tool_choice").and_then(|x| x.as_str()) == Some("none") => String::new(),
        Some(Json::Arr(v)) => tools_json(v)?,
        Some(_) => return Err("tools must be a list".into()),
    };
    let mut ids = vec![c.bos];
    let mut images: Vec<ImageInput> = vec![];
    let (mut first_user, mut open_think) = (true, false);
    let wrap = |ids: &mut Vec<u32>, open: u32, text: &str, close: u32| { ids.push(open); tok.encode_into(text, ids); ids.push(close); };
    for m in &msgs {
        open_think = false;
        match m {
            Msg::System(t) => wrap(&mut ids, c.sys, t, c.sys_end),
            Msg::User(p) => {
                if std::mem::take(&mut first_user) {
                    if !tools.is_empty() { wrap(&mut ids, c.tools, &tools, c.tools_end); }
                    wrap(&mut ids, c.settings, &format!("{{\"reasoning_effort\": \"{effort}\"}}"), c.settings_end);
                }
                ids.push(c.inst);
                for part in p {
                    match part {
                        Part::Text(t) => tok.encode_into(t, &mut ids),
                        Part::Image(im) => {
                            let (hm, wm) = (im.hp / 2, im.wp / 2);
                            for r in 0..hm {
                                for _ in 0..wm { ids.push(c.img); }
                                ids.push(if r + 1 < hm { c.img_break } else { c.img_end });
                            }
                            images.push(im.clone());
                        }
                        Part::Think { .. } => {}
                    }
                }
                ids.push(c.inst_end);
            }
            Msg::Tool { content, .. } => wrap(&mut ids, c.results, content, c.results_end),
            Msg::Assistant { parts, calls, prefix } => {
                // Content that is one plain string loses trailing spaces; content with a thinking chunk is kept as is.
                let plain = !parts.iter().any(|p| matches!(p, Part::Think { .. }));
                for p in parts {
                    match p {
                        Part::Text(t) => tok.encode_into(if plain { t.trim_end_matches(' ') } else { t }, &mut ids),
                        Part::Think { text, closed } => { ids.push(c.think); tok.encode_into(text, &mut ids); if *closed { ids.push(c.think_end); } }
                        Part::Image(_) => {}
                    }
                }
                for call in calls { ids.push(c.tool_calls); tok.encode_into(&call.name, &mut ids); ids.push(c.args); tok.encode_into(&call.args, &mut ids); }
                if !*prefix { ids.push(c.eos); }
                open_think = *prefix && calls.is_empty() && matches!(parts.last(), Some(Part::Think { closed: false, .. }));
            }
        }
    }
    Ok(Prompt { ids, effort, open_think, images })
}
