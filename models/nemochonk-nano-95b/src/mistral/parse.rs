//! Output parser for the Mistral v15 reply grammar, driven by token ids so that text spelling `[THINK]` can never be
//! taken for the control token:
//!
//!   ( [THINK] reasoning [/THINK] )?  content?  ( [TOOL_CALLS] name [ARGS] json )*
//!
//! Sampling is not grammar-constrained here, so the parser also takes what the reference server never sees: a missing
//! `[ARGS]`, truncated or trailing argument text, control tokens out of place. Nothing panics; malformed calls are
//! passed on as they are so the client can see them.
use super::tok::Ctl;
use crate::server::Detok;
use std::hash::{BuildHasher, Hasher};

/// One streaming delta.
#[derive(Debug, Clone, PartialEq)]
pub enum Ev {
    Reasoning(String),
    Content(String),
    /// A tool call's name is complete; its arguments follow as `ToolArgs` with the same index.
    ToolStart { index: usize, id: String, name: String },
    ToolArgs { index: usize, text: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Call { pub id: String, pub name: String, pub args: String }

#[derive(Clone, Copy, PartialEq)]
enum St { Content, Reasoning, Name, Args }

/// Finds the end of the first JSON value in streamed text (brackets and strings are tracked, grammar is not checked).
#[derive(Default)]
struct JsonScan { started: bool, done: bool, scalar: bool, in_str: bool, esc: bool, depth: u32 }
impl JsonScan {
    /// The part of `t` that belongs to the value: leading whitespace and everything after the value's end are cut.
    fn take<'a>(&mut self, t: &'a str) -> &'a str {
        if self.done { return ""; }
        let mut from = 0;
        for (i, c) in t.char_indices() {
            let next = i + c.len_utf8();
            if !self.started {
                if c.is_whitespace() { from = next; continue; }
                self.started = true;
                match c { '{' | '[' => self.depth = 1, '"' => self.in_str = true, _ => self.scalar = true }
            } else if self.scalar {
                if c.is_whitespace() || matches!(c, ',' | ']' | '}') { self.done = true; return &t[from..i]; }
            } else if self.in_str {
                if self.esc { self.esc = false; } else if c == '\\' { self.esc = true; } else if c == '"' { self.in_str = false; self.done = self.depth == 0; }
            } else {
                match c { '"' => self.in_str = true, '{' | '[' => self.depth += 1, '}' | ']' => { self.depth -= 1; self.done = self.depth == 0; } _ => {} }
            }
            if self.done { return &t[from..next]; }
        }
        &t[from..]
    }
}

pub struct Parser {
    think: u32, think_end: u32, tool_calls: u32, args: u32,
    st: St,
    det: Detok,
    /// Whitespace not yet passed on: leading whitespace of the content, or a trailing run of the reasoning or of
    /// the arguments. It is emitted once other text follows on the same channel, else dropped.
    held: String,
    name: String,
    scan: JsonScan,
    rng: u64,
    /// Everything emitted so far, for the non-streaming reply.
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<Call>,
}

impl Parser {
    /// `in_reasoning`: the prompt ended inside an open `[THINK]`, so the reply starts as reasoning.
    pub fn new(ctl: &Ctl, in_reasoning: bool) -> Parser {
        Parser { think: ctl.think, think_end: ctl.think_end, tool_calls: ctl.tool_calls, args: ctl.args,
                 st: if in_reasoning { St::Reasoning } else { St::Content }, det: Detok::new(), held: String::new(), name: String::new(),
                 scan: JsonScan::default(), rng: std::collections::hash_map::RandomState::new().build_hasher().finish() | 1,
                 content: String::new(), reasoning: String::new(), calls: vec![] }
    }

    /// Feed one generated token (`bytes` = its raw bytes, empty for control tokens); deltas are appended to `out`.
    pub fn push(&mut self, id: u32, bytes: &[u8], out: &mut Vec<Ev>) {
        let to = if id == self.think { (self.st == St::Content).then_some(St::Reasoning) }
            else if id == self.think_end { (self.st == St::Reasoning).then_some(St::Content) }
            else if id == self.tool_calls { Some(St::Name) }
            else if id == self.args { (self.st == St::Name).then_some(St::Args) }
            else { let t = self.det.push(bytes); return self.text(&t, out); };
        if let Some(to) = to { self.leave(to, out); }      // a control token out of place is dropped
    }

    /// End of generation (stop token, length limit or error): close whatever is open.
    pub fn finish(&mut self, out: &mut Vec<Ev>) {
        if self.st == St::Content && !self.held.is_empty() {   // a reply of nothing but whitespace is passed on as it is
            let t = std::mem::take(&mut self.held);
            self.content += &t; out.push(Ev::Content(t));
        }
        self.leave(St::Content, out);
    }

    /// Close the current state and enter `to`.
    fn leave(&mut self, to: St, out: &mut Vec<Ev>) {
        let tail = self.det.flush();                        // a split UTF-8 sequence stays on the channel it began on
        self.text(&tail, out);
        self.held.clear();
        match self.st {
            St::Name if to != St::Args => { self.start_call(out); self.end_call(out); }   // a call without [ARGS]
            St::Name => self.start_call(out),
            St::Args => self.end_call(out),
            _ => {}
        }
        self.st = to;
    }

    fn start_call(&mut self, out: &mut Vec<Ev>) {
        let call = Call { id: self.call_id(), name: std::mem::take(&mut self.name).trim().to_string(), args: String::new() };
        out.push(Ev::ToolStart { index: self.calls.len(), id: call.id.clone(), name: call.name.clone() });
        self.calls.push(call);
        self.scan = JsonScan::default();
    }
    fn end_call(&mut self, out: &mut Vec<Ev>) {
        let index = self.calls.len() - 1;
        if self.calls[index].args.is_empty() { self.calls[index].args = "{}".into(); out.push(Ev::ToolArgs { index, text: "{}".into() }); }
    }

    fn text(&mut self, t: &str, out: &mut Vec<Ev>) {
        if t.is_empty() { return; }
        match self.st {
            St::Content => {
                let t = if self.content.is_empty() {
                    self.held += t;
                    if self.held.trim().is_empty() { return; }
                    std::mem::take(&mut self.held)
                } else { t.to_string() };
                self.content += &t; out.push(Ev::Content(t));
            }
            St::Reasoning => if let Some(t) = self.hold_tail(t) { self.reasoning += &t; out.push(Ev::Reasoning(t)); },
            St::Name => {
                self.name += t;
                // No [ARGS] but a brace: the name ends there and the arguments begin.
                if let Some(p) = self.name.find('{') {
                    let rest = self.name.split_off(p);
                    self.start_call(out);
                    self.st = St::Args;
                    self.text(&rest, out);
                }
            }
            St::Args => {
                let t = self.scan.take(t);
                if let Some(text) = self.hold_tail(t) {
                    let index = self.calls.len() - 1;
                    self.calls[index].args += &text;
                    out.push(Ev::ToolArgs { index, text });
                }
            }
        }
    }

    /// `held + t` up to its last non-whitespace char; the whitespace after it becomes the new `held`.
    fn hold_tail(&mut self, t: &str) -> Option<String> {
        self.held += t;
        let cut = self.held.trim_end().len();
        if cut == 0 { return None; }
        let tail = self.held.split_off(cut);
        Some(std::mem::replace(&mut self.held, tail))
    }

    /// The model emits no call ids; like the reference server, invent 9 random characters of [A-Za-z0-9].
    fn call_id(&mut self) -> String {
        const AL: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        (0..9).map(|_| {
            self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17;   // xorshift64
            AL[(self.rng >> 33) as usize % AL.len()] as char
        }).collect()
    }
}
