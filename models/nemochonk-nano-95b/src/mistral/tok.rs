//! Mistral Tekken tokenizer (`tekken.json`, format v15), std only: the pre-tokeniser regex hand-coded as a matcher,
//! tiktoken-style rank BPE over raw bytes, control tokens by id. Text is never scanned for control-token strings
//! (`encode`), so user data cannot inject `[INST]`, `</s>`, ...; the one opt-in exception is `encode_with_control`.
use super::unicode_tables::{CAT_LL, CAT_LT, CAT_LU};
use crate::json::Json;
use crate::tok::{b64_decode, in_ranges, unicode_tables::{CAT_L, CAT_M, CAT_N}};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

/// The only pre-tokenisation pattern `split` implements; the loader refuses any other.
const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// How `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` splits a digit run. `true`: the regex engine backtracks into
/// `{1,3}` when the lookahead fails, so groups of three are aligned to the right end (`1234567` -> `1|234|567`).
/// `false`: no backtracking, the lookahead failure falls through to `\p{N}{1,2}` (`12|34|567`). Not yet settled
/// against the reference encoder (spec open question 5); flip here only.
pub const DIGIT_GROUPS_RIGHT_ALIGNED: bool = true;
/// Length of the first piece of a run of `n >= 1` digits.
fn digit_piece_len(n: usize) -> usize {
    if DIGIT_GROUPS_RIGHT_ALIGNED { (n - 1) % 3 + 1 } else if n <= 3 || n % 3 == 0 { n.min(3) } else { 2 }
}

// Character classes of the pattern, one bit each. U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}], W = [\p{Ll}\p{Lm}\p{Lo}\p{M}].
const L: u8 = 1; const N: u8 = 2; const WS: u8 = 4; const U: u8 = 8; const W: u8 = 16;
fn class(c: char) -> u8 {
    let cp = c as u32;
    if c.is_ascii_lowercase() { L | W } else if c.is_ascii_uppercase() { L | U } else if c.is_ascii_digit() { N }
    else if c.is_whitespace() { WS }                       // Unicode White_Space, as `\s`
    else if c.is_ascii() { 0 }
    else if in_ranges(CAT_L, cp) {
        if in_ranges(CAT_LL, cp) { L | W } else if in_ranges(CAT_LU, cp) || in_ranges(CAT_LT, cp) { L | U } else { L | U | W }   // rest: Lm, Lo
    } else if in_ranges(CAT_M, cp) { U | W } else if in_ranges(CAT_N, cp) { N } else { 0 }
}

/// End of the regex match starting at char `p` (alternatives tried in order, leftmost-first with backtracking).
fn match_at(ch: &[char], cls: &[u8], p: usize) -> usize {
    let n = ch.len();
    let run = |mut i: usize, f: &dyn Fn(usize) -> bool| { while i < n && f(i) { i += 1; } i };
    let is = |bit: u8| move |i: usize| cls[i] & bit != 0;
    let nl = |i: usize| ch[i] == '\r' || ch[i] == '\n';
    // The optional leading [^\r\n\p{L}\p{N}] is tried consumed first, then skipped.
    let lead = cls[p] & (L | N) == 0 && !nl(p);
    let starts = [if lead { p + 1 } else { p }, p];
    let starts = &starts[if lead { 0 } else { 1 }..];
    for &q in starts {                                     // 1: X? U* W+
        let ue = run(q, &is(U));
        for k in (q..=ue).rev() { let we = run(k, &is(W)); if we > k { return we; } }
    }
    for &q in starts {                                     // 2: X? U+ W*
        let ue = run(q, &is(U));
        if ue > q { return run(ue, &is(W)); }
    }
    if cls[p] & N != 0 { return p + digit_piece_len(run(p, &is(N)) - p); }   // 3, 4: digits
    let punct = |i: usize| cls[i] & (WS | L | N) == 0;
    for q in [p + 1, p] {                                  // 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if q > p && ch[p] != ' ' { continue; }
        let pe = run(q, &punct);
        if pe > q { return run(pe, &|i| nl(i) || ch[i] == '/'); }
    }
    let we = run(p, &is(WS));
    if let Some(k) = (p..we).rev().find(|&k| nl(k)) { return k + 1; }        // 6: \s*[\r\n]+
    if we == n || we - p < 2 { we } else { we - 1 }                           // 7: \s+(?!\S)   8: \s+
}

/// Pre-tokenise: call `f` with each piece, in order. The pieces concatenate back to `text`.
fn split<'a>(text: &'a str, mut f: impl FnMut(&'a str)) {
    let ch: Vec<char> = text.chars().collect();
    let cls: Vec<u8> = ch.iter().map(|&c| class(c)).collect();
    let (mut p, mut b) = (0, 0);
    while p < ch.len() {
        let e = match_at(&ch, &cls, p).max(p + 1);
        let nb: usize = ch[p..e].iter().map(|c| c.len_utf8()).sum();
        f(&text[b..b + nb]);
        p = e; b += nb;
    }
}
pub fn pieces(text: &str) -> Vec<&str> { let mut v = vec![]; split(text, |p| v.push(p)); v }

/// Ids of the control tokens the renderer and the output parser use, looked up by string at load.
#[derive(Clone, Debug)]
pub struct Ctl {
    pub bos: u32, pub eos: u32, pub inst: u32, pub inst_end: u32, pub tools: u32, pub tools_end: u32,
    pub results: u32, pub results_end: u32, pub tool_calls: u32, pub sys: u32, pub sys_end: u32, pub args: u32,
    pub think: u32, pub think_end: u32, pub settings: u32, pub settings_end: u32,
    pub img: u32, pub img_break: u32, pub img_end: u32,
}

/// Pieces up to this many bytes are cached once merged (longer ones are rare and would bloat the cache).
const CACHE_PIECE_MAX: usize = 64;
const CACHE_ENTRIES_MAX: usize = 200_000;

pub struct Tekken {
    ranks: HashMap<Vec<u8>, u32>,          // token bytes -> rank
    bytes: Vec<Box<[u8]>>,                 // id -> token bytes; empty for special ids
    specials: Vec<String>,                 // special id -> its string
    literal: Vec<(String, u32)>,           // named specials, longest first (for `encode_with_control` only)
    pub ctl: Ctl,
    cache: Mutex<HashMap<Vec<u8>, Vec<u32>>>,
}

impl Tekken {
    #[cfg(test)]
    pub(crate) fn test_tokenizer() -> Tekken {
        let names = ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"];
        let specials: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        let ctl = Ctl { bos: 0, eos: 1, inst: 2, inst_end: 3, tools: 4, tools_end: 5, results: 6,
            results_end: 7, tool_calls: 8, sys: 9, sys_end: 10, args: 11, think: 12, think_end: 13,
            settings: 14, settings_end: 15, img: 16, img_break: 17, img_end: 18 };
        let mut bytes: Vec<Box<[u8]>> = vec![Box::default(); specials.len()];
        let mut ranks = HashMap::new();
        for n in 0..=255u32 {
            let b = vec![n as u8]; ranks.insert(b.clone(), n); bytes.push(b.into_boxed_slice());
        }
        let literal = specials.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        Tekken { ranks, bytes, specials, literal, ctl, cache: Mutex::new(HashMap::new()) }
    }

    /// Load `<model_dir>/tekken.json`.
    pub fn load(model_dir: &str) -> Result<Tekken, String> { Self::load_file(&format!("{model_dir}/tekken.json")) }

    pub fn load_file(path: &str) -> Result<Tekken, String> {
        let j = Json::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
        let cfg = j.get("config").ok_or("tekken: no config")?;
        let int = |k: &str| cfg.get(k).and_then(|x| x.as_i64()).filter(|&x| x >= 0).map(|x| x as usize).ok_or(format!("tekken: bad config.{k}"));
        if cfg.get("pattern").and_then(|x| x.as_str()) != Some(PATTERN) { return Err("tekken: config.pattern is not the one this tokenizer implements".into()); }
        if cfg.get("version").and_then(|x| x.as_str()) != Some("v15") { return Err("tekken: config.version is not v15".into()); }
        let ns = int("default_num_special_tokens")?;
        let inner = int("default_vocab_size")?.checked_sub(ns).ok_or("tekken: vocab size below special count")?;

        // Special ids are 0..ns; ids the file does not list get the reference's filler name.
        let mut specials: Vec<String> = (0..ns).map(|i| format!("<SPECIAL_{i}>")).collect();
        for t in j.get("special_tokens").and_then(|x| x.as_arr()).ok_or("tekken: no special_tokens")? {
            let (rank, name) = (t.get("rank").and_then(|x| x.as_i64()), t.get("token_str").and_then(|x| x.as_str()));
            match (rank, name) {
                (Some(r), Some(name)) if (r as usize) < ns && r >= 0 => specials[r as usize] = name.to_string(),
                _ => return Err("tekken: bad special_tokens entry".into()),
            }
        }
        let id = |name: &str| specials.iter().position(|x| x == name).map(|i| i as u32).ok_or(format!("tekken: required special token {name} is missing"));
        let ctl = Ctl {
            bos: id("<s>")?, eos: id("</s>")?, inst: id("[INST]")?, inst_end: id("[/INST]")?,
            tools: id("[AVAILABLE_TOOLS]")?, tools_end: id("[/AVAILABLE_TOOLS]")?,
            results: id("[TOOL_RESULTS]")?, results_end: id("[/TOOL_RESULTS]")?, tool_calls: id("[TOOL_CALLS]")?,
            sys: id("[SYSTEM_PROMPT]")?, sys_end: id("[/SYSTEM_PROMPT]")?, args: id("[ARGS]")?,
            think: id("[THINK]")?, think_end: id("[/THINK]")?, settings: id("[MODEL_SETTINGS]")?, settings_end: id("[/MODEL_SETTINGS]")?,
            img: id("[IMG]").unwrap_or(10), img_break: id("[IMG_BREAK]").unwrap_or(12), img_end: id("[IMG_END]").unwrap_or(13),
        };
        let mut literal: Vec<(String, u32)> = specials.iter().enumerate().filter(|(i, x)| **x != format!("<SPECIAL_{i}>")).map(|(i, x)| (x.clone(), i as u32)).collect();
        literal.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        // BPE tokens: id = rank + ns. Only `token_bytes` counts (`token_str` is null for non-UTF-8 tokens).
        let vocab = j.get("vocab").and_then(|x| x.as_arr()).ok_or("tekken: no vocab")?;
        let vocab = &vocab[..inner.min(vocab.len())];
        let mut ranks = HashMap::with_capacity(vocab.len());
        let mut bytes: Vec<Box<[u8]>> = vec![Box::default(); ns];
        for (i, t) in vocab.iter().enumerate() {
            if t.get("rank").and_then(|x| x.as_i64()) != Some(i as i64) { return Err(format!("tekken: vocab entry {i} has a different rank")); }
            let b = b64_decode(t.get("token_bytes").and_then(|x| x.as_str()).ok_or(format!("tekken: vocab entry {i} has no token_bytes"))?)?;
            if b.is_empty() || (i < 256 && b != [i as u8]) { return Err(format!("tekken: vocab entry {i} is not the expected byte token")); }
            if ranks.insert(b.clone(), i as u32).is_some() { return Err(format!("tekken: vocab entry {i} duplicates an earlier token")); }
            bytes.push(b.into_boxed_slice());
        }
        if vocab.len() < 256 { return Err("tekken: vocab lacks the 256 byte tokens".into()); }
        Ok(Tekken { ranks, bytes, specials, literal, ctl, cache: Mutex::new(HashMap::new()) })
    }

    pub fn vocab_size(&self) -> usize { self.bytes.len() }
    pub fn num_special(&self) -> usize { self.specials.len() }
    pub fn is_special(&self, id: u32) -> bool { (id as usize) < self.specials.len() }
    /// Id of the token that is exactly these bytes.
    pub fn token_id(&self, bytes: &[u8]) -> Option<u32> { self.ranks.get(bytes).map(|r| r + self.specials.len() as u32) }
    /// String of a special token (`[INST]`, `<SPECIAL_38>`, ...); None for BPE ids.
    pub fn special_name(&self, id: u32) -> Option<&str> { self.specials.get(id as usize).map(|x| x.as_str()) }

    /// Rank BPE of one piece (tiktoken `byte_pair_encode`): repeatedly merge the adjacent pair whose concatenation
    /// has the lowest rank, leftmost on ties. Done with a heap over a linked list of parts, so a long piece (a run of
    /// thousands of `=` or spaces) costs O(n log n) instead of O(n^2); the merge order is the same.
    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) {
        let n = piece.len();
        let ns = self.specials.len() as u32;
        // The part starting at byte i ends at end[i] (0 = no part starts here any more); prev[i] is where the part before it starts.
        let mut end: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let rank = |a: usize, b: usize| self.ranks.get(&piece[a..b]).copied();
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize)>> = (0..n.saturating_sub(1)).filter_map(|i| rank(i, i + 2).map(|r| Reverse((r, i, i + 2)))).collect();
        while let Some(Reverse((_, i, e))) = heap.pop() {
            // Stale unless a part still starts at i and it and its right neighbour still span exactly i..e.
            let mid = end[i];
            if mid == 0 || mid >= e || end[mid] != e { continue; }
            end[i] = e; end[mid] = 0;
            if e < n { prev[e] = i; if let Some(r) = rank(i, end[e]) { heap.push(Reverse((r, i, end[e]))); } }
            if i > 0 { if let Some(r) = rank(prev[i], e) { heap.push(Reverse((r, prev[i], e))); } }
        }
        let mut i = 0;
        while i < n { out.push(self.ranks[&piece[i..end[i]]] + ns); i = end[i]; }   // every part is a byte or a merged vocab entry
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) {
        // Whole-piece lookup first: the merge loop is not guaranteed to reach the same single token.
        if let Some(&r) = self.ranks.get(piece) { out.push(r + self.specials.len() as u32); return; }
        if piece.len() > CACHE_PIECE_MAX { return self.merge(piece, out); }
        if let Some(v) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(piece) { out.extend_from_slice(v); return; }
        let st = out.len();
        self.merge(piece, out);
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.len() >= CACHE_ENTRIES_MAX { c.clear(); }
        c.insert(piece.to_vec(), out[st..].to_vec());
    }

    /// Append the ids of `text` to `out`. No BOS/EOS; control-token strings in `text` are ordinary text.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) { split(text, |p| self.bpe(p.as_bytes(), out)); }
    pub fn encode(&self, text: &str) -> Vec<u32> { let mut v = vec![]; self.encode_into(text, &mut v); v }

    /// Encode a trusted raw prompt in which named control tokens are written out (`<s>[INST]hi[/INST]`): each becomes
    /// its id, the text between them is encoded piecewise. For developer prompts only, never for request content.
    pub fn encode_with_control(&self, text: &str) -> Vec<u32> {
        let (mut out, mut st, mut i) = (vec![], 0, 0);
        while i < text.len() {
            if let Some((name, id)) = self.literal.iter().find(|(name, _)| text.as_bytes()[i..].starts_with(name.as_bytes())) {
                self.encode_into(&text[st..i], &mut out);
                out.push(*id); i += name.len(); st = i;
            } else { i += 1; }
        }
        self.encode_into(&text[st..], &mut out);
        out
    }

    /// Raw bytes of a token; empty for special ids and ids out of range.
    pub fn decode_bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map(|b| &b[..]).unwrap_or(&[]) }
    /// Text of `ids` (special ids dropped, invalid UTF-8 as U+FFFD).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut v = vec![]; for &t in ids { v.extend_from_slice(self.decode_bytes(t)); }
        String::from_utf8_lossy(&v).into_owned()
    }
    /// Like `decode`, with special tokens shown by name (for logs and the render CLI; not reversible).
    pub fn show(&self, ids: &[u32]) -> String {
        let (mut out, mut run) = (String::new(), vec![]);
        for &t in ids {
            match self.special_name(t) {
                Some(name) => { out += &String::from_utf8_lossy(&run); run.clear(); out += name; }
                None => run.extend_from_slice(self.decode_bytes(t)),
            }
        }
        out + &String::from_utf8_lossy(&run)
    }
}
