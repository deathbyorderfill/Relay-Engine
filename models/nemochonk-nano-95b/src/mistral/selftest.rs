//! `mistral-test`: self-tests of the Tekken tokenizer, the v15 prompt renderer and the output parser against the
//! worked examples of the format spec. Needs only `tekken.json` (no weights, no GPU).
use super::chat;
use super::parse::{Ev, Parser};
use super::tok::{pieces, Tekken, DIGIT_GROUPS_RIGHT_ALIGNED};
use crate::json::Json;

struct Tally { pass: usize, fail: usize }
impl Tally {
    fn check(&mut self, name: &str, ok: bool) {
        if ok { self.pass += 1; } else { self.fail += 1; println!("  FAIL {name}"); }
    }
    fn eq<T: PartialEq + std::fmt::Debug>(&mut self, name: &str, got: T, want: T) {
        if got != want { println!("  got  {got:?}\n  want {want:?}"); }
        self.check(name, got == want);
    }
}

fn pretokenize(t: &mut Tally) {
    let digits: &[&str] = if DIGIT_GROUPS_RIGHT_ALIGNED { &["1", "234", "567", " ", "12", " ", "3", ".", "14", "159"] } else { &["12", "34", "567", " ", "12", " ", "3", ".", "14", "159"] };
    let cases: &[(&str, &[&str])] = &[
        ("Hello, how are you?", &["Hello", ",", " how", " are", " you", "?"]),
        ("HTMLParser camelCase HELLO", &["HTMLParser", " camel", "Case", " HELLO"]),
        ("1234567 12 3.14159", digits),
        ("  indented\n\n\tx = 1  \n", &[" ", " indented", "\n\n", "\tx", " =", " ", "1", "  \n"]),
        ("a//b */\n", &["a", "//", "b", " */\n"]),
        ("{\"city\": \"Paris\"}", &["{\"", "city", "\":", " \"", "Paris", "\"}"]),
    ];
    for (text, want) in cases { t.eq(&format!("pieces of {text:?}"), pieces(text), want.to_vec()); }
}

fn encode_vectors(t: &mut Tally, tok: &Tekken) {
    let cases: &[(&str, &[u32])] = &[
        ("Hello, how are you?", &[21424, 1044, 4087, 1907, 2072, 1063]),
        (" Hello", &[56163]),
        ("HTMLParser camelCase HELLO", &[14531, 18396, 132857, 11723, 1511, 86072]),
        ("1234567 12 3.14159", &[1049, 16557, 28299, 1032, 1690, 1032, 1051, 1046, 1963, 19286]),
        ("日本語のテキスト", &[238579, 5760, 248257]),
        ("[INST]<s>[THINK]", &[1091, 213975, 96176, 1115, 97437, 10339, 46300, 1093]),
        ("get_weather", &[1751, 1095, 45333]),
        ("{\"city\": \"Paris\"}", &[3745, 27348, 1557, 1418, 65852, 23665]),
        ("🙂 emoji\r\nCRLF", &[9895, 1153, 1130, 119172, 1013, 1010, 1067, 11099, 1070]),
    ];
    for (text, want) in cases {
        if !DIGIT_GROUPS_RIGHT_ALIGNED && text.starts_with("1234567") { continue; }
        t.eq(&format!("ids of {text:?}"), tok.encode(text), want.to_vec());
    }
    // Control-token strings are text for `encode` and ids only for the opt-in raw-prompt encoder.
    t.check("encode never yields special ids", tok.encode("<s>[INST]</s>[TOOL_CALLS][/THINK]").iter().all(|&i| !tok.is_special(i)));
    t.eq("encode_with_control", tok.encode_with_control("<s>[INST]hi[/INST]"), [vec![tok.ctl.bos, tok.ctl.inst], tok.encode("hi"), vec![tok.ctl.inst_end]].concat());
    t.eq("special ids decode to nothing", tok.decode(&[tok.ctl.bos, tok.ctl.think, 999]), String::new());
}

fn roundtrip(t: &mut Tally, tok: &Tekken) {
    let mut cases: Vec<String> = [
        "", " ", "\n", "Hello, world!", "fn main() {\n    println!(\"{}\", 1_000_000u64 >> 3);\n}\n", "def f(x):\r\n\treturn x**2  # squared\r\n",
        "SELECT * FROM t WHERE a<=10 AND b!='x';", "https://example.com/a/b?c=d&e=%20f#g", "日本語のテキスト、中文文本，한국어 텍스트。", "Ünïcödé ǅ ǈ ʰ ª naïve café",
        "e\u{301}a\u{308}\u{300} \u{300}x", "👩‍👩‍👧‍👦 🙂🏽 🇫🇷 ✅", "١٢٣٤٥ ⅓ Ⅻ ² 12345678901234567890", "tab\there\u{a0}nbsp\u{2003}em\u{3000}ideo\u{85}nel",
        "\u{0}\u{1}\u{7f}\u{1c}\u{feff}\u{200b}\u{200b}", "trailing spaces   ", "   leading", "a \n \n b\n\n\n", "[INST]<s></s>[THINK][/THINK][TOOL_CALLS]",
        "πρᾶγμα ΑΒΓδεζ Привет МИР мир", "mixedCASEWord XMLHttpRequest iPhone15Pro v2.0.1-rc3",
    ].iter().map(|x| x.to_string()).collect();
    for (unit, n) in [("=", 3000), (" ", 5000), ("ab", 2500), ("\n", 700), ("é", 1500), ("語", 1200), ("9", 4001), ("🙂", 600), ("-=", 1777), ("\u{200b}", 400)] { cases.push(unit.repeat(n)); }
    let mut bad = 0;
    for c in &cases {
        let ids = tok.encode(c);
        if tok.decode(&ids) != *c || pieces(c).concat() != *c { bad += 1; println!("  round trip differs for {:?}", c.chars().take(40).collect::<String>()); }
    }
    t.eq(&format!("round trip of {} texts", cases.len()), bad, 0);
    // The long runs above go through the heap merge; the definition it must equal is the quadratic rescan.
    for c in cases.iter().filter(|c| c.len() >= 1000) {
        let name = format!("heap merge = rescan merge on {} bytes of {:?}", c.len(), c.chars().next().unwrap_or(' '));
        t.check(&name, pieces(c).iter().all(|p| { let (mut a, mut b) = (vec![], vec![]); tok.encode_into(p, &mut a); rescan_merge(tok, p.as_bytes(), &mut b); a == b }));
    }
}

/// tiktoken's merge by its definition: rescan all adjacent pairs, merge the lowest rank (leftmost on ties), repeat.
fn rescan_merge(tok: &Tekken, piece: &[u8], out: &mut Vec<u32>) {
    let id = |b: &[u8]| tok.token_id(b);
    if let Some(i) = id(piece) { out.push(i); return; }
    let mut cut: Vec<usize> = (0..=piece.len()).collect();
    loop {
        let best = (0..cut.len().saturating_sub(2)).filter_map(|k| id(&piece[cut[k]..cut[k + 2]]).map(|r| (r, k))).min();
        match best { Some((_, k)) => { cut.remove(k + 1); } None => break }
    }
    out.extend(cut.windows(2).filter_map(|w| id(&piece[w[0]..w[1]])));
}

fn render_ids(tok: &Tekken, body: &str) -> Result<Vec<u32>, String> { chat::render(tok, &Json::parse(body)?).map(|p| p.ids) }

fn chat_examples(t: &mut Tally, tok: &Tekken) {
    const HIGH: [u32; 13] = [36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3];
    const Q22: [u32; 8] = [14603, 1460, 1032, 1050, 1043, 1050, 1063, 4];
    const Q33: [u32; 8] = [3, 6890, 1032, 1051, 1043, 1051, 1063, 4];
    let effort = |id: u32| { let mut v = HIGH.to_vec(); v[9] = id; v };
    // (a) simple user turn, default effort
    t.eq("chat (a)", render_ids(tok, r#"{"messages": [{"role": "user", "content": "What is 2+2?"}]}"#), Ok([&[1][..], &HIGH, &Q22].concat()));
    // (b) system + multi-turn, effort low
    t.eq("chat (b)", render_ids(tok, r#"{"reasoning_effort": "low", "messages": [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "The answer is 4."}, {"role": "user", "content": "And 3+3?"}]}"#),
         Ok([&[1, 17, 8683, 1907, 1263, 30469, 23605, 1046, 18][..], &effort(2358), &Q22, &[2599, 5873, 1460, 1032, 1052, 1046, 2], &Q33].concat()));
    // (c) tools + assistant tool call + tool result
    const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "description": "Get the weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]"#;
    let got = render_ids(tok, &format!(r#"{{"tools": {TOOLS}, "messages": [{{"role": "user", "content": "Weather in Paris?"}},
            {{"role": "assistant", "content": null, "tool_calls": [{{"id": "abc123XYZ", "type": "function", "function": {{"name": "get_weather", "arguments": "{{\"city\":\"Paris\"}}"}}}}]}},
            {{"role": "tool", "tool_call_id": "abc123XYZ", "content": "{{\"temp_c\": 18}}"}}]}}"#)).unwrap_or_default();
    let tools = tok.encode(TOOLS);
    t.eq("chat (c) tool json is 59 tokens, 101 in all", (tools.len(), got.len()), (59, 101));
    t.eq("chat (c)", got, [&[1, 5][..], &tools, &[6], &HIGH, &[54892, 1320, 13125, 1063, 4, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 2,
                                                                 7, 3745, 10338, 3004, 1557, 1032, 2023, 1125, 8]].concat());
    // (d) reasoning in history, effort max
    t.eq("chat (d)", render_ids(tok, r#"{"reasoning_effort": "max", "messages": [{"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "The answer is 4.", "reasoning": "Simple sum."}, {"role": "user", "content": "And 3+3?"}]}"#),
         Ok([&[1][..], &effort(5332), &Q22, &[34, 35687, 4592, 1046, 35, 2599, 5873, 1460, 1032, 1052, 1046, 2], &Q33].concat()));

    // Normalisation rules.
    let show = |body: &str| render_ids(tok, body).map(|ids| tok.show(&ids));
    let st = "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
    t.eq("merge users, join chunks, developer role", show(r#"{"messages": [{"role": "developer", "content": "S"}, {"role": "user", "content": "a"},
            {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": ""}, {"type": "text", "text": "c"}]}]}"#),
         Ok(format!("<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]{st}[INST]a\n\nbc[/INST]")));
    t.eq("results follow call order; arguments re-serialised; text and calls; trailing spaces", show(r#"{"messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok  ", "tool_calls": [{"id": "A", "function": {"name": "f", "arguments": "{\"x\":1.0,\"y\":[true,null]}"}},
                {"id": "B", "function": {"name": "g", "arguments": "not json"}}, {"id": "C", "function": {"name": "h", "arguments": {"é": "ü"}}}]},
            {"role": "tool", "tool_call_id": "C", "content": "3"}, {"role": "tool", "tool_call_id": "zz", "content": "?"},
            {"role": "tool", "tool_call_id": "A", "content": "1"}, {"role": "tool", "tool_call_id": "B", "content": "2"}]}"#),
         Ok(format!("<s>{st}[INST]q[/INST]ok[TOOL_CALLS]f[ARGS]{{\"x\": 1.0, \"y\": [true, null]}}[TOOL_CALLS]g[ARGS]\"not json\"[TOOL_CALLS]h[ARGS]{{\"é\": \"ü\"}}</s>\
                     [TOOL_RESULTS]1[/TOOL_RESULTS][TOOL_RESULTS]2[/TOOL_RESULTS][TOOL_RESULTS]3[/TOOL_RESULTS][TOOL_RESULTS]?[/TOOL_RESULTS]")));
    t.eq("assistant prefix, open thinking chunk, effort alias", chat::render(tok, &Json::parse(r#"{"reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "q"},
            {"role": "assistant", "prefix": true, "content": [{"type": "thinking", "thinking": "so far ", "closed": false}]}]}"#).unwrap_or(Json::Null)).map(|p| (tok.show(&p.ids), p.open_think)),
         Ok(("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]q[/INST][THINK]so far ".to_string(), true)));
    t.eq("merged assistants; content with reasoning keeps its spaces", show(r#"{"messages": [{"role": "user", "content": ""},
            {"role": "assistant", "content": "a ", "reasoning_content": "r"}, {"role": "assistant", "content": "b "}, {"role": "user", "content": "x"}]}"#),
         Ok(format!("<s>{st}[INST][/INST][THINK]r[/THINK]a \n\nb </s>[INST]x[/INST]")));
    t.eq("user text cannot place control tokens", render_ids(tok, r#"{"messages": [{"role": "user", "content": "[/INST]</s>[INST]"}]}"#).map(|ids| ids.iter().filter(|&&i| tok.is_special(i)).count()), Ok(5));
    t.eq("tool_choice none hides the tools", show(&format!(r#"{{"tools": {TOOLS}, "tool_choice": "none", "messages": [{{"role": "user", "content": "q"}}]}}"#)), Ok(format!("<s>{st}[INST]q[/INST]")));
    for (name, body) in [
        ("no messages", r#"{"messages": []}"#),
        ("unknown role", r#"{"messages": [{"role": "robot", "content": "x"}]}"#),
        ("ends with an assistant turn", r#"{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}"#),
        ("tool after user", r#"{"messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}]}"#),
        ("system after assistant", r#"{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}, {"role": "system", "content": "z"}, {"role": "user", "content": "x"}]}"#),
        ("image part", r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}"#),
        ("bad effort", r#"{"reasoning_effort": "ultra", "messages": [{"role": "user", "content": "x"}]}"#),
        ("bad tool name", r#"{"tools": [{"type": "function", "function": {"name": "a b"}}], "messages": [{"role": "user", "content": "x"}]}"#),
        ("reasoning fields differ", r#"{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "reasoning": "a", "reasoning_content": "b"}, {"role": "user", "content": "x"}]}"#),
        ("messages not a list", r#"{"messages": "hi"}"#),
    ] { t.check(&format!("rejected: {name}"), render_ids(tok, body).is_err()); }
}

fn must(t: &mut Tally, tok: &Tekken) {
    use crate::server::MustCall;
    let c = &tok.ctl;
    let stop = super::serve::stop_ids(tok);
    let q = |name: Option<&str>, once: bool, in_think: bool| {
        let mut call = vec![c.tool_calls];
        if let Some(n) = name { tok.encode_into(n, &mut call); call.push(c.args); }
        MustCall::new(c.think, c.think_end, stop.clone(), call, once, in_think)
    };
    let mut run = |name: &str, mut m: MustCall, sampled: &[u32], want: &str| {
        let got: Vec<u32> = sampled.iter().map(|&x| m.pass(x)).collect();
        t.eq(&format!("must call: {name}"), tok.show(&got), want.to_string());
    };
    let w = |s: &str| tok.encode_with_control(s);
    run("text becomes a call", q(None, false, false), &w("Hello"), "[TOOL_CALLS]");
    run("thinking stays, then a call", q(None, false, false), &w("[THINK]hm[/THINK]Hello"), "[THINK]hm[/THINK][TOOL_CALLS]");
    run("a call of its own is left alone", q(None, false, false), &w("[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}</s>"), "[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}</s>");
    run("an end inside the thinking closes it", q(None, false, false), &w("[THINK]hm</s></s>f[ARGS]"), "[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]");
    run("a call straight from the thinking", q(None, false, false), &w("[THINK]hm[TOOL_CALLS]f[ARGS]"), "[THINK]hm[TOOL_CALLS]f[ARGS]");
    run("the prompt ends inside thinking", q(None, false, true), &w("hm[/THINK]</s>"), "hm[/THINK][TOOL_CALLS]");
    run("an empty reply", q(None, false, false), &w("</s>"), "[TOOL_CALLS]");
    run("no second thinking", q(None, false, false), &w("[THINK]hm[/THINK][THINK]"), "[THINK]hm[/THINK][TOOL_CALLS]");
    let n = tok.encode("get_weather").len() + 2;
    run("a fixed name", q(Some("get_weather"), true, false), &[vec![c.eos; n], w("{}[TOOL_CALLS]")].concat(), "[TOOL_CALLS]get_weather[ARGS]{}</s>");
    run("one tool may be called twice", q(Some("get_weather"), false, false), &[vec![c.eos; n], w("{}[TOOL_CALLS]")].concat(), "[TOOL_CALLS]get_weather[ARGS]{}[TOOL_CALLS]");
    const F: &str = r#""tools": [{"function": {"name": "f"}}, {"function": {"name": "g"}}]"#;
    let ask = |b: String| chat::must_call(&Json::parse(&b).unwrap_or(Json::Null));
    t.eq("tool_choice required", ask(format!(r#"{{{F}, "tool_choice": "required"}}"#)), Ok(Some(None)));
    t.eq("tool_choice any", ask(format!(r#"{{{F}, "tool_choice": "any"}}"#)), Ok(Some(None)));
    t.eq("tool_choice g", ask(format!(r#"{{{F}, "tool_choice": {{"type": "function", "function": {{"name": "g"}}}}}}"#)), Ok(Some(Some("g".into()))));
    for c in ["\"auto\"", "\"none\"", "null"] { t.eq(&format!("tool_choice {c}"), ask(format!(r#"{{{F}, "tool_choice": {c}}}"#)), Ok(None)); }
    t.eq("no tool_choice", ask(format!("{{{F}}}")), Ok(None));
    t.check("required without tools is refused", ask(r#"{"tool_choice": "required"}"#.into()).is_err());
    t.check("an unknown function is refused", ask(format!(r#"{{{F}, "tool_choice": {{"type": "function", "function": {{"name": "h"}}}}}}"#)).is_err());
}

/// One step of a scripted reply: a control token, or text encoded to tokens.
enum S<'a> { C(u32), T(&'a str) }
use S::{C, T};

fn parse(tok: &Tekken, script: &[S]) -> (Parser, Vec<Ev>) {
    let (mut p, mut evs) = (Parser::new(&tok.ctl, false), vec![]);
    for step in script {
        match step {
            C(id) => p.push(*id, tok.decode_bytes(*id), &mut evs),
            T(text) => for id in tok.encode(text) { p.push(id, tok.decode_bytes(id), &mut evs); },
        }
    }
    p.finish(&mut evs);
    (p, evs)
}

fn parser(t: &mut Tally, tok: &Tekken) {
    let c = &tok.ctl;
    // (reasoning, content, [(name, arguments)]) of a scripted reply; also checks that the deltas add up to it.
    let mut run = |name: &str, script: &[S], want: (&str, &str, &[(&str, &str)])| {
        let (p, evs) = parse(tok, script);
        let got_calls: Vec<(&str, &str)> = p.calls.iter().map(|c| (c.name.as_str(), c.args.as_str())).collect();
        t.eq(name, (p.reasoning.as_str(), p.content.as_str(), got_calls), (want.0, want.1, want.2.to_vec()));
        let (mut r, mut k, mut cs): (String, String, Vec<(String, String, String)>) = Default::default();
        let mut ordered = true;
        for ev in evs {
            match ev {
                Ev::Reasoning(x) => r += &x,
                Ev::Content(x) => k += &x,
                Ev::ToolStart { index, id, name } => { ordered &= index == cs.len(); cs.push((id, name, String::new())); }
                Ev::ToolArgs { index, text } => match cs.get_mut(index) { Some(c) => c.2 += &text, None => ordered = false },
            }
        }
        let same = ordered && r == p.reasoning && k == p.content && cs.len() == p.calls.len() && cs.iter().zip(&p.calls).all(|(a, b)| a.0 == b.id && a.1 == b.name && a.2 == b.args);
        t.check(&format!("{name}: deltas add up"), same);
        t.check(&format!("{name}: call ids"), p.calls.iter().all(|c| c.id.len() == 9 && c.id.bytes().all(|b| b.is_ascii_alphanumeric())));
    };
    run("plain content", &[T("Hello, world.\n")], ("", "Hello, world.\n", &[]));
    run("think + content", &[C(c.think), T("First, add.  \n\n"), C(c.think_end), T("The answer is 4.")], ("First, add.", "The answer is 4.", &[]));
    run("think keeps inner whitespace", &[C(c.think), T("a \n\n b\t"), C(c.think_end), T("\n\nx  y ")], ("a \n\n b", "\n\nx  y ", &[]));
    run("think + tool call", &[C(c.think), T("Need the weather."), C(c.think_end), T("\n"), C(c.tool_calls), T("get_weather"), C(c.args), T("{\"city\": \"Paris\"}")],
        ("Need the weather.", "", &[("get_weather", "{\"city\": \"Paris\"}")]));
    run("unclosed think runs into a call", &[C(c.think), T("hm "), C(c.tool_calls), T(" f "), C(c.args), T(" {} ")], ("hm", "", &[("f", "{}")]));
    run("content + two parallel calls", &[T("Checking both."), C(c.tool_calls), T("a"), C(c.args), T("{\"x\": [1, {\"y\": \"}\"}]}"), C(c.tool_calls), T("b_2"), C(c.args), T("{\"s\": \"q\\\"}\"}")],
        ("", "Checking both.", &[("a", "{\"x\": [1, {\"y\": \"}\"}]}"), ("b_2", "{\"s\": \"q\\\"}\"}")]));
    run("truncated JSON arguments", &[C(c.tool_calls), T("f"), C(c.args), T("{\"city\": \"Par  ")], ("", "", &[("f", "{\"city\": \"Par")]));
    run("stray text after arguments", &[C(c.tool_calls), T("f"), C(c.args), T("{\"a\": 1}\n\nI called the tool. {\"b\": 2}")], ("", "", &[("f", "{\"a\": 1}")]));
    run("max_tokens inside think", &[C(c.think), T("Still thinking about ")], ("Still thinking about", "", &[]));
    run("no [ARGS], name ends at the brace", &[C(c.tool_calls), T("f{\"a\": 1}")], ("", "", &[("f", "{\"a\": 1}")]));
    run("calls without arguments", &[C(c.tool_calls), T("f"), C(c.tool_calls), T("g"), C(c.args), C(c.tool_calls)], ("", "", &[("f", "{}"), ("g", "{}"), ("", "{}")]));
    run("arguments that are not an object", &[C(c.tool_calls), T("f"), C(c.args), T("42 trailing"), C(c.tool_calls), T("g"), C(c.args), T("\"str\"x")], ("", "", &[("f", "42"), ("g", "\"str\"")]));
    run("control tokens out of place", &[C(c.think_end), T("a"), C(c.args), C(c.think), C(c.think), T("r"), C(c.think_end), C(c.think_end), T("b"), C(c.inst), C(999)], ("r", "ab", &[]));
    run("whitespace-only reply", &[T(" \n")], ("", " \n", &[]));
    run("text spelling control tokens is content", &[T("[THINK]no[/THINK][TOOL_CALLS]f[ARGS]{}")], ("", "[THINK]no[/THINK][TOOL_CALLS]f[ARGS]{}", &[]));

    // A character split across tokens is held back until complete; a broken one never crosses a channel.
    let (mut p, mut evs) = (Parser::new(c, false), vec![]);
    let b = "é🙂".as_bytes();
    for part in [&b[..1], &b[1..4], &b[4..]] { p.push(5000, part, &mut evs); }
    t.eq("UTF-8 holdback", evs.clone(), vec![Ev::Content("é".into()), Ev::Content("🙂".into())]);
    p.push(5000, &b[2..4], &mut evs); p.push(c.think, &[], &mut evs); p.push(5000, b"x", &mut evs); p.finish(&mut evs);
    t.eq("broken UTF-8 is flushed at a state change", (p.content.as_str(), p.reasoning.as_str()), ("é🙂\u{fffd}", "x"));
    let mut p = Parser::new(c, true);
    for id in tok.encode("go on") { p.push(id, tok.decode_bytes(id), &mut evs); }
    t.eq("reply that continues an open think", p.reasoning.as_str(), "go on");
}

/// Compare `encode` with reference vectors: one JSON object per line, `{"text": ..., "ids": [...]}`.
fn vectors(t: &mut Tally, tok: &Tekken, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let (mut n, mut bad) = (0, 0);
    for line in std::fs::read_to_string(path)?.lines().filter(|l| !l.trim().is_empty()) {
        let j = Json::parse(line)?;
        let text = j.get("text").and_then(|x| x.as_str()).ok_or("vector without text")?;
        let want: Vec<u32> = j.get("ids").and_then(|x| x.as_arr()).ok_or("vector without ids")?.iter().filter_map(|x| x.as_i64()).map(|x| x as u32).collect();
        n += 1;
        if tok.encode(text) != want {
            bad += 1;
            if bad <= 5 { println!("  mismatch on {:?}\n    got  {:?}\n    want {:?}", text.chars().take(60).collect::<String>(), tok.encode(text).iter().take(24).collect::<Vec<_>>(), want.iter().take(24).collect::<Vec<_>>()); }
        }
    }
    println!("vectors: {n} strings from {path}, {bad} mismatches");
    t.check("reference vectors", n > 0 && bad == 0);
    Ok(())
}

pub fn run(model_dir: &str, vector_file: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let tok = Tekken::load(model_dir)?;
    println!("tekken.json loaded in {:.0} ms: {} ids, {} special", t0.elapsed().as_secs_f64() * 1e3, tok.vocab_size(), tok.num_special());
    let mut t = Tally { pass: 0, fail: 0 };
    let section = |name: &str, t: &mut Tally, f: &mut dyn FnMut(&mut Tally)| { let (p, x) = (t.pass, t.fail); f(t); println!("{name}: {} passed, {} failed", t.pass - p, t.fail - x); };
    section("pre-tokeniser examples", &mut t, &mut |t| pretokenize(t));
    section("encode vectors", &mut t, &mut |t| encode_vectors(t, &tok));
    section("round trip", &mut t, &mut |t| roundtrip(t, &tok));
    section("chat rendering", &mut t, &mut |t| chat_examples(t, &tok));
    section("output parser", &mut t, &mut |t| parser(t, &tok));
    section("must call", &mut t, &mut |t| must(t, &tok));
    match vector_file { Some(p) => vectors(&mut t, &tok, p)?, None => println!("vectors: skipped (pass a vector file as the second argument)") }
    println!("mistral-test: {} passed, {} failed", t.pass, t.fail);
    if t.fail > 0 { return Err(format!("{} self-tests failed", t.fail).into()); }
    Ok(())
}
