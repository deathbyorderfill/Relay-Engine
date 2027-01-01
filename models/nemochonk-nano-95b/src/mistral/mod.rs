//! Mistral v15 chat models (Tekken tokenizer): tokenizer, prompt renderer, output parser and the OpenAI-compatible
//! API on top of `crate::server::Engine`. Nothing here touches the GPU; the model's forward pass plugs in as an `Engine`.
pub mod chat;
pub mod parse;
mod selftest;
pub mod serve;
pub mod tok;
mod unicode_tables;

use std::sync::Arc;
type R<T> = Result<T, Box<dyn std::error::Error>>;

/// `mistral-tokenize <model dir> <text file | --text "..."> [--control]`: print the ids of the text. With
/// `--control`, control tokens written out in it (`<s>[INST]..`) become their ids.
pub fn cli_tokenize(a: &[String]) -> R<()> {
    let (dir, src) = (a.first().ok_or("usage: mistral-tokenize <model dir> <text file | --text \"...\"> [--control]")?, a.get(1).ok_or("no text given")?);
    let text = if src == "--text" { a.get(2).ok_or("--text needs a string")?.clone() } else { std::fs::read_to_string(src)? };
    let t = tok::Tekken::load(dir)?;
    let ids = if a.iter().any(|x| x == "--control") { t.encode_with_control(&text) } else { t.encode(&text) };
    println!("{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

/// `mistral-chat-render <model dir> <request.json>`: print the prompt ids of an OpenAI-style chat request, then the
/// prompt as text with control tokens shown by name.
pub fn cli_chat_render(a: &[String]) -> R<()> {
    let (dir, file) = (a.first().ok_or("usage: mistral-chat-render <model dir> <request.json>")?, a.get(1).ok_or("no request file given")?);
    let t = tok::Tekken::load(dir)?;
    let p = chat::render(&t, &crate::json::Json::parse(&std::fs::read_to_string(file)?)?)?;
    println!("{}", p.ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    println!("{}", t.show(&p.ids));
    eprintln!("{} tokens, reasoning_effort {}", p.ids.len(), p.effort);
    Ok(())
}

/// `mistral-test <model dir> [vectors.jsonl]`: tokenizer, renderer and parser self-tests.
pub fn cli_test(a: &[String]) -> R<()> {
    selftest::run(a.first().ok_or("usage: mistral-test <model dir> [vectors.jsonl]")?, a.get(1).map(|x| x.as_str()))
}

/// `mistral-serve-echo <model dir> [addr]`: serve the API with the scripted stand-in engine (no model, no GPU).
pub fn cli_serve_echo(a: &[String]) -> R<()> {
    let dir = a.first().ok_or("usage: mistral-serve-echo <model dir> [addr]")?;
    let t = Arc::new(tok::Tekken::load(dir)?);
    let srv = serve::Server { engine: Arc::new(serve::ScriptEngine { tok: t.clone() }), tok: t, model: "nemochonk-echo".into(), aliases: vec![],
        allow_half_close: serve::half_close_enabled(std::env::var("RELAY_ALLOW_TCP_HALF_CLOSE").ok().as_deref()) };
    Arc::new(srv).serve(a.get(1).map(|x| x.as_str()).unwrap_or("127.0.0.1:8092"))?;
    Ok(())
}
