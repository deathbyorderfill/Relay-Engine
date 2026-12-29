#![allow(dead_code)]
//! Relay FITQ 2.0 standalone binary for NemoChonk Nano 95B-A7B (trellis experts + trellis trunk + 8-warp prefill + lossless branching MTP trees + Q2G32 greedy screening).
#[path = "../../models/qwen4-35b-a3b/src/chat.rs"] mod chat;
#[path = "../../engine/src/cuda.rs"] mod cuda;
#[path = "../../engine/src/fp.rs"] mod fp;
#[path = "../../engine/src/json.rs"] mod json;
#[path = "../models/nemochonk-nano-95b/src/mistral/mod.rs"] mod mistral;
#[path = "../models/nemochonk-nano-95b/src/nemo.rs"] mod nemo;
#[path = "../models/nemochonk-nano-95b/src/nemo_vision.rs"] mod nemo_vision;
#[path = "../models/nemochonk-nano-95b/src/nemo_fq.rs"] mod nemo_fq;
#[path = "../models/nemochonk-nano-95b/src/nemo_engine.rs"] mod nemo_engine;
#[path = "../../engine/src/safetensors.rs"] mod safetensors;
#[path = "../../engine/src/server.rs"] mod server;
#[path = "../../engine/src/tc.rs"] mod tc;
#[path = "../../engine/src/tok/mod.rs"] mod tok;
#[path = "../../models/qwen4-35b-a3b/src/tools.rs"] mod tools;
#[path = "../../engine/src/weights.rs"] mod weights;

mod model {
    pub const VOCAB: usize = crate::nemo::VOCAB;
}

pub fn mem_available_gib() -> f64 {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for l in s.lines() {
        if let Some(r) = l.strip_prefix("MemAvailable:") {
            let kb: f64 = r.trim().trim_end_matches("kB").trim().parse().unwrap_or(0.0);
            return kb / 1048576.0;
        }
    }
    0.0
}

fn usage() -> ! {
    eprintln!("usage: relay-fitq2 <command> ...
  NemoChonk-95B FITQ 2.0:
    nemo-serve <dir> [addr] [--no-vision]
    nemo-selftest <dir> <ids>
    nemo-score <dir> <ids> [out]
    nemo-bench <dir>
    nemo-decbench <dir> <ids> [dks] [rows]
    nemo-pfbench <dir> <ids> [chunk] [lengths]
    nemo-pfcheck <dir> <ids> [chunk] [sets] [tokens]
    nemo-head-err <dir> <ids>
    nemo-gemm-bench <dir>
    nemo-trialcap <dir> <seqs>
    nemo-kl <dir> <seqs> <trials>
    nemo-capture <dir> <ids> <out>
    nemo-taps <dir> <ids> <out>
    nemo-gen <dir> <ids> [n] [--step]
    mistral-test | mistral-tokenize | mistral-chat-render | mistral-serve-echo");
    std::process::exit(2)
}

fn nemo_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut pos: Vec<&str> = vec![];
    for x in args {
        match x.as_str() {
            "--no-vision" => std::env::set_var("NEMO_VISION", "0"),
            "--vision" => std::env::set_var("NEMO_VISION", "1"),
            s if s.starts_with("--") => return Err(format!("nemo-serve: unknown flag `{s}` (expected --no-vision or --vision)").into()),
            s => pos.push(s),
        }
    }
    let dir = *pos.first().ok_or("nemo-serve: missing <model dir>")?;
    let addr = pos.get(1).copied().unwrap_or("127.0.0.1:30001");
    drop(std::net::TcpListener::bind(addr).map_err(|e| format!("{addr} is not free ({e}); is another nemo-serve running?"))?);
    let engine = nemo_engine::NemoEngine::start(dir)?;
    eprintln!("nemo: serving on http://{addr}");
    mistral::serve::serve(addr, dir, std::sync::Arc::new(engine), "nemochonk-nano")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 { usage(); }
    let flag = |f: &str| a.iter().any(|x| x == f);
    let r = match a[1].as_str() {
        "nemo-taps" => nemo::cli_taps(&a[2], &a[3], &a[4]),
        "nemo-serve" => nemo_serve(&a[2..]),
        "nemo-score" => nemo::cli_score(&a[2], &a[3], a.get(4).map(|s| s.as_str())),
        "nemo-gemm-bench" => nemo::cli_gemm_bench(&a[2]),
        "nemo-trialcap" => nemo::cli_trialcap(&a[2], &a[3]),
        "nemo-kl" => nemo::cli_kl(&a[2], &a[3], &a[4]),
        "nemo-bench" => nemo::cli_bench(&a[2]),
        "nemo-decbench" => nemo::cli_decbench(&a[2], &a[3], a.get(4).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(5).map(|s| s.as_str()).unwrap_or("1,2,3,4,16")),
        "nemo-pfcheck" => nemo::cli_pfcheck(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024), a.get(5).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(6).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX)),
        "nemo-pfbench" => nemo::cli_pfbench(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024),
            &a.get(5).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()).unwrap_or_else(|| vec![1024, 4096, 8192, 32768])),
        "nemo-head-err" => nemo::cli_head_err(&a[2], &a[3]),
        "nemo-capture" => nemo::cli_capture(&a[2], &a[3], &a[4]),
        "nemo-selftest" => nemo::cli_selftest(&a[2], &a[3]),
        "nemo-gen" => nemo::cli_gen(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(16), flag("--step")),
        "mistral-tokenize" => mistral::cli_tokenize(&a[2..]),
        "mistral-chat-render" => mistral::cli_chat_render(&a[2..]),
        "mistral-test" => mistral::cli_test(&a[2..]),
        "mistral-serve-echo" => mistral::cli_serve_echo(&a[2..]),
        _ => usage(),
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}
