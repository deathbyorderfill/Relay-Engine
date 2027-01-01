#![allow(dead_code)]   // engine core is a library for the model folders; not every piece is used by every build
//! Relay engine: Rust-native CUDA inference engine for DGX Spark (GB10); one binary, one folder per model under models/. std only.
#[path = "../../models/qwen4-35b-a3b/src/chat.rs"] mod chat;
mod cuda;
#[path = "../../models/qwen4-35b-a3b/src/dflash.rs"] mod dflash;
#[path = "../../models/qwen4-35b-a3b/src/engine.rs"] mod engine;
mod fp;
mod json;
#[path = "../../models/nemochonk-nano-95b/src/mistral/mod.rs"] mod mistral;
#[path = "../../models/qwen4-35b-a3b/src/model.rs"] mod model;
#[path = "../../models/nemochonk-nano-95b/src/nemo.rs"] mod nemo;
#[path = "../../models/nemochonk-nano-95b/src/nemo_vision.rs"] mod nemo_vision;
#[path = "../../models/nemochonk-nano-95b/src/nemo_engine.rs"] mod nemo_engine;
#[path = "../../models/nemochonk-nano-95b-trellis/src/mod.rs"] mod nano_trellis;
#[path = "../../models/muse-glimmer-30b/src/glimmer.rs"] mod glimmer;
#[path = "../../models/muse-glimmer-30b/src/glimmer_draft.rs"] mod glimmer_draft;
#[path = "../../models/muse-glimmer-30b/src/glimmer_look.rs"] mod glimmer_look;
#[path = "../../models/muse-glimmer-30b/src/glimmer_make.rs"] mod glimmer_make;
#[path = "../../models/muse-glimmer-30b/src/glimmer_samples.rs"] mod glimmer_samples;
#[path = "../../models/muse-glimmer-30b/src/glimmer_net.rs"] mod glimmer_net;
#[path = "../../models/muse-glimmer-30b/src/glimmer_tree.rs"] mod glimmer_tree;
#[path = "../../models/muse-glimmer-30b/src/glimmer_tree_weights.rs"] mod glimmer_tree_weights;
#[path = "../../models/muse-glimmer-30b/src/glimmer_engine.rs"] mod glimmer_engine;
#[path = "../../models/muse-glimmer-30b/src/glimmer_chat.rs"] mod glimmer_chat;
#[path = "../../models/muse-glimmer-30b/src/glimmer_serve.rs"] mod glimmer_serve;
#[path = "../../models/nemochonk-flash-422b/src/flash_fq.rs"] mod flash_fq;
#[path = "../../models/nemochonk-flash-422b/src/flash.rs"] mod flash;
#[path = "../../models/nemochonk-flash-422b/src/flash_engine.rs"] mod flash_engine;
mod safetensors;
mod server;
mod telemetry;
mod tc;
mod tok;
#[path = "../../models/qwen4-35b-a3b/src/tools.rs"] mod tools;
mod weights;

use std::path::PathBuf;

pub fn default_view() -> String {
    format!("{}/Qwen4-35B-A3B-NVFP4", safetensors::weights_dir())
}

fn usage() -> ! {
    eprintln!("usage: relay <command> ...
  engine probes:  info | bw | mma-peak | launch-lat | gemm-roof | gemm-bench | hc-bench
  weights:        list [view] [--all] | load-test <weights dir> [prefix] [--drop-cache]
  Qwen4-35B-A3B:  serve [addr] [model] [view] | q4-oracle | q4-chat-check | test-rowseq | test-prefilldet
                  test-dflash | test-tree | test-tools | bench-pass | head-err | tokenize | chat-render | serve-echo
  NemoChonk-95B:  nemo-serve <dir> [addr] [--no-vision] | nemo-selftest | nemo-score | nemo-bench | nemo-head-err | nemo-capture
                  nemo-gemm-bench | nemo-taps | nemo-gen | mistral-test | mistral-tokenize | mistral-chat-render | mistral-serve-echo
  NemoChonk-95B, trellis weights:  nemo-trellis-serve <dir> [addr] [--no-vision] | nemo-trellis-selftest | nemo-trellis-soak | nemo-trellis-score
                  nemo-trellis-bench | nemo-trellis-decbench | nemo-trellis-pfbench | nemo-trellis-pfcheck | nemo-trellis-cutcheck
  NemoChonk-422B: flash-serve <dir> [addr] | flash-bench | flash-spec-bench | flash-route-probe | flash-score | flash-capture | flash-gen");
    std::process::exit(2)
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

fn info() -> Result<(), Box<dyn std::error::Error>> {
    use cuda::attr::*;
    let d = cuda::Device::open(0)?;
    println!("driver {}  device {}  sm_{}{}  SMs {}  clock {} MHz  L2 {} MiB  persisting L2 max {} MiB",
             cuda::Device::driver_version(), d.name(), d.attr(CC_MAJOR), d.attr(CC_MINOR), d.attr(SM_COUNT),
             d.attr(CLOCK_RATE) / 1000, d.attr(L2_CACHE_SIZE) >> 20, d.attr(MAX_PERSISTING_L2) >> 20);
    println!("integrated {}  pageable access {}  (host page tables {})  concurrent managed {}  host-register {}  host-ptr-for-registered {}",
             d.attr(INTEGRATED), d.attr(PAGEABLE_MEMORY_ACCESS), d.attr(PAGEABLE_USES_HOST_PAGE_TABLES), d.attr(CONCURRENT_MANAGED_ACCESS),
             d.attr(HOST_REGISTER_SUPPORTED), d.attr(HOST_PTR_FOR_REGISTERED_MEM));
    println!("smem/SM {} KiB  smem/block optin {} KiB  threads/SM {}", d.attr(MAX_SMEM_PER_SM) >> 10, d.attr(MAX_SMEM_PER_BLOCK_OPTIN) >> 10, d.attr(MAX_THREADS_PER_SM));
    let (f, t) = d.mem_info();
    println!("mem free {:.1} GiB / total {:.1} GiB   host MemAvailable {:.1} GiB", f as f64 / 1073741824.0, t as f64 / 1073741824.0, mem_available_gib());
    println!("cubins: {:?}", cuda::cubin_names());
    Ok(())
}

fn list(view: &str, all: bool) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let v = safetensors::View::open(&PathBuf::from(view))?;
    let total: usize = v.tensors.iter().map(|t| t.nbytes).sum();
    println!("view {}: {} files, {} tensors, {:.2} GiB, header scan {:.0} ms", view, v.files.len(), v.tensors.len(),
             total as f64 / 1073741824.0, t0.elapsed().as_secs_f64() * 1e3);
    let mut groups: std::collections::BTreeMap<(String, String), (usize, usize, Vec<usize>)> = Default::default();
    for t in &v.tensors {
        let mut pat = String::new();
        let mut in_num = false;
        for c in t.name.chars() {
            if c.is_ascii_digit() { if !in_num { pat.push('#'); in_num = true; } } else { in_num = false; pat.push(c); }
        }
        let e = groups.entry((pat, format!("{:?}", t.dtype))).or_insert((0, 0, t.shape.clone()));
        e.0 += 1; e.1 += t.nbytes;
    }
    if all {
        for t in &v.tensors { println!("{}\t{:?}\t{:?}\t{}", t.name, t.dtype, t.shape, t.nbytes); }
    }
    println!("{:>6} {:>10}  {:<8} {:<18} pattern", "count", "MiB", "dtype", "shape(first)");
    for ((pat, dt), (n, b, shape)) in &groups {
        println!("{:>6} {:>10.1}  {:<8} {:<18} {}", n, *b as f64 / 1048576.0, dt, format!("{:?}", shape), pat);
    }
    Ok(())
}

fn tokenize(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = std::time::Instant::now();
    let t = tok::Tokenizer::load(std::path::Path::new(&a[0]))?;
    eprintln!("tokenizer loaded in {:.0} ms ({} vocab)", t0.elapsed().as_secs_f64() * 1e3, t.vocab.len());
    if a.get(1).map(|s| s.as_str()) == Some("--bench") {
        let s = std::fs::read_to_string(&a[2])?;
        let t1 = std::time::Instant::now();
        let ids = t.encode(&s);
        let dt = t1.elapsed().as_secs_f64();
        let ok = t.decode(&ids) == s;
        println!("{} bytes -> {} tokens in {:.1} ms ({:.1} MB/s), roundtrip {}", s.len(), ids.len(), dt * 1e3, s.len() as f64 / dt / 1e6, ok);
        return Ok(());
    }
    for f in &a[1..] {
        let s = std::fs::read_to_string(f)?;
        let ids = t.encode(&s);
        println!("{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}

fn chat_render(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let j = json::Json::parse(&std::fs::read_to_string(&a[0])?)?;
    let mut out = vec![];
    for c in j.as_arr().ok_or("cases must be an array")? {
        let o = chat::ChatOpts {
            enable_thinking: c.get("enable_thinking").and_then(|x| x.as_bool()),
            reasoning_effort: c.get("reasoning_effort").and_then(|x| x.as_str()).map(|s| s.to_string()),
            preserve_thinking: c.get("preserve_thinking").and_then(|x| x.as_bool()),
            add_generation_prompt: true,
        };
        let r = chat::normalize(c.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]))
            .and_then(|m| chat::render(&m, c.get("tools").and_then(|x| x.as_arr()), &o));
        out.push(match r { Ok(s) => json::Json::Str(s), Err(e) => json::Json::Obj(vec![("error".into(), json::Json::Str(e))]) });
    }
    println!("{}", json::Json::Arr(out).dump());
    Ok(())
}

fn load_test(view: &str, prefix: &str, drop: bool) -> Result<(), Box<dyn std::error::Error>> {
    if mem_available_gib() < 8.0 { return Err("MemAvailable < 8 GiB".into()); }
    let d = cuda::Device::open(0)?;
    let v = safetensors::View::open(&PathBuf::from(view))?;
    let total: usize = v.tensors.iter().filter(|t| t.name.starts_with(prefix)).map(|t| t.nbytes).sum();
    if total as f64 / 1073741824.0 > (mem_available_gib() - 8.0).min(20.0) {
        return Err(format!("{:.1} GiB too large while sharing the GPU", total as f64 / 1073741824.0).into());
    }
    let w = weights::Weights::load(&v, &|n: &str| n.starts_with(prefix), drop, true)?;
    d.sync()?;
    let mut checked = 0; let mut names: Vec<&String> = w.map.keys().collect(); names.sort();
    for n in names.iter().step_by(97) {
        let t = &w.map[*n]; let nb = t.info.nbytes.min(4 << 20);
        let host = &v.bytes(n).unwrap()[..nb];
        let mut back = vec![0u8; nb];
        unsafe { cuda::dtoh_raw(back.as_mut_ptr(), t.ptr, nb)?; }
        if back != host { return Err(format!("{n}: device copy differs").into()); }
        checked += 1;
    }
    println!("load-test OK: {} tensors, {:.2} GiB, {} verified byte-exact", w.map.len(), w.bytes as f64 / 1073741824.0, checked);
    Ok(())
}

fn serve_echo(addr: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = std::env::var("FERRITE_MODEL").unwrap_or_else(|_| default_view());
    let tok = std::sync::Arc::new(tok::Tokenizer::load_from_dir(&tok_dir)?);
    let im_start = tok.id("<|im_start|>").unwrap();
    let eos = vec![tok.id("<|im_end|>").unwrap(), tok.id("<|endoftext|>").unwrap()];
    let think_end = tok.id("</think>");
    let srv = std::sync::Arc::new(server::Server { tok, engine: std::sync::Arc::new(server::EchoEngine { im_start }), model: "qwen4".into(), eos, think_end });
    srv.serve(addr)?;
    Ok(())
}

fn serve(addr: &str, name: &str, view: &str) -> Result<(), Box<dyn std::error::Error>> {
    server::abort_on_panic();
    let t_boot = std::time::Instant::now();
    let tok = std::sync::Arc::new(tok::Tokenizer::load_from_dir(view)?);
    let eos = vec![tok.id("<|im_end|>").unwrap(), tok.id("<|endoftext|>").unwrap()];
    let think_end = tok.id("</think>");
    eprintln!("ferrite: </think> token {:?}", think_end);
    let engine = engine::BatchEngine::start(view)?;
    eprintln!("ferrite: server boot total {:.2} s (listening on {addr}, model={name})", t_boot.elapsed().as_secs_f64());
    let srv = std::sync::Arc::new(server::Server { tok, engine: std::sync::Arc::new(engine), model: name.into(), eos, think_end });
    srv.serve(addr)?;
    Ok(())
}

fn bw() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("read_bw")?;
    let n = std::env::var("FERRITE_BW_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(1usize << 30);
    let b = cuda::DBuf::new(n)?; b.zero()?; let o = cuda::DBuf::new(4)?;
    let s = cuda::Stream::new()?;
    for blocks in [48u32, 96, 192, 384, 768, 1536] {
        for threads in [256u32, 512] {
            let (p, n16, op) = (b.ptr, (n / 16) as u64, o.ptr);
            let mut a = args![p, n16, op];
            unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
            let (e0, e1) = (cuda::Event::new()?, cuda::Event::new()?);
            e0.record(&s)?;
            for _ in 0..5 { unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; } }
            e1.record(&s)?; e1.sync()?;
            let ms = e1.elapsed_ms(&e0)? as f64 / 5.0;
            println!("blocks {blocks:5} x {threads}: {:6.1} GB/s", n as f64 / ms / 1e6);
        }
    }
    d.sync()?; Ok(())
}

/// launch-lat: per-kernel latency of an empty kernel inside a CUDA graph (the floor every extra launch in a pass pays).
fn launch_lat() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("read_bw")?;
    let b = cuda::DBuf::new(1 << 20)?; b.zero()?; let o = cuda::DBuf::new(4)?;
    let s = cuda::Stream::new()?;
    for (blocks, threads) in [(1u32, 32u32), (1, 256), (8, 256), (48, 128), (200, 128), (512, 128)] {
        let (p, n16, op) = (b.ptr, 0u64, o.ptr);
        let n = 1000;
        s.begin_capture()?;
        for _ in 0..n { unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut args![p, n16, op])?; } }
        let g = s.end_capture()?;
        s.launch_graph(&g)?; s.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..5 { s.launch_graph(&g)?; s.sync()?; }
        println!("empty kernel {blocks:4} x {threads:3}: {:5.2} us/launch (graph of {n}, pdl={})", t.elapsed().as_secs_f64() * 1e6 / (5 * n) as f64, cuda::pdl());
    }
    d.sync()?; Ok(())
}

fn mma_peak() -> Result<(), Box<dyn std::error::Error>> {
    let d = cuda::Device::open(0)?;
    let m = cuda::Module::load(cuda::cubin("basic"))?; let f = m.func("mma_peak")?;
    let o = cuda::DBuf::new(4)?; let s = cuda::Stream::new()?;
    for kind in [0i32, 2, 1, 3, 4, 6] { for (blocks, threads) in [(48u32, 128u32), (48, 256), (96, 256), (192, 256), (384, 512)] {
        let (it, op) = (4096i32, o.ptr);
        let mut a = args![it, kind, op];
        unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
        let (e0, e1) = (cuda::Event::new()?, cuda::Event::new()?);
        e0.record(&s)?;
        unsafe { f.launch((blocks, 1, 1), (threads, 1, 1), 0, s.s, &mut a)?; }
        e1.record(&s)?; e1.sync()?;
        let ms = e1.elapsed_ms(&e0)? as f64;
        let k = if kind == 1 { 32.0 } else { 16.0 };
        let fl = 2.0 * 16.0 * 8.0 * k * 8.0 * it as f64 * (blocks * threads / 32) as f64;
        println!("mma kind {kind} ({}) {blocks}x{threads}: {:6.1} TFLOPS", ["bf16", "e4m3", "f16", "bf16x1", "bf16x2", "", "bf16x4"][kind as usize], fl / ms * 1e-9);
    } }
    d.sync()?; Ok(())
}

/// The trellis weights lie in <model dir>/nq and <model dir>/body, or where NEMO_NQ and NEMO_BODY say.
fn trellis_dirs(dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    for (k, sub) in [("NEMO_NQ", "nq"), ("NEMO_BODY", "body")] {
        let d = std::env::var_os(k).map(std::path::PathBuf::from).unwrap_or_else(|| std::path::Path::new(dir).join(sub));
        if !d.is_dir() { return Err(format!("no trellis weights at {} (set {k} to use another folder)", d.display()).into()); }
        std::env::set_var(k, d);
    }
    Ok(())
}

/// nemo-serve / nemo-trellis-serve <model dir> [addr] [--no-vision]: OpenAI-compatible API for NemoChonk Nano (vision on by default).
fn nemo_serve(args: &[String], trellis: bool) -> Result<(), Box<dyn std::error::Error>> {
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
    let aliases = mistral::serve::model_aliases("nemochonk-nano", &std::env::var("RELAY_MODEL_ALIASES").unwrap_or_default());
    // fail before loading 56 GiB of weights if another server already holds the port
    drop(std::net::TcpListener::bind(addr).map_err(|e| format!("{addr} is not free ({e}); is another nemo-serve running?"))?);
    if trellis {
        trellis_dirs(dir)?;
        let engine = nano_trellis::nemo_engine::NemoEngine::start(dir)?;
        eprintln!("nemo-trellis: serving on http://{addr}");
        return mistral::serve::serve_with_aliases(addr, dir, std::sync::Arc::new(engine), "nemochonk-nano", aliases);
    }
    let engine = nemo_engine::NemoEngine::start(dir)?;
    eprintln!("nemo: serving on http://{addr}");
    mistral::serve::serve_with_aliases(addr, dir, std::sync::Arc::new(engine), "nemochonk-nano", aliases)
}

/// flash-serve <model dir> [addr]: OpenAI-compatible API for NemoChonk Flash 422B NVFP2+NVFP4.
fn flash_serve(dir: &str, addr: &str) -> Result<(), Box<dyn std::error::Error>> {
    drop(std::net::TcpListener::bind(addr).map_err(|e| format!("{addr} is not free ({e}); is another server running?"))?);
    let engine = flash_engine::FlashEngine::start(dir)?;
    eprintln!("flash: serving on http://{addr}");
    mistral::serve::serve(addr, dir, std::sync::Arc::new(engine), "nemochonk-flash-422b-nvfp2")
}

/// `glimmer-serve <model dir> [addr] [drafter dir | -]`
fn glimmer_serve(dir: &str, addr: &str, draft: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    server::abort_on_panic();
    drop(std::net::TcpListener::bind(addr).map_err(|e| format!("{addr} is not free ({e}); is another server running?"))?);
    let d = draft.map(|s| s.to_string()).unwrap_or(format!("{}-assistant", dir.trim_end_matches('/')));
    let engine = glimmer_engine::GlimmerEngine::start(dir, (d != "-").then_some(d))?;
    glimmer_serve::serve(addr, dir, std::sync::Arc::new(engine), "muse-glimmer-1.5-30b")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 { usage(); }
    let view = std::env::var("FERRITE_MODEL").unwrap_or_else(|_| default_view());
    let arg_view = a.get(2).filter(|s| !s.starts_with("--")).cloned().unwrap_or_else(|| view.clone());
    let flag = |f: &str| a.iter().any(|x| x == f);
    if a[1].starts_with("nemo-trellis-") && a[1] != "nemo-trellis-serve" && a.len() > 2 { if let Err(e) = trellis_dirs(&a[2]) { eprintln!("error: {e}"); std::process::exit(1); } }
    let r = match a[1].as_str() {
        "info" => info(),
        "list" => list(&arg_view, flag("--all")),
        "bw" => bw(),
        "mma-peak" => mma_peak(),
        "launch-lat" => launch_lat(),
        "gemm-roof" => tc::gemm_roof(),
        "gemm-bench" => tc::gemm_bench(),
        "hc-bench" => tc::hc_bench(),
        "serve" => serve(
            a.get(2).map(|s| s.as_str()).unwrap_or("0.0.0.0:30000"),
            a.get(3).map(|s| s.as_str()).unwrap_or("qwen4"),
            a.get(4).map(|s| s.as_str()).unwrap_or(&view),
        ),
        "q4-chat-check" => model::q4_chat_check(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "q4-oracle" => model::q4_oracle(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-dflash" => model::test_dflash(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-tree" => model::test_tree(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-rowbisect" => model::test_rowbisect(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-rowseq" => model::test_rowseq(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-gdnrace" => model::test_gdnrace(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-prefilldet" => model::test_prefilldet(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "test-rowdep" => model::test_rowdep(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "bench-pass" => model::bench_pass(&view),
        "score-check" => model::score_check(&view, a.get(2).map(|s| s.as_str())),
        "prefill-hash" => model::prefill_hash(&view),
        "dump-moe-cal" => model::dump_moe_cal(&view, a.get(2).map(|s| s.as_str()).unwrap_or(""), a.get(3).map(|s| s.as_str()).unwrap_or("")),
        "nemo-taps" => nemo::cli_taps(&a[2], &a[3], &a[4]),
        "nemo-serve" => nemo_serve(&a[2..], false),
        "nemo-trellis-serve" => nemo_serve(&a[2..], true),
        "nemo-vision-bench" => nemo_vision::cli_bench(&a[2], &a[3..]),
        "nemo-trellis-score" => nano_trellis::nemo::cli_score(&a[2], &a[3], a.get(4).map(|s| s.as_str())),
        "nemo-trellis-bench" => nano_trellis::nemo::cli_bench(&a[2]),
        "nemo-trellis-pdltune" => nano_trellis::nemo::cli_pdltune(&a[2], &a[3], a.get(4).map(|s| s.as_str()).unwrap_or("4"), a.get(5).map(|s| s.as_str()).unwrap_or("")),
        "nemo-trellis-decbench" => nano_trellis::nemo::cli_decbench(&a[2], &a[3], a.get(4).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(5).map(|s| s.as_str()).unwrap_or("1,2,3,4,16")),
        "nemo-trellis-pfcheck" => nano_trellis::nemo::cli_pfcheck(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024), a.get(5).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(6).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX)),
        "nemo-trellis-cutcheck" => nano_trellis::nemo::cli_cutcheck(&a[2], &a[3]),
        "nemo-trellis-pfbench" => nano_trellis::nemo::cli_pfbench(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024),
            &a.get(5).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()).unwrap_or_else(|| vec![1024, 4096, 8192, 32768])),
        "nemo-trellis-pfskip" => nano_trellis::nemo::cli_pfskip(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(8192)),
        "nemo-trellis-wrbench" => nano_trellis::nemo::cli_wrbench(&a[2]),
        "nemo-trellis-soak" => nano_trellis::nemo::cli_soak(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024), a.get(5).and_then(|x| x.parse().ok()).unwrap_or(300)),
        "nemo-trellis-selftest" => nano_trellis::nemo::cli_selftest(&a[2], &a[3]),
        "nemo-score" => nemo::cli_score(&a[2], &a[3], a.get(4).map(|s| s.as_str())),
        "nemo-gemm-bench" => nemo::cli_gemm_bench(&a[2]),
        "nemo-bench" => nemo::cli_bench(&a[2]),
        "nemo-decbench" => nemo::cli_decbench(&a[2], &a[3], a.get(4).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(5).map(|s| s.as_str()).unwrap_or("1,2,3,4,16")),
        "nemo-pfcheck" => nemo::cli_pfcheck(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024), a.get(5).map(|s| s.as_str()).unwrap_or("0,65535"), a.get(6).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX)),
        "nemo-pfbench" => nemo::cli_pfbench(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(1024),
            &a.get(5).map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()).unwrap_or_else(|| vec![1024, 4096, 8192, 32768])),
        "nemo-head-err" => nemo::cli_head_err(&a[2], &a[3]),
        "nemo-capture" => nemo::cli_capture(&a[2], &a[3], &a[4]),
        "nemo-selftest" => nemo::cli_selftest(&a[2], &a[3]),
        "nemo-gen" => nemo::cli_gen(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(16), flag("--step")),
        "flash-serve" => flash_serve(&a[2], a.get(3).map(|s| s.as_str()).unwrap_or("127.0.0.1:30001")),
        "flash-bench" => flash::cli_bench(&a[2], a.get(3).and_then(|x| x.parse().ok()).unwrap_or(64)),
        "flash-route-probe" => flash::cli_route_probe(&a[2]),
        "flash-spec-bench" => flash::cli_spec_bench(&a[2]),
        "flash-pfcheck" => flash::cli_pfcheck(&a[2], &a[3], &a[4], a.get(5).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX)),
        "flash-pfbench" => flash::cli_pfbench(&a[2], &a[3], a[4].parse().expect("rows per pass"), &a[5].split(',').filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()),
        "flash-score" => flash::cli_score(&a[2], &a[3]),
        "flash-capture" => flash::cli_capture(
            &a[2], &a[3], &a[4],
            a.get(5).and_then(|x| x.parse().ok()).unwrap_or(16),
            a.get(6).and_then(|x| x.parse().ok()).unwrap_or(1024),
        ),
        "glimmer-bench" => glimmer_engine::cli_bench(&a[2], &a[3], &a[4], a.get(5).and_then(|x| x.parse().ok()).unwrap_or(256)),
        "glimmer-replay" => { let n = |i: usize, d: usize| a.get(i).and_then(|x| x.parse().ok()).unwrap_or(d); glimmer_engine::cli_replay(&a[2], &a[3], &a[4], &a[5], n(6, 0), n(7, usize::MAX), n(8, usize::MAX)) }
        "glimmer-exact" => glimmer::cli_exact(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(3000)),
        "glimmer-score" => glimmer_engine::cli_score(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(2048)),
        "glimmer-pass" => glimmer::cli_pass(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(512), a.get(5).is_some()),
        "glimmer-pfbench" => glimmer::cli_pfbench(&a[2], &a[3], a[4].parse().expect("rows per pass"), &a[5].split(',').filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()),
        "glimmer-pfcheck" => glimmer::cli_pfcheck(&a[2], &a[3], &a[4], a.get(5).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX)),
        "glimmer-pfexact" => glimmer::cli_pfexact(&a[2], &a[3]),
        "glimmer-draftpass" => glimmer_draft::cli_draftpass(&a[2], &a[3], a[4].parse().unwrap()),
        "glimmer-look" => glimmer_make::cli_make(&a[2], &a[3], &a[4..]),
        "glimmer-gemm" => glimmer::cli_gemm(&a[2], &a[3]),
        "glimmer-serve" => glimmer_serve(&a[2], a.get(3).map(|s| s.as_str()).unwrap_or("127.0.0.1:30000"), a.get(4).map(|s| s.as_str())),
        "glimmer-text" => glimmer_chat::cli_text(&a[2]),
        "glimmer-ref" => glimmer::cli_ref(&a[2], &a[3]),
        "flash-gen" => flash::cli_gen(&a[2], &a[3], a.get(4).and_then(|x| x.parse().ok()).unwrap_or(128)),
        "test-tools" => tools::selftest(),
        "test-tc" => tc::test(&arg_view),
        "test-qsa" => model::test_qsa(),
        "test-tk" => model::test_tk(),
        "head-err" => model::head_err(&view, a.get(2).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b/bench/sglang_oracle.json")),
        "tokenize" => tokenize(&a[2..]),
        "chat-render" => chat_render(&a[2..]),
        "serve-echo" => serve_echo(a.get(2).map(|s| s.as_str()).unwrap_or("127.0.0.1:8091")),
        "mistral-tokenize" => mistral::cli_tokenize(&a[2..]),
        "mistral-chat-render" => mistral::cli_chat_render(&a[2..]),
        "mistral-test" => mistral::cli_test(&a[2..]),
        "mistral-serve-echo" => mistral::cli_serve_echo(&a[2..]),
        "load-test" => load_test(&arg_view, a.get(3).map(|s| s.as_str()).unwrap_or("model.language_model.layers.0."), flag("--drop-cache")),
        _ => usage(),
    };
    if let Err(e) = r { eprintln!("error: {e}"); std::process::exit(1); }
}
