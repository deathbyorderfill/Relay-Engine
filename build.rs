// Compiles kernels/*.cu in parallel to cubins for Blackwell (auto-detects sm_120a on RTX 5090 / sm_121a on DGX Spark GB10).
use std::{env, fs, path::{Path, PathBuf}, process::Command};

const CU_FLAGS: [&str; 4] = ["-cubin", "-O3", "-std=c++17", "-lineinfo"];

fn detect_arch() -> String {
    if let Ok(a) = env::var("FERRITE_ARCH") {
        if !a.is_empty() { return a; }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            let cap = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = cap.lines().next() {
                let c = first.trim();
                if let Some((maj, min)) = c.split_once('.') {
                    if let (Ok(m), Ok(n)) = (maj.parse::<u32>(), min.parse::<u32>()) {
                        return format!("sm_{m}{n}a");
                    }
                }
            }
        }
    }
    "sm_121a".into()
}

fn detect_nvcc() -> String {
    if let Ok(n) = env::var("NVCC") {
        if !n.is_empty() { return n; }
    }
    if Path::new("/usr/local/cuda/bin/nvcc").exists() {
        "/usr/local/cuda/bin/nvcc".into()
    } else {
        "nvcc".into()
    }
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = detect_nvcc();
    let arch = detect_arch();
    // kernels: the shared library (engine/kernels) plus every model folder (models/*/kernels), all in one binary
    let mut dirs = vec![PathBuf::from("engine/kernels")];
    println!("cargo:rerun-if-changed=models");
    if let Ok(rd) = fs::read_dir("models") { for e in rd { let k = e.unwrap().path().join("kernels"); if k.is_dir() { dirs.push(k); } } }
    dirs.sort();
    for d in &dirs { println!("cargo:rerun-if-changed={}", d.display()); }
    println!("cargo:rerun-if-env-changed=FERRITE_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    let mut files = vec![];
    for e in dirs.iter().flat_map(|d| fs::read_dir(d).unwrap()) {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "cu").unwrap_or(false) {
            println!("cargo:rerun-if-changed={}", p.display());
            files.push(p);
        }
    }
    files.sort();
    let incs: Vec<String> = dirs.iter().map(|d| format!("-I{}", d.display())).collect();
    // A cubin is reused while its source, every shared header, the include paths, the target and the compiler stay the same.
    let fnv = |h: u64, b: &[u8]| b.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3));
    let mut base = fnv(0xcbf29ce484222325, format!("{arch}|{nvcc}|{incs:?}|{CU_FLAGS:?}").as_bytes());
    base = fnv(base, &Command::new(&nvcc).arg("--version").output().map(|o| o.stdout).unwrap_or_default());
    let mut heads: Vec<PathBuf> = dirs.iter().flat_map(|d| fs::read_dir(d).unwrap()).map(|e| e.unwrap().path()).filter(|p| p.is_file() && p.extension().map_or(true, |x| x != "cu")).collect();
    heads.sort();
    for h in &heads { base = fnv(fnv(base, h.to_string_lossy().as_bytes()), &fs::read(h).unwrap()); }
    let mut names = vec![];
    std::thread::scope(|s| {
        let mut hs = vec![];
        for p in &files {
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let cubin = out.join(format!("{stem}.cubin"));
            let nvcc_ = nvcc.clone();
            let arch_ = arch.clone();
            let incs_ = incs.clone();
            let src = fs::read(p).unwrap();
            let mut key = fnv(base, &src);
            if String::from_utf8_lossy(&src).lines().any(|l| l.trim_start().starts_with("#include") && l.contains(".cu\"")) { for f in &files { key = fnv(key, &fs::read(f).unwrap()); } }
            let (kf, key) = (out.join(format!("{stem}.key")), format!("{key:016x}"));
            names.push(stem);
            if cubin.exists() && fs::read_to_string(&kf).map_or(false, |k| k == key) { continue; }
            hs.push(s.spawn(move || {
                let st = Command::new(&nvcc_)
                    .args(CU_FLAGS)
                    .arg(format!("-arch={arch_}"))
                    .args(&incs_)
                    .arg("-o").arg(&cubin).arg(p)
                    .status().expect("nvcc not runnable");
                assert!(st.success(), "nvcc failed on {}", p.display());
                fs::write(&kf, key).unwrap();
            }));
        }
        for h in hs { h.join().unwrap(); }
    });
    names.sort();
    let mut src = String::from("pub static CUBINS: &[(&str, &[u8])] = &[\n");
    for n in &names {
        src += &format!("    (\"{n}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.cubin\"))),\n");
    }
    src += "];\n";
    fs::write(out.join("cubins.rs"), src).unwrap();
}
