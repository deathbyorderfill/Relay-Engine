//! Pixtral / Mistral-5 Vision Encoder for NemoChonk-Nano-95B (30-layer ViT + 2x2 PatchMerger + GELU-tanh Adapter -> D=3072).
//! Runs ONLY on requests containing images (zero overhead on text-only requests; zero changes to GPTQ trunk or decode graphs).
use crate::args;
use crate::cuda::{self, DBuf, Func, Module, Stream};
use crate::server::ImageInput;
use crate::tc::Tc;
use crate::weights::Weights;
use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

type R<T> = Result<T, Box<dyn std::error::Error>>;

const VD: usize = 2048;
const VM: usize = 6144;
const VL: usize = 30;
const D_LLM: usize = 3072;
const PATCH: usize = 14;
const PK: usize = 3 * PATCH * PATCH; // 588
const MAX_SIDE_DEFAULT: usize = 1540;

const VKERNELS: &[&str] = &[
    "nv_im2patch", "nv_patch_conv", "nv_rmsnorm", "nv_rope_2d",
    "nv_vit_attn", "nv_add_inplace", "nv_swiglu", "nv_gelu_tanh", "nv_patch_unfold_2x2", "nv_rope_tab", "nv_vt", "nv_attn",
];
/// = VA_SMEM in kernels/nemo_vision.cu
const NV_ATTN_SMEM: u32 = 2 * (64 * 272 + 128 * 144);

struct VLayer {
    att_norm: u64,
    wq: u64, wk: u64, wv: u64, wo: u64,
    ffn_norm: u64,
    w1: u64, w2: u64, w3: u64,
}

pub struct NemoVision {
    _m: Module,
    f: HashMap<&'static str, Func>,
    patch_conv: u64,
    ln_pre: u64,
    layers: Vec<VLayer>,
    pre_mm_norm: u64,
    merging_layer: u64,
    adapter_in: u64,
    adapter_out: u64,
    /// test switch: the first version's attention, one pair at a time
    pub plain: std::cell::Cell<bool>,
    /// test switch: old attention, but with the table version of the rotary turn (a change of rounding only)
    pub plain_tab: std::cell::Cell<bool>,
    /// test switch: at every layer compare both attentions on the same input with a double-precision reference
    pub check: std::cell::Cell<bool>,
    /// test switch: time per kernel, microseconds
    pub times: std::cell::RefCell<Option<HashMap<&'static str, f64>>>,
}

impl NemoVision {
    pub fn is_vision_tensor(n: &str) -> bool {
        n.starts_with("vision_encoder.")
            || n.starts_with("patch_merger.")
            || n.starts_with("pre_mm_projector_norm.")
            || n.starts_with("vision_language_adapter.")
    }

    pub fn load(w: &Weights) -> R<NemoVision> {
        let m = Module::load(cuda::cubin("nemo_vision"))?;
        let mut f = HashMap::new();
        for k in VKERNELS { f.insert(*k, m.func(k)?); }
        f["nv_attn"].set_max_dyn_smem(NV_ATTN_SMEM as i32)?;
        let mut layers = Vec::with_capacity(VL);
        for i in 0..VL {
            let p = format!("vision_encoder.transformer.layers.{i}");
            layers.push(VLayer {
                att_norm: w.ptr(&format!("{p}.attention_norm.weight")),
                wq: w.ptr(&format!("{p}.attention.wq.weight")),
                wk: w.ptr(&format!("{p}.attention.wk.weight")),
                wv: w.ptr(&format!("{p}.attention.wv.weight")),
                wo: w.ptr(&format!("{p}.attention.wo.weight")),
                ffn_norm: w.ptr(&format!("{p}.ffn_norm.weight")),
                w1: w.ptr(&format!("{p}.feed_forward.w1.weight")),
                w2: w.ptr(&format!("{p}.feed_forward.w2.weight")),
                w3: w.ptr(&format!("{p}.feed_forward.w3.weight")),
            });
        }
        Ok(NemoVision {
            _m: m, f,
            patch_conv: w.ptr("vision_encoder.patch_conv.weight"),
            ln_pre: w.ptr("vision_encoder.ln_pre.weight"),
            layers,
            pre_mm_norm: w.ptr("pre_mm_projector_norm.weight"),
            merging_layer: w.ptr("patch_merger.merging_layer.weight"),
            adapter_in: w.ptr("vision_language_adapter.w_in.weight"),
            adapter_out: w.ptr("vision_language_adapter.w_out.weight"),
            plain: std::cell::Cell::new(false), plain_tab: std::cell::Cell::new(false), check: std::cell::Cell::new(false), times: Default::default(),
        })
    }

    fn l(&self, name: &'static str, g: (u32, u32), b: u32, s: &Stream, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        self.timed(name, s, || unsafe { Ok(self.f[name].launch((g.0, g.1, 1), (b, 1, 1), if name == "nv_attn" { NV_ATTN_SMEM } else { 0 }, s.s, a)?) })
    }
    fn timed(&self, name: &'static str, s: &Stream, go: impl FnOnce() -> R<()>) -> R<()> {
        if self.times.borrow().is_none() { return go(); }
        s.sync()?;
        let t = std::time::Instant::now();
        go()?;
        s.sync()?;
        *self.times.borrow_mut().as_mut().unwrap().entry(name).or_insert(0.0) += t.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// Chunked BF16 Tensor Core linear projection (`tc.dense` in slices of <= chunk_m rows so `skp` never overflows!).
    fn linear(&self, tc: &Tc, w: u64, x: u64, y: u64, n: usize, k: usize, m: usize, chunk_m: usize, skp: u64, s: &Stream) -> R<()> { self.timed("linear", s, || {
        let mut r0 = 0usize;
        while r0 < m {
            let mc = (m - r0).min(chunk_m);
            let xp = x + (r0 * k * 2) as u64;
            let yp = y + (r0 * n * 2) as u64;
            tc.dense(crate::tc::BF16, w, 0, 1.0, xp, k, yp, n | crate::tc::BF16_OUT, n, k, mc, 4 * chunk_m, skp, s)?;
            r0 += mc;
        }
        Ok(())
    }) }

    /// Encode one or more preprocessed images into a single contiguous GPU BF16 buffer `[sum_i (hp_i/2)*(wp_i/2), 3072]`.
    pub fn encode_images(&self, images: &[ImageInput], tc: &Tc, chunk_m: usize, skp: u64, s: &Stream) -> R<DBuf> {
        let tot_m: usize = images.iter().map(|im| (im.hp / 2) * (im.wp / 2)).sum();
        let out = DBuf::new(tot_m * D_LLM * 2)?;
        let mut out_off = 0usize;
        let eps = 1e-5f32;
        let theta = 10000.0f32;
        let vd_i = VD as i32;

        for im in images {
            let (hp, wp) = (im.hp, im.wp);
            let np = hp * wp;
            let nm = (hp / 2) * (wp / 2);

            // Dynamic per-image scratch buffers (automatically freed when leaving this scope!)
            let d_img = DBuf::from_slice(&im.rgb_f32)?;
            let d_pat = DBuf::new(np * PK * 2)?;
            let d_x   = DBuf::new(np * VD * 2)?;
            let d_h   = DBuf::new(np * VD * 2)?;
            let d_q   = DBuf::new(np * VD * 2)?;
            let d_k   = DBuf::new(np * VD * 2)?;
            let d_v   = DBuf::new(np * VD * 2)?;
            let d_o   = DBuf::new(np * VD * 2)?;
            let d_g   = DBuf::new(np * VM * 2)?;
            let d_u   = DBuf::new(np * VM * 2)?;

            let (hp_i, wp_i, np_i) = (hp as i32, wp as i32, np as i32);
            self.l("nv_im2patch", (np as u32, 1), 256, s, &mut args![d_img.ptr, d_pat.ptr, hp_i, wp_i])?;
            self.l("nv_patch_conv", ((VD / 8) as u32, ((np + 7) / 8) as u32), 256, s, &mut args![self.patch_conv, d_pat.ptr, d_x.ptr, np_i])?;
            self.l("nv_rmsnorm", (np as u32, 1), 256, s, &mut args![d_x.ptr, self.ln_pre, d_x.ptr, vd_i, eps])?;

            // attention: tables of the rotary turns, and the values laid out by dim
            let npad = np.div_ceil(64) * 64;
            let npad_i = npad as i32;
            let plain = self.plain.get();
            let tab = |n: usize, o: usize| -> Vec<f32> { (0..n).flat_map(|p| (0..32).flat_map(move |k| { let a = p as f32 * theta.powf(-((4 * k + o) as f32) / 128.0); [a.cos(), a.sin()] })).collect() };
            let (d_ty, d_tx) = (DBuf::from_slice(&tab(hp, 0))?, DBuf::from_slice(&tab(wp, 2))?);
            let d_t = DBuf::new(if plain { 16 } else { npad * VD * 2 })?;

            let tot_vd = (np * VD) as u64;
            let tot_vm = (np * VM) as u64;
            let g_vd = ((tot_vd + 255) / 256) as u32;
            let g_vm = ((tot_vm + 255) / 256) as u32;

            for (li, lay) in self.layers.iter().enumerate() {
                self.l("nv_rmsnorm", (np as u32, 1), 256, s, &mut args![d_x.ptr, lay.att_norm, d_h.ptr, vd_i, eps])?;
                self.linear(tc, lay.wq, d_h.ptr, d_q.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.linear(tc, lay.wk, d_h.ptr, d_k.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.linear(tc, lay.wv, d_h.ptr, d_v.ptr, VD, VD, np, chunk_m, skp, s)?;
                if plain && self.plain_tab.get() {
                    self.l("nv_rope_tab", (np as u32, 1), 256, s, &mut args![d_q.ptr, d_k.ptr, d_ty.ptr, d_tx.ptr, wp_i])?;
                    self.l("nv_vit_attn", (((np + 7) / 8) as u32, 16), 256, s, &mut args![d_q.ptr, d_k.ptr, d_v.ptr, d_o.ptr, np_i])?;
                } else if plain {
                    self.l("nv_rope_2d", (np as u32, 16), 64, s, &mut args![d_q.ptr, d_k.ptr, wp_i, theta])?;
                    self.l("nv_vit_attn", (((np + 7) / 8) as u32, 16), 256, s, &mut args![d_q.ptr, d_k.ptr, d_v.ptr, d_o.ptr, np_i])?;
                } else {
                    self.l("nv_rope_tab", (np as u32, 1), 256, s, &mut args![d_q.ptr, d_k.ptr, d_ty.ptr, d_tx.ptr, wp_i])?;
                    self.l("nv_vt", ((npad / 64) as u32, 16), 256, s, &mut args![d_v.ptr, d_t.ptr, np_i, npad_i])?;
                    self.l("nv_attn", (np.div_ceil(128) as u32, 16), 256, s, &mut args![d_q.ptr, d_k.ptr, d_t.ptr, d_o.ptr, np_i, npad_i])?;
                    if self.check.get() {
                        s.sync()?;
                        let n = np * VD;
                        let (q, k, v, new) = (d_q.download::<u16>(n)?, d_k.download::<u16>(n)?, d_v.download::<u16>(n)?, d_o.download::<u16>(n)?);
                        let d_c = DBuf::new(n * 2)?;
                        self.l("nv_vit_attn", (((np + 7) / 8) as u32, 16), 256, s, &mut args![d_q.ptr, d_k.ptr, d_v.ptr, d_c.ptr, np_i])?;
                        s.sync()?;
                        println!("   layer {li:2}: {}", attn_errors(np, &q, &k, &v, &d_c.download::<u16>(n)?, &new));
                    }
                }
                self.linear(tc, lay.wo, d_o.ptr, d_h.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.l("nv_add_inplace", (g_vd, 1), 256, s, &mut args![d_x.ptr, d_h.ptr, tot_vd])?;

                self.l("nv_rmsnorm", (np as u32, 1), 256, s, &mut args![d_x.ptr, lay.ffn_norm, d_h.ptr, vd_i, eps])?;
                self.linear(tc, lay.w1, d_h.ptr, d_g.ptr, VM, VD, np, chunk_m, skp, s)?;
                self.linear(tc, lay.w3, d_h.ptr, d_u.ptr, VM, VD, np, chunk_m, skp, s)?;
                self.l("nv_swiglu", (g_vm, 1), 256, s, &mut args![d_g.ptr, d_u.ptr, tot_vm])?;
                self.linear(tc, lay.w2, d_g.ptr, d_h.ptr, VD, VM, np, chunk_m, skp, s)?;
                self.l("nv_add_inplace", (g_vd, 1), 256, s, &mut args![d_x.ptr, d_h.ptr, tot_vd])?;
            }

            // Pre-MM RMSNorm -> 2x2 F.unfold PatchMerger -> Adapter (w_in -> GELU-tanh -> w_out) -> D=3072
            self.l("nv_rmsnorm", (np as u32, 1), 256, s, &mut args![d_x.ptr, self.pre_mm_norm, d_x.ptr, vd_i, eps])?;
            let d_unf = DBuf::new(nm * (VD * 4) * 2)?;
            let d_mrg = DBuf::new(nm * VD * 2)?;
            let d_a1  = DBuf::new(nm * D_LLM * 2)?;
            self.l("nv_patch_unfold_2x2", (nm as u32, 1), 256, s, &mut args![d_x.ptr, d_unf.ptr, hp_i, wp_i])?;
            self.linear(tc, self.merging_layer, d_unf.ptr, d_mrg.ptr, VD, VD * 4, nm, chunk_m, skp, s)?;
            self.linear(tc, self.adapter_in, d_mrg.ptr, d_a1.ptr, D_LLM, VD, nm, chunk_m, skp, s)?;
            let tot_a1 = (nm * D_LLM) as u64;
            self.l("nv_gelu_tanh", (((tot_a1 + 255) / 256) as u32, 1), 256, s, &mut args![d_a1.ptr, tot_a1])?;
            let dst_ptr = out.ptr + (out_off * D_LLM * 2) as u64;
            self.linear(tc, self.adapter_out, d_a1.ptr, dst_ptr, D_LLM, D_LLM, nm, chunk_m, skp, s)?;
            s.sync()?;
            out_off += nm;
        }
        Ok(out)
    }
}

/// Decode raw image bytes (PNG/JPEG/WebP/GIF/BMP) via Python PIL, apply EXIF orientation + Pixtral bicubic resize
/// (multiple of 28 = patch 14 x merge 2, longest edge <= max_side) + CLIP normalization -> ImageInput.
pub fn preprocess_image(raw: &[u8]) -> Result<ImageInput, String> {
    let mut hash = 0xcbf29ce484222325u64;
    for &b in raw { hash = (hash ^ b as u64).wrapping_mul(0x100000001b3); }
    if hash == 0 { hash = 1; }
    let max_side: usize = std::env::var("NEMO_VISION_MAX_SIDE").ok()
        .and_then(|x| x.parse().ok()).unwrap_or(MAX_SIDE_DEFAULT).clamp(28, 1540);

    let script = r#"
import io, struct, sys
import numpy as np
from PIL import Image, ImageOps
max_side = int(sys.argv[1])
data = sys.stdin.buffer.read()
im = Image.open(io.BytesIO(data))
im = ImageOps.exif_transpose(im)
if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im.convert("RGBA")).convert("RGB")
else:
    im = im.convert("RGB")
ow, oh = im.size
ratio = max(oh / max_side, ow / max_side)
if ratio > 1.0:
    nh = max(1, int(round(oh / ratio)))
    nw = max(1, int(round(ow / ratio)))
else:
    nh, nw = oh, ow
step = 28 # patch=14 * spatial_merge=2
H = min(max_side, max(step, ((nh - 1) // step + 1) * step))
W = min(max_side, max(step, ((nw - 1) // step + 1) * step))
if (W, H) != (ow, oh):
    im = im.resize((W, H), Image.Resampling.BICUBIC)
arr = np.asarray(im, dtype=np.float32) / 255.0
mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
std  = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
arr = ((arr - mean) / std).transpose(2, 0, 1).copy()
sys.stdout.buffer.write(struct.pack("<II", H // 14, W // 14))
sys.stdout.buffer.write(arr.tobytes())
"#;

    let mut child = Command::new("python3")
        .args(["-c", script, &max_side.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("vision: failed to launch python3 PIL decoder: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(raw).map_err(|e| format!("vision: stdin write failed: {e}"))?;
    }
    let out = child.wait_with_output().map_err(|e| format!("vision: decoder wait failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("vision: image decode failed: {}", err.trim()));
    }
    if out.stdout.len() < 8 { return Err("vision: truncated decoder output".into()); }
    let hp = u32::from_le_bytes(out.stdout[0..4].try_into().unwrap()) as usize;
    let wp = u32::from_le_bytes(out.stdout[4..8].try_into().unwrap()) as usize;
    let n_floats = 3 * (hp * PATCH) * (wp * PATCH);
    if out.stdout.len() != 8 + n_floats * 4 {
        return Err(format!("vision: unexpected pixel payload {} != {}", out.stdout.len() - 8, n_floats * 4));
    }
    let mut rgb_f32 = vec![0f32; n_floats];
    unsafe {
        std::ptr::copy_nonoverlapping(out.stdout.as_ptr().add(8), rgb_f32.as_mut_ptr() as *mut u8, n_floats * 4);
    }
    Ok(ImageInput { hash, hp, wp, rgb_f32 })
}

/// Relative error of the old and the new attention against a double-precision one, on 96 (patch, head) pairs.
fn attn_errors(np: usize, q: &[u16], k: &[u16], v: &[u16], old: &[u16], new: &[u16]) -> String {
    let f = |x: &[u16], p: usize, h: usize, d: usize| crate::fp::bf16_to_f32(x[p * VD + h * 128 + d]) as f64;
    let (mut eo, mut en) = (vec![], vec![]);
    for i in 0..96 {
        let (p, h) = ((i * 7919 + 13) % np, i % 16);
        let l: Vec<f64> = (0..np).map(|j| (0..128).map(|d| f(q, p, h, d) * f(k, j, h, d)).sum::<f64>() / 128f64.sqrt()).collect();
        let m = l.iter().cloned().fold(f64::MIN, f64::max);
        let (mut o, mut su) = (vec![0.0; 128], 0.0);
        for j in 0..np { let w = (l[j] - m).exp(); su += w; for d in 0..128 { o[d] += w * f(v, j, h, d); } }
        let nn = o.iter().map(|x| (x / su).powi(2)).sum::<f64>().sqrt();
        let e = |x: &[u16]| (0..128).map(|d| (o[d] / su - f(x, p, h, d)).powi(2)).sum::<f64>().sqrt() / nn;
        eo.push(e(old)); en.push(e(new));
    }
    let r = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); format!("middle {:.5} worst {:.5}", v[48], v[95]) };
    format!("error old {} | new {}", r(&mut eo), r(&mut en))
}

/// Test: encode pictures with the first version's attention and with the matrix-unit one; compare the results and the times.
/// Loads only the picture weights (about 3 GiB).
pub fn cli_bench(dir: &str, files: &[String]) -> R<()> {
    let _dev = cuda::Device::open(0)?;
    let v = crate::safetensors::View::open(&std::path::PathBuf::from(dir))?;
    let w = Weights::load(&v, &|n| NemoVision::is_vision_tensor(n), false, false)?;
    let vis = NemoVision::load(&w)?;
    let tc = Tc::load()?;
    let skp = DBuf::new(tc.skp_bytes)?;
    let s = Stream::new()?;
    let mmax = std::env::var("NEMO_MMAX").ok().and_then(|x| x.parse().ok()).unwrap_or(8192);
    for f in files {
        let t = std::time::Instant::now();
        let im = [preprocess_image(&std::fs::read(f)?)?];
        let t_read = t.elapsed().as_secs_f64();
        let mut res: Vec<Vec<u16>> = vec![];
        for (plain, tab) in [(true, false), (false, false), (true, true)] {
            vis.plain.set(plain); vis.plain_tab.set(tab);
            let mut best = f64::MAX;
            let mut out = vec![];
            let mut prints = vec![];
            for _ in 0..if plain && im[0].hp * im[0].wp > 4000 { 2 } else { 4 } {
                let t = std::time::Instant::now();
                let b = vis.encode_images(&im, &tc, mmax, skp.ptr, &s)?;
                best = best.min(t.elapsed().as_secs_f64());
                out = b.download::<u16>(b.bytes / 2)?;
                prints.push(out.iter().fold(0xcbf29ce484222325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3)) as u32);
            }
            println!("{f}: {} patches, {}: {:.3} s (file reading {:.3} s)", im[0].hp * im[0].wp, if tab { "old, other rounding" } else if plain { "old" } else { "new" }, best, t_read);
            println!("   the same every time: {} {prints:08x?}", prints.iter().all(|x| *x == prints[0]));
            res.push(out);
        }
        let g = |x: &Vec<u16>, i: usize| crate::fp::bf16_to_f32(x[i]) as f64;
        for (r1, what) in [(1, "new"), (2, "old with other rounding")] {
        let (mut worst, mut mean, n) = (1.0f64, 0.0f64, res[0].len() / D_LLM);
        for r in 0..n {
            let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for i in r * D_LLM..(r + 1) * D_LLM { let (a, b) = (g(&res[0], i), g(&res[r1], i)); ab += a * b; aa += a * a; bb += b * b; }
            let c = ab / (aa * bb).sqrt(); mean += c / n as f64; if !(c >= worst) { worst = c; }
        }
        println!("   agreement old v {what} over {n} picture tokens: mean {mean:.6}, worst {worst:.6}");
        }
        vis.plain.set(false); vis.plain_tab.set(false);
        if std::env::var("CHECK").is_ok() { vis.check.set(true); vis.encode_images(&im, &tc, mmax, skp.ptr, &s)?; vis.check.set(false); }
        *vis.times.borrow_mut() = Some(HashMap::new());
        vis.encode_images(&im, &tc, mmax, skp.ptr, &s)?;
        let mut l: Vec<_> = vis.times.borrow_mut().take().unwrap().into_iter().collect();
        l.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("   new, per kernel (ms): {}", l.iter().map(|(k, t)| format!("{k} {:.1}", t / 1e3)).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}
