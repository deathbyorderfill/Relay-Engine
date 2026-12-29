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
    "nv_vit_attn", "nv_add_inplace", "nv_swiglu", "nv_gelu_tanh", "nv_patch_unfold_2x2",
];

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
        })
    }

    fn l(&self, name: &str, g: (u32, u32), b: u32, s: &Stream, a: &mut [*mut std::ffi::c_void]) -> R<()> {
        unsafe { self.f[name].launch((g.0, g.1, 1), (b, 1, 1), 0, s.s, a)?; }
        Ok(())
    }

    /// Chunked BF16 Tensor Core linear projection (`tc.dense` in slices of <= chunk_m rows so `skp` never overflows!).
    fn linear(&self, tc: &Tc, w: u64, x: u64, y: u64, n: usize, k: usize, m: usize, chunk_m: usize, skp: u64, s: &Stream) -> R<()> {
        let mut r0 = 0usize;
        while r0 < m {
            let mc = (m - r0).min(chunk_m);
            let xp = x + (r0 * k * 2) as u64;
            let yp = y + (r0 * n * 2) as u64;
            tc.dense(crate::tc::BF16, w, 0, 1.0, xp, k, yp, n | crate::tc::BF16_OUT, n, k, mc, 4 * chunk_m, skp, s)?;
            r0 += mc;
        }
        Ok(())
    }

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

            let tot_vd = (np * VD) as u64;
            let tot_vm = (np * VM) as u64;
            let g_vd = ((tot_vd + 255) / 256) as u32;
            let g_vm = ((tot_vm + 255) / 256) as u32;

            for lay in &self.layers {
                self.l("nv_rmsnorm", (np as u32, 1), 256, s, &mut args![d_x.ptr, lay.att_norm, d_h.ptr, vd_i, eps])?;
                self.linear(tc, lay.wq, d_h.ptr, d_q.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.linear(tc, lay.wk, d_h.ptr, d_k.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.linear(tc, lay.wv, d_h.ptr, d_v.ptr, VD, VD, np, chunk_m, skp, s)?;
                self.l("nv_rope_2d", (np as u32, 16), 64, s, &mut args![d_q.ptr, d_k.ptr, wp_i, theta])?;
                self.l("nv_vit_attn", (((np + 7) / 8) as u32, 16), 256, s, &mut args![d_q.ptr, d_k.ptr, d_v.ptr, d_o.ptr, np_i])?;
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
