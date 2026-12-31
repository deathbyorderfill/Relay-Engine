// Pixtral / Mistral-5 Vision Encoder CUDA kernels for NemoChonk-Nano-95B (VD=2048, VH=16, VHD=128, VM=6144, PATCH=14, MERGE=2, D=3072).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "pdl.h"
#include "fp4_tile.h"

typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)

static constexpr int VD    = 2048;
static constexpr int VH    = 16;
static constexpr int VHD   = 128;
static constexpr int PATCH = 14;
static constexpr int PK    = 3 * PATCH * PATCH; // 588

__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

// 1. Pack [3, H, W] normalized FP32 image into [hp * wp, 588] BF16 patches (row = py*wp + px, elem = c*196 + dy*14 + dx).
// grid (hp * wp, 1), block 256.
extern "C" __global__ void nv_im2patch(const float* __restrict__ img, bf16* __restrict__ patches, int hp, int wp) {
    PDL_ENTRY
    const int p = blockIdx.x;
    const int py = p / wp, px = p % wp;
    const int H = hp * PATCH, W = wp * PATCH;
    bf16* dst = patches + (size_t)p * PK;
    for (int i = threadIdx.x; i < PK; i += blockDim.x) {
        const int c = i / 196;
        const int rem = i - c * 196;
        const int dy = rem / PATCH;
        const int dx = rem - dy * PATCH;
        const int y = py * PATCH + dy;
        const int x = px * PATCH + dx;
        dst[i] = F2B(img[((size_t)c * H + y) * W + x]);
    }
}

// 2. Patch Conv GEMM: patches [N_p, 588] bf16 @ W [2048, 588]^T bf16 -> Out [N_p, 2048] bf16.
// grid (2048/8 = 256, ceil(N_p/8)), block 256 (8 warps = 8 output channels, up to 8 patches per weight load).
extern "C" __global__ void __launch_bounds__(256) nv_patch_conv(
    const bf16* __restrict__ W, const bf16* __restrict__ P, bf16* __restrict__ Out, int Np
) {
    PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (n >= VD || r0 >= Np) return;
    const int nb = (r0 + 8 <= Np) ? 8 : (Np - r0);
    const bf16* w = W + (size_t)n * PK;
    const bf16* p0 = P + (size_t)r0 * PK;
    const bf16* p1 = nb > 1 ? p0 + PK : p0;
    const bf16* p2 = nb > 2 ? p0 + 2 * PK : p0;
    const bf16* p3 = nb > 3 ? p0 + 3 * PK : p0;
    const bf16* p4 = nb > 4 ? p0 + 4 * PK : p0;
    const bf16* p5 = nb > 5 ? p0 + 5 * PK : p0;
    const bf16* p6 = nb > 6 ? p0 + 6 * PK : p0;
    const bf16* p7 = nb > 7 ? p0 + 7 * PK : p0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int k = lane; k < PK; k += 32) {
        const float wk = B2F(w[k]);
        a0 = fmaf(wk, B2F(p0[k]), a0);
        if (nb > 1) a1 = fmaf(wk, B2F(p1[k]), a1);
        if (nb > 2) a2 = fmaf(wk, B2F(p2[k]), a2);
        if (nb > 3) a3 = fmaf(wk, B2F(p3[k]), a3);
        if (nb > 4) a4 = fmaf(wk, B2F(p4[k]), a4);
        if (nb > 5) a5 = fmaf(wk, B2F(p5[k]), a5);
        if (nb > 6) a6 = fmaf(wk, B2F(p6[k]), a6);
        if (nb > 7) a7 = fmaf(wk, B2F(p7[k]), a7);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        if (nb > 1) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        if (nb > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        if (nb > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        if (nb > 4) a4 += __shfl_xor_sync(0xffffffffu, a4, o);
        if (nb > 5) a5 += __shfl_xor_sync(0xffffffffu, a5, o);
        if (nb > 6) a6 += __shfl_xor_sync(0xffffffffu, a6, o);
        if (nb > 7) a7 += __shfl_xor_sync(0xffffffffu, a7, o);
    }
    if (lane == 0) {
        Out[(size_t)r0 * VD + n] = F2B(a0);
        if (nb > 1) Out[(size_t)(r0 + 1) * VD + n] = F2B(a1);
        if (nb > 2) Out[(size_t)(r0 + 2) * VD + n] = F2B(a2);
        if (nb > 3) Out[(size_t)(r0 + 3) * VD + n] = F2B(a3);
        if (nb > 4) Out[(size_t)(r0 + 4) * VD + n] = F2B(a4);
        if (nb > 5) Out[(size_t)(r0 + 5) * VD + n] = F2B(a5);
        if (nb > 6) Out[(size_t)(r0 + 6) * VD + n] = F2B(a6);
        if (nb > 7) Out[(size_t)(r0 + 7) * VD + n] = F2B(a7);
    }
}

// 3. RMSNorm: Y[row] = bf16(X[row] * rsqrt(mean(X^2) + eps) * W). grid (N, 1), block 256.
extern "C" __global__ void nv_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int D, float eps) {
    PDL_ENTRY
    __shared__ float wpart[8];
    const bf16* x = X + (size_t)blockIdx.x * D;
    bf16* y = Y + (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = B2F(x[i]); s += v * v; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) wpart[threadIdx.x >> 5] = s;
    __syncthreads();
    float tot = 0.f;
    for (int q = 0; q < 8; q++) tot += wpart[q];
    const float rs = rsqrtf(tot / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = F2B(B2F(x[i]) * rs * B2F(W[i]));
}

// 4. Exact Mistral native axial 2D complex-interleaved RoPE on Q and K ([Np, 16, 128] bf16).
// Matches mistral_inference/rope.py: precompute_freqs_cis_2d(dim=128, theta=10000.0).
// grid (Np, 16), block 64 (1 thread per complex pair k = 0..63).
extern "C" __global__ void nv_rope_2d(bf16* __restrict__ Q, bf16* __restrict__ K, int wp, float theta) {
    PDL_ENTRY
    const int p = blockIdx.x, h = blockIdx.y, k = threadIdx.x;
    const int py = p / wp, px = p % wp;
    float angle;
    if (k < 32) {
        angle = (float)py * powf(theta, -(float)(4 * k) / 128.0f);
    } else {
        angle = (float)px * powf(theta, -(float)(4 * (k - 32) + 2) / 128.0f);
    }
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    const size_t off = (size_t)p * VD + h * VHD + 2 * k;
    {
        const float q0 = B2F(Q[off]), q1 = B2F(Q[off + 1]);
        Q[off]     = F2B(q0 * cs - q1 * sn);
        Q[off + 1] = F2B(q0 * sn + q1 * cs);
    }
    {
        const float k0 = B2F(K[off]), k1 = B2F(K[off + 1]);
        K[off]     = F2B(k0 * cs - k1 * sn);
        K[off + 1] = F2B(k0 * sn + k1 * cs);
    }
}

// 5. Bidirectional Online-Softmax FlashAttention for Pixtral ViT (H=16, HD=128, scale=1/sqrt(128)).
// Zero O(N^2) buffer: handles up to 1540x1540 (N_p = 12,100) cleanly in 16 KB smem!
// grid (ceil(Np / 8), 16), block 256 (8 warps = 8 query patches; 32 lanes x 4 dims = 128).
extern "C" __global__ void __launch_bounds__(256) nv_vit_attn(
    const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V, bf16* __restrict__ O, int Np
) {
    PDL_ENTRY
    __shared__ bf16 sk[32][128];
    __shared__ bf16 sv[32][128];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.y;
    const int qi = blockIdx.x * 8 + warp;
    const int d0 = lane * 4;

    float q[4] = {0.f, 0.f, 0.f, 0.f};
    if (qi < Np) {
        const bf16* qp = Q + (size_t)qi * VD + h * VHD + d0;
        const uint2 qv = *reinterpret_cast<const uint2*>(qp);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
        q[0] = f0.x; q[1] = f0.y; q[2] = f1.x; q[3] = f1.y;
    }
    float o[4] = {0.f, 0.f, 0.f, 0.f};
    float mi = -INFINITY, li = 0.f;
    const float scale = 0.08838834764831845f; // 1/sqrt(128)

    // Each thread loads 16 bf16s (2 x uint4) per tile: 256 * 16 = 4096 = 32 * 128!
    const int ld_row = tid >> 3;        // 0..31
    const int ld_col = (tid & 7) * 16;  // 0, 16, ..., 112
    for (int k0 = 0; k0 < Np; k0 += 32) {
        const int ki = k0 + ld_row;
        if (ki < Np) {
            const bf16* kp = K + (size_t)ki * VD + h * VHD + ld_col;
            const bf16* vp = V + (size_t)ki * VD + h * VHD + ld_col;
            *reinterpret_cast<uint4*>(&sk[ld_row][ld_col])     = *reinterpret_cast<const uint4*>(kp);
            *reinterpret_cast<uint4*>(&sk[ld_row][ld_col + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
            *reinterpret_cast<uint4*>(&sv[ld_row][ld_col])     = *reinterpret_cast<const uint4*>(vp);
            *reinterpret_cast<uint4*>(&sv[ld_row][ld_col + 8]) = *reinterpret_cast<const uint4*>(vp + 8);
        }
        __syncthreads();
        if (qi < Np) {
            const int lim = (k0 + 32 <= Np) ? 32 : (Np - k0);
            for (int j = 0; j < lim; j++) {
                const uint2 kv = *reinterpret_cast<const uint2*>(&sk[j][d0]);
                const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
                const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
                float d = q[0] * kf0.x + q[1] * kf0.y + q[2] * kf1.x + q[3] * kf1.y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
                const float sc = d * scale;
                const float m_new = fmaxf(mi, sc);
                const float alpha = (mi == -INFINITY) ? 0.f : expf(mi - m_new);
                const float p = expf(sc - m_new);
                li = li * alpha + p;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sv[j][d0]);
                const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
                const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
                o[0] = fmaf(o[0], alpha, p * vf0.x);
                o[1] = fmaf(o[1], alpha, p * vf0.y);
                o[2] = fmaf(o[2], alpha, p * vf1.x);
                o[3] = fmaf(o[3], alpha, p * vf1.y);
                mi = m_new;
            }
        }
        __syncthreads();
    }
    if (qi < Np) {
        const float inv = (li > 0.f) ? (1.0f / li) : 0.f;
        bf16* op = O + (size_t)qi * VD + h * VHD + d0;
        op[0] = F2B(o[0] * inv);
        op[1] = F2B(o[1] * inv);
        op[2] = F2B(o[2] * inv);
        op[3] = F2B(o[3] * inv);
    }
}

// 5b. The same attention on the bf16 matrix units. A block takes one head and 128 query patches (16 per warp) and walks over all
// patches 64 keys at a time: logits, running softmax maximum, bf16 weights, then the product with the values. The next 64 keys and
// values travel to shared memory while the current ones are worked on.
// nv_rope_tab: the 2D rotary turn from tables of (cos, sin): ty [hp][32], tx [wp][32].   grid (Np, 1), block 256
extern "C" __global__ void nv_rope_tab(bf16* __restrict__ Q, bf16* __restrict__ K, const float2* __restrict__ ty, const float2* __restrict__ tx, int wp) {
    PDL_ENTRY
    const int p = blockIdx.x, py = p / wp, px = p % wp;
    for (int i = threadIdx.x; i < VD / 2; i += 256) {
        const int k = i & 63;
        const float2 r = k < 32 ? ty[py * 32 + k] : tx[px * 32 + k - 32];
        const size_t off = (size_t)p * VD + 2 * i;
        __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(Q + off); __nv_bfloat162* y = reinterpret_cast<__nv_bfloat162*>(K + off);
        const float2 a = __bfloat1622float2(*q), b = __bfloat1622float2(*y);
        *q = __floats2bfloat162_rn(a.x * r.x - a.y * r.y, a.x * r.y + a.y * r.x);
        *y = __floats2bfloat162_rn(b.x * r.x - b.y * r.y, b.x * r.y + b.y * r.x);
    }
}
// nv_vt: values [Np][16][128] -> [16][128][Npad], keys past Np are zero.   grid (Npad / 64, 16), block 256
extern "C" __global__ void nv_vt(const bf16* __restrict__ V, bf16* __restrict__ T, int Np, int Npad) {
    PDL_ENTRY
    __shared__ __align__(16) bf16 s[64][128 + 2];
    const int k0 = blockIdx.x * 64, h = blockIdx.y, tid = threadIdx.x;
    for (int i = tid; i < 64 * 32; i += 256) {         // 8 bytes each
        const int r = i >> 5, c = (i & 31) * 4;
        uint2 v = make_uint2(0, 0);
        if (k0 + r < Np) v = *reinterpret_cast<const uint2*>(V + (size_t)(k0 + r) * VD + h * VHD + c);
        reinterpret_cast<uint32_t*>(&s[r][c])[0] = v.x; reinterpret_cast<uint32_t*>(&s[r][c])[1] = v.y;
    }
    __syncthreads();
    for (int i = tid; i < 128 * 16; i += 256) {        // four keys of one dim
        const int d = i >> 4, c = (i & 15) * 4;
        __nv_bfloat162 o[2] = {__halves2bfloat162(s[c][d], s[c + 1][d]), __halves2bfloat162(s[c + 2][d], s[c + 3][d])};
        *reinterpret_cast<uint2*>(T + ((size_t)h * 128 + d) * Npad + k0 + c) = make_uint2(*reinterpret_cast<uint32_t*>(&o[0]), *reinterpret_cast<uint32_t*>(&o[1]));
    }
}
constexpr int VA_K = 272, VA_V = 144, VA_ST = 64 * VA_K + 128 * VA_V, VA_SMEM = 2 * VA_ST;      // = NV_ATTN_SMEM in nemo_vision.rs
__device__ __forceinline__ uint32_t va_l(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t va_p(float a, float b) { const __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&v); }
// grid (ceil(Np / 128), 16), block 256, dynamic shared memory VA_SMEM
extern "C" __global__ void __launch_bounds__(256) nv_attn(const bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ T, bf16* __restrict__ O, int Np, int Npad) {
    PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, h = blockIdx.y;
    const int q0 = blockIdx.x * 128, nt = Npad >> 6;
    uint32_t qa[8][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = q0 + warp * 16 + g + 8 * hh;
        const bf16* qp = Q + (size_t)min(r, Np - 1) * VD + h * VHD + 2 * t;
#pragma unroll
        for (int st = 0; st < 8; st++) { qa[st][hh] = va_l(qp + st * 16); qa[st][2 + hh] = va_l(qp + st * 16 + 8); }
    }
    auto load = [&](int n) {
        uint8_t* ks = sm + (n & 1) * VA_ST; uint8_t* vs = ks + 64 * VA_K; const int k0 = n * 64;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + 256 * j, r = i >> 4, c = i & 15, d = i >> 3, e = i & 7;
            if (k0 + r < Np) cp16(ks + r * VA_K + c * 16, K + (size_t)(k0 + r) * VD + h * VHD + c * 8);
            cp16(vs + d * VA_V + e * 16, T + ((size_t)h * 128 + d) * Npad + k0 + e * 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float out[16][4], mi[2] = {-INFINITY, -INFINITY}, li[2] = {0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 16; c++) out[c][0] = out[c][1] = out[c][2] = out[c][3] = 0.f;
    load(0);
#pragma unroll 1
    for (int n = 0; n < nt; n++) {
        if (n + 1 < nt) { load(n + 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const uint8_t* ks = sm + (n & 1) * VA_ST; const uint8_t* vs = ks + 64 * VA_K; const int k0 = n * 64;
        float l[8][4];
#pragma unroll
        for (int c = 0; c < 8; c++) l[c][0] = l[c][1] = l[c][2] = l[c][3] = 0.f;
#pragma unroll
        for (int st = 0; st < 8; st++)
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const uint8_t* pb = ks + (c * 8 + g) * VA_K + st * 32 + 4 * t;
                mma16(l[c], qa[st][0], qa[st][1], qa[st][2], qa[st][3], va_l(pb), va_l(pb + 16));
            }
        float mn[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int c = 0; c < 8; c++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const bool in = k0 + c * 8 + 2 * t + j < Np;
#pragma unroll
                for (int hh = 0; hh < 2; hh++) { float& x = l[c][2 * hh + j]; x = in ? x * 0.08838834764831845f : -INFINITY; mn[hh] = fmaxf(mn[hh], x); }
            }
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) mn[hh] = fmaxf(mn[hh], __shfl_xor_sync(0xffffffffu, mn[hh], o));
            const float m = fmaxf(mi[hh], mn[hh]), al = n == 0 ? 0.f : expf(mi[hh] - m);
            mi[hh] = m;
            float su = 0.f;
#pragma unroll
            for (int c = 0; c < 8; c++)
#pragma unroll
                for (int j = 0; j < 2; j++) { float& x = l[c][2 * hh + j]; x = expf(x - m); su += x; }
            li[hh] = li[hh] * al + su;
#pragma unroll
            for (int c = 0; c < 16; c++) { out[c][2 * hh] *= al; out[c][2 * hh + 1] *= al; }
        }
#pragma unroll
        for (int st = 0; st < 4; st++) {
            const uint32_t a0 = va_p(l[2 * st][0], l[2 * st][1]), a1 = va_p(l[2 * st][2], l[2 * st][3]);
            const uint32_t a2 = va_p(l[2 * st + 1][0], l[2 * st + 1][1]), a3 = va_p(l[2 * st + 1][2], l[2 * st + 1][3]);
#pragma unroll
            for (int c = 0; c < 16; c++) {
                const uint8_t* pb = vs + (c * 8 + g) * VA_V + st * 32 + 4 * t;
                mma16(out[c], a0, a1, a2, a3, va_l(pb), va_l(pb + 16));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) li[hh] += __shfl_xor_sync(0xffffffffu, li[hh], o);
        const float inv = 1.0f / li[hh];
#pragma unroll
        for (int c = 0; c < 16; c++) *reinterpret_cast<uint32_t*>(sm + (warp * 16 + g + 8 * hh) * VA_K + (c * 8 + 2 * t) * 2) = va_p(out[c][2 * hh] * inv, out[c][2 * hh + 1] * inv);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = tid + 256 * j, r = i >> 4, c = i & 15;
        if (q0 + r < Np) *reinterpret_cast<uint4*>(O + (size_t)(q0 + r) * VD + h * VHD + c * 8) = *reinterpret_cast<const uint4*>(sm + r * VA_K + c * 16);
    }
}

// 6. Elementwise helpers: residual add, SwiGLU, GELU(tanh), and exact 2x2 F.unfold patch merger!
extern "C" __global__ void nv_add_inplace(bf16* __restrict__ X, const bf16* __restrict__ Y, size_t n) {
    PDL_ENTRY
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = F2B(B2F(X[i]) + B2F(Y[i]));
}

extern "C" __global__ void nv_swiglu(bf16* __restrict__ G, const bf16* __restrict__ U, size_t n) {
    PDL_ENTRY
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) G[i] = F2B(siluf(B2F(G[i])) * B2F(U[i]));
}

extern "C" __global__ void nv_gelu_tanh(bf16* __restrict__ X, size_t n) {
    PDL_ENTRY
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = B2F(X[i]);
        const float y = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        X[i] = F2B(y);
    }
}

// Exact Mistral3PatchMerger / torch.nn.functional.unfold(kernel_size=2, stride=2) layout:
// Out[by*wm + bx, c*4 + dy*2 + dx] = X[(2*by + dy)*wp + (2*bx + dx), c].
// grid (hm * wm, 1), block 256.
extern "C" __global__ void nv_patch_unfold_2x2(const bf16* __restrict__ X, bf16* __restrict__ Out, int hp, int wp) {
    PDL_ENTRY
    const int wm = wp >> 1;
    const int m = blockIdx.x;
    const int by = m / wm, bx = m % wm;
    const bf16* x00 = X + ((size_t)(2 * by + 0) * wp + (2 * bx + 0)) * VD;
    const bf16* x01 = X + ((size_t)(2 * by + 0) * wp + (2 * bx + 1)) * VD;
    const bf16* x10 = X + ((size_t)(2 * by + 1) * wp + (2 * bx + 0)) * VD;
    const bf16* x11 = X + ((size_t)(2 * by + 1) * wp + (2 * bx + 1)) * VD;
    bf16* dst = Out + (size_t)m * (VD * 4);
    for (int c = threadIdx.x; c < VD; c += blockDim.x) {
        dst[c * 4 + 0] = x00[c];
        dst[c * 4 + 1] = x01[c];
        dst[c * 4 + 2] = x10[c];
        dst[c * 4 + 3] = x11[c];
    }
}
