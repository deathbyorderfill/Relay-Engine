// NemoChonk Flash 422B-A24B (Mistral 5 Flash Preview) NVFP2+NVFP4+FP8 CUDA kernels for Relay-Engine.
// High-occupancy zero-smem H16-NVFP2-Dual-G64 routed experts, Flash GDP (40h, lower_bound=-20.0, snapshots),
// Flash logit-space adaptive router, 32-head MQA + 8-head DSA indexer, batched FP8-G64 LM head + MTP support.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include "pdl.h"

typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)

static constexpr int FD     = 5632;
static constexpr int FD3    = 16896;
static constexpr int FVOCAB = 262144;
static constexpr int FGDP_H = 40;
static constexpr int FGDP_Q = 5120;
static constexpr int FGDP_K = 15360;
static constexpr int FGDP_V = 7680;
static constexpr int FGDP_G = 2560;
static constexpr int FGDP_C = 28160;
static constexpr int FGDP_U = 30720;
static constexpr int FGDP_AB= 160;
static constexpr int FMOE_L = 1536;
static constexpr int FMOE_H = 7168;

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float block_sum_det(float v, float* wpart) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) wpart[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int q = 0; q < (int)(blockDim.x >> 5); q++) t += wpart[q];
    __syncthreads();
    return t;
}

__device__ __forceinline__ float serial_sum(const float* p, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += p[i];
    return s;
}

// ---------------------------------------------------------------- 1. FP8-G64 Embedding (staged rows -> 3 wide streams or single D)
// emb_fp8 [m][5632] u8, emb_sc [m][88] bf16 -> if dst_stride == 16896 writes all 3 streams; else writes 1 stream [m][dst_stride].
// grid m, block 256.
extern "C" __global__ void nf_embed_fp8_rows(const uint8_t* __restrict__ emb_fp8, const bf16* __restrict__ emb_sc,
                                             bf16* __restrict__ dst, int dst_stride) { PDL_ENTRY
    const size_t row = blockIdx.x;
    const uint8_t* ep = emb_fp8 + row * FD;
    const bf16* sp = emb_sc + row * (FD / 64);
    bf16* r = dst + row * dst_stride;
    if (dst_stride == FD3) {
        for (int i = threadIdx.x; i < FD; i += blockDim.x) {
            const bf16 bv = F2B(fp8_e4m3_to_f32(ep[i]) * B2F(sp[i >> 6]));
            r[i] = bv; r[FD + i] = bv; r[2 * FD + i] = bv;
        }
    } else {
        for (int i = threadIdx.x; i < FD; i += blockDim.x) {
            r[i] = F2B(fp8_e4m3_to_f32(ep[i]) * B2F(sp[i >> 6]));
        }
    }
}

// ---------------------------------------------------------------- 2. RMSNorm, Wide-Residual Read / Write, Add, Cat, Act, LayerNorm
extern "C" __global__ void nf_norm(const bf16* __restrict__ X, int ldx, int n, const bf16* __restrict__ W,
                                   bf16* __restrict__ Y, int ldy, float eps) { PDL_ENTRY
    __shared__ float part[32];
    const bf16* x = X + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = B2F(x[i]); s += v * v; }
    const float rs = 1.0f / sqrtf(block_sum_det(s, part) / (float)n + eps);
    bf16* y = Y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = F2B(B2F(x[i]) * rs * B2F(W[i]));
}

extern "C" __global__ void nf_read(const bf16* __restrict__ R, float a0, float a1, float a2,
                                   const bf16* __restrict__ W, bf16* __restrict__ Y, int ldy) { PDL_ENTRY
    __shared__ float part[32];
    const bf16* r = R + (size_t)blockIdx.x * FD3;
    float mx[22]; float s = 0.f; int c = 0;
    for (int i = threadIdx.x; i < FD; i += blockDim.x, c++) {
        float v = a0 * B2F(r[i]) + a1 * B2F(r[FD + i]) + a2 * B2F(r[2 * FD + i]);
        v = B2F(F2B(v)); mx[c] = v; s += v * v;
    }
    const float rs = 1.0f / sqrtf(block_sum_det(s, part) / (float)FD + 1e-5f);
    bf16* y = Y + (size_t)blockIdx.x * ldy; c = 0;
    for (int i = threadIdx.x; i < FD; i += blockDim.x, c++) y[i] = F2B(mx[c] * rs * B2F(W[i]));
}

extern "C" __global__ void nf_write(bf16* __restrict__ R, const bf16* __restrict__ U, int ldu,
                                    const bf16* __restrict__ U2, int ldu2,
                                    float w0, float w1, float w2, float r0, float r1, float r2) { PDL_ENTRY
    bf16* r = R + (size_t)blockIdx.x * FD3;
    const bf16* u = U + (size_t)blockIdx.x * ldu;
    const bf16* u2 = U2 ? U2 + (size_t)blockIdx.x * ldu2 : nullptr;
    for (int i = threadIdx.x; i < FD; i += blockDim.x) {
        float v = B2F(u[i]); if (u2) v += B2F(u2[i]);
        r[i]          = F2B(v * w0 + B2F(r[i])          * r0);
        r[FD + i]     = F2B(v * w1 + B2F(r[FD + i])     * r1);
        r[2 * FD + i] = F2B(v * w2 + B2F(r[2 * FD + i]) * r2);
    }
}

extern "C" __global__ void nf_add(const bf16* __restrict__ A, int lda, const bf16* __restrict__ B, int ldb,
                                  bf16* __restrict__ Y, int ldy, int n) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) Y[r * ldy + i] = F2B(B2F(A[r * lda + i]) + B2F(B[r * ldb + i]));
}

extern "C" __global__ void nf_cat(const bf16* __restrict__ A, int lda, int na, const bf16* __restrict__ B, int ldb, int nb, bf16* __restrict__ Y) { PDL_ENTRY
    const size_t r = blockIdx.x;
    bf16* y = Y + r * (na + nb);
    for (int i = threadIdx.x; i < na; i += blockDim.x) y[i] = A[r * lda + i];
    for (int i = threadIdx.x; i < nb; i += blockDim.x) y[na + i] = B[r * ldb + i];
}

extern "C" __global__ void nf_act(bf16* __restrict__ X, int ldx, int n) { PDL_ENTRY
    bf16* x = X + (size_t)blockIdx.x * ldx;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float c = fmaxf(0.f, 16.0f * tanhf(B2F(x[i]) * 0.0625f));
        x[i] = F2B(c * c);
    }
}

extern "C" __global__ void nf_layernorm(const bf16* __restrict__ X, int ldx, int n,
                                        const bf16* __restrict__ W, const bf16* __restrict__ Bv,
                                        bf16* __restrict__ Y, int ldy) { PDL_ENTRY
    __shared__ float part[32];
    const bf16* x = X + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += B2F(x[i]);
    const float mu = block_sum_det(s, part) / (float)n;
    s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = B2F(x[i]) - mu; s += d * d; }
    const float rs = 1.0f / sqrtf(block_sum_det(s, part) / (float)n + 1e-6f);
    bf16* y = Y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = F2B((B2F(x[i]) - mu) * rs * B2F(W[i]) + B2F(Bv[i]));
}

// ---------------------------------------------------------------- 3. Generic BF16 GEMM (small BF16 projections, 8 rows per weight load!)
// grid (ceil(N/8), ceil(M/8)), block 256
extern "C" __global__ void __launch_bounds__(256) nf_gemm_bf16(const bf16* __restrict__ W, const bf16* __restrict__ X, int ldx,
                                                               void* __restrict__ Y, int ldy, int N, int K, int M) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (n >= N || r0 >= M) return;
    const int nb = (r0 + 8 <= M) ? 8 : (M - r0);
    const bf16* w = W + (size_t)n * K;
    const bf16* x0 = X + (size_t)r0 * ldx;
    const bf16* x1 = nb > 1 ? x0 + ldx : x0;
    const bf16* x2 = nb > 2 ? x0 + 2 * ldx : x0;
    const bf16* x3 = nb > 3 ? x0 + 3 * ldx : x0;
    const bf16* x4 = nb > 4 ? x0 + 4 * ldx : x0;
    const bf16* x5 = nb > 5 ? x0 + 5 * ldx : x0;
    const bf16* x6 = nb > 6 ? x0 + 6 * ldx : x0;
    const bf16* x7 = nb > 7 ? x0 + 7 * ldx : x0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int i = lane * 8; i + 7 < K; i += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w + i);
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[j]));
            wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
        }
        auto dot8 = [&](const bf16* xp) {
            const uint4 xv = *reinterpret_cast<const uint4*>(xp);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            float d = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[j]));
                d = fmaf(wf[2 * j], xf.x, d);
                d = fmaf(wf[2 * j + 1], xf.y, d);
            }
            return d;
        };
        a0 += dot8(x0 + i);
        if (nb > 1) a1 += dot8(x1 + i);
        if (nb > 2) a2 += dot8(x2 + i);
        if (nb > 3) a3 += dot8(x3 + i);
        if (nb > 4) a4 += dot8(x4 + i);
        if (nb > 5) a5 += dot8(x5 + i);
        if (nb > 6) a6 += dot8(x6 + i);
        if (nb > 7) a7 += dot8(x7 + i);
    }
    for (int k = (K & ~7) + lane; k < K; k += 32) {
        const float wk = B2F(w[k]);
        a0 = fmaf(wk, B2F(x0[k]), a0);
        if (nb > 1) a1 = fmaf(wk, B2F(x1[k]), a1);
        if (nb > 2) a2 = fmaf(wk, B2F(x2[k]), a2);
        if (nb > 3) a3 = fmaf(wk, B2F(x3[k]), a3);
        if (nb > 4) a4 = fmaf(wk, B2F(x4[k]), a4);
        if (nb > 5) a5 = fmaf(wk, B2F(x5[k]), a5);
        if (nb > 6) a6 = fmaf(wk, B2F(x6[k]), a6);
        if (nb > 7) a7 = fmaf(wk, B2F(x7[k]), a7);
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
        auto store = [&](int r, float v) {
            if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)r * (-ldy) + n] = F2B(v);
            else reinterpret_cast<float*>(Y)[(size_t)r * ldy + n] = v;
        };
        store(r0, a0);
        if (nb > 1) store(r0 + 1, a1);
        if (nb > 2) store(r0 + 2, a2);
        if (nb > 3) store(r0 + 3, a3);
        if (nb > 4) store(r0 + 4, a4);
        if (nb > 5) store(r0 + 5, a5);
        if (nb > 6) store(r0 + 6, a6);
        if (nb > 7) store(r0 + 7, a7);
    }
}

// ---------------------------------------------------------------- 4. Exact H_16 Walsh-Hadamard Transform along K
extern "C" __global__ void nf_h16(const bf16* __restrict__ X, bf16* __restrict__ Y, int K, int rows) { PDL_ENTRY
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= rows || col >= K) return;
    float v = B2F(X[(size_t)row * K + col]);
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, mask, 16);
        v = (threadIdx.x & mask) ? (o - v) : (v + o);
    }
    Y[(size_t)row * K + col] = F2B(v * 0.25f);
}

// ---------------------------------------------------------------- 5. Flash Logit-Space Adaptive MoE Router + Grouper
extern "C" __global__ void nf_route_logit(const float* __restrict__ L, const float* __restrict__ bias,
                                          int* __restrict__ ids, float* __restrict__ wts,
                                          int topk_cap, int min_k, float mass_cut, float min_rel) { PDL_ENTRY
    __shared__ float key[512];
    __shared__ float sc[512];
    const float lg = L[(size_t)blockIdx.x * 512 + threadIdx.x];
    sc[threadIdx.x] = sigmoidf(lg);
    key[threadIdx.x] = lg + bias[threadIdx.x];
    __syncthreads();
    if (threadIdx.x != 0) return;
    int id[10]; float sv[10]; float tot10 = 0.f;
    for (int k = 0; k < 10; k++) {
        int best = 0; float bk = -INFINITY;
        for (int e = 0; e < 512; e++) if (key[e] > bk) { bk = key[e]; best = e; }
        id[k] = best; sv[k] = sc[best]; key[best] = -INFINITY; tot10 += sv[k];
    }
    int keep = topk_cap < 10 ? topk_cap : 10;
    if (keep < 1) keep = 1;
    if (mass_cut < 0.9999f || min_rel > 0.f) {
        for (int i = 0; i < 10; i++) {
            for (int j = i + 1; j < 10; j++) {
                if (sv[j] > sv[i]) {
                    float ts = sv[i]; sv[i] = sv[j]; sv[j] = ts;
                    int ti = id[i]; id[i] = id[j]; id[j] = ti;
                }
            }
        }
        float cum = 0.f;
        const float top_s = sv[0];
        int k_eff = 0;
        for (int k = 0; k < keep; k++) {
            if (k >= min_k) {
                if (min_rel > 0.f && sv[k] < top_s * min_rel) break;
                if (mass_cut < 0.9999f && cum >= tot10 * mass_cut) break;
            }
            cum += sv[k];
            k_eff = k + 1;
        }
        keep = k_eff;
    }
    float tot = 0.f;
    for (int k = 0; k < keep; k++) tot += sv[k];
    const float inv = (tot > 0.f) ? (3.16f / tot) : 0.f;
    for (int k = 0; k < 10; k++) {
        if (k < keep) {
            ids[(size_t)blockIdx.x * 10 + k] = id[k];
            wts[(size_t)blockIdx.x * 10 + k] = sv[k] * inv;
        } else {
            ids[(size_t)blockIdx.x * 10 + k] = -1;
            wts[(size_t)blockIdx.x * 10 + k] = 0.f;
        }
    }
}

extern "C" __global__ void nf_group(const int* __restrict__ ids, int P, int* __restrict__ ent,
                                    uint32_t* __restrict__ prs, int* __restrict__ nexp) { PDL_ENTRY
    __shared__ int cnt[512];
    __shared__ int off[512];
    const int e = threadIdx.x;
    int c = 0;
    for (int p = 0; p < P; p++) c += (ids[p] == e);
    cnt[e] = c;
    __syncthreads();
    if (e == 0) {
        int pos = 0, ne = 0;
        for (int i = 0; i < 512; i++) {
            off[i] = pos;
            if (cnt[i] > 0) {
                ent[ne * 3 + 0] = i;
                ent[ne * 3 + 1] = pos;
                ent[ne * 3 + 2] = cnt[i];
                ne++;
                pos += cnt[i];
            }
        }
        *nexp = ne;
    }
    __syncthreads();
    if (c > 0) {
        int w = off[e];
        for (int p = 0; p < P; p++) if (ids[p] == e) prs[w++] = (uint32_t)p;
    }
}

// ---------------------------------------------------------------- 6. High-Occupancy Zero-SMEM H16-NVFP2-Dual-G64 Routed Experts
// Streaming on-the-fly decode of 16 2-bit codes from uint32_t + 1 block-64 scale byte -> 0 local spill, 0 smem, max SM occupancy!
__device__ __forceinline__ float dot16_nvfp2(uint32_t w32, float lo, float hi, const bf16* __restrict__ xp) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint32_t u[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[j]));
        const uint32_t c0 = w32 & 3u;
        const uint32_t c1 = (w32 >> 2) & 3u;
        w32 >>= 4;
        const float m0 = (c0 & 1u) ? hi : lo;
        const float m1 = (c1 & 1u) ? hi : lo;
        acc = fmaf((c0 & 2u) ? -m0 : m0, xf.x, acc);
        acc = fmaf((c1 & 2u) ? -m1 : m1, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ void dot16_nvfp2_2row(
    uint32_t wA, float loA, float hiA, uint32_t wB, float loB, float hiB,
    const bf16* __restrict__ xp, float& aA, float& aB
) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint32_t u[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[j]));
        const uint32_t cA0 = wA & 3u, cA1 = (wA >> 2) & 3u; wA >>= 4;
        const float mA0 = (cA0 & 1u) ? hiA : loA;
        const float mA1 = (cA1 & 1u) ? hiA : loA;
        aA = fmaf((cA0 & 2u) ? -mA0 : mA0, xf.x, aA);
        aA = fmaf((cA1 & 2u) ? -mA1 : mA1, xf.y, aA);
        const uint32_t cB0 = wB & 3u, cB1 = (wB >> 2) & 3u; wB >>= 4;
        const float mB0 = (cB0 & 1u) ? hiB : loB;
        const float mB1 = (cB1 & 1u) ? hiB : loB;
        aB = fmaf((cB0 & 2u) ? -mB0 : mB0, xf.x, aB);
        aB = fmaf((cB1 & 2u) ? -mB1 : mB1, xf.y, aB);
    }
}

// Stage 1: W1 [H, 1536] -> A_h16 [P, H] (clamped squared ReLU + FUSED exact H_16!).
// 2 rows/warp = 16 rows/CTA -> 2x fewer CTAs, 2x fewer Z_h16 loads, coalesced stores, ZERO separate nf_h16 launch!
// grid (H/16, max_ne), block 256 (8 warps = 16 output rows). H is a multiple of 64.
extern "C" __global__ void __launch_bounds__(256) nf_exp1_fp2(
    const uint64_t* __restrict__ tab, const int* __restrict__ ent, const uint32_t* __restrict__ prs,
    const int* __restrict__ nexp, const bf16* __restrict__ Z_h16, bf16* __restrict__ A, int H
) { PDL_ENTRY
    __shared__ float sh[8][16];
    const int ei = blockIdx.y;
    if (ei >= *nexp) return;
    const int e = ent[ei * 3 + 0];
    const int st = ent[ei * 3 + 1];
    const int cnt = ent[ei * 3 + 2];

    const uint8_t* W = reinterpret_cast<const uint8_t*>(tab[e * 6 + 0]);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(tab[e * 6 + 1]);
    const float g = __uint_as_float((uint32_t)tab[e * 6 + 2]);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n0 = blockIdx.x * 16;
    const int rA = n0 + warp, rB = n0 + warp + 8;
    if (rA >= H) return;
    const uint8_t* WA = W + (size_t)rA * (FMOE_L / 4);
    const uint8_t* SA = S + (size_t)rA * (FMOE_L / 64);
    const uint8_t* WB = W + (size_t)rB * (FMOE_L / 4);
    const uint8_t* SB = S + (size_t)rB * (FMOE_L / 64);

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int nb = (c0 + 8 <= cnt) ? 8 : (cnt - c0);
        const uint32_t p0 = prs[st + c0];
        const uint32_t p1 = nb > 1 ? prs[st + c0 + 1] : p0;
        const uint32_t p2 = nb > 2 ? prs[st + c0 + 2] : p0;
        const uint32_t p3 = nb > 3 ? prs[st + c0 + 3] : p0;
        const uint32_t p4 = nb > 4 ? prs[st + c0 + 4] : p0;
        const uint32_t p5 = nb > 5 ? prs[st + c0 + 5] : p0;
        const uint32_t p6 = nb > 6 ? prs[st + c0 + 6] : p0;
        const uint32_t p7 = nb > 7 ? prs[st + c0 + 7] : p0;
        const bf16* z0 = Z_h16 + (size_t)(p0 / 10) * FMOE_L;
        const bf16* z1 = Z_h16 + (size_t)(p1 / 10) * FMOE_L;
        const bf16* z2 = Z_h16 + (size_t)(p2 / 10) * FMOE_L;
        const bf16* z3 = Z_h16 + (size_t)(p3 / 10) * FMOE_L;
        const bf16* z4 = Z_h16 + (size_t)(p4 / 10) * FMOE_L;
        const bf16* z5 = Z_h16 + (size_t)(p5 / 10) * FMOE_L;
        const bf16* z6 = Z_h16 + (size_t)(p6 / 10) * FMOE_L;
        const bf16* z7 = Z_h16 + (size_t)(p7 / 10) * FMOE_L;

        float aA0 = 0.f, aA1 = 0.f, aA2 = 0.f, aA3 = 0.f, aA4 = 0.f, aA5 = 0.f, aA6 = 0.f, aA7 = 0.f;
        float aB0 = 0.f, aB1 = 0.f, aB2 = 0.f, aB3 = 0.f, aB4 = 0.f, aB5 = 0.f, aB6 = 0.f, aB7 = 0.f;
#pragma unroll
        for (int it = 0; it < 3; it++) {
            uint32_t wA, wB;
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(wA) : "l"(WA + it * 128 + lane * 4));
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(wB) : "l"(WB + it * 128 + lane * 4));
            const uint8_t sbA = SA[it * 8 + (lane >> 2)];
            const uint8_t sbB = SB[it * 8 + (lane >> 2)];
            if ((sbA | sbB) != 0) {
                const float scA = sbA ? (fp8_e4m3_to_f32(sbA & 0x7Fu) * g) : 0.f;
                const float loA = 0.5f * scA, hiA = (sbA & 0x80u) ? (2.0f * scA) : (1.5f * scA);
                const float scB = sbB ? (fp8_e4m3_to_f32(sbB & 0x7Fu) * g) : 0.f;
                const float loB = 0.5f * scB, hiB = (sbB & 0x80u) ? (2.0f * scB) : (1.5f * scB);
                const int xoff = it * 512 + lane * 16;
                dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z0 + xoff, aA0, aB0);
                if (nb > 1) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z1 + xoff, aA1, aB1);
                if (nb > 2) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z2 + xoff, aA2, aB2);
                if (nb > 3) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z3 + xoff, aA3, aB3);
                if (nb > 4) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z4 + xoff, aA4, aB4);
                if (nb > 5) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z5 + xoff, aA5, aB5);
                if (nb > 6) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z6 + xoff, aA6, aB6);
                if (nb > 7) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, z7 + xoff, aA7, aB7);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            aA0 += __shfl_xor_sync(0xffffffffu, aA0, o); aB0 += __shfl_xor_sync(0xffffffffu, aB0, o);
            if (nb > 1) { aA1 += __shfl_xor_sync(0xffffffffu, aA1, o); aB1 += __shfl_xor_sync(0xffffffffu, aB1, o); }
            if (nb > 2) { aA2 += __shfl_xor_sync(0xffffffffu, aA2, o); aB2 += __shfl_xor_sync(0xffffffffu, aB2, o); }
            if (nb > 3) { aA3 += __shfl_xor_sync(0xffffffffu, aA3, o); aB3 += __shfl_xor_sync(0xffffffffu, aB3, o); }
            if (nb > 4) { aA4 += __shfl_xor_sync(0xffffffffu, aA4, o); aB4 += __shfl_xor_sync(0xffffffffu, aB4, o); }
            if (nb > 5) { aA5 += __shfl_xor_sync(0xffffffffu, aA5, o); aB5 += __shfl_xor_sync(0xffffffffu, aB5, o); }
            if (nb > 6) { aA6 += __shfl_xor_sync(0xffffffffu, aA6, o); aB6 += __shfl_xor_sync(0xffffffffu, aB6, o); }
            if (nb > 7) { aA7 += __shfl_xor_sync(0xffffffffu, aA7, o); aB7 += __shfl_xor_sync(0xffffffffu, aB7, o); }
        }
        if (lane == 0) {
            auto act = [](float a) -> float { float v = fmaxf(0.f, 16.0f * tanhf(a * 0.0625f)); return B2F(F2B(v * v)); };
            sh[0][warp] = act(aA0); sh[0][warp + 8] = act(aB0);
            if (nb > 1) { sh[1][warp] = act(aA1); sh[1][warp + 8] = act(aB1); }
            if (nb > 2) { sh[2][warp] = act(aA2); sh[2][warp + 8] = act(aB2); }
            if (nb > 3) { sh[3][warp] = act(aA3); sh[3][warp + 8] = act(aB3); }
            if (nb > 4) { sh[4][warp] = act(aA4); sh[4][warp + 8] = act(aB4); }
            if (nb > 5) { sh[5][warp] = act(aA5); sh[5][warp + 8] = act(aB5); }
            if (nb > 6) { sh[6][warp] = act(aA6); sh[6][warp + 8] = act(aB6); }
            if (nb > 7) { sh[7][warp] = act(aA7); sh[7][warp + 8] = act(aB7); }
        }
        __syncthreads();
        if (tid < 128) {
            const int k = tid >> 4, c = tid & 15;
            float v = (k < nb) ? sh[k][c] : 0.f;
#pragma unroll
            for (int mask = 1; mask < 16; mask <<= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, v, mask, 16);
                v = (c & mask) ? (o - v) : (v + o);
            }
            if (k < nb) A[(size_t)prs[st + c0 + k] * H + n0 + c] = F2B(v * 0.25f);
        }
        if (c0 + 8 < cnt) __syncthreads();
    }
}

// Stage 2: W2 [1536, H] -> O [P, 1536] fp32. 2 rows/warp = 16 rows/CTA -> 2x fewer CTAs & 2x fewer A_h16 loads!
// grid (96, max_ne), block 256 (8 warps = 16 output rows). H is a multiple of 64.
extern "C" __global__ void __launch_bounds__(256) nf_exp2_fp2(
    const uint64_t* __restrict__ tab, const int* __restrict__ ent, const uint32_t* __restrict__ prs,
    const int* __restrict__ nexp, const bf16* __restrict__ A_h16, float* __restrict__ O, int H
) { PDL_ENTRY
    const int ei = blockIdx.y;
    if (ei >= *nexp) return;
    const int e = ent[ei * 3 + 0];
    const int st = ent[ei * 3 + 1];
    const int cnt = ent[ei * 3 + 2];

    const uint8_t* W = reinterpret_cast<const uint8_t*>(tab[e * 6 + 3]);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(tab[e * 6 + 4]);
    const float g = __uint_as_float((uint32_t)tab[e * 6 + 5]);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rA = blockIdx.x * 16 + warp, rB = rA + 8;
    const uint8_t* WA = W + (size_t)rA * (H >> 2);
    const uint8_t* SA = S + (size_t)rA * (H >> 6);
    const uint8_t* WB = W + (size_t)rB * (H >> 2);
    const uint8_t* SB = S + (size_t)rB * (H >> 6);
    const int nit = (H + 511) >> 9;

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int nb = (c0 + 8 <= cnt) ? 8 : (cnt - c0);
        const uint32_t p0 = prs[st + c0];
        const uint32_t p1 = nb > 1 ? prs[st + c0 + 1] : p0;
        const uint32_t p2 = nb > 2 ? prs[st + c0 + 2] : p0;
        const uint32_t p3 = nb > 3 ? prs[st + c0 + 3] : p0;
        const uint32_t p4 = nb > 4 ? prs[st + c0 + 4] : p0;
        const uint32_t p5 = nb > 5 ? prs[st + c0 + 5] : p0;
        const uint32_t p6 = nb > 6 ? prs[st + c0 + 6] : p0;
        const uint32_t p7 = nb > 7 ? prs[st + c0 + 7] : p0;
        const bf16* a0 = A_h16 + (size_t)p0 * H;
        const bf16* a1 = A_h16 + (size_t)p1 * H;
        const bf16* a2 = A_h16 + (size_t)p2 * H;
        const bf16* a3 = A_h16 + (size_t)p3 * H;
        const bf16* a4 = A_h16 + (size_t)p4 * H;
        const bf16* a5 = A_h16 + (size_t)p5 * H;
        const bf16* a6 = A_h16 + (size_t)p6 * H;
        const bf16* a7 = A_h16 + (size_t)p7 * H;

        float aA0 = 0.f, aA1 = 0.f, aA2 = 0.f, aA3 = 0.f, aA4 = 0.f, aA5 = 0.f, aA6 = 0.f, aA7 = 0.f;
        float aB0 = 0.f, aB1 = 0.f, aB2 = 0.f, aB3 = 0.f, aB4 = 0.f, aB5 = 0.f, aB6 = 0.f, aB7 = 0.f;
#pragma unroll 2
        for (int it = 0; it < nit; it++) {
            const int xoff = it * 512 + lane * 16;
            if (xoff < H) {
                uint32_t wA, wB;
                asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(wA) : "l"(WA + it * 128 + lane * 4));
                asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(wB) : "l"(WB + it * 128 + lane * 4));
                const uint8_t sbA = SA[it * 8 + (lane >> 2)];
                const uint8_t sbB = SB[it * 8 + (lane >> 2)];
                if ((sbA | sbB) != 0) {
                    const float scA = sbA ? (fp8_e4m3_to_f32(sbA & 0x7Fu) * g) : 0.f;
                    const float loA = 0.5f * scA, hiA = (sbA & 0x80u) ? (2.0f * scA) : (1.5f * scA);
                    const float scB = sbB ? (fp8_e4m3_to_f32(sbB & 0x7Fu) * g) : 0.f;
                    const float loB = 0.5f * scB, hiB = (sbB & 0x80u) ? (2.0f * scB) : (1.5f * scB);
                    dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a0 + xoff, aA0, aB0);
                    if (nb > 1) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a1 + xoff, aA1, aB1);
                    if (nb > 2) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a2 + xoff, aA2, aB2);
                    if (nb > 3) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a3 + xoff, aA3, aB3);
                    if (nb > 4) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a4 + xoff, aA4, aB4);
                    if (nb > 5) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a5 + xoff, aA5, aB5);
                    if (nb > 6) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a6 + xoff, aA6, aB6);
                    if (nb > 7) dot16_nvfp2_2row(wA, loA, hiA, wB, loB, hiB, a7 + xoff, aA7, aB7);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            aA0 += __shfl_xor_sync(0xffffffffu, aA0, o); aB0 += __shfl_xor_sync(0xffffffffu, aB0, o);
            if (nb > 1) { aA1 += __shfl_xor_sync(0xffffffffu, aA1, o); aB1 += __shfl_xor_sync(0xffffffffu, aB1, o); }
            if (nb > 2) { aA2 += __shfl_xor_sync(0xffffffffu, aA2, o); aB2 += __shfl_xor_sync(0xffffffffu, aB2, o); }
            if (nb > 3) { aA3 += __shfl_xor_sync(0xffffffffu, aA3, o); aB3 += __shfl_xor_sync(0xffffffffu, aB3, o); }
            if (nb > 4) { aA4 += __shfl_xor_sync(0xffffffffu, aA4, o); aB4 += __shfl_xor_sync(0xffffffffu, aB4, o); }
            if (nb > 5) { aA5 += __shfl_xor_sync(0xffffffffu, aA5, o); aB5 += __shfl_xor_sync(0xffffffffu, aB5, o); }
            if (nb > 6) { aA6 += __shfl_xor_sync(0xffffffffu, aA6, o); aB6 += __shfl_xor_sync(0xffffffffu, aB6, o); }
            if (nb > 7) { aA7 += __shfl_xor_sync(0xffffffffu, aA7, o); aB7 += __shfl_xor_sync(0xffffffffu, aB7, o); }
        }
        if (lane == 0) {
            O[(size_t)p0 * FMOE_L + rA] = aA0; O[(size_t)p0 * FMOE_L + rB] = aB0;
            if (nb > 1) { O[(size_t)p1 * FMOE_L + rA] = aA1; O[(size_t)p1 * FMOE_L + rB] = aB1; }
            if (nb > 2) { O[(size_t)p2 * FMOE_L + rA] = aA2; O[(size_t)p2 * FMOE_L + rB] = aB2; }
            if (nb > 3) { O[(size_t)p3 * FMOE_L + rA] = aA3; O[(size_t)p3 * FMOE_L + rB] = aB3; }
            if (nb > 4) { O[(size_t)p4 * FMOE_L + rA] = aA4; O[(size_t)p4 * FMOE_L + rB] = aB4; }
            if (nb > 5) { O[(size_t)p5 * FMOE_L + rA] = aA5; O[(size_t)p5 * FMOE_L + rB] = aB5; }
            if (nb > 6) { O[(size_t)p6 * FMOE_L + rA] = aA6; O[(size_t)p6 * FMOE_L + rB] = aB6; }
            if (nb > 7) { O[(size_t)p7 * FMOE_L + rA] = aA7; O[(size_t)p7 * FMOE_L + rB] = aB7; }
        }
    }
}

extern "C" __global__ void nf_combine(const float* __restrict__ O, const float* __restrict__ wts, bf16* __restrict__ Y) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < FMOE_L; i += blockDim.x) {
        float v = 0.f;
        for (int k = 0; k < 10; k++) {
            const float w = wts[r * 10 + k];
            if (w != 0.f) v += w * O[(r * 10 + k) * FMOE_L + i];
        }
        Y[r * FMOE_L + i] = F2B(v);
    }
}

// ---------------------------------------------------------------- 7. Flash GDP (40 heads, lower_bound=-20.0, optional snapshots)
__device__ __forceinline__ void load16_bf16(const bf16* __restrict__ p, float out[16]) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(p);
    const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t u[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
    }
}

extern "C" __global__ void nf_gdp_conv(const bf16* __restrict__ U, int ldu, const int* __restrict__ rpos,
                                       const uint64_t* __restrict__ tails,
                                       const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv,
                                       bf16* __restrict__ Yc) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (c >= FGDP_C) return;
    const bf16* wf = c < FGDP_Q ? Wq + (size_t)c * 4
                   : c < (FGDP_Q + FGDP_K) ? Wk + (size_t)(c - FGDP_Q) * 4
                   : Wv + (size_t)(c - FGDP_Q - FGDP_K) * 4;
    const int rp = rpos[row];
    const bf16* tail = reinterpret_cast<const bf16*>(tails[row]);
    float acc = 0.f;
    for (int j = 0; j < 4; j++) {
        const int back = 3 - j;
        const float xv = back <= rp ? B2F(U[(size_t)(row - back) * ldu + c])
                                    : B2F(tail[(size_t)(3 - (back - rp)) * FGDP_C + c]);
        acc += xv * B2F(wf[j]);
    }
    Yc[(size_t)row * FGDP_C + c] = F2B(siluf(acc));
}

// Fused conv + tail update + optional tail snapshot for small-M decode/verify (grid 110, ng; block 256)
extern "C" __global__ void nf_gdp_conv_fused(const bf16* __restrict__ U, int ldu,
                                             const int* __restrict__ gfirst, const int* __restrict__ gcnt,
                                             const uint64_t* __restrict__ tails, const uint64_t* __restrict__ snapt,
                                             const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv,
                                             bf16* __restrict__ Yc) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= FGDP_C) return;
    const bf16* wf = c < FGDP_Q ? Wq + (size_t)c * 4
                   : c < (FGDP_Q + FGDP_K) ? Wk + (size_t)(c - FGDP_Q) * 4
                   : Wv + (size_t)(c - FGDP_Q - FGDP_K) * 4;
    const float w0 = B2F(wf[0]), w1 = B2F(wf[1]), w2 = B2F(wf[2]), w3 = B2F(wf[3]);
    const int r0 = gfirst[blockIdx.y], cnt = gcnt[blockIdx.y];
    bf16* tail = reinterpret_cast<bf16*>(tails[r0]);
    bf16 b0 = tail[c], b1 = tail[FGDP_C + c], b2 = tail[2 * FGDP_C + c];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t;
        const bf16 b3 = U[(size_t)row * ldu + c];
        const float acc = B2F(b0) * w0 + B2F(b1) * w1 + B2F(b2) * w2 + B2F(b3) * w3;
        Yc[(size_t)row * FGDP_C + c] = F2B(siluf(acc));
        b0 = b1; b1 = b2; b2 = b3;
        if (snapt && snapt[row]) {
            bf16* d = reinterpret_cast<bf16*>(snapt[row]);
            d[c] = b0; d[FGDP_C + c] = b1; d[2 * FGDP_C + c] = b2;
        }
    }
    tail[c] = b0; tail[FGDP_C + c] = b1; tail[2 * FGDP_C + c] = b2;
}

extern "C" __global__ void nf_gdp_tail(const bf16* __restrict__ U, int ldu, const int* __restrict__ rpos,
                                       const uint64_t* __restrict__ tails, const int* __restrict__ glast) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= FGDP_C) return;
    const int row = glast[blockIdx.y], cnt = rpos[row] + 1;
    bf16* t = reinterpret_cast<bf16*>(tails[row]);
    const bf16 n0 = U[(size_t)row * ldu + c];
    if (cnt >= 3) { t[c] = U[(size_t)(row - 2) * ldu + c]; t[FGDP_C + c] = U[(size_t)(row - 1) * ldu + c]; }
    else if (cnt == 2) { t[c] = t[2 * FGDP_C + c]; t[FGDP_C + c] = U[(size_t)(row - 1) * ldu + c]; }
    else { t[c] = t[FGDP_C + c]; t[FGDP_C + c] = t[2 * FGDP_C + c]; }
    t[2 * FGDP_C + c] = n0;
}

__device__ __forceinline__ float red8(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    return x;
}
extern "C" __global__ void __launch_bounds__(512) nf_gdp_rec(
    const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
    const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate,
    const uint64_t* __restrict__ snap, bf16* __restrict__ Nn
) { PDL_ENTRY
    __shared__ float part[64];
    __shared__ float red;
    const int h = blockIdx.x, g = blockIdx.y, v = threadIdx.x >> 3, cg = threadIdx.x & 7;
    float* Sg = reinterpret_cast<float*>(gstate[g]) + (size_t)h * 8192 + v * 128 + cg * 16;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = Sg[i];
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t;
        const bf16* y = Yc + (size_t)row * FGDP_C;
        const bf16* kp = y + FGDP_Q + h * 384 + cg * 16;
        const bf16* vp = y + (FGDP_Q + FGDP_K) + h * 192;
        const bf16* ab = AB + (size_t)row * FGDP_AB;
        const float z = B2F(ab[h]) + db;
        const float log_decay = fmaxf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))), -20.0f);
        const float alpha = expf(log_decay);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float k[16]; float nk = 0.f;
            load16_bf16(kp + j * 128, k);
#pragma unroll
            for (int i = 0; i < 16; i++) nk = fmaf(k[i], k[i], nk);
            const float rk = rsqrtf(red8(nk) + 1e-6f);
            float p = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { k[i] *= rk; if (j == 0) s[i] *= alpha; p = fmaf(s[i], k[i], p); }
            const float cf = sigmoidf(B2F(ab[FGDP_H + h * 3 + j])) * (B2F(vp[j * 64 + v]) - red8(p));
#pragma unroll
            for (int i = 0; i < 16; i++) s[i] = fmaf(cf, k[i], s[i]);
        }
        const bf16* qp = y + h * 128 + cg * 16;
        float q[16]; float nq = 0.f;
        load16_bf16(qp, q);
#pragma unroll
        for (int i = 0; i < 16; i++) nq = fmaf(q[i], q[i], nq);
        const float rq = rsqrtf(red8(nq) + 1e-6f);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o = fmaf(s[i], q[i] * rq, o);
        o = B2F(F2B(red8(o) * 0.08838834764831845f));
        const float yy = o * siluf(B2F(U[(size_t)row * ldu + FGDP_C + h * 64 + v]));
        if (cg == 0) part[v] = yy * yy;
        if (snap && snap[row]) {
            float* d = reinterpret_cast<float*>(snap[row]) + (size_t)h * 8192 + v * 128 + cg * 16;
#pragma unroll
            for (int i = 0; i < 16; i++) d[i] = s[i];
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            float su = part[threadIdx.x] + part[threadIdx.x + 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) su += __shfl_xor_sync(0xffffffffu, su, off);
            if (threadIdx.x == 0) red = rsqrtf(su * 0.015625f + 1e-5f);
        }
        __syncthreads();
        if (cg == 0) Nn[(size_t)row * FGDP_G + h * 64 + v] = F2B(yy * red * B2F(onw[h * 64 + v]));
    }
#pragma unroll
    for (int i = 0; i < 16; i++) Sg[i] = s[i];
}

// ---------------------------------------------------------------- 8. Flash Sparse Attention (32 Q heads, 1 KV head, DSA 8 heads)
extern "C" __global__ void nf_put(const bf16* __restrict__ SRC, int ld, int off, int w, const uint64_t* __restrict__ dst) { PDL_ENTRY
    const bf16* s = SRC + (size_t)blockIdx.x * ld + off;
    bf16* d = reinterpret_cast<bf16*>(dst[blockIdx.x]);
    for (int i = threadIdx.x; i < w; i += blockDim.x) d[i] = s[i];
}

extern "C" __global__ void nf_attn(const bf16* __restrict__ Q, int ldq, const uint64_t* __restrict__ kc, const uint64_t* __restrict__ vc,
                                   const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O) { PDL_ENTRY
    __shared__ float qs[256]; __shared__ float lg[2048]; __shared__ float wpart[8]; __shared__ float red[2];
    const int h = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bf16* K = reinterpret_cast<const bf16*>(kc[row]);
    const bf16* V = reinterpret_cast<const bf16*>(vc[row]);
    const int n_all = nk[row];
    const bool use_sel = sel && n_all > 2048;
    const int n = use_sel ? 2048 : n_all;
    const int* sl = sel + (size_t)row * 2048;
    qs[tid] = B2F(Q[(size_t)row * ldq + h * 256 + tid]);
    __syncthreads();
    float q8[8];
#pragma unroll
    for (int j = 0; j < 8; j++) q8[j] = qs[lane * 8 + j];
    float mx = -INFINITY;
    for (int s = warp; s < n; s += 8) {
        const uint4 kv = *reinterpret_cast<const uint4*>(K + (size_t)(use_sel ? sl[s] : s) * 256 + lane * 8);
        const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku[j]));
            d = fmaf(q8[2 * j], kf.x, d);
            d = fmaf(q8[2 * j + 1], kf.y, d);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) { const float ds = d * 0.0625f; lg[s] = ds; mx = fmaxf(mx, ds); }
    }
    if (lane == 0) wpart[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m2 = lane < 8 ? wpart[lane] : -INFINITY;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
        if (lane == 0) red[0] = m2;
    }
    __syncthreads();
    const float mval = red[0];
    float su = 0.f;
    for (int s = tid; s < n; s += 256) { const float p = expf(lg[s] - mval); lg[s] = p; su += p; }
    const float tot = block_sum_det(su, wpart);
    const float inv = 1.0f / tot;
    float acc = 0.f;
    if (!use_sel) {
        int s = 0;
        for (; s + 3 < n; s += 4) {
            acc = fmaf(lg[s],     B2F(V[(size_t)s * 256 + tid]), acc);
            acc = fmaf(lg[s + 1], B2F(V[(size_t)(s + 1) * 256 + tid]), acc);
            acc = fmaf(lg[s + 2], B2F(V[(size_t)(s + 2) * 256 + tid]), acc);
            acc = fmaf(lg[s + 3], B2F(V[(size_t)(s + 3) * 256 + tid]), acc);
        }
        for (; s < n; s++) acc = fmaf(lg[s], B2F(V[(size_t)s * 256 + tid]), acc);
    } else {
        for (int s = 0; s < n; s++) acc = fmaf(lg[s], B2F(V[(size_t)sl[s] * 256 + tid]), acc);
    }
    O[(size_t)row * 8192 + h * 256 + tid] = F2B(acc * inv);
}

// Fast MQA multi-head tiled FlashAttention for prefill (m >= 8): 16 Q heads share ONE K/V DRAM load (16x less KV traffic!).
// grid (2, m), block 256 (8 warps, each warp holds 2 Q heads in registers, streams BK=16 K/V tiles via 8 KB smem).
extern "C" __global__ void __launch_bounds__(256) nf_attn_mqa(
    const bf16* __restrict__ Q, int ldq, const uint64_t* __restrict__ kc, const uint64_t* __restrict__ vc,
    const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O
) { PDL_ENTRY
    __shared__ uint4 sKV[16][32]; // 16 keys/vals x 256 bf16 (32 x uint4) = 8 KB
    const int hbase = blockIdx.x * 16;
    const int row = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h0 = hbase + warp * 2;
    const int h1 = h0 + 1;

    const bf16* K = reinterpret_cast<const bf16*>(kc[row]);
    const bf16* V = reinterpret_cast<const bf16*>(vc[row]);
    const int n_all = nk[row];
    const bool use_sel = sel && n_all > 2048;
    const int n = use_sel ? 2048 : n_all;
    const int* sl = sel + (size_t)row * 2048;

    float q0[8], q1[8];
    {
        const uint4 qv0 = *reinterpret_cast<const uint4*>(Q + (size_t)row * ldq + h0 * 256 + lane * 8);
        const uint4 qv1 = *reinterpret_cast<const uint4*>(Q + (size_t)row * ldq + h1 * 256 + lane * 8);
        const uint32_t u0[4] = {qv0.x, qv0.y, qv0.z, qv0.w};
        const uint32_t u1[4] = {qv1.x, qv1.y, qv1.z, qv1.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0[j]));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1[j]));
            q0[2 * j] = f0.x * 0.0625f; q0[2 * j + 1] = f0.y * 0.0625f;
            q1[2 * j] = f1.x * 0.0625f; q1[2 * j + 1] = f1.y * 0.0625f;
        }
    }

    float m0 = -INFINITY, l0 = 0.f, o0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float m1 = -INFINITY, l1 = 0.f, o1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    for (int s0 = 0; s0 < n; s0 += 16) {
        const int nb = (s0 + 16 <= n) ? 16 : (n - s0);
        // Load K[s0..s0+nb] into sKV: 256 threads load 512 uint4s (2 per thread)
#pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int idx = pass * 256 + tid;
            const int r = idx >> 5, c = idx & 31;
            if (r < nb) {
                const int pos = use_sel ? sl[s0 + r] : (s0 + r);
                sKV[r][c] = *reinterpret_cast<const uint4*>(K + (size_t)pos * 256 + c * 8);
            }
        }
        __syncthreads();

        float sc0[16], sc1[16];
        float bm0 = m0, bm1 = m1;
        for (int r = 0; r < nb; r++) {
            const uint4 kv = sKV[r][lane];
            const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
            float d0 = 0.f, d1 = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku[j]));
                d0 = fmaf(q0[2 * j], kf.x, d0); d0 = fmaf(q0[2 * j + 1], kf.y, d0);
                d1 = fmaf(q1[2 * j], kf.x, d1); d1 = fmaf(q1[2 * j + 1], kf.y, d1);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            }
            sc0[r] = d0; sc1[r] = d1;
            bm0 = fmaxf(bm0, d0); bm1 = fmaxf(bm1, d1);
        }
        __syncthreads();

        // Load V[s0..s0+nb] into sKV
#pragma unroll
        for (int pass = 0; pass < 2; pass++) {
            const int idx = pass * 256 + tid;
            const int r = idx >> 5, c = idx & 31;
            if (r < nb) {
                const int pos = use_sel ? sl[s0 + r] : (s0 + r);
                sKV[r][c] = *reinterpret_cast<const uint4*>(V + (size_t)pos * 256 + c * 8);
            }
        }
        __syncthreads();

        const float a0 = (l0 > 0.f) ? expf(m0 - bm0) : 0.f;
        const float a1 = (l1 > 0.f) ? expf(m1 - bm1) : 0.f;
        l0 *= a0; l1 *= a1;
#pragma unroll
        for (int j = 0; j < 8; j++) { o0[j] *= a0; o1[j] *= a1; }
        m0 = bm0; m1 = bm1;

        for (int r = 0; r < nb; r++) {
            const float p0 = expf(sc0[r] - m0);
            const float p1 = expf(sc1[r] - m1);
            l0 += p0; l1 += p1;
            const uint4 vv = sKV[r][lane];
            const uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu[j]));
                o0[2 * j] = fmaf(p0, vf.x, o0[2 * j]); o0[2 * j + 1] = fmaf(p0, vf.y, o0[2 * j + 1]);
                o1[2 * j] = fmaf(p1, vf.x, o1[2 * j]); o1[2 * j + 1] = fmaf(p1, vf.y, o1[2 * j + 1]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
    const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
    uint32_t out0[4], out1[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o0[2 * j] * inv0, o0[2 * j + 1] * inv0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o1[2 * j] * inv1, o1[2 * j + 1] * inv1);
        out0[j] = *reinterpret_cast<const uint32_t*>(&b0);
        out1[j] = *reinterpret_cast<const uint32_t*>(&b1);
    }
    *reinterpret_cast<uint4*>(O + (size_t)row * 8192 + h0 * 256 + lane * 8) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
    *reinterpret_cast<uint4*>(O + (size_t)row * 8192 + h1 * 256 + lane * 8) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
}

// Fast warp-coalesced DSA indexer scoring: 1 warp per key position s, uint2 coalesced K load reused across all 8 Q heads!
// Persistent grid-stride over keys: loads q[1024] into smem ONCE per CTA, zero wasted blocks at 256k context!
// grid (256, mc), block 256 (8 warps = 8 keys per stride).
extern "C" __global__ void __launch_bounds__(256) nf_idx_score(const bf16* __restrict__ IQ, const bf16* __restrict__ KW,
                                                               const uint64_t* __restrict__ ikc, const int* __restrict__ nk,
                                                               float* __restrict__ S, int cap) { PDL_ENTRY
    __shared__ float q[1024];
    __shared__ float w[8];
    const int row = blockIdx.y, tid = threadIdx.x;
    const int n = nk[row];
    if ((int)blockIdx.x * 8 >= n) return;
    for (int i = tid; i < 1024; i += 256) q[i] = B2F(IQ[(size_t)row * 1024 + i]);
    if (tid < 8) w[tid] = B2F(KW[(size_t)row * 136 + 128 + tid]);
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const bf16* IK = reinterpret_cast<const bf16*>(ikc[row]);
    const int stride = (int)gridDim.x * 8;
    const int off = lane * 4;
    for (int s = (int)blockIdx.x * 8 + warp; s < n; s += stride) {
        // Coalesced 8-byte load: 32 lanes x 4 BF16s = 128 elements = 256 bytes in 1 transaction!
        const uint2 kv = *reinterpret_cast<const uint2*>(IK + (size_t)s * 128 + off);
        const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
        float tot = 0.f;
#pragma unroll
        for (int hh = 0; hh < 8; hh++) {
            const float* qh = q + hh * 128 + off;
            float d = qh[0] * k0.x + qh[1] * k0.y + qh[2] * k1.x + qh[3] * k1.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) tot += w[hh] * fmaxf(d, 0.f);
        }
        if (lane == 0) S[(size_t)row * cap + s] = tot * 0.03125f;
    }
}

__device__ __forceinline__ uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
extern "C" __global__ void nf_topk(const float* __restrict__ S, int cap, const int* __restrict__ nk, int* __restrict__ sel) { PDL_ENTRY
    __shared__ int cnt; __shared__ uint32_t thr; __shared__ int wsum[2][32]; __shared__ int base[2];
    const int row = blockIdx.x, n = nk[row], lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (n <= 2048) return;
    const float* s = S + (size_t)row * cap;
    if (threadIdx.x == 0) thr = 0;
    __syncthreads();
    for (int bit = 31; bit >= 0; bit--) {
        const uint32_t cand = thr | (1u << bit);
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) c += fkey(s[i]) >= cand;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (threadIdx.x == 0 && cnt >= 2048) thr = cand;
        __syncthreads();
    }
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += fkey(s[i]) > thr;
    atomicAdd(&cnt, c);
    __syncthreads();
    const int need_eq = 2048 - cnt;
    if (threadIdx.x == 0) { base[0] = 0; base[1] = 0; }
    int* o = sel + (size_t)row * 2048;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t k = i < n ? fkey(s[i]) : 0u;
        const int gt = i < n && k > thr, eq = i < n && k == thr;
        int sg = gt, se = eq;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a2 = __shfl_up_sync(0xffffffffu, sg, d), b2 = __shfl_up_sync(0xffffffffu, se, d);
            if (lane >= d) { sg += a2; se += b2; }
        }
        if (lane == 31) { wsum[0][w] = sg; wsum[1][w] = se; }
        __syncthreads();
        if (w == 0) {
            int wg = lane < nw ? wsum[0][lane] : 0, we = lane < nw ? wsum[1][lane] : 0;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int a2 = __shfl_up_sync(0xffffffffu, wg, d), b2 = __shfl_up_sync(0xffffffffu, we, d);
                if (lane >= d) { wg += a2; we += b2; }
            }
            if (lane < nw) { wsum[0][lane] = wg; wsum[1][lane] = we; }
        }
        __syncthreads();
        const int pg = base[0] + (w ? wsum[0][w - 1] : 0) + sg - gt;
        const int pe = base[1] + (w ? wsum[1][w - 1] : 0) + se - eq;
        const int take_eq = eq && pe < need_eq;
        if (gt || take_eq) {
            const int out_pos = pg + (pe < need_eq ? pe : need_eq);
            if (out_pos < 2048) o[out_pos] = i;
        }
        __syncthreads();
        if (threadIdx.x == 0) { base[0] += wsum[0][nw - 1]; base[1] += wsum[1][nw - 1]; }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- 9. Batched FP8-G64 & NVFP4 LM Head (reads W ONCE for 1..7 rows!)
// Streaming weight load helpers (L1::no_allocate keeps X/Xh hot in L1!)
__device__ __forceinline__ uint4 nf_ldw16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 nf_ldw8(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
__device__ __forceinline__ uint32_t nf_ldw2(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return (uint32_t)r;
}
__device__ __forceinline__ uint8_t nf_ldw1(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=h"(r) : "l"(p));
    return (uint8_t)r;
}

__device__ __forceinline__ float dot16_w(const float (&w)[16], const bf16* __restrict__ xp) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[j]));
        acc0 = fmaf(w[2 * j],     xf.x, acc0);
        acc1 = fmaf(w[2 * j + 1], xf.y, acc1);
    }
    return acc0 + acc1;
}

// Hardware SM121 FP8x2 -> FP16x2 -> float2 unpack (16 weights decoded ONCE for all m rows!)
__device__ __forceinline__ void unpack_fp8x16(uint4 wv, float (&w)[16]) {
    const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t u = wu[j];
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        w[4 * j + 0] = f0.x; w[4 * j + 1] = f0.y;
        w[4 * j + 2] = f1.x; w[4 * j + 3] = f1.y;
    }
}

// Hardware SM121 PTX cvt.rn.f16x2.e2m1x2 unpack: 8 FP4 weights in 4 instructions, ZERO __constant__ reads!
__device__ __forceinline__ void unpack_e2m1x8(uint32_t u, float* out) {
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(u));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

extern "C" __global__ void __launch_bounds__(256) nf_lm_head_fp8_batch(
    const uint8_t* __restrict__ W_fp8, const bf16* __restrict__ S_bf16,
    const bf16* __restrict__ X, float* __restrict__ Out, int nv, int m
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + warp;
    if (v >= nv) return;

    const uint8_t* Wrow = W_fp8 + (size_t)v * FD;
    const bf16* Srow = S_bf16 + (size_t)v * (FD / 64);
    const bf16* x0 = X;
    const bf16* x1 = m > 1 ? X + FD : x0;
    const bf16* x2 = m > 2 ? X + 2 * FD : x0;
    const bf16* x3 = m > 3 ? X + 3 * FD : x0;
    const bf16* x4 = m > 4 ? X + 4 * FD : x0;
    const bf16* x5 = m > 5 ? X + 5 * FD : x0;
    const bf16* x6 = m > 6 ? X + 6 * FD : x0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f;
#pragma unroll 2
    for (int it = 0; it < 11; it++) {
        const uint4 wv = nf_ldw16(Wrow + it * 512 + lane * 16);
        const float sc = B2F(Srow[it * 8 + (lane >> 2)]);
        float w[16];
        unpack_fp8x16(wv, w);
        const int xoff = it * 512 + lane * 16;
        a0 = fmaf(dot16_w(w, x0 + xoff), sc, a0);
        if (m > 1) a1 = fmaf(dot16_w(w, x1 + xoff), sc, a1);
        if (m > 2) a2 = fmaf(dot16_w(w, x2 + xoff), sc, a2);
        if (m > 3) a3 = fmaf(dot16_w(w, x3 + xoff), sc, a3);
        if (m > 4) a4 = fmaf(dot16_w(w, x4 + xoff), sc, a4);
        if (m > 5) a5 = fmaf(dot16_w(w, x5 + xoff), sc, a5);
        if (m > 6) a6 = fmaf(dot16_w(w, x6 + xoff), sc, a6);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        if (m > 1) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        if (m > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        if (m > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        if (m > 4) a4 += __shfl_xor_sync(0xffffffffu, a4, o);
        if (m > 5) a5 += __shfl_xor_sync(0xffffffffu, a5, o);
        if (m > 6) a6 += __shfl_xor_sync(0xffffffffu, a6, o);
    }
    if (lane == 0) {
        Out[v] = a0;
        if (m > 1) Out[(size_t)nv + v] = a1;
        if (m > 2) Out[(size_t)2 * nv + v] = a2;
        if (m > 3) Out[(size_t)3 * nv + v] = a3;
        if (m > 4) Out[(size_t)4 * nv + v] = a4;
        if (m > 5) Out[(size_t)5 * nv + v] = a5;
        if (m > 6) Out[(size_t)6 * nv + v] = a6;
    }
}

// ---------------------------------------------------------------- 10. Batched NVFP4 LM Head (0.77 GiB, SM121 PTX e2m1x2, m=1..7!)
// grid (ceil(nv/8), 1), block 256 (8 warps = 8 vocab rows). Zero smem, zero __constant__ LUT!
extern "C" __global__ void __launch_bounds__(256) nf_lm_head_fp4_batch(
    const uint8_t* __restrict__ Q4, const uint8_t* __restrict__ SC, float g,
    const bf16* __restrict__ X, float* __restrict__ Out, int nv, int m
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blockIdx.x * 8 + warp;
    if (v >= nv) return;

    const uint8_t* Wrow = Q4 + (size_t)v * (FD / 2);
    const uint8_t* Srow = SC + (size_t)v * (FD / 16);
    const bf16* x0 = X;
    const bf16* x1 = m > 1 ? X + FD : x0;
    const bf16* x2 = m > 2 ? X + 2 * FD : x0;
    const bf16* x3 = m > 3 ? X + 3 * FD : x0;
    const bf16* x4 = m > 4 ? X + 4 * FD : x0;
    const bf16* x5 = m > 5 ? X + 5 * FD : x0;
    const bf16* x6 = m > 6 ? X + 6 * FD : x0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f;
    // 5632 = 11 chunks of 512 elements -> each lane handles 16 consecutive elements = 8 bytes + 1 E4M3 scale!
#pragma unroll 2
    for (int it = 0; it < 11; it++) {
        const uint2 wv = nf_ldw8(Wrow + it * 256 + lane * 8);
        const uint8_t sb = nf_ldw1(Srow + it * 32 + lane);
        if (sb != 0) {
            const float sc = fp8_e4m3_to_f32(sb) * g;
            float w[16];
            unpack_e2m1x8(wv.x, w);
            unpack_e2m1x8(wv.y, w + 8);
            const int xoff = it * 512 + lane * 16;
            a0 = fmaf(dot16_w(w, x0 + xoff), sc, a0);
            if (m > 1) a1 = fmaf(dot16_w(w, x1 + xoff), sc, a1);
            if (m > 2) a2 = fmaf(dot16_w(w, x2 + xoff), sc, a2);
            if (m > 3) a3 = fmaf(dot16_w(w, x3 + xoff), sc, a3);
            if (m > 4) a4 = fmaf(dot16_w(w, x4 + xoff), sc, a4);
            if (m > 5) a5 = fmaf(dot16_w(w, x5 + xoff), sc, a5);
            if (m > 6) a6 = fmaf(dot16_w(w, x6 + xoff), sc, a6);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, o);
        if (m > 1) a1 += __shfl_xor_sync(0xffffffffu, a1, o);
        if (m > 2) a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        if (m > 3) a3 += __shfl_xor_sync(0xffffffffu, a3, o);
        if (m > 4) a4 += __shfl_xor_sync(0xffffffffu, a4, o);
        if (m > 5) a5 += __shfl_xor_sync(0xffffffffu, a5, o);
        if (m > 6) a6 += __shfl_xor_sync(0xffffffffu, a6, o);
    }
    if (lane == 0) {
        Out[v] = a0;
        if (m > 1) Out[(size_t)nv + v] = a1;
        if (m > 2) Out[(size_t)2 * nv + v] = a2;
        if (m > 3) Out[(size_t)3 * nv + v] = a3;
        if (m > 4) Out[(size_t)4 * nv + v] = a4;
        if (m > 5) Out[(size_t)5 * nv + v] = a5;
        if (m > 6) Out[(size_t)6 * nv + v] = a6;
    }
}

// ---------------------------------------------------------------- 11. Bit-Sliced H16-LM3-Dual-G32 Trunk GEMV (3.25 bpw, M=1..8 in 1 pass!)
// Pure register FSEL decode (ZERO __constant__ bank conflicts!), weights unpacked ONCE for all nb <= 8 rows!
__device__ __forceinline__ void lm3_row_loop(
    const uint8_t* __restrict__ Wrow, const uint8_t* __restrict__ Srow, float g,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy,
    int out_col, int nch, int r0, int nb, int lane
) {
    const bf16* x0 = Xh + (size_t)r0 * ldx;
    const bf16* x1 = nb > 1 ? x0 + ldx : x0;
    const bf16* x2 = nb > 2 ? x0 + 2 * ldx : x0;
    const bf16* x3 = nb > 3 ? x0 + 3 * ldx : x0;
    const bf16* x4 = nb > 4 ? x0 + 4 * ldx : x0;
    const bf16* x5 = nb > 5 ? x0 + 5 * ldx : x0;
    const bf16* x6 = nb > 6 ? x0 + 6 * ldx : x0;
    const bf16* x7 = nb > 7 ? x0 + 7 * ldx : x0;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    for (int it = 0; it < nch; it++) {
        const uint8_t* chp = Wrow + (size_t)it * 192;
        const uint32_t b0 = nf_ldw2(chp + lane * 2);
        const uint32_t b1 = nf_ldw2(chp + 64 + lane * 2);
        const uint32_t b2 = nf_ldw2(chp + 128 + lane * 2);
        const uint8_t sb = nf_ldw1(Srow + it * 16 + (lane >> 1));
        if (sb != 0) {
            const float sc = fp8_e4m3_to_f32(sb & 0x7Fu) * g;
            const bool isB = (sb & 0x80u) != 0u;
            const float c0 = (isB ? 0.2150f : 0.2451f) * sc;
            const float c1 = (isB ? 0.6900f : 0.7560f) * sc;
            const float c2 = (isB ? 1.3400f : 1.3440f) * sc;
            const float c3 = (isB ? 2.6000f : 2.1520f) * sc;
            float w[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float lo = ((b0 >> i) & 1u) ? c1 : c0;
                const float hi = ((b0 >> i) & 1u) ? c3 : c2;
                const float mag = ((b1 >> i) & 1u) ? hi : lo;
                w[i] = ((b2 >> i) & 1u) ? -mag : mag;
            }
            const int xoff = it * 512 + lane * 16;
            a0 += dot16_w(w, x0 + xoff);
            if (nb > 1) a1 += dot16_w(w, x1 + xoff);
            if (nb > 2) a2 += dot16_w(w, x2 + xoff);
            if (nb > 3) a3 += dot16_w(w, x3 + xoff);
            if (nb > 4) a4 += dot16_w(w, x4 + xoff);
            if (nb > 5) a5 += dot16_w(w, x5 + xoff);
            if (nb > 6) a6 += dot16_w(w, x6 + xoff);
            if (nb > 7) a7 += dot16_w(w, x7 + xoff);
        }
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
        Y[(size_t)r0 * ldy + out_col] = F2B(a0);
        if (nb > 1) Y[(size_t)(r0 + 1) * ldy + out_col] = F2B(a1);
        if (nb > 2) Y[(size_t)(r0 + 2) * ldy + out_col] = F2B(a2);
        if (nb > 3) Y[(size_t)(r0 + 3) * ldy + out_col] = F2B(a3);
        if (nb > 4) Y[(size_t)(r0 + 4) * ldy + out_col] = F2B(a4);
        if (nb > 5) Y[(size_t)(r0 + 5) * ldy + out_col] = F2B(a5);
        if (nb > 6) Y[(size_t)(r0 + 6) * ldy + out_col] = F2B(a6);
        if (nb > 7) Y[(size_t)(r0 + 7) * ldy + out_col] = F2B(a7);
    }
}

// Single LM3 GEMV: grid (ceil(N/8), ceil(M/8)), block 256.
extern "C" __global__ void __launch_bounds__(256) nf_gemm_lm3(
    const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Ws, float g,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy, int N, int K, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (n >= N || r0 >= M) return;
    const int nb = (r0 + 8 <= M) ? 8 : (M - r0);
    const int nch = K >> 9;
    lm3_row_loop(
        Wc + (size_t)n * (nch * 192), Ws + (size_t)n * (K >> 5), g,
        Xh, ldx, Y, ldy, n, nch, r0, nb, lane
    );
}

// Fused 4-way GDP LM3 projection (wq 5120 | wk 15360 | wv 7680 | wg 2560 = 30720 cols) sharing Xh in 1 launch!
// grid (30720/8 = 3840, ceil(M/8)), block 256.
extern "C" __global__ void __launch_bounds__(256) nf_gemm_lm3_gdp4(
    const uint8_t* __restrict__ Wqc, const uint8_t* __restrict__ Wqs, float gq,
    const uint8_t* __restrict__ Wkc, const uint8_t* __restrict__ Wks, float gk,
    const uint8_t* __restrict__ Wvc, const uint8_t* __restrict__ Wvs, float gv,
    const uint8_t* __restrict__ Wgc, const uint8_t* __restrict__ Wgs, float gg,
    const bf16* __restrict__ Xh, bf16* __restrict__ U, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 8;
    if (col >= FGDP_U || r0 >= M) return;
    const int nb = (r0 + 8 <= M) ? 8 : (M - r0);
    const int nch = FD >> 9; // 11
    const uint8_t *Wc, *Ws;
    float g;
    int local_n;
    if (col < FGDP_Q) {
        Wc = Wqc; Ws = Wqs; g = gq; local_n = col;
    } else if (col < FGDP_Q + FGDP_K) {
        Wc = Wkc; Ws = Wks; g = gk; local_n = col - FGDP_Q;
    } else if (col < FGDP_C) {
        Wc = Wvc; Ws = Wvs; g = gv; local_n = col - (FGDP_Q + FGDP_K);
    } else {
        Wc = Wgc; Ws = Wgs; g = gg; local_n = col - FGDP_C;
    }
    lm3_row_loop(
        Wc + (size_t)local_n * (nch * 192), Ws + (size_t)local_n * (FD >> 5), g,
        Xh, FD, U, FGDP_U, col, nch, r0, nb, lane
    );
}

// 16-row prefill LM3 loop: decodes w[16] ONCE for up to 16 rows (2x fewer DRAM weight passes during prefill!)
__device__ __forceinline__ void lm3_row_loop16(
    const uint8_t* __restrict__ Wrow, const uint8_t* __restrict__ Srow, float g,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy,
    int out_col, int nch, int r0, int nb, int lane
) {
    float a[16];
#pragma unroll
    for (int r = 0; r < 16; r++) a[r] = 0.f;
    for (int it = 0; it < nch; it++) {
        const uint8_t* chp = Wrow + (size_t)it * 192;
        const uint32_t b0 = nf_ldw2(chp + lane * 2);
        const uint32_t b1 = nf_ldw2(chp + 64 + lane * 2);
        const uint32_t b2 = nf_ldw2(chp + 128 + lane * 2);
        const uint8_t sb = nf_ldw1(Srow + it * 16 + (lane >> 1));
        if (sb != 0) {
            const float sc = fp8_e4m3_to_f32(sb & 0x7Fu) * g;
            const bool isB = (sb & 0x80u) != 0u;
            const float c0 = (isB ? 0.2150f : 0.2451f) * sc;
            const float c1 = (isB ? 0.6900f : 0.7560f) * sc;
            const float c2 = (isB ? 1.3400f : 1.3440f) * sc;
            const float c3 = (isB ? 2.6000f : 2.1520f) * sc;
            float w[16];
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const float lo = ((b0 >> i) & 1u) ? c1 : c0;
                const float hi = ((b0 >> i) & 1u) ? c3 : c2;
                const float mag = ((b1 >> i) & 1u) ? hi : lo;
                w[i] = ((b2 >> i) & 1u) ? -mag : mag;
            }
            const int xoff = it * 512 + lane * 16;
            const bf16* xb = Xh + (size_t)r0 * ldx + xoff;
#pragma unroll
            for (int r = 0; r < 16; r++) {
                if (r < nb) a[r] += dot16_w(w, xb + (size_t)r * ldx);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; r++) {
        if (r < nb) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a[r] += __shfl_xor_sync(0xffffffffu, a[r], o);
            if (lane == 0) Y[(size_t)(r0 + r) * ldy + out_col] = F2B(a[r]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nf_gemm_lm3_m16(
    const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Ws, float g,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy, int N, int K, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 16;
    if (n >= N || r0 >= M) return;
    const int nb = (r0 + 16 <= M) ? 16 : (M - r0);
    const int nch = K >> 9;
    lm3_row_loop16(
        Wc + (size_t)n * (nch * 192), Ws + (size_t)n * (K >> 5), g,
        Xh, ldx, Y, ldy, n, nch, r0, nb, lane
    );
}

extern "C" __global__ void __launch_bounds__(256) nf_gemm_lm3_gdp4_m16(
    const uint8_t* __restrict__ Wqc, const uint8_t* __restrict__ Wqs, float gq,
    const uint8_t* __restrict__ Wkc, const uint8_t* __restrict__ Wks, float gk,
    const uint8_t* __restrict__ Wvc, const uint8_t* __restrict__ Wvs, float gv,
    const uint8_t* __restrict__ Wgc, const uint8_t* __restrict__ Wgs, float gg,
    const bf16* __restrict__ Xh, bf16* __restrict__ U, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp;
    const int r0 = blockIdx.y * 16;
    if (col >= FGDP_U || r0 >= M) return;
    const int nb = (r0 + 16 <= M) ? 16 : (M - r0);
    const int nch = FD >> 9;
    const uint8_t *Wc, *Ws;
    float g;
    int local_n;
    if (col < FGDP_Q) {
        Wc = Wqc; Ws = Wqs; g = gq; local_n = col;
    } else if (col < FGDP_Q + FGDP_K) {
        Wc = Wkc; Ws = Wks; g = gk; local_n = col - FGDP_Q;
    } else if (col < FGDP_C) {
        Wc = Wvc; Ws = Wvs; g = gv; local_n = col - (FGDP_Q + FGDP_K);
    } else {
        Wc = Wgc; Ws = Wgs; g = gg; local_n = col - FGDP_C;
    }
    lm3_row_loop16(
        Wc + (size_t)local_n * (nch * 192), Ws + (size_t)local_n * (FD >> 5), g,
        Xh, FD, U, FGDP_U, col, nch, r0, nb, lane
    );
}

// Fast top-32 screening from NVFP4 logits [m][VOCAB] -> top_ids [m][32] for exact host-mmap FP8 rescore!
// grid m, block 1024.
extern "C" __global__ void nf_top32_screen(const float* __restrict__ L, int nv, int* __restrict__ out_ids) { PDL_ENTRY
    __shared__ float bv[32]; __shared__ int bi[32];
    __shared__ int picked[32];
    const float* l = L + (size_t)blockIdx.x * nv;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < 32) picked[threadIdx.x] = -1;
    __syncthreads();
    for (int k = 0; k < 32; k++) {
        float mv = -INFINITY; int mi = 0;
        for (int i = threadIdx.x; i < nv; i += blockDim.x) {
            bool skip = false;
            for (int j = 0; j < k; j++) if (picked[j] == i) { skip = true; break; }
            if (!skip) {
                const float v = l[i];
                if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { bv[warp] = mv; bi[warp] = mi; }
        __syncthreads();
        if (warp == 0) {
            mv = bv[lane]; mi = bi[lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0) { picked[k] = mi; out_ids[(size_t)blockIdx.x * 32 + k] = mi; }
        }
        __syncthreads();
    }
}

// Argmax + softmax peak probability for rows [0..m-1] over nv logits. grid m, block 1024.
extern "C" __global__ void nf_argmax_conf(const float* __restrict__ L, int nv, int* __restrict__ out_id, float* __restrict__ out_prob) { PDL_ENTRY
    __shared__ float bv[32]; __shared__ int bi[32]; __shared__ float wsum[32]; __shared__ float smax;
    const float* l = L + (size_t)blockIdx.x * nv;
    float mv = -INFINITY; int mi = 0;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        const float v = l[i];
        if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { bv[warp] = mv; bi[warp] = mi; }
    __syncthreads();
    if (warp == 0) {
        mv = bv[lane]; mi = bi[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { out_id[blockIdx.x] = mi; smax = mv; }
    }
    __syncthreads();
    if (out_prob) {
        const float mx = smax;
        float s = 0.f;
        for (int i = threadIdx.x; i < nv; i += blockDim.x) s += expf(l[i] - mx);
        const float tot = block_sum_det(s, wsum);
        if (threadIdx.x == 0) out_prob[blockIdx.x] = (tot > 0.f) ? (1.0f / tot) : 0.f;
    }
}

// Fast GPU min_p / threshold candidate extractor for temperature > 0 sampling (downloads ~160 B instead of 7.3 MB!).
// For each row b in [0..m-1], finds max logit mx and emits up to cap (256) (id, val) pairs with val >= mx - cut.
// If count > cap, sets out_cnt[b] = -1 (caller falls back to full logits download). grid m, block 1024.
extern "C" __global__ void nf_candidates(
    const float* __restrict__ L, int nv, float cut, int cap,
    int* __restrict__ out_ids, float* __restrict__ out_vals, int* __restrict__ out_cnt
) { PDL_ENTRY
    __shared__ float bv[32];
    __shared__ float smax;
    __shared__ int scnt;
    const int row = blockIdx.x;
    const float* l = L + (size_t)row * nv;
    float mv = -INFINITY;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) mv = fmaxf(mv, l[i]);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
    if (lane == 0) bv[warp] = mv;
    __syncthreads();
    if (warp == 0) {
        mv = bv[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
        if (lane == 0) { smax = mv; scnt = 0; }
    }
    __syncthreads();
    const float thr = smax - cut;
    int* oids = out_ids + (size_t)row * cap;
    float* ovals = out_vals + (size_t)row * cap;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
        const float v = l[i];
        if (v >= thr) {
            const int pos = atomicAdd(&scnt, 1);
            if (pos < cap) { oids[pos] = i; ovals[pos] = v; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) out_cnt[row] = (scnt <= cap) ? scnt : -1;
}

// ---------------------------------------------------------------- 12. SM121 BF16 Tensor-Core Prefill GEMMs (LM3 Trunk + NVFP2 Routed Experts)
__device__ __forceinline__ void nf_mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t nf_f2bu(float x) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint32_t nf_dual2x2(uint32_t c, uint32_t lo, uint32_t hi) {
    const uint32_t v0 = ((c & 1u) ? hi : lo) | ((c & 2u) << 14);
    const uint32_t v1 = ((c & 4u) ? hi : lo) | ((c & 8u) << 12);
    return v0 | (v1 << 16);
}
__device__ __forceinline__ uint32_t nf_lm3_pair(uint32_t b0, uint32_t b1, uint32_t b2, int i,
                                                uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
    const uint32_t lo0 = ((b0 >> i) & 1u) ? m1 : m0;
    const uint32_t hi0 = ((b0 >> i) & 1u) ? m3 : m2;
    const uint32_t v0 = (((b1 >> i) & 1u) ? hi0 : lo0) | (((b2 >> i) & 1u) << 15);
    const int j = i + 1;
    const uint32_t lo1 = ((b0 >> j) & 1u) ? m1 : m0;
    const uint32_t hi1 = ((b0 >> j) & 1u) ? m3 : m2;
    const uint32_t v1 = (((b1 >> j) & 1u) ? hi1 : lo1) | (((b2 >> j) & 1u) << 15);
    return v0 | (v1 << 16);
}

// L1-cached read-only loads for Tensor Core prefill tiles (sub-sector loads stay hot in L1 across consecutive kb steps!)
__device__ __forceinline__ uint32_t nf_ldg4(const void* p) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
__device__ __forceinline__ uint32_t nf_ldg2(const void* p) { unsigned short r; asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p)); return r; }
__device__ __forceinline__ uint8_t  nf_ldg1(const void* p) { unsigned short r; asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(r) : "l"(p)); return (uint8_t)r; }

// Tensor-Core H16-LM3-Dual-G32 tile: 64 output rows (4 warps x 16) x 64 tokens (CT=8 x 8 tokens) per weight decode!
template <int CT>
__device__ __forceinline__ void tc_lm3_blk(
    const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Ws, float g_scale,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy,
    int out_col0, int N, int K, int M, int n0, int m0
) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (n0 >= N || m0 >= M) return;
    const int rA = min(n0 + g, N - 1);
    const int rB = min(n0 + g + 8, N - 1);
    const int nch = K >> 9;
    const uint8_t* WcA = Wc + (size_t)rA * (nch * 192);
    const uint8_t* WcB = Wc + (size_t)rB * (nch * 192);
    const uint8_t* WsA = Ws + (size_t)rA * (K >> 5);
    const uint8_t* WsB = Ws + (size_t)rB * (K >> 5);

    const bf16* xc[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) {
        const int m = m0 + c * 8 + g;
        xc[c] = (m < M) ? (Xh + (size_t)m * ldx) : nullptr;
    }
    float acc[CT][4];
#pragma unroll
    for (int c = 0; c < CT; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;

    for (int kb = 0; kb < K; kb += 64) {
        const int it = kb >> 9;
        const int off16 = ((kb & 511) >> 4) + t; // 0..31 within 512-elem chunk
        const uint8_t* chA = WcA + (size_t)it * 192;
        const uint8_t* chB = WcB + (size_t)it * 192;
        const uint32_t b0A = nf_ldg2(chA + off16 * 2);
        const uint32_t b1A = nf_ldg2(chA + 64 + off16 * 2);
        const uint32_t b2A = nf_ldg2(chA + 128 + off16 * 2);
        const uint8_t sbA = nf_ldg1(WsA + ((kb + 16 * t) >> 5));
        const uint32_t b0B = nf_ldg2(chB + off16 * 2);
        const uint32_t b1B = nf_ldg2(chB + 64 + off16 * 2);
        const uint32_t b2B = nf_ldg2(chB + 128 + off16 * 2);
        const uint8_t sbB = nf_ldg1(WsB + ((kb + 16 * t) >> 5));

        uint32_t a[4][4];
        if (sbA != 0) {
            const float scA = fp8_e4m3_to_f32(sbA & 0x7Fu);
            const bool isBA = (sbA & 0x80u) != 0u;
            const uint32_t m0 = nf_f2bu((isBA ? 0.2150f : 0.2451f) * scA);
            const uint32_t m1 = nf_f2bu((isBA ? 0.6900f : 0.7560f) * scA);
            const uint32_t m2 = nf_f2bu((isBA ? 1.3400f : 1.3440f) * scA);
            const uint32_t m3 = nf_f2bu((isBA ? 2.6000f : 2.1520f) * scA);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                a[s][0] = nf_lm3_pair(b0A, b1A, b2A, 4 * s,     m0, m1, m2, m3);
                a[s][2] = nf_lm3_pair(b0A, b1A, b2A, 4 * s + 2, m0, m1, m2, m3);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; s++) { a[s][0] = 0u; a[s][2] = 0u; }
        }
        if (sbB != 0) {
            const float scB = fp8_e4m3_to_f32(sbB & 0x7Fu);
            const bool isBB = (sbB & 0x80u) != 0u;
            const uint32_t m0 = nf_f2bu((isBB ? 0.2150f : 0.2451f) * scB);
            const uint32_t m1 = nf_f2bu((isBB ? 0.6900f : 0.7560f) * scB);
            const uint32_t m2 = nf_f2bu((isBB ? 1.3400f : 1.3440f) * scB);
            const uint32_t m3 = nf_f2bu((isBB ? 2.6000f : 2.1520f) * scB);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                a[s][1] = nf_lm3_pair(b0B, b1B, b2B, 4 * s,     m0, m1, m2, m3);
                a[s][3] = nf_lm3_pair(b0B, b1B, b2B, 4 * s + 2, m0, m1, m2, m3);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; s++) { a[s][1] = 0u; a[s][3] = 0u; }
        }

        const int xoff = kb + 16 * t;
#pragma unroll
        for (int c = 0; c < CT; c++) {
            if (m0 + c * 8 >= M) break;
            uint32_t xb[8];
            if (xc[c]) {
                const uint4 x0 = *reinterpret_cast<const uint4*>(xc[c] + xoff);
                const uint4 x1 = *reinterpret_cast<const uint4*>(xc[c] + xoff + 8);
                xb[0] = x0.x; xb[1] = x0.y; xb[2] = x0.z; xb[3] = x0.w;
                xb[4] = x1.x; xb[5] = x1.y; xb[6] = x1.z; xb[7] = x1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; i++) xb[i] = 0u;
            }
#pragma unroll
            for (int s = 0; s < 4; s++) nf_mma16816(acc[c], a[s][0], a[s][1], a[s][2], a[s][3], xb[2 * s], xb[2 * s + 1]);
        }
    }

#pragma unroll
    for (int c = 0; c < CT; c++) {
        if (m0 + c * 8 >= M) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int n = n0 + g + 8 * h;
            if (n < N) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int m = m0 + c * 8 + 2 * t + j;
                    if (m < M) Y[(size_t)m * ldy + out_col0 + n] = F2B(acc[c][2 * h + j] * g_scale);
                }
            }
        }
    }
}

// Single Tensor-Core LM3 prefill GEMM: grid (ceil(M/64), ceil(N/64)), block 128 (4 warps).
// M-tiles vary along blockIdx.x so all M-tiles for the same 64 weight rows co-schedule and hit 100% L2!
extern "C" __global__ void __launch_bounds__(128) nf_tc_lm3(
    const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Ws, float g_scale,
    const bf16* __restrict__ Xh, int ldx, bf16* __restrict__ Y, int ldy, int N, int K, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * 64;
    const int n0 = (blockIdx.y * 4 + warp) * 16;
    tc_lm3_blk<8>(Wc, Ws, g_scale, Xh, ldx, Y, ldy, 0, N, K, M, n0, m0);
}

// Fused 4-way GDP Tensor-Core LM3 prefill GEMM (30720 cols = 480 N-tiles): grid (ceil(M/64), 480), block 128.
extern "C" __global__ void __launch_bounds__(128) nf_tc_lm3_gdp4(
    const uint8_t* __restrict__ Wqc, const uint8_t* __restrict__ Wqs, float gq,
    const uint8_t* __restrict__ Wkc, const uint8_t* __restrict__ Wks, float gk,
    const uint8_t* __restrict__ Wvc, const uint8_t* __restrict__ Wvs, float gv,
    const uint8_t* __restrict__ Wgc, const uint8_t* __restrict__ Wgs, float gg,
    const bf16* __restrict__ Xh, bf16* __restrict__ U, int M
) { PDL_ENTRY
    const int warp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * 64;
    const int blk_col = blockIdx.y * 64;
    const uint8_t *Wc, *Ws;
    float g_scale;
    int col_base, local_N;
    if (blk_col < FGDP_Q) {
        Wc = Wqc; Ws = Wqs; g_scale = gq; col_base = 0; local_N = FGDP_Q;
    } else if (blk_col < FGDP_Q + FGDP_K) {
        Wc = Wkc; Ws = Wks; g_scale = gk; col_base = FGDP_Q; local_N = FGDP_K;
    } else if (blk_col < FGDP_C) {
        Wc = Wvc; Ws = Wvs; g_scale = gv; col_base = FGDP_Q + FGDP_K; local_N = FGDP_V;
    } else {
        Wc = Wgc; Ws = Wgs; g_scale = gg; col_base = FGDP_C; local_N = FGDP_G;
    }
    const int local_n0 = (blk_col - col_base) + warp * 16;
    tc_lm3_blk<8>(Wc, Ws, g_scale, Xh, FD, U, FGDP_U, col_base, local_N, FD, M, local_n0, m0);
}

// Tensor-Core H16-NVFP2-Dual-G64 Stage 1 (W1 [H, 1536] -> A_h16 [P, H], clamped squared ReLU + FUSED H_16).
// 8 warps = 128 output rows per CTA + 4 KB shared-memory Z_h16 tile -> 8x fewer Z_h16 global reads!
// grid (H/128, max_ne), block 256 (8 warps = 128 output rows), up to 32 tokens (CT=4) per weight sweep!
extern "C" __global__ void __launch_bounds__(256) nf_tc_exp1_fp2(
    const uint64_t* __restrict__ tab, const int* __restrict__ ent, const uint32_t* __restrict__ prs,
    const int* __restrict__ nexp, const bf16* __restrict__ Z_h16, bf16* __restrict__ A, int H
) { PDL_ENTRY
    __shared__ uint4 sx[32][8]; // 32 tokens x 64 bf16 = 4 KB shared tile across all 8 warps!
    const int ei = blockIdx.y;
    if (ei >= *nexp) return;
    const int e = ent[ei * 3 + 0];
    const int st = ent[ei * 3 + 1];
    const int cnt = ent[ei * 3 + 2];

    const uint8_t* W = reinterpret_cast<const uint8_t*>(tab[e * 6 + 0]);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(tab[e * 6 + 1]);
    const float g_scale = __uint_as_float((uint32_t)tab[e * 6 + 2]);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 16;
    const int rA = n0 + g, rB = n0 + g + 8;
    const uint8_t* WA = W + (size_t)rA * (FMOE_L / 4);
    const uint8_t* WB = W + (size_t)rB * (FMOE_L / 4);
    const uint8_t* SA = S + (size_t)rA * (FMOE_L / 64);
    const uint8_t* SB = S + (size_t)rB * (FMOE_L / 64);
    const int tr = tid >> 3, tc = tid & 7; // 256 threads load 32x8 uint4s (1 uint4/thread!)

    constexpr int CT = 4; // 32 tokens per weight sweep!
    for (int c0 = 0; c0 < cnt; c0 += 8 * CT) {
        const int row_idx = c0 + tr;
        const bf16* xload = (row_idx < cnt) ? (Z_h16 + (size_t)(prs[st + row_idx] / 10) * FMOE_L) : nullptr;
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;

        for (int kb = 0; kb < FMOE_L; kb += 64) {
            sx[tr][tc] = xload ? *reinterpret_cast<const uint4*>(xload + kb + tc * 8) : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            const uint32_t wA = nf_ldg4(WA + (kb >> 2) + 4 * t);
            const uint32_t wB = nf_ldg4(WB + (kb >> 2) + 4 * t);
            const uint8_t sbA = nf_ldg1(SA + (kb >> 6));
            const uint8_t sbB = nf_ldg1(SB + (kb >> 6));

            uint32_t a[4][4];
            if (sbA != 0) {
                const float scA = fp8_e4m3_to_f32(sbA & 0x7Fu);
                const uint32_t loA = nf_f2bu(0.5f * scA);
                const uint32_t hiA = nf_f2bu(((sbA & 0x80u) ? 2.0f : 1.5f) * scA);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    a[s][0] = nf_dual2x2(wA >> (8 * s),     loA, hiA);
                    a[s][2] = nf_dual2x2(wA >> (8 * s + 4), loA, hiA);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; s++) { a[s][0] = 0u; a[s][2] = 0u; }
            }
            if (sbB != 0) {
                const float scB = fp8_e4m3_to_f32(sbB & 0x7Fu);
                const uint32_t loB = nf_f2bu(0.5f * scB);
                const uint32_t hiB = nf_f2bu(((sbB & 0x80u) ? 2.0f : 1.5f) * scB);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    a[s][1] = nf_dual2x2(wB >> (8 * s),     loB, hiB);
                    a[s][3] = nf_dual2x2(wB >> (8 * s + 4), loB, hiB);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; s++) { a[s][1] = 0u; a[s][3] = 0u; }
            }

#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (c0 + c * 8 >= cnt) break;
                const uint4 x0 = sx[c * 8 + g][2 * t];
                const uint4 x1 = sx[c * 8 + g][2 * t + 1];
                nf_mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                nf_mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                nf_mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                nf_mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
            }
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < CT; c++) {
            if (c0 + c * 8 >= cnt) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int idx = c0 + c * 8 + 2 * t + j;
                const float r0 = fmaxf(0.f, 16.0f * tanhf(acc[c][0 + j] * g_scale * 0.0625f));
                const float r1 = fmaxf(0.f, 16.0f * tanhf(acc[c][2 + j] * g_scale * 0.0625f));
                const float v0 = B2F(F2B(r0 * r0));
                const float v1 = B2F(F2B(r1 * r1));
                // Fused exact 16-point normalized Walsh-Hadamard across n0 + {0..15} (zero extra DRAM pass!)
                float ha = v0 + v1, hb = v0 - v1;
                float oa = __shfl_xor_sync(0xffffffffu, ha, 4);  ha = (g & 1) ? (oa - ha) : (ha + oa);
                float ob = __shfl_xor_sync(0xffffffffu, hb, 4);  hb = (g & 1) ? (ob - hb) : (hb + ob);
                oa = __shfl_xor_sync(0xffffffffu, ha, 8);        ha = (g & 2) ? (oa - ha) : (ha + oa);
                ob = __shfl_xor_sync(0xffffffffu, hb, 8);        hb = (g & 2) ? (ob - hb) : (hb + ob);
                oa = __shfl_xor_sync(0xffffffffu, ha, 16);       ha = (g & 4) ? (oa - ha) : (ha + oa);
                ob = __shfl_xor_sync(0xffffffffu, hb, 16);       hb = (g & 4) ? (ob - hb) : (hb + ob);
                if (idx < cnt) {
                    const uint32_t pm = prs[st + idx];
                    A[(size_t)pm * H + n0 + g]     = F2B(ha * 0.25f);
                    A[(size_t)pm * H + n0 + g + 8] = F2B(hb * 0.25f);
                }
            }
        }
    }
}

// Tensor-Core H16-NVFP2-Dual-G64 Stage 2 (W2 [1536, H] -> O [P, 1536] fp32).
// 8 warps = 128 output rows per CTA + 4 KB shared-memory A_h16 tile -> 8x fewer A_h16 global reads & zero L2 thrashing!
// grid (1536/128 = 12, max_ne), block 256 (8 warps), up to 32 tokens (CT=4) per weight sweep!
extern "C" __global__ void __launch_bounds__(256) nf_tc_exp2_fp2(
    const uint64_t* __restrict__ tab, const int* __restrict__ ent, const uint32_t* __restrict__ prs,
    const int* __restrict__ nexp, const bf16* __restrict__ A_h16, float* __restrict__ O, int H
) { PDL_ENTRY
    __shared__ uint4 sx[32][8]; // 32 tokens x 64 bf16 = 4 KB shared tile across all 8 warps!
    const int ei = blockIdx.y;
    if (ei >= *nexp) return;
    const int e = ent[ei * 3 + 0];
    const int st = ent[ei * 3 + 1];
    const int cnt = ent[ei * 3 + 2];

    const uint8_t* W = reinterpret_cast<const uint8_t*>(tab[e * 6 + 3]);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(tab[e * 6 + 4]);
    const float g_scale = __uint_as_float((uint32_t)tab[e * 6 + 5]);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 16;
    const int rA = n0 + g, rB = n0 + g + 8;
    const uint8_t* WA = W + (size_t)rA * (H >> 2);
    const uint8_t* WB = W + (size_t)rB * (H >> 2);
    const uint8_t* SA = S + (size_t)rA * (H >> 6);
    const uint8_t* SB = S + (size_t)rB * (H >> 6);
    const int tr = tid >> 3, tc = tid & 7; // 256 threads load 32x8 uint4s (1 uint4/thread!)

    constexpr int CT = 4; // 32 tokens per weight sweep!
    for (int c0 = 0; c0 < cnt; c0 += 8 * CT) {
        const int row_idx = c0 + tr;
        const bf16* xload = (row_idx < cnt) ? (A_h16 + (size_t)prs[st + row_idx] * H) : nullptr;
        float acc[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;

        for (int kb = 0; kb < H; kb += 64) {
            sx[tr][tc] = xload ? *reinterpret_cast<const uint4*>(xload + kb + tc * 8) : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            const uint32_t wA = nf_ldg4(WA + (kb >> 2) + 4 * t);
            const uint32_t wB = nf_ldg4(WB + (kb >> 2) + 4 * t);
            const uint8_t sbA = nf_ldg1(SA + (kb >> 6));
            const uint8_t sbB = nf_ldg1(SB + (kb >> 6));

            uint32_t a[4][4];
            if (sbA != 0) {
                const float scA = fp8_e4m3_to_f32(sbA & 0x7Fu);
                const uint32_t loA = nf_f2bu(0.5f * scA);
                const uint32_t hiA = nf_f2bu(((sbA & 0x80u) ? 2.0f : 1.5f) * scA);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    a[s][0] = nf_dual2x2(wA >> (8 * s),     loA, hiA);
                    a[s][2] = nf_dual2x2(wA >> (8 * s + 4), loA, hiA);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; s++) { a[s][0] = 0u; a[s][2] = 0u; }
            }
            if (sbB != 0) {
                const float scB = fp8_e4m3_to_f32(sbB & 0x7Fu);
                const uint32_t loB = nf_f2bu(0.5f * scB);
                const uint32_t hiB = nf_f2bu(((sbB & 0x80u) ? 2.0f : 1.5f) * scB);
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    a[s][1] = nf_dual2x2(wB >> (8 * s),     loB, hiB);
                    a[s][3] = nf_dual2x2(wB >> (8 * s + 4), loB, hiB);
                }
            } else {
#pragma unroll
                for (int s = 0; s < 4; s++) { a[s][1] = 0u; a[s][3] = 0u; }
            }

#pragma unroll
            for (int c = 0; c < CT; c++) {
                if (c0 + c * 8 >= cnt) break;
                const uint4 x0 = sx[c * 8 + g][2 * t];
                const uint4 x1 = sx[c * 8 + g][2 * t + 1];
                nf_mma16816(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x0.x, x0.y);
                nf_mma16816(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x0.z, x0.w);
                nf_mma16816(acc[c], a[2][0], a[2][1], a[2][2], a[2][3], x1.x, x1.y);
                nf_mma16816(acc[c], a[3][0], a[3][1], a[3][2], a[3][3], x1.z, x1.w);
            }
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < CT; c++) {
            if (c0 + c * 8 >= cnt) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int idx = c0 + c * 8 + 2 * t + j;
                if (idx < cnt) {
                    const uint32_t pm = prs[st + idx];
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        O[(size_t)pm * FMOE_L + n0 + g + 8 * h] = acc[c][2 * h + j] * g_scale;
                    }
                }
            }
        }
    }
}
