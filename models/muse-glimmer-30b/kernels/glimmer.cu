// Muse Glimmer 1.5 30B (dense, 52 layers, D 6656, I 19968) and its DFlash-2 drafter: everything around the shared GEMMs (tcg.cu).
// Original work. Row tensors are [M][*] bf16. Shapes the target and the drafter share are compile-time constants.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "pdl.h"
#define GD 6656
#define GI 19968
__device__ __forceinline__ void cp16(void* dst, const void* src, bool v);
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
#define RND(x) B2F(F2B(x))

// ---- deterministic block reductions (256..1024 threads)
__device__ __forceinline__ float blk_red(float v, bool mx) {
    __shared__ float red[32]; __shared__ float res;
    for (int o = 16; o > 0; o >>= 1) { const float w = __shfl_xor_sync(~0u, v, o); v = mx ? fmaxf(v, w) : v + w; }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = l < nw ? red[l] : 0.f;
        for (int o = 16; o > 0; o >>= 1) { const float u = __shfl_xor_sync(~0u, t, o); t = mx ? fmaxf(t, u) : t + u; }
        if (l == 0) res = t;
    }
    __syncthreads();
    const float r = res;
    __syncthreads();
    return r;
}
// ---- NVFP4 activation snap: 16 consecutive elements = 16 adjacent lanes. y is already divided by the row scale (amax / 2688).
__device__ __forceinline__ float e2m1_rn(float v) {
    const float a = fabsf(v);
    float r = a < 2.f ? rintf(a * 2.f) * 0.5f : (a < 4.f ? rintf(a) : rintf(a * 0.5f) * 2.f);
    return copysignf(fminf(r, 6.f), v);
}
__device__ __forceinline__ float snap16(float y) {
    float am = fabsf(y);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
    const __nv_fp8_e4m3 sb(fminf(am * (1.0f / 6.0f), 448.0f));
    const float s = fmaxf(float(sb), 0.001953125f);
    return e2m1_rn(y / s) * s;     // 7 significant bits: exact in bf16
}

// tokens -> rows from NVFP4 embeddings; norm != 0: the target's weightless RMSNorm (the drafter takes the plain row). grid M x 256
extern "C" __global__ void __launch_bounds__(256) gl_embed(const uint8_t* __restrict__ E, const uint8_t* __restrict__ Es, float g,
        const int* __restrict__ tok, int norm, float eps, bf16* __restrict__ R) { PDL_ENTRY
    const int r = blockIdx.x; const size_t t = tok[r];
    float v[26]; float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 26; k++) {
        const int d = threadIdx.x + 256 * k;
        const uint32_t c = (E[t * (GD / 2) + (d >> 1)] >> ((d & 1) * 4)) & 15u;
        const uint32_t m = c & 7u;
        const float a = m < 4 ? m * 0.5f : (m < 6 ? (float)(m - 2) : (float)(2 * m - 8));   // 0 .5 1 1.5 2 3 4 6
        __nv_fp8_e4m3 sc; sc.__x = Es[t * (GD / 16) + (d >> 4)];
        v[k] = RND((c & 8u ? -a : a) * float(sc) * g); ss += v[k] * v[k];
    }
    const float ri = norm ? 1.0f / sqrtf(blk_red(ss, false) / GD + eps) : 1.0f;
#pragma unroll
    for (int k = 0; k < 26; k++) R[(size_t)r * GD + threadIdx.x + 256 * k] = F2B(v[k] * ri);
}

// Fused sublayer epilogue + next prologue:
//   if Y:  R += postnorm(Y * ys)              (Wpost given: gain 1 + Wpost, eps_post; Wpost null: plain residual add)
//   X = rmsnorm(R) * (centered ? 1 + Wn : Wn)
//   snap: X /= g, g = amax(X)/2688, then NVFP4-snapped (what the W4A4 GEMMs consume); g goes to rs[r]
// grid M x 256
// Fast coalesced uint4 path when snap == 0 (8 bf16 per 16B load/store -> 8x fewer memory ops; exact snap16 path when snap != 0).
extern "C" __global__ void __launch_bounds__(256) gl_add_norm(const bf16* __restrict__ Y, const float* __restrict__ ys, bf16* __restrict__ R,
        const bf16* __restrict__ Wpost, float eps_post, const bf16* __restrict__ Wn, float eps, int centered, int snap,
        float* __restrict__ rs, bf16* __restrict__ X) { PDL_ENTRY
    const int r = blockIdx.x, t = threadIdx.x;
    bf16* rr = R + (size_t)r * GD; bf16* xr = X + (size_t)r * GD;
    if (!snap) {
        constexpr int NV = GD / 8; // 832 uint4s = 3*256 + 64
        float v[4][8]; float ss = 0.f;
        if (Y) {
            const uint4* yv = reinterpret_cast<const uint4*>(Y + (size_t)r * GD);
            uint4* rv = reinterpret_cast<uint4*>(rr);
            const uint4* wp = Wpost ? reinterpret_cast<const uint4*>(Wpost) : nullptr;
            const float sc = ys ? ys[r] : 1.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int idx = t + 256 * k;
                if (idx < NV) {
                    const uint4 q = yv[idx]; const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[j]));
                        v[k][2 * j] = f.x; v[k][2 * j + 1] = f.y; ss += f.x * f.x + f.y * f.y;
                    }
                }
            }
            const float ri = Wpost ? sc / sqrtf(blk_red(ss, false) / GD * sc * sc + eps_post) : sc;
            ss = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int idx = t + 256 * k;
                if (idx < NV) {
                    const uint4 rq = rv[idx]; const uint32_t ru[4] = {rq.x, rq.y, rq.z, rq.w};
                    uint32_t wu[4] = {0, 0, 0, 0};
                    if (wp) { const uint4 wq = wp[idx]; wu[0] = wq.x; wu[1] = wq.y; wu[2] = wq.z; wu[3] = wq.w; }
                    uint32_t out[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru[j]));
                        float p0 = v[k][2 * j] * ri, p1 = v[k][2 * j + 1] * ri;
                        if (wp) {
                            const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[j]));
                            p0 = RND(p0 * (1.f + wf.x)); p1 = RND(p1 * (1.f + wf.y));
                        }
                        const __nv_bfloat162 qb = __floats2bfloat162_rn(rf.x + p0, rf.y + p1);
                        out[j] = *reinterpret_cast<const uint32_t*>(&qb);
                        const float2 qf = __bfloat1622float2(qb);
                        v[k][2 * j] = qf.x; v[k][2 * j + 1] = qf.y; ss += qf.x * qf.x + qf.y * qf.y;
                    }
                    rv[idx] = make_uint4(out[0], out[1], out[2], out[3]);
                }
            }
        } else {
            const uint4* rv = reinterpret_cast<const uint4*>(rr);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int idx = t + 256 * k;
                if (idx < NV) {
                    const uint4 q = rv[idx]; const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[j]));
                        v[k][2 * j] = f.x; v[k][2 * j + 1] = f.y; ss += f.x * f.x + f.y * f.y;
                    }
                }
            }
        }
        const float ri = 1.0f / sqrtf(blk_red(ss, false) / GD + eps);
        const uint4* wnv = reinterpret_cast<const uint4*>(Wn);
        uint4* xv = reinterpret_cast<uint4*>(xr);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int idx = t + 256 * k;
            if (idx < NV) {
                const uint4 wq = wnv[idx]; const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
                uint32_t out[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[j]));
                    const float g0 = centered ? (1.f + wf.x) : wf.x, g1 = centered ? (1.f + wf.y) : wf.y;
                    const __nv_bfloat162 xb = __floats2bfloat162_rn(v[k][2 * j] * ri * g0, v[k][2 * j + 1] * ri * g1);
                    out[j] = *reinterpret_cast<const uint32_t*>(&xb);
                }
                xv[idx] = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
        return;
    }
    float v[26]; float ss = 0.f;
    if (Y) {
        const bf16* yr = Y + (size_t)r * GD;
        const float sc = ys ? ys[r] : 1.f;
#pragma unroll
        for (int k = 0; k < 26; k++) { v[k] = B2F(yr[t + 256 * k]); ss += v[k] * v[k]; }
        const float ri = Wpost ? sc / sqrtf(blk_red(ss, false) / GD * sc * sc + eps_post) : sc;
        ss = 0.f;
#pragma unroll
        for (int k = 0; k < 26; k++) {
            const int d = t + 256 * k;
            const float p = Wpost ? RND(v[k] * ri * (1.f + B2F(Wpost[d]))) : v[k] * ri;
            const bf16 q = F2B(B2F(rr[d]) + p);
            rr[d] = q; v[k] = B2F(q); ss += v[k] * v[k];
        }
    } else {
#pragma unroll
        for (int k = 0; k < 26; k++) { v[k] = B2F(rr[t + 256 * k]); ss += v[k] * v[k]; }
    }
    const float ri = 1.0f / sqrtf(blk_red(ss, false) / GD + eps);
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 26; k++) { const float w = B2F(Wn[t + 256 * k]); v[k] = RND(v[k] * ri * (centered ? 1.f + w : w)); am = fmaxf(am, fabsf(v[k])); }
    const float g = fmaxf(blk_red(am, true), 1e-12f) / 2688.f, gi = 1.f / g;
    if (t == 0) rs[r] = g;
#pragma unroll
    for (int k = 0; k < 26; k++) v[k] = snap16(v[k] * gi);
#pragma unroll
    for (int k = 0; k < 26; k++) xr[t + 256 * k] = F2B(v[k]);
}

// SwiGLU: act = silu(G * gs) * (U * gs); coalesced uint4 path when snap == 0, exact snap16 when snap != 0. grid M x 1024
extern "C" __global__ void __launch_bounds__(1024) gl_swiglu(const bf16* __restrict__ G, const bf16* __restrict__ U, const float* __restrict__ gs,
        int snap, float* __restrict__ rs, bf16* __restrict__ A) { PDL_ENTRY
    const size_t r = blockIdx.x; const int t = threadIdx.x;
    const float sc = gs ? gs[r] : 1.f;
    if (!snap) {
        constexpr int NV = GI / 8; // 2496 uint4s -> 3 iters/thread!
        const uint4* gv = reinterpret_cast<const uint4*>(G + r * GI);
        const uint4* uv = reinterpret_cast<const uint4*>(U + r * GI);
        uint4* av = reinterpret_cast<uint4*>(A + r * GI);
#pragma unroll
        for (int k = 0; k < 3; k++) {
            const int idx = t + 1024 * k;
            if (idx < NV) {
                const uint4 gq = gv[idx], uq = uv[idx];
                const uint32_t gu[4] = {gq.x, gq.y, gq.z, gq.w};
                const uint32_t uu[4] = {uq.x, uq.y, uq.z, uq.w};
                uint32_t out[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu[j]));
                    const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu[j]));
                    const float g0 = RND(gf.x * sc), u0 = RND(uf.x * sc);
                    const float g1 = RND(gf.y * sc), u1 = RND(uf.y * sc);
                    const __nv_bfloat162 ab = __floats2bfloat162_rn(RND(g0 / (1.f + expf(-g0))) * u0, RND(g1 / (1.f + expf(-g1))) * u1);
                    out[j] = *reinterpret_cast<const uint32_t*>(&ab);
                }
                av[idx] = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
        return;
    }
    float v[20]; float am = 0.f;
#pragma unroll
    for (int k = 0; k < 20; k++) {
        const int d = t + 1024 * k; v[k] = 0.f;
        if (d < GI) {
            const float g = RND(B2F(G[r * GI + d]) * sc), u = RND(B2F(U[r * GI + d]) * sc);
            v[k] = RND(RND(g / (1.f + expf(-g))) * u); am = fmaxf(am, fabsf(v[k]));
        }
    }
    const float g = fmaxf(blk_red(am, true), 1e-12f) / 2688.f, gi = 1.f / g;
    if (t == 0) rs[r] = g;
#pragma unroll
    for (int k = 0; k < 20; k++) v[k] = snap16(v[k] * gi);
#pragma unroll
    for (int k = 0; k < 20; k++) { const int d = t + 1024 * k; if (d < GI) A[r * GI + d] = F2B(v[k]); }
}

// Q/K RMS norm (per head; optional gains Qn/Kn; Q also * qs), RoPE when inv_freq is given, K/V into the slot's cache at pos (or rst[r]) & (cap-1).
// One warp per head: heads 0..nq-1 are queries (in place), nq..nq+nkv-1 the KV heads. grid ((nq + nkv + 7) / 8, M) x 256
extern "C" __global__ void __launch_bounds__(256) gl_attn_prep(bf16* __restrict__ Q, const bf16* __restrict__ K, const bf16* __restrict__ V, int nq, int nkv,
        const bf16* __restrict__ Qn, const bf16* __restrict__ Kn, float qs, const float* __restrict__ inv_freq,
        const int* __restrict__ rpos, const int* __restrict__ rslot, const int* __restrict__ rst, int cap, bf16* __restrict__ KC, bf16* __restrict__ VC) { PDL_ENTRY
    const size_t r = blockIdx.y; const int h = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (h >= nq + nkv) return;
    const bool isq = h < nq; const int kh = h - nq, pos = rpos[r];
    const bf16* src = isq ? Q + r * (nq * 128) + h * 128 : K + r * (nkv * 128) + kh * 128;
    const bf16* gn = isq ? Qn : Kn;
    float v[4]; float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) { v[j] = B2F(src[l + 32 * j]); ss += v[j] * v[j]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    const float ri = 1.0f / sqrtf(ss / 128.f + 1e-5f);
#pragma unroll
    for (int j = 0; j < 4; j++) { v[j] = RND(v[j] * ri * (gn ? B2F(gn[l + 32 * j]) : 1.f)); if (isq) v[j] = RND(v[j] * qs); }
    if (inv_freq) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float s, c; sincosf((float)pos * inv_freq[l + 32 * j], &s, &c);
            const float a = v[j], b = v[j + 2];
            v[j] = a * c - b * s; v[j + 2] = b * c + a * s;
        }
    }
    if (isq) {
#pragma unroll
        for (int j = 0; j < 4; j++) Q[r * (nq * 128) + h * 128 + l + 32 * j] = F2B(v[j]);
    } else {
        const size_t base = ((size_t)rslot[r] * cap + ((rst ? rst[r] : pos) & (cap - 1))) * (nkv * 128) + kh * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) { KC[base + l + 32 * j] = F2B(v[j]); VC[base + l + 32 * j] = V[r * (nkv * 128) + kh * 128 + l + 32 * j]; }
    }
}

// ---- shared-KV attention. All query heads of one KV head and up to NW*16/HPK consecutive rows of one slot scan the keys together,
// so a key is read once per block however many rows are verified. Tensor cores for Q K^T and P V, online softmax in registers.
// blk[b] = (first row, rows, slot, noncausal end position or 0). Partials (m, l, o[128]) per split go to tmp; gl_attn_red merges.
__device__ __forceinline__ void cp16(void* dst, const void* src, bool v) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
    if (v) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
}
__device__ __forceinline__ uint32_t pk(float a, float b) { const __nv_bfloat162 x = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&x); }
// TREE: blk.w = last committed position P. The rows are nodes of draft trees; node n of a slot stores its K/V at P + 1 + n, and byte d of a
// row's path is the node it has at position P + 1 + d (255: none). Keys after P are looked up through the path into the tile place they
// would have in plain decoding, so the result is bit-identical to it.
template <int HPK, int NW, bool TREE>
__device__ __forceinline__ void attn_impl(const bf16* __restrict__ Q, const bf16* __restrict__ KC, const bf16* __restrict__ VC, const int* __restrict__ rpos,
        const int4* blk, const uint8_t* path, int nkv, int cap, int win, float* __restrict__ tmp) {
    constexpr int BC = 32, TN = 32;
    __shared__ __align__(16) bf16 sK[(TREE ? BC + TN : BC) * 128]; __shared__ __align__(16) bf16 sV[(TREE ? BC + TN : BC) * 128];
    const int kh = blockIdx.x, sp = blockIdx.z, ns = gridDim.z, nq = nkv * HPK;
    const int4 bk = blk[blockIdx.y];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    int tk[2], hd[2]; bool has[2]; int lo[2], hi[2]; size_t row[2];
    const int p0 = TREE ? bk.w : rpos[bk.x]; int pl = p0 + bk.y - 1; const int own = min(warp * 16 / HPK, bk.y - 1);
    if (TREE) { pl = p0; for (int i = 0; i < bk.y; i++) pl = max(pl, rpos[bk.x + i]); }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int qr = warp * 16 + g + 8 * i; tk[i] = qr / HPK; hd[i] = kh * HPK + qr % HPK; has[i] = tk[i] < bk.y;
        const int p = TREE ? rpos[bk.x + own] : p0 + tk[i]; hi[i] = !TREE && bk.w ? bk.w - 1 : p; lo[i] = win ? max(0, p + 1 - win) : 0; row[i] = bk.x + (has[i] ? tk[i] : 0);
    }
    const int k0 = win ? max(0, p0 + 1 - win) : 0, kend = !TREE && bk.w ? bk.w : pl + 1, t0 = k0 / BC, tn = (kend + BC - 1) / BC;
    // tile t = keys [32 t, 32 t + 32) by absolute position, split = t % ns: a row adds its tiles in an order that does not depend on the
    // rows it shares a block or pass with, so its result is bit-identical in any pass with the same ns
    const int tf = t0 + ((sp - t0) % ns + ns) % ns, n = tf < tn ? (tn - tf + ns - 1) / ns : 0;
    uint32_t qa[8][4];
    {
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Q + (row[0] * nq + hd[0]) * 128);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Q + (row[1] * nq + hd[1]) * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ks++) { qa[ks][0] = q0[ks * 8 + t4]; qa[ks][1] = q1[ks * 8 + t4]; qa[ks][2] = q0[ks * 8 + 4 + t4]; qa[ks][3] = q1[ks * 8 + 4 + t4]; }
    }
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) { o[nt][0] = 0.f; o[nt][1] = 0.f; o[nt][2] = 0.f; o[nt][3] = 0.f; }
    float mr[2] = {-INFINITY, -INFINITY}, lr[2] = {0.f, 0.f};
    const bf16* kc = KC + ((size_t)bk.z * cap * nkv + kh) * 128; const bf16* vc = VC + ((size_t)bk.z * cap * nkv + kh) * 128;
    constexpr int NT = NW * 32, NC = (BC * 16 + NT - 1) / NT;
    auto load = [&](bf16* sm, const bf16* gb, int it) {
        const int kb = (tf + it * ns) * BC, cn = min(BC, (TREE ? p0 + 1 : kend) - kb);
#pragma unroll
        for (int j = 0; j < NC; j++) {
            const int i = tid + j * NT, kk = i >> 4, pc = i & 15; const bool v = kk < cn;
            const size_t sps = v ? ((kb + kk) & (cap - 1)) : 0;
            cp16(sm + (kk * 16 + (pc ^ (kk & 7))) * 8, gb + sps * nkv * 128 + pc * 8, v);
        }
        if (TREE && kb + BC > p0 + 1) {
#pragma unroll
            for (int j = 0; j < (TN * 16 + NT - 1) / NT; j++) {
                const int i = tid + j * NT, kk = i >> 4, pc = i & 15; if (kk >= TN) break;
                cp16(sm + ((BC + kk) * 16 + (pc ^ (kk & 7))) * 8, gb + (size_t)((p0 + 1 + kk) & (cap - 1)) * nkv * 128 + pc * 8, true);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // shared-memory row of the tile's key kr
    auto place = [&](int kb, int kr) { const int d = kb + kr - p0 - 1; if (!TREE || d < 0) return kr; const int q = d < 16 ? path[(bk.x + own) * 16 + d] : 255; return q < TN ? BC + q : kr; };
    if (n > 0) load(sK, kc, 0);
    for (int it = 0; it < n; it++) {
        const int kb = (tf + it * ns) * BC, cn = min(BC, kend - kb);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load(sV, vc, it);
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
            const int kr = place(kb, nt * 8 + (lane & 7)), hf = (lane >> 3) & 1;
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                const uint32_t ad = (uint32_t)__cvta_generic_to_shared(sK + (kr * 16 + ((ks * 2 + hf) ^ (kr & 7))) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(ad));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(a), "+f"(b), "+f"(c), "+f"(d) : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
            }
            const int i0 = nt * 8 + 2 * t4, kp = kb + i0; constexpr float S = 0.08838834764831845f;
            sc[nt][0] = (has[0] && i0 < cn && kp >= lo[0] && kp <= hi[0]) ? a * S : -INFINITY;
            sc[nt][1] = (has[0] && i0 + 1 < cn && kp + 1 >= lo[0] && kp + 1 <= hi[0]) ? b * S : -INFINITY;
            sc[nt][2] = (has[1] && i0 < cn && kp >= lo[1] && kp <= hi[1]) ? c * S : -INFINITY;
            sc[nt][3] = (has[1] && i0 + 1 < cn && kp + 1 >= lo[1] && kp + 1 <= hi[1]) ? d * S : -INFINITY;
        }
        float mn[2]; bool act[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            float mc = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) mc = fmaxf(mc, fmaxf(sc[nt][2 * i], sc[nt][2 * i + 1]));
            mc = fmaxf(mc, __shfl_xor_sync(~0u, mc, 1)); mc = fmaxf(mc, __shfl_xor_sync(~0u, mc, 2));
            act[i] = mc > -1e30f; mn[i] = act[i] ? fmaxf(mr[i], mc) : mr[i];
            const float al = act[i] ? (mr[i] > -1e30f ? expf(mr[i] - mn[i]) : 0.f) : 1.f;
            lr[i] *= al; mr[i] = mn[i];
#pragma unroll
            for (int nt = 0; nt < 16; nt++) { o[nt][2 * i] *= al; o[nt][2 * i + 1] *= al; }
        }
        uint32_t pa[2][4]; float ps[2] = {0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 2; ks++)
#pragma unroll
            for (int i = 0; i < 2; i++) {
                float p[4];
#pragma unroll
                for (int j = 0; j < 4; j++) { const float s = sc[2 * ks + (j >> 1)][2 * i + (j & 1)]; p[j] = s > -1e30f ? RND(expf(s - mn[i])) : 0.f; ps[i] += p[j]; }
                pa[ks][i] = pk(p[0], p[1]); pa[ks][2 + i] = pk(p[2], p[3]);
            }
#pragma unroll
        for (int i = 0; i < 2; i++) { ps[i] += __shfl_xor_sync(~0u, ps[i], 1); ps[i] += __shfl_xor_sync(~0u, ps[i], 2); lr[i] += ps[i]; }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (it + 1 < n) load(sK, kc, it + 1);
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int vr = place(kb, ks * 16 + (lane & 15));
#pragma unroll
            for (int nt = 0; nt < 16; nt++) {
                const uint32_t ad = (uint32_t)__cvta_generic_to_shared(sV + (vr * 16 + (nt ^ (vr & 7))) * 8);
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(ad));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(o[nt][0]), "+f"(o[nt][1]), "+f"(o[nt][2]), "+f"(o[nt][3]) : "r"(pa[ks][0]), "r"(pa[ks][1]), "r"(pa[ks][2]), "r"(pa[ks][3]), "r"(b0), "r"(b1));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) if (has[i]) {
        float* d = tmp + ((row[i] * nq + hd[i]) * ns + sp) * 132;      // 132: keeps the vector part 16-byte aligned
        if (t4 == 0) { d[0] = mr[i]; d[1] = lr[i]; }
#pragma unroll
        for (int nt = 0; nt < 16; nt++) *reinterpret_cast<float2*>(d + 4 + nt * 8 + 2 * t4) = make_float2(o[nt][2 * i], o[nt][2 * i + 1]);
    }
}
#define ATTN(NAME, HPK, NW) extern "C" __global__ void __launch_bounds__(NW * 32) NAME(const bf16* __restrict__ Q, const bf16* __restrict__ KC, const bf16* __restrict__ VC, \
    const int* __restrict__ rpos, const int4* blk, int nkv, int cap, int win, float* __restrict__ tmp) { PDL_ENTRY attn_impl<HPK, NW, false>(Q, KC, VC, rpos, blk, nullptr, nkv, cap, win, tmp); }
ATTN(gl_attn_t8, 16, 8)      // target, 8 rows per block
ATTN(gl_attn_t4, 16, 4)      // target, 4 rows per block
ATTN(gl_attn_t16, 16, 16)    // target, prompt passes: 16 rows per block, so each key is read half as often
ATTN(gl_attn_d16, 4, 4)      // drafter, 16 rows per block
extern "C" __global__ void __launch_bounds__(256) gl_attn_tree(const bf16* __restrict__ Q, const bf16* __restrict__ KC, const bf16* __restrict__ VC,
    const int* __restrict__ rpos, const int4* blk, const uint8_t* path, int nkv, int cap, int win, float* __restrict__ tmp) { PDL_ENTRY attn_impl<16, 8, true>(Q, KC, VC, rpos, blk, path, nkv, cap, win, tmp); }

// Move the K/V of an accepted tree path to consecutive places. e[i] = (slot, first place, n, -), node numbers in src[i * 16 ..]. grid (buffers, slots) x 256
extern "C" __global__ void gl_compact(bf16* const* bufs, const int4* e, const int* src, int cap, int nkv) { PDL_ENTRY
    const int4 x = e[blockIdx.y]; const int k = threadIdx.x >> 4, c = threadIdx.x & 15, h = blockIdx.x % nkv;
    uint4* b = reinterpret_cast<uint4*>(bufs[blockIdx.x / nkv] + (size_t)x.x * cap * nkv * 128 + h * 128) + c;
    uint4 v; if (k < x.z) v = b[(size_t)(x.y + src[blockIdx.y * 16 + k]) * nkv * 16];
    __syncthreads();
    if (k < x.z) b[(size_t)(x.y + k) * nkv * 16] = v;
}

// merge splits; O = bf16(o / l) [* sigmoid(G)]. One warp per head. grid (nq / 8, M) x 256
extern "C" __global__ void __launch_bounds__(256) gl_attn_red(const float* __restrict__ tmp, int ns, int nq, const bf16* __restrict__ G, bf16* __restrict__ O) { PDL_ENTRY
    const size_t r = blockIdx.y; const int h = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    const float* b = tmp + (r * nq + h) * ns * 132;
    float m = -INFINITY, L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < ns; s++) m = fmaxf(m, b[(size_t)s * 132]);
    for (int s = 0; s < ns; s++) {
        const float* p = b + (size_t)s * 132; const float ms = p[0]; if (!(ms > -1e30f)) continue;
        const float w = expf(ms - m); L += w * p[1];
        const float4 v = *reinterpret_cast<const float4*>(p + 4 + 4 * l);
        o[0] += w * v.x; o[1] += w * v.y; o[2] += w * v.z; o[3] += w * v.w;
    }
    const float inv = 1.f / L; const size_t at = (r * nq + h) * 128 + 4 * l;
#pragma unroll
    for (int j = 0; j < 4; j++) { float v = RND(o[j] * inv); if (G) v *= RND(1.f / (1.f + expf(-B2F(G[at + j])))); O[at + j] = F2B(v); }
}

// Sampling candidates per row: every token whose raw logit falls in the histogram bins that hold the top `want`, unordered (host sorts),
// and Z = sum over the whole vocabulary of exp((f(x) - f(max)) / T), f = the soft cap. n > cap: the caller must take the full row. grid M x 512
extern "C" __global__ void __launch_bounds__(512) gl_cands(const float* __restrict__ L, int V, int want, int cap, float mul, float sc, const float* __restrict__ T,
        int* __restrict__ cnt, float* __restrict__ zz, int* __restrict__ ids, float* __restrict__ vals) { PDL_ENTRY
    const size_t r = blockIdx.x; const float* x = L + r * V; const int t = threadIdx.x;
    __shared__ int hist[512]; __shared__ int cut;
    float mx = -INFINITY;
    for (int i = t; i < V; i += 512) mx = fmaxf(mx, x[i]);
    // blk_red's max starts from 0 for unused lanes, so shift by hand: 512 threads = 16 warps < 32 lanes
    { __shared__ float s[512]; s[t] = mx; __syncthreads(); for (int k = 256; k > 0; k >>= 1) { if (t < k) s[t] = fmaxf(s[t], s[t + k]); __syncthreads(); } mx = s[0]; __syncthreads(); }
    hist[t] = 0; __syncthreads();
    const float fm = sc * tanhf(mx * mul / sc), it = 1.f / fmaxf(T[r], 1e-5f);
    float z = 0.f;
    for (int i = t; i < V; i += 512) {
        const float v = x[i], d = (mx - v) * 2.f; if (d < 511.f) atomicAdd(&hist[(int)d], 1);
        z += expf((sc * tanhf(v * mul / sc) - fm) * it);
    }
    z = blk_red(z, false);
    if (t == 0) { int c = 0, b = 0; for (; b < 511; b++) { c += hist[b]; if (c >= want) break; } cut = b; cnt[r] = 0; zz[r] = z; }
    __syncthreads();
    const float c1 = (float)(cut + 1);
    for (int i = t; i < V; i += 512) if ((mx - x[i]) * 2.f < c1) { const int k = atomicAdd(&cnt[r], 1); if (k < cap) { ids[r * cap + k] = i; vals[r * cap + k] = x[i]; } }
}

// ---- small row copies: rows idx[i] (or i when idx is null) of S [.][lds] cols [so, so+n) -> D [i][ldd] at do. grid ((n + 255) / 256, M) x 256
extern "C" __global__ void gl_copy(const bf16* __restrict__ S, int lds, int so, const int* __restrict__ idx, bf16* __restrict__ Dst, int ldd, int dof, int n) { PDL_ENTRY
    const int e = blockIdx.x * 256 + threadIdx.x; const size_t i = blockIdx.y; if (e >= n) return;
    Dst[i * ldd + dof + e] = S[(size_t)(idx ? idx[i] : (int)i) * lds + so + e];
}
// drafter: 2-tap grouped (16) dynamic depthwise conv along each block of B rows. C [M][1664] = [side 2][tap 2][group 416]; base [2][2][D]. grid (26, M) x 256
extern "C" __global__ void gl_conv(const bf16* __restrict__ X, const bf16* __restrict__ C, const bf16* __restrict__ base, int B, int side, bf16* __restrict__ Y) { PDL_ENTRY
    const int d = blockIdx.x * 256 + threadIdx.x, g = d >> 4; const size_t r = blockIdx.y;
    const float c0 = B2F(base[(side * 2) * GD + d]) + B2F(C[r * 1664 + (side * 2) * 416 + g]), c1 = B2F(base[(side * 2 + 1) * GD + d]) + B2F(C[r * 1664 + (side * 2 + 1) * 416 + g]);
    const float x1 = (int)(r % B) ? B2F(X[(r - 1) * GD + d]) : 0.f;
    Y[r * GD + d] = F2B(c0 * B2F(X[r * GD + d]) + c1 * x1);
}

// ---- decode-size GEMM for NVFP4 weights and bf16 activations, 5..32 rows: every weight is read from DRAM once per pass.
// Original work. An e2m1 code c, put at bit 6 of a bf16 word, is the bf16 number value(c) * 2^-126 (subnormals included), so one packed
// multiply with scale * 2^116 decodes and scales two weights at once, exactly (7 significant bits); 2^10 moves into the output scale.
__device__ __forceinline__ uint32_t w4_two(uint32_t c, __nv_bfloat162 s) {     // two codes (bits 0-7) -> bf16x2
    const uint32_t t = (c * 0x1001u) & 0x000F000Fu;
    const uint32_t v = ((t << 6) & 0x01C001C0u) | ((t << 12) & 0x80008000u);
    const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v), s);
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ __nv_bfloat162 w4_scale(uint32_t b) {               // e4m3 byte -> bf16x2 of scale * 2^116
    __nv_fp8_e4m3 v; v.__x = (__nv_fp8_storage_t)(b & 0xffu);
    const float s = float(v) * 0x1p116f; return __floats2bfloat162_rn(s, s);
}
struct G4Mat { const uint8_t* w; const uint8_t* s; void* y; float g; int n, b0, f32; };
struct G4Args { G4Mat m[4]; int nm, ks; };   // ks > 1 (one matrix): grid.y column ranges, partial sums [ks][M][n] f32, merged by gl_g4_sum
// 64 weight rows per block (4 warps x 16), read in contiguous runs of G4_RUN bytes per row through shared memory: long runs are what lets
// GB10's memory reach its read roof. grid (sum of blocks, 1) x 128
#ifndef G4_RUN
#define G4_RUN 256
#endif
// XS: the activations also go through shared memory, read once per block instead of once per warp (for inputs too wide for L1)
template <int CT, int ST, bool XS, int RUN>
__device__ __forceinline__ void g4_impl(uint4 (*sX)[CT * 8][RUN / 4], uint4 (*sW)[64][RUN / 16], uint4 (*sS)[64 * RUN / 128], const G4Args& a, const bf16* __restrict__ X, int K, int M) {
    int i = 0; while (i + 1 < a.nm && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const int K0 = K / a.ks * blockIdx.y;      // first column of this block's range
    const G4Mat& mt = a.m[i];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nb = (blockIdx.x - mt.b0) * 64, n0 = nb + warp * 16;
    constexpr int KR = RUN * 2, PC = RUN / 16;
    float acc[CT][4]; const bf16* xc[CT]; bool any[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; any[c] = c * 8 < M; xc[c] = X + (size_t)min(c * 8 + g, M - 1) * K + K0 + 32 * t; }
    const int nk = K / a.ks / KR; const uint8_t* gw = mt.w + (K0 >> 1); const uint8_t* gs = mt.s + (K0 >> 4);
    auto load = [&](int q) {
        uint4 (*w)[PC] = sW[q % ST]; uint4* sc = sS[q % ST];
#pragma unroll
        for (int j = 0; j < 64 * PC / 128; j++) { const int e = tid + 128 * j, r = e / PC, c = e % PC, n = min(nb + r, mt.n - 1); cp16(&w[r][c], gw + (size_t)n * (K >> 1) + (size_t)q * RUN + 16 * c, true); }
#pragma unroll
        for (int j = 0; j < (64 * PC / 8 + 127) / 128; j++) { const int e = tid + 128 * j, r = e / (PC / 8), c = e % (PC / 8); if (e >= 64 * PC / 8) break; const int n = min(nb + r, mt.n - 1); cp16(&sc[e], gs + (size_t)n * (K >> 4) + (size_t)q * (RUN / 8) + 16 * c, true); }
        if (XS) {
            constexpr int XP = RUN / 4;     // 16-byte pieces per row and run
#pragma unroll
            for (int j = 0; j < CT * 8 * XP / 128; j++) { const int e = tid + 128 * j, r = e / XP, c = e % XP; if (r < M) cp16(&sX[q % ST][r][c], X + (size_t)r * K + K0 + (size_t)q * KR + 8 * c, true); }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll
    for (int q = 0; q < ST - 1; q++) if (q < nk) load(q); else asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        if (ST == 2) asm volatile("cp.async.wait_group 0;" ::: "memory"); else asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (q + ST - 1 < nk) load(q + ST - 1); else asm volatile("cp.async.commit_group;" ::: "memory");
        const uint8_t *ra = reinterpret_cast<const uint8_t*>(sW[q % ST][warp * 16 + g]) + 16 * t, *rb = reinterpret_cast<const uint8_t*>(sW[q % ST][warp * 16 + g + 8]) + 16 * t;
        const uint8_t *ca_ = reinterpret_cast<const uint8_t*>(sS[q % ST]) + (warp * 16 + g) * (RUN / 8) + 2 * t, *cb_ = ca_ + 8 * (RUN / 8);
#pragma unroll
        for (int u = 0; u < KR / 128; u++) {
            const int k = q * KR + u * 128;
            const uint4 A = *reinterpret_cast<const uint4*>(ra + 64 * u), Bq = *reinterpret_cast<const uint4*>(rb + 64 * u);
            const uint32_t sa = *reinterpret_cast<const uint16_t*>(ca_ + 8 * u), sb = *reinterpret_cast<const uint16_t*>(cb_ + 8 * u);
            uint32_t w[8][4];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const __nv_bfloat162 sA = w4_scale(sa >> (8 * h)), sB = w4_scale(sb >> (8 * h));
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const uint32_t ca = h ? (j ? A.w : A.z) : (j ? A.y : A.x), cb = h ? (j ? Bq.w : Bq.z) : (j ? Bq.y : Bq.x);
                    const int s = 4 * h + 2 * j;
                    w[s][0] = w4_two(ca & 0xffu, sA); w[s][2] = w4_two((ca >> 8) & 0xffu, sA); w[s + 1][0] = w4_two((ca >> 16) & 0xffu, sA); w[s + 1][2] = w4_two(ca >> 24, sA);
                    w[s][1] = w4_two(cb & 0xffu, sB); w[s][3] = w4_two((cb >> 8) & 0xffu, sB); w[s + 1][1] = w4_two((cb >> 16) & 0xffu, sB); w[s + 1][3] = w4_two(cb >> 24, sB);
                }
            }
#pragma unroll
            for (int c = 0; c < CT; c++) if (any[c]) {
                uint32_t x[16];
                if (XS) {
                    const uint4* xp = &sX[q % ST][min(c * 8 + g, M - 1)][u * 16 + 4 * t];
#pragma unroll
                    for (int j = 0; j < 4; j++) { const uint4 v = xp[j]; x[4 * j] = v.x; x[4 * j + 1] = v.y; x[4 * j + 2] = v.z; x[4 * j + 3] = v.w; }
                } else
#pragma unroll
                for (int j = 0; j < 4; j++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x[4 * j]), "=r"(x[4 * j + 1]), "=r"(x[4 * j + 2]), "=r"(x[4 * j + 3]) : "l"(xc[c] + k + 8 * j));
#pragma unroll
                for (int s = 0; s < 8; s++)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3]) : "r"(w[s][0]), "r"(w[s][1]), "r"(w[s][2]), "r"(w[s][3]), "r"(x[2 * s]), "r"(x[2 * s + 1]));
            }
        }
        __syncthreads();
    }
    const float sc = mt.g * 1024.f;
#pragma unroll
    for (int c = 0; c < CT; c++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int n = n0 + g + 8 * h, m = c * 8 + 2 * t + j; if (n >= mt.n || m >= M) continue;
                const float v = acc[c][2 * h + j] * sc; const size_t at = ((size_t)blockIdx.y * M + m) * mt.n + n;
                if (mt.f32) reinterpret_cast<float*>(mt.y)[at] = v; else reinterpret_cast<bf16*>(mt.y)[at] = F2B(v);
            }
}
#define G4(CT) extern "C" __global__ void __launch_bounds__(128) gl_g4_c##CT(const G4Args a, const bf16* __restrict__ X, int K, int M) { PDL_ENTRY \
    __shared__ __align__(16) uint4 sW[3][64][G4_RUN / 16]; __shared__ __align__(16) uint4 sS[3][64 * G4_RUN / 128]; g4_impl<CT, 3, false, G4_RUN>(nullptr, sW, sS, a, X, K, M); }
#define G4X(CT, ST, RUN) extern "C" __global__ void __launch_bounds__(128) gl_g4x_c##CT(const G4Args a, const bf16* __restrict__ X, int K, int M) { PDL_ENTRY \
    __shared__ __align__(16) uint4 sX[ST][CT * 8][RUN / 4]; __shared__ __align__(16) uint4 sW[ST][64][RUN / 16]; __shared__ __align__(16) uint4 sS[ST][64 * RUN / 128]; \
    g4_impl<CT, ST, true, RUN>(sX, sW, sS, a, X, K, M); }
G4(1) G4(2) G4(3) G4(4)
G4X(1, 3, 256) G4X(2, 2, 256) G4X(3, 2, 256) G4X(4, 3, 128)      // static shared memory ends at 99 KB
extern "C" __global__ void gl_g4_sum(const float* __restrict__ P, int ks, int M, int n, bf16* __restrict__ Y) { PDL_ENTRY
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x, tot = (size_t)M * n; if (e >= tot) return;
    float v = 0.f; for (int k = 0; k < ks; k++) v += P[k * tot + e];
    Y[e] = F2B(v);
}
// Gather unmodified NVFP4 rows (codes + scales) for the drafter's compact ASCII+special sub-head (zero requanting!).
// grid (n_sub, 1) x 256. Each block copies one row of W [K/2 bytes] and S [K/16 bytes].
extern "C" __global__ void __launch_bounds__(256) gl_gather_fp4(
        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const int* __restrict__ ids, int K, int n_sub,
        uint8_t* __restrict__ Wo, uint8_t* __restrict__ So) { PDL_ENTRY
    const int r = blockIdx.x; if (r >= n_sub) return;
    const size_t src = (size_t)ids[r], wb = (size_t)(K >> 1), sb = (size_t)(K >> 4);
    const uint4* sw = reinterpret_cast<const uint4*>(W + src * wb);
    uint4* dw = reinterpret_cast<uint4*>(Wo + (size_t)r * wb);
    for (int i = threadIdx.x; i < (int)(wb >> 4); i += 256) dw[i] = sw[i];
    const uint4* ss = reinterpret_cast<const uint4*>(S + src * sb);
    uint4* ds = reinterpret_cast<uint4*>(So + (size_t)r * sb);
    for (int i = threadIdx.x; i < (int)(sb >> 4); i += 256) ds[i] = ss[i];
}

// every (code pair, scale) through the fast decode against plain arithmetic; bad = mismatches. grid 128 x 256
extern "C" __global__ void gl_w4_check(int* bad) { PDL_ENTRY
    const uint32_t c = threadIdx.x, s = blockIdx.x; if (s == 127) return;
    const uint32_t r = w4_two(c, w4_scale(s)); __nv_fp8_e4m3 v; v.__x = s;
    for (int h = 0; h < 2; h++) {
        const uint32_t q = (c >> (4 * h)) & 15u, m = q & 7u; const float a = m < 4 ? m * 0.5f : (m < 6 ? (float)(m - 2) : (float)(2 * m - 8));
        const float want = (q & 8u ? -a : a) * float(v); bf16 b; const uint16_t u = (uint16_t)(r >> (16 * h)); b = *reinterpret_cast<const bf16*>(&u);
        if (B2F(b) * 1024.f != want) atomicAdd(bad, 1);
    }
}
