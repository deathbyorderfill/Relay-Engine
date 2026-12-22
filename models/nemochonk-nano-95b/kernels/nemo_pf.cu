// NemoChonk Nano prompt-reading (prefill) kernels: passes of >= 32 rows.
//   * routed experts: device grouping into (expert, start, count <= 64) tiles, both stages on the MXFP8 tensor-core MMA. The MXFP4
//     weights widen to FP8 exactly (E2M1 fields fit E4M3, uniform factor 2^-6) and the activations are FP8 already, so the
//     arithmetic is that of the bf16 kernels without their rounding-free but slower number format.
//   * GDP recurrence: one thread owns a whole 128-value state row, so nothing inside a token crosses threads. Same operations in
//     the same order as nm_gdp_rec9 (bit-identical).
//   * attention: every row reads only the keys it attends to (at most 2048), 16 heads at once on the bf16 MMA.
//   * indexer: scores and head combination in one kernel; exact top-2048 with three histogram passes.
// Every kernel writes a result that depends only on the row's own inputs, never on thread timing.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
struct ExpTab { const uint8_t* w1; const uint8_t* s1; const uint8_t* w2; const uint8_t* s2; };
constexpr int TT = 64;      // tokens per expert tile

template <int SEL>
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
}
__device__ __forceinline__ void mma8s(int sel, float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    if (sel == 0) mma8<0>(c, a0, a1, a2, a3, b0, b1, sfa, sfb); else if (sel == 1) mma8<1>(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
    else if (sel == 2) mma8<2>(c, a0, a1, a2, a3, b0, b1, sfa, sfb); else mma8<3>(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
}
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_all() { asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ uint4 ldg16(const void* p) {
    uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint32_t ldg4(const void* p) {
    uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
// four E2M1 codes in the low 16 bits (low nibble first) -> four E4M3 bytes holding value * 2^-6 (s.ee.m -> s.00ee.m00)
__device__ __forceinline__ uint32_t widen4(uint32_t u) {
    u &= 0xFFFFu;
    u = (u | (u << 8)) & 0x00FF00FFu;
    u = (u | (u << 4)) & 0x0F0F0F0Fu;
    return ((u & 0x07070707u) << 2) | ((u & 0x08080808u) << 4);
}
// 4x4 byte transpose: out[r] byte j = in[j] byte r
__device__ __forceinline__ void tr4(const uint32_t* a, uint32_t* o) {
    const uint32_t t0 = __byte_perm(a[0], a[1], 0x5140), t1 = __byte_perm(a[0], a[1], 0x7362);
    const uint32_t t2 = __byte_perm(a[2], a[3], 0x5140), t3 = __byte_perm(a[2], a[3], 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410); o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410); o[3] = __byte_perm(t1, t3, 0x7632);
}

// ---------------------------------------------------------------- grouping of the P = 10 m (row, k) pairs by expert
// counts and tiles: est[e] = first sorted index of expert e (est[512] = P); tl[3 j] = (expert, start, count <= 64); nt[0] = tiles.
// grid 1, block 1024
extern "C" __global__ void np_tiles(const int* __restrict__ ids, int P, int* __restrict__ est, int* __restrict__ tl, int* __restrict__ nt) { PDL_ENTRY
    __shared__ int cnt[512];
    const int tid = threadIdx.x;
    if (tid < 512) cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 1024) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0, j = 0;
        for (int e = 0; e < 512; e++) {
            est[e] = s;
            const int c = cnt[e];
            for (int o = 0; o < c; o += TT, j++) { tl[3 * j] = e; tl[3 * j + 1] = s + o; tl[3 * j + 2] = min(TT, c - o); }
            s += c;
        }
        est[512] = s; nt[0] = j;
    }
}
// prs[est[e] ..] = the pairs of expert e in ascending order.  grid 512 (one block per expert), block 256
extern "C" __global__ void np_fill(const int* __restrict__ ids, int P, const int* __restrict__ est, int* __restrict__ prs) { PDL_ENTRY
    __shared__ int wc[8];
    const int e = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, end = est[e + 1];
    int base = est[e];
    if (base == end) return;
    for (int p0 = 0; p0 < P; p0 += 256) {
        const int p = p0 + tid;
        const bool hit = p < P && ids[p] == e;
        const uint32_t mk = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) wc[w] = __popc(mk);
        __syncthreads();
        int before = 0, all = 0;
#pragma unroll
        for (int q = 0; q < 8; q++) { const int c = wc[q]; if (q < w) before += c; all += c; }
        if (hit) prs[base + before + __popc(mk & ((1u << lane) - 1u))] = p;
        base += all;
        __syncthreads();
        if (base == end) break;
    }
}

// ---------------------------------------------------------------- experts, stage 1 (768 -> 4096) + activation + FP8 snap
// tile = 128 output rows x 64 tokens, three stages of 256 columns; the next stage's weights (packed MXFP4) and activations are
// requested into registers before the current stage is multiplied.
// Zq [m][768] e4m3, Zs [m][24] ue8m0 -> Aq [sorted pair][4096] e4m3, As [sorted pair][128] ue8m0.
// grid (32, tiles), block 256, dynamic shared memory NP_E1_SM
constexpr int E1_WS = 144, E1_XS = 288;
constexpr int E1_X = 128 * E1_WS, E1_SW = E1_X + TT * E1_XS, E1_SX = E1_SW + 128 * 8, NP_E1_SM = E1_SX + TT * 8;
extern "C" __global__ void __launch_bounds__(256) np_e1(const ExpTab* tab, const int* tl, const int* nt, const int* prs, const uint8_t* Zq, const uint8_t* Zs,
                                                       uint8_t* Aq, uint8_t* As) { PDL_ENTRY
    if ((int)blockIdx.y >= nt[0]) return;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = tl[3 * blockIdx.y], start = tl[3 * blockIdx.y + 1], cnt = tl[3 * blockIdx.y + 2], nb = blockIdx.x * 128;
    const ExpTab tb = tab[e];
    const uint8_t* W = tb.w1 + (size_t)nb * 384; const uint8_t* S = tb.s1 + (size_t)nb * 24;
    const int ntile = (cnt + 7) >> 3;
    // thread -> its four activation pieces: tokens (tid >> 4) + 16 r, 16 B piece tid & 15; weights: rows (tid >> 3) + 32 r, piece tid & 7
    int xr[4];
#pragma unroll
    for (int r = 0; r < 4; r++) { const int tok = (tid >> 4) + 16 * r; xr[r] = tok < cnt ? prs[start + tok] / 10 : -1; }
    uint4 rw[4], rx[4]; uint2 rs, rz;
    const int zr = tid < cnt && tid < TT ? prs[start + tid] / 10 : -1;
    auto load = [&](int it) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            rw[r] = ldg16(W + (size_t)((tid >> 3) + 32 * r) * 384 + it * 128 + (tid & 7) * 16);
            rx[r] = xr[r] >= 0 ? ldg16(Zq + (size_t)xr[r] * 768 + it * 256 + (tid & 15) * 16) : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) rs = *reinterpret_cast<const uint2*>(S + tid * 24 + it * 8);
        if (tid < TT) rz = zr >= 0 ? *reinterpret_cast<const uint2*>(Zs + (size_t)zr * 24 + it * 8) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    float acc[8][4];
#pragma unroll
    for (int c = 0; c < 8; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int r0 = warp * 16 + g;
    uint8_t* xsm = sm + E1_X;
    load(0);
#pragma unroll 1
    for (int it = 0; it < 3; it++) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; r++) {
            *reinterpret_cast<uint4*>(sm + ((tid >> 3) + 32 * r) * E1_WS + (tid & 7) * 16) = rw[r];
            *reinterpret_cast<uint4*>(xsm + ((tid >> 4) + 16 * r) * E1_XS + (tid & 15) * 16) = rx[r];
        }
        if (tid < 128) reinterpret_cast<uint2*>(sm + E1_SW)[tid] = rs;
        if (tid < TT) reinterpret_cast<uint2*>(sm + E1_SX)[tid] = rz;
        __syncthreads();
        if (it + 1 < 3) load(it + 1);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            uint32_t sfa = 0u, sfb[8];
            if (t < 2) sfa = lds32(sm + E1_SW + (r0 + 8 * t) * 8 + p * 4);
#pragma unroll
            for (int c = 0; c < 8; c++) sfb[c] = t == 0 ? lds32(sm + E1_SX + (c * 8 + g) * 8 + p * 4) : 0u;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int b = p * 4 + q;
                const uint32_t u0 = lds32(sm + r0 * E1_WS + b * 16 + 4 * t), u1 = lds32(sm + (r0 + 8) * E1_WS + b * 16 + 4 * t);
                const uint32_t a0 = widen4(u0), a2 = widen4(u0 >> 16), a1 = widen4(u1), a3 = widen4(u1 >> 16);
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    if (c >= ntile) break;
                    const uint2 x = *reinterpret_cast<const uint2*>(xsm + (c * 8 + g) * E1_XS + b * 32 + 8 * t);
                    mma8s(q, acc[c], a0, a1, a2, a3, x.x, x.y, sfa, sfb[c]);
                }
            }
        }
    }
    __syncthreads();
    // activation (clamped squared ReLU, rounded to bf16), then FP8 per 32 outputs
    bf16* y = reinterpret_cast<bf16*>(xsm);
#pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c >= ntile) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float v = acc[c][2 * hh + j] * 64.0f;
                float cl = 0.f;
                if (v > 0.f) cl = 16.0f * tanhf(v * 0.0625f);
                y[(c * 8 + 2 * t + j) * 128 + r0 + 8 * hh] = F2B(cl * cl);
            }
    }
    __syncthreads();
    if (tid < cnt * 4) {
        const int tok = tid >> 2, gr = tid & 3;
        const size_t q = (size_t)(start + tok);
        const uint32_t* yw = reinterpret_cast<const uint32_t*>(y + tok * 128 + gr * 32);
        uint32_t v[16], mx = 0u;
#pragma unroll
        for (int i = 0; i < 16; i++) { v[i] = yw[i]; mx = max(mx, max(v[i] & 0xFFFFu, v[i] >> 16)); }      // values are >= 0: bf16 bits order like the values
        uint32_t o[8], sc = 127u;
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] = 0u;
        if (mx) {
            sc = (__float_as_uint(__uint_as_float(mx << 16) * (1.0f / 448.0f)) + 0x007FFFFFu) >> 23;
            sc = min(max(sc, 1u), 254u);
            const float inv = __uint_as_float((254u - sc) << 23);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float f0 = __uint_as_float(v[2 * i] << 16) * inv, f1 = __uint_as_float(v[2 * i] & 0xFFFF0000u) * inv;
                const float f2 = __uint_as_float(v[2 * i + 1] << 16) * inv, f3 = __uint_as_float(v[2 * i + 1] & 0xFFFF0000u) * inv;
                unsigned short lo, hi;
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f1), "f"(f0));
                asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f3), "f"(f2));
                o[i] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
        }
        uint4* d = reinterpret_cast<uint4*>(Aq + q * 4096 + nb + gr * 32);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        As[q * 128 + nb / 32 + gr] = (uint8_t)sc;
    }
}

// ---------------------------------------------------------------- experts, stage 2 (4096 -> 768)
// Weights are stored by input column (w2_T [4096][384], s2_T [128][768]; see nm_tr_w2_to_tmp); each 128-column stage is widened
// and transposed into row order on its way into shared memory. The next stage's weights and activations are requested into
// registers before the current stage is multiplied.  O fp32 [pair][768].
// grid (6, tiles), block 256, dynamic shared memory NP_E2_SM
constexpr int E2_RS = 144;
constexpr int NP_E2_X = 128 * E2_RS, NP_E2_SW = NP_E2_X + TT * E2_RS, NP_E2_SX = NP_E2_SW + 128 * 4, NP_E2_SM = TT * 128 * 4;
extern "C" __global__ void __launch_bounds__(256) np_e2(const ExpTab* tab, const int* tl, const int* nt, const int* prs, const uint8_t* Aq, const uint8_t* As, float* O) { PDL_ENTRY
    if ((int)blockIdx.y >= nt[0]) return;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = tl[3 * blockIdx.y], start = tl[3 * blockIdx.y + 1], cnt = tl[3 * blockIdx.y + 2], nb = blockIdx.x * 128;
    const ExpTab tb = tab[e];
    const uint8_t* W = tb.w2 + nb / 2; const uint8_t* S = tb.s2 + nb;
    const int ntile = (cnt + 7) >> 3;
    const uint8_t* X = Aq + (size_t)start * 4096; const uint8_t* Xs = As + (size_t)start * 128;
    uint32_t rw[2][4], rs[4], rxs; uint4 rx[2];
    auto load = [&](int it) {
        const int k0 = it * 128;
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int j = 0; j < 4; j++) rw[r][j] = ldg4(W + (size_t)(k0 + ((tid >> 4) + 16 * r) * 4 + j) * 384 + (tid & 15) * 4);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = tid + 256 * r, tok = i >> 3;
            rx[r] = tok < cnt ? ldg16(X + (size_t)tok * 4096 + k0 + (i & 7) * 16) : make_uint4(0, 0, 0, 0);
        }
        if (tid < 32) {
#pragma unroll
            for (int j = 0; j < 4; j++) rs[j] = ldg4(S + (size_t)(it * 4 + j) * 768 + tid * 4);
        }
        if (tid < TT) rxs = tid < cnt ? ldg4(Xs + (size_t)tid * 128 + it * 4) : 0x7F7F7F7Fu;
    };
    float acc[8][4];
#pragma unroll
    for (int c = 0; c < 8; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int r0 = warp * 16 + g;
    load(0);
#pragma unroll 1
    for (int it = 0; it < 32; it++) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; r++) {
            uint32_t a[4], o[4];
            const int kq = (tid >> 4) + 16 * r, row = (tid & 15) * 8;
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int j = 0; j < 4; j++) a[j] = widen4(h ? rw[r][j] >> 16 : rw[r][j]);
                tr4(a, o);
#pragma unroll
                for (int j = 0; j < 4; j++) *reinterpret_cast<uint32_t*>(sm + (row + 4 * h + j) * E2_RS + kq * 4) = o[j];
            }
            const int i = tid + 256 * r;
            *reinterpret_cast<uint4*>(sm + NP_E2_X + (i >> 3) * E2_RS + (i & 7) * 16) = rx[r];
        }
        if (tid < 32) {
            uint32_t o[4]; tr4(rs, o);
#pragma unroll
            for (int j = 0; j < 4; j++) reinterpret_cast<uint32_t*>(sm + NP_E2_SW)[tid * 4 + j] = o[j];
        }
        if (tid < TT) reinterpret_cast<uint32_t*>(sm + NP_E2_SX)[tid] = rxs;
        __syncthreads();
        if (it + 1 < 32) load(it + 1);
        uint32_t sfa = 0u, sfb[8];
        if (t < 2) sfa = reinterpret_cast<const uint32_t*>(sm + NP_E2_SW)[r0 + 8 * t];
#pragma unroll
        for (int c = 0; c < 8; c++) sfb[c] = t == 0 ? reinterpret_cast<const uint32_t*>(sm + NP_E2_SX)[c * 8 + g] : 0u;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint8_t* pa = sm + r0 * E2_RS + q * 32 + 4 * t;
            const uint32_t a0 = lds32(pa), a1 = lds32(pa + 8 * E2_RS), a2 = lds32(pa + 16), a3 = lds32(pa + 8 * E2_RS + 16);
#pragma unroll
            for (int c = 0; c < 8; c++) {
                if (c >= ntile) break;
                const uint8_t* pb = sm + NP_E2_X + (c * 8 + g) * E2_RS + q * 32 + 4 * t;
                const uint32_t b0 = lds32(pb), b1 = lds32(pb + 16);
                mma8s(q, acc[c], a0, a1, a2, a3, b0, b1, sfa, sfb[c]);
            }
        }
    }
    __syncthreads();
    float* y = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c >= ntile) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) y[(c * 8 + 2 * t + j) * 128 + r0 + 8 * hh] = acc[c][2 * hh + j] * 64.0f;
    }
    __syncthreads();
    for (int i = tid; i < cnt * 32; i += 256) {
        const int tok = i >> 5, c4 = i & 31;
        *reinterpret_cast<float4*>(O + (size_t)prs[start + tok] * 768 + nb + c4 * 4) = *reinterpret_cast<const float4*>(y + tok * 128 + c4 * 4);
    }
}

// ---------------------------------------------------------------- GDP convolution + recurrence
// One block per (32 state rows of a head, group). Two worker warps run the recurrence: threads 2i and 2i+1 hold columns 0..63 and
// 64..127 of one state row in registers. Two helper warps prepare the next 16 tokens in the other half of a double buffer: the
// 4-tap convolution + SiLU of this head's keys, queries and values straight from the projections U (as nm_gdp_conv, so the
// 16896-wide convolved rows never go through memory), normalised keys/queries, gates.
// Operation order equals nm_gdp_conv + nm_gdp_rec9 (bit-identical): a dot product is 8 partial sums of 16 terms, added pairwise.
// YB fp32 [m][1536] = gated outputs before the per-head RMS norm (np_rec_norm).   grid (48, G), block 128
constexpr int RT = 16;
struct RecBuf { float k[RT][4][128]; float vv[RT][3][32]; float gt[RT][32]; float al[RT]; float sb[RT][3]; };
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu1(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float red8s(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); x += __shfl_xor_sync(0xffffffffu, x, 4); return x; }
extern "C" __global__ void __launch_bounds__(128) np_rec(const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB, int ldab, const uint64_t* __restrict__ tails,
                                      const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate, float* __restrict__ YB) { PDL_ENTRY
    __shared__ __align__(16) RecBuf buf[2];
    const int h = blockIdx.x >> 1, gr = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, vb = (blockIdx.x & 1) * 32;
    const int r0 = gfirst[gr], cnt = gcnt[gr];
    if (warp >= 2) {
        const bf16* tail = reinterpret_cast<const bf16*>(tails[r0]);        // [3][16896], index 2 newest
        const float ea = expf(A_log[h]), db = dt_bias[h];
        const int j = lane >> 3, cg = lane & 7, v = vb + lane;
        const int c = (j < 3 ? 3072 + h * 384 + j * 128 : h * 128) + cg * 16, cv = 12288 + h * 192 + v;
        const bf16* wf = j < 3 ? Wk + (size_t)(c - 3072) * 4 : Wq + (size_t)c * 4;
        // row of U (or of the tail) that lies `back` tokens before token i of the group
        auto src = [&](int i, int back) { const int q = i - back; return q >= 0 ? U + (size_t)(r0 + q) * ldu : tail + (size_t)(3 + q) * 16896; };
        auto unpack = [&](const uint4 a, float* x) {
            const uint32_t u[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int i = 0; i < 4; i++) { x[2 * i] = __uint_as_float(u[i] << 16); x[2 * i + 1] = __uint_as_float(u[i] & 0xFFFF0000u); }
        };
        float fw[4][16], fv[3][4];                                          // filter taps of this lane's 16 key columns and 3 value columns
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float x[8]; unpack(reinterpret_cast<const uint4*>(wf)[i], x);
#pragma unroll
            for (int q = 0; q < 4; q++) { fw[q][2 * i] = x[q]; fw[q][2 * i + 1] = x[4 + q]; }
        }
#pragma unroll
        for (int q = 0; q < 3; q++)
#pragma unroll
            for (int tap = 0; tap < 4; tap++) fv[q][tap] = B2F(Wv[(size_t)(cv - 12288 + q * 64) * 4 + tap]);
        auto prep = [&](int c0) {
            RecBuf& B = buf[(c0 / RT) & 1];
            const int n = min(RT, cnt - c0);
            for (int tt = warp - 2; tt < n; tt += 2) {
                uint4 ra[4][2]; float rv[4][3];
#pragma unroll
                for (int tap = 0; tap < 4; tap++) {
                    const bf16* y = src(c0 + tt, 3 - tap);
                    ra[tap][0] = *reinterpret_cast<const uint4*>(y + c); ra[tap][1] = *reinterpret_cast<const uint4*>(y + c + 8);
#pragma unroll
                    for (int q = 0; q < 3; q++) rv[tap][q] = B2F(y[cv + q * 64]);
                }
                const float gate = B2F(U[(size_t)(r0 + c0 + tt) * ldu + 16896 + h * 64 + v]);
                float ac[16], nk = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) ac[i] = 0.f;
#pragma unroll
                for (int tap = 0; tap < 4; tap++) {
                    float x[16]; unpack(ra[tap][0], x); unpack(ra[tap][1], x + 8);
#pragma unroll
                    for (int i = 0; i < 16; i++) ac[i] = fmaf(x[i], fw[tap][i], ac[i]);
                }
#pragma unroll
                for (int i = 0; i < 16; i++) { ac[i] = B2F(F2B(silu1(ac[i]))); nk = fmaf(ac[i], ac[i], nk); }
                const float rk = 1.0f / sqrtf(red8s(nk) + 1e-6f);
                float4* o = reinterpret_cast<float4*>(&B.k[tt][j][cg * 16]);
#pragma unroll
                for (int i = 0; i < 4; i++) o[i] = make_float4(ac[4 * i] * rk, ac[4 * i + 1] * rk, ac[4 * i + 2] * rk, ac[4 * i + 3] * rk);
#pragma unroll
                for (int q = 0; q < 3; q++) {
                    float a = 0.f;
#pragma unroll
                    for (int tap = 0; tap < 4; tap++) a = fmaf(rv[tap][q], fv[q][tap], a);
                    B.vv[tt][q][lane] = B2F(F2B(silu1(a)));
                }
                B.gt[tt][lane] = silu1(gate);
            }
            if (warp == 2 && lane < n) {
                const bf16* ab = AB + (size_t)(r0 + c0 + lane) * ldab;
                const float z = B2F(ab[h]) + db;
                B.al[lane] = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
                for (int q = 0; q < 3; q++) B.sb[lane][q] = sigm(B2F(ab[24 + h * 3 + q]));
            }
        };
        prep(0);
        __syncthreads();
        for (int c0 = 0; c0 < cnt; c0 += RT) { if (c0 + RT < cnt) prep(c0 + RT); __syncthreads(); }
        return;
    }
    const int vl = warp * 16 + (lane >> 1), v = vb + vl, half = lane & 1;
    float s[64];
    float4* S4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(gstate[gr]) + (size_t)h * 8192 + v * 128 + half * 64);
#pragma unroll
    for (int i = 0; i < 16; i++) { const float4 f = S4[i]; s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w; }
    __syncthreads();
    for (int c0 = 0; c0 < cnt; c0 += RT) {
        const RecBuf& B = buf[(c0 / RT) & 1];
        const int n = min(RT, cnt - c0);
#pragma unroll 1
        for (int tt = 0; tt < n; tt++) {
            const float alpha = B.al[tt];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float k[64], p[4];
                const float4* k4 = reinterpret_cast<const float4*>(&B.k[tt][j][half * 64]);
#pragma unroll
                for (int i = 0; i < 16; i++) { const float4 f = k4[i]; k[4 * i] = f.x; k[4 * i + 1] = f.y; k[4 * i + 2] = f.z; k[4 * i + 3] = f.w; }
#pragma unroll
                for (int q = 0; q < 4; q++) p[q] = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++)
#pragma unroll
                    for (int q = 0; q < 4; q++) { if (j == 0) s[q * 16 + i] *= alpha; p[q] = fmaf(s[q * 16 + i], k[q * 16 + i], p[q]); }
                float d = (p[0] + p[1]) + (p[2] + p[3]);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                if (j < 3) {
                    const float cf = B.sb[tt][j] * (B.vv[tt][j][vl] - d);
#pragma unroll
                    for (int i = 0; i < 64; i++) s[i] = fmaf(cf, k[i], s[i]);
                } else if (half == 0) {
                    const float o = B2F(F2B(d * 0.08838834764831845f));
                    YB[(size_t)(r0 + c0 + tt) * 1536 + h * 64 + v] = o * B.gt[tt][vl];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 16; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
}
// per-head RMS norm (serial sum over the 64 values, products not fused, as in nm_gdp_rec9) and gain.  thread = (row, head).
// grid ceil(24 m / 256), block 256
extern "C" __global__ void np_rec_norm(const float* __restrict__ YB, const bf16* __restrict__ onw, bf16* __restrict__ Nn, int m) { PDL_ENTRY
    const int i = blockIdx.x * 256 + threadIdx.x, row = i / 24, h = i % 24;
    if (row >= m) return;
    const float4* y = reinterpret_cast<const float4*>(YB + (size_t)row * 1536 + h * 64);
    float x[64], sq = 0.f;
#pragma unroll
    for (int q = 0; q < 16; q++) { const float4 f = y[q]; x[4 * q] = f.x; x[4 * q + 1] = f.y; x[4 * q + 2] = f.z; x[4 * q + 3] = f.w; }
#pragma unroll
    for (int q = 0; q < 64; q++) sq += __fmul_rn(x[q], x[q]);
    const float rs = 1.0f / sqrtf(sq / 64.0f + 1e-5f);
    bf16* d = Nn + (size_t)row * 1536 + h * 64;
#pragma unroll
    for (int q = 0; q < 8; q++) {
        uint32_t w[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int a = q * 8 + c * 2;
            const __nv_bfloat162 b = __floats2bfloat162_rn(x[a] * rs * B2F(onw[h * 64 + a]), x[a + 1] * rs * B2F(onw[h * 64 + a + 1]));
            w[c] = *reinterpret_cast<const uint32_t*>(&b);
        }
        reinterpret_cast<uint4*>(d)[q] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// ---------------------------------------------------------------- indexer scores for one sequence
// S[r][s] = c * sum_h w[r][h] * relu(IQ[r][h] . IK[s]) for keys s < npad.  tile = 32 rows (128 head rows) x 128 keys.
// IQ bf16 [m][4][128], IK bf16 [npad][128], KW [m][132] (weights at 128..131).  grid (npad/128, ceil(m/32)), block 256, smem NP_SC_SM
constexpr int SC_RS = 272, NP_SC_SM = 2 * 128 * SC_RS;
extern "C" __global__ void __launch_bounds__(256) np_score(const bf16* __restrict__ IQ, const bf16* __restrict__ IK, const bf16* __restrict__ KW, float* __restrict__ S, int lds, int m) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float w4[32][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.y * 32, s0 = blockIdx.x * 128, nr = min(32, m - r0);
    uint8_t* qs = sm; uint8_t* ks = sm + 128 * SC_RS;
    for (int i = tid; i < 128 * 16; i += 256) {
        if ((i >> 6) < nr) cp16(qs + (i >> 4) * SC_RS + (i & 15) * 16, reinterpret_cast<const uint8_t*>(IQ + (size_t)r0 * 512) + (size_t)i * 16);
        cp16(ks + (i >> 4) * SC_RS + (i & 15) * 16, reinterpret_cast<const uint8_t*>(IK + (size_t)s0 * 128) + (size_t)i * 16);
    }
    if (tid < nr * 4) w4[tid >> 2][tid & 3] = B2F(KW[(size_t)(r0 + (tid >> 2)) * 132 + 128 + (tid & 3)]);
    cp_all();
    __syncthreads();
    float acc[16][4];
#pragma unroll
    for (int c = 0; c < 16; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int hr = warp * 16 + g;
    if (warp * 4 < nr) {
#pragma unroll
        for (int st = 0; st < 8; st++) {
            const uint8_t* pa = qs + hr * SC_RS + st * 32 + 4 * t;
            const uint32_t a0 = lds32(pa), a1 = lds32(pa + 8 * SC_RS), a2 = lds32(pa + 16), a3 = lds32(pa + 8 * SC_RS + 16);
#pragma unroll
            for (int c = 0; c < 16; c++) {
                const uint8_t* pb = ks + (c * 8 + g) * SC_RS + st * 32 + 4 * t;
                mma16(acc[c], a0, a1, a2, a3, lds32(pb), lds32(pb + 16));
            }
        }
    }
    __syncthreads();
    float* y = reinterpret_cast<float*>(sm);        // [head row][128 keys]
#pragma unroll
    for (int c = 0; c < 16; c++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) y[(hr + 8 * hh) * 128 + c * 8 + 2 * t + j] = acc[c][2 * hh + j];
    __syncthreads();
    for (int i = tid; i < nr * 32; i += 256) {
        const int r = i >> 5, c4 = (i & 31) * 4;
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; q++) o[q] = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float4 d = *reinterpret_cast<const float4*>(y + (4 * r + h) * 128 + c4);
            const float w = w4[r][h];
            o[0] = fmaf(w, fmaxf(d.x, 0.f), o[0]); o[1] = fmaf(w, fmaxf(d.y, 0.f), o[1]); o[2] = fmaf(w, fmaxf(d.z, 0.f), o[2]); o[3] = fmaf(w, fmaxf(d.w, 0.f), o[3]);
        }
        constexpr float C = 0.044194173824159216f;
        *reinterpret_cast<float4*>(S + (size_t)(r0 + r) * lds + s0 + c4) = make_float4(o[0] * C, o[1] * C, o[2] * C, o[3] * C);
    }
}
// exact top-2048 of S[row][0 .. nk): same selection and output order as nm_topk (keys above the 2048th largest value, then the
// lowest-index keys equal to it; ascending). The threshold is found 11 + 11 + 10 bits at a time by counting keys per digit.
// grid m, block 1024
__device__ __forceinline__ uint32_t okey(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
extern "C" __global__ void np_topk(const float* __restrict__ S, int lds, const int* __restrict__ nk, int* __restrict__ sel) { PDL_ENTRY
    __shared__ int hist[2048]; __shared__ int ws[33]; __shared__ uint32_t thr; __shared__ int above;
    const int row = blockIdx.x, n = nk[row], tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (n <= 2048) return;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(S + (size_t)row * lds);
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    if (tid == 0) { thr = 0u; above = 0; }
    int sh_prev = 32;
#pragma unroll
    for (int lv = 0; lv < 3; lv++) {
        const int sh = lv == 0 ? 21 : lv == 1 ? 10 : 0, nb = lv == 2 ? 1024 : 2048;
        hist[tid] = 0; hist[tid + 1024] = 0;
        __syncthreads();
        const uint32_t pre = thr;
        for (int i = tid; i * 4 < n; i += 1024) {
            const uint4 v = s4[i]; const uint32_t x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                if (i * 4 + q >= n) break;
                const uint32_t k = okey(x[q]);
                if (lv == 0 || (k >> (sh_prev & 31)) == pre) atomicAdd(&hist[(k >> sh) & (nb - 1)], 1);
            }
        }
        __syncthreads();
        // bins from the top: 32 warps of 64 bins (warp 0 = the highest)
        const int hi = nb - 1 - (w * (nb >> 5) + lane), hi2 = hi - 32;
        const bool two = nb == 2048;
        const int c0 = hist[hi], c1 = two ? hist[hi2] : 0;
        int sm = c0 + c1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) ws[w] = sm;
        __syncthreads();
        int b = above;
        for (int q = 0; q < w; q++) b += ws[q];
        __syncthreads();
        if (b < 2048 && b + sm >= 2048) {       // the threshold digit is in this warp's bins
            int p0 = c0, p1 = c1;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const int x0 = __shfl_up_sync(0xffffffffu, p0, d), x1 = __shfl_up_sync(0xffffffffu, p1, d); if (lane >= d) { p0 += x0; p1 += x1; } }
            const int t0 = __shfl_sync(0xffffffffu, p0, 31);
            p0 += b; p1 += b + t0;
            if (p0 >= 2048 && p0 - c0 < 2048) { thr = (pre << (lv == 2 ? 10 : 11)) | (uint32_t)hi; above = p0 - c0; }
            if (two && p1 >= 2048 && p1 - c1 < 2048) { thr = (pre << 11) | (uint32_t)hi2; above = p1 - c1; }
        }
        __syncthreads();
        sh_prev = sh;
    }
    const uint32_t th = thr;
    const int need_eq = 2048 - above;           // threshold-equal keys to take, lowest index first
    int bg = 0, be = 0;
    int* o = sel + (size_t)row * 2048;
    for (int i0 = 0; i0 < n; i0 += 1024) {
        const int i = i0 + tid;
        const uint32_t k = i < n ? okey(s[i]) : 0u;
        const uint32_t mg = __ballot_sync(0xffffffffu, i < n && k > th), me = __ballot_sync(0xffffffffu, i < n && k == th);
        if (lane == 0) hist[w] = __popc(mg) | (__popc(me) << 16);
        __syncthreads();
        int pg = bg, pe = be, ag = 0, ae = 0;
#pragma unroll
        for (int q = 0; q < 32; q++) { const int c = hist[q], cg = c & 0xFFFF, ce = c >> 16; if (q < w) { pg += cg; pe += ce; } ag += cg; ae += ce; }
        const uint32_t lt = (1u << lane) - 1u;
        const int gb = pg + __popc(mg & lt), eb = pe + __popc(me & lt);
        if (((mg >> lane) & 1u) || (((me >> lane) & 1u) && eb < need_eq)) o[gb + min(eb, need_eq)] = i;
        bg += ag; be += ae;
        __syncthreads();
    }
}

// ---------------------------------------------------------------- attention for one sequence: one block per row, all 16 heads
// Row r attends to keys 0 .. nk-1, or to its 2048 selected keys, taken 1024 at a time: logits on the bf16 MMA (Q 16 heads x K 8
// keys), exp(l - max of the part) rounded to bf16 for the P.V product, and the two parts joined in fp32 by their maxima and sums.
// O bf16 [m][16][256].   grid m, block 512, dynamic shared memory NP_AT_SM
constexpr int AT_NK = 1024, AT_LS = AT_NK * 4 + 16, AT_VS = 80;
constexpr int NP_AT_SM = 16 * AT_LS + 256 * AT_VS;
extern "C" __global__ void __launch_bounds__(512) np_attn(const bf16* __restrict__ Q, int ldq, const bf16* __restrict__ K, const bf16* __restrict__ V,
                                                         const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int ix[AT_NK]; __shared__ float mxs[16][16]; __shared__ float hm[16], hs[16];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int na = nk[row]; const bool us = sel && na > 2048; const int ntot = us ? 2048 : na;
    // a lane (g, t) holds dims 8 (4 i + t) .. +7 (i < 8) of heads g and g + 8, and the same dims of key g: the four lanes of
    // a key read 64 contiguous bytes per load, and both operands use the same order of the 256 dims
    uint32_t qa[2][32];
#pragma unroll
    for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint4 v = ldg16(Q + (size_t)row * ldq + (g + 8 * hh) * 256 + (4 * i + t) * 8);
            qa[hh][4 * i] = v.x; qa[hh][4 * i + 1] = v.y; qa[hh][4 * i + 2] = v.z; qa[hh][4 * i + 3] = v.w;
        }
    uint8_t* vs = sm + 16 * AT_LS;
    float out[2][4] = {}, omx[2][2], osu[2][2] = {};       // running sums of P.V, and per head (c * 8 + 2 t + j) max and sum
    omx[0][0] = omx[0][1] = omx[1][0] = omx[1][1] = -INFINITY;
#pragma unroll 1
    for (int part = 0; part < ntot; part += AT_NK) {
        const int n = min(AT_NK, ntot - part);
        __syncthreads();
        for (int i = tid; i < n; i += 512) ix[i] = us ? sel[(size_t)row * 2048 + part + i] : part + i;
        __syncthreads();
        float m0 = -INFINITY, m1 = -INFINITY;
        for (int s0 = warp * 8; s0 < n; s0 += 128) {
            const size_t key = s0 + g < n ? ix[s0 + g] : ix[0];
            uint4 kv[8];
#pragma unroll
            for (int i = 0; i < 8; i++) kv[i] = ldg16(K + key * 256 + (4 * i + t) * 8);
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                mma16(c, qa[0][4 * i], qa[1][4 * i], qa[0][4 * i + 1], qa[1][4 * i + 1], kv[i].x, kv[i].y);
                mma16(c, qa[0][4 * i + 2], qa[1][4 * i + 2], qa[0][4 * i + 3], qa[1][4 * i + 3], kv[i].z, kv[i].w);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int s = s0 + 2 * t + j;
                if (s < n) {
                    const float a = c[j] * 0.0625f, b = c[2 + j] * 0.0625f;
                    *reinterpret_cast<float*>(sm + g * AT_LS + s * 4) = a; *reinterpret_cast<float*>(sm + (g + 8) * AT_LS + s * 4) = b;
                    m0 = fmaxf(m0, a); m1 = fmaxf(m1, b);
                }
            }
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o)); }
        if (t == 0) { mxs[warp][g] = m0; mxs[warp][g + 8] = m1; }
        __syncthreads();
        {   // head `warp`: the fp32 logits are replaced in place by bf16 exp(l - max), padded with zeros to 128 keys
            float mx = lane < 16 ? mxs[lane][warp] : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            uint8_t* l = sm + warp * AT_LS;
            float su = 0.f;
            const int np = (n + 127) & ~127;
            for (int s = lane; s < np; s += 32) {
                float e = 0.f;
                if (s < n) { e = expf(*reinterpret_cast<const volatile float*>(l + s * 4) - mx); su += e; }
                __syncwarp();
                *reinterpret_cast<volatile uint16_t*>(l + s * 2) = __bfloat16_as_ushort(F2B(e));
                __syncwarp();
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) su += __shfl_xor_sync(0xffffffffu, su, o);
            if (lane == 0) { hm[warp] = mx; hs[warp] = su; }
        }
        __syncthreads();
        uint4 va[4], vb[4];
        auto load = [&](int k0) {
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int s = k0 + (warp + 16 * r) * 2;
                va[r] = s < n ? ldg16(V + (size_t)ix[s] * 256 + lane * 8) : make_uint4(0, 0, 0, 0);
                vb[r] = s + 1 < n ? ldg16(V + (size_t)ix[s + 1] * 256 + lane * 8) : make_uint4(0, 0, 0, 0);
            }
        };
        float ac[2][4] = {};
        load(0);
#pragma unroll 1
        for (int k0 = 0; k0 < n; k0 += 128) {
            uint4 ca[4], cb[4];
#pragma unroll
            for (int r = 0; r < 4; r++) { ca[r] = va[r]; cb[r] = vb[r]; }
            if (k0 + 128 < n) load(k0 + 128);
#pragma unroll
            for (int r = 0; r < 4; r++) {           // 32 keys through shared memory at a time
                __syncthreads();
                const uint32_t a[4] = {ca[r].x, ca[r].y, ca[r].z, ca[r].w}, b[4] = {cb[r].x, cb[r].y, cb[r].z, cb[r].w};
                uint8_t* d = vs + lane * 8 * AT_VS + warp * 4;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    *reinterpret_cast<uint32_t*>(d + 2 * q * AT_VS) = (a[q] & 0xFFFFu) | (b[q] << 16);
                    *reinterpret_cast<uint32_t*>(d + (2 * q + 1) * AT_VS) = (a[q] >> 16) | (b[q] & 0xFFFF0000u);
                }
                __syncthreads();
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const uint8_t* pa = vs + (warp * 16 + g) * AT_VS + st * 32 + 4 * t;
                    const uint32_t a0 = lds32(pa), a1 = lds32(pa + 8 * AT_VS), a2 = lds32(pa + 16), a3 = lds32(pa + 8 * AT_VS + 16);
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        const uint8_t* pb = sm + (c * 8 + g) * AT_LS + (k0 + r * 32) * 2 + st * 32 + 4 * t;
                        mma16(ac[c], a0, a1, a2, a3, lds32(pb), lds32(pb + 16));
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int h = c * 8 + 2 * t + j;
                const float mn = hm[h], m = fmaxf(omx[c][j], mn), fo = expf(omx[c][j] - m), fn = expf(mn - m);
                osu[c][j] = osu[c][j] * fo + hs[h] * fn; omx[c][j] = m;
                out[c][j] = out[c][j] * fo + ac[c][j] * fn; out[c][2 + j] = out[c][2 + j] * fo + ac[c][2 + j] * fn;
            }
    }
    __syncthreads();
    bf16* ob = reinterpret_cast<bf16*>(sm);         // [head][256]
#pragma unroll
    for (int c = 0; c < 2; c++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) ob[(c * 8 + 2 * t + j) * 256 + warp * 16 + g + 8 * hh] = F2B(out[c][2 * hh + j] * (1.0f / osu[c][j]));
    __syncthreads();
    reinterpret_cast<uint4*>(O + (size_t)row * 4096)[tid] = reinterpret_cast<const uint4*>(ob)[tid];
}
