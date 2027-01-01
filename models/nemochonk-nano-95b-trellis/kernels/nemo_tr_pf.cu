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
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
#include "fp4_tile.h"
#include "fp4_decode.h"
struct ExpTab { const uint8_t* w1; const uint8_t* s1; const uint8_t* w2; const uint8_t* s2; };
#ifndef NP_TT
#define NP_TT 64
#endif
constexpr int TT = NP_TT, NC = TT / 8;      // tokens per expert tile, token tiles of 8

template <int SEL>
__device__ __forceinline__ void mma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11, 0}, %12, {%11, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "n"(SEL), "r"(sfb));
}
__device__ __forceinline__ uint32_t lds32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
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
// counts and tiles: est[e] = first sorted index of expert e (est[512] = P); tl[3 j] = (expert, start, count <= TT); nt[0] = tiles.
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
// N token tiles of one 32-column step: all loads first, then the products (a branch per tile would make every product wait on its load)
template <int N, int Q>
__device__ __forceinline__ void mma8n(float (*acc)[4], const uint32_t* a, const uint8_t* xp, int stride, int second, uint32_t sfa, const uint32_t* sfb) {
    uint32_t x[N], y[N];
#pragma unroll
    for (int c = 0; c < N; c++) {
        if (second == 4) { const uint2 v = *reinterpret_cast<const uint2*>(xp + c * 8 * stride); x[c] = v.x; y[c] = v.y; }
        else { x[c] = lds32(xp + c * 8 * stride); y[c] = lds32(xp + c * 8 * stride + second); }
    }
#pragma unroll
    for (int c = 0; c < N; c++) mma8<Q>(acc[c], a[0], a[1], a[2], a[3], x[c], y[c], sfa, sfb[c]);
}
template <int N>
__device__ __forceinline__ void mma8q(int q, float (*acc)[4], const uint32_t* a, const uint8_t* xp, int stride, int second, uint32_t sfa, const uint32_t* sfb) {
    if (q == 0) mma8n<N, 0>(acc, a, xp, stride, second, sfa, sfb); else if (q == 1) mma8n<N, 1>(acc, a, xp, stride, second, sfa, sfb);
    else if (q == 2) mma8n<N, 2>(acc, a, xp, stride, second, sfa, sfb); else mma8n<N, 3>(acc, a, xp, stride, second, sfa, sfb);
}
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
    int xr[NC / 2];
#pragma unroll
    for (int r = 0; r < NC / 2; r++) { const int tok = (tid >> 4) + 16 * r; xr[r] = tok < cnt ? prs[start + tok] / 10 : -1; }
    uint4 rw[4], rx[NC / 2]; uint2 rs, rz;
    const int zr = tid < cnt && tid < TT ? prs[start + tid] / 10 : -1;
    auto load = [&](int it) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            rw[r] = ldg16(W + (size_t)((tid >> 3) + 32 * r) * 384 + it * 128 + (tid & 7) * 16);
        }
#pragma unroll
        for (int r = 0; r < NC / 2; r++) {
            rx[r] = xr[r] >= 0 ? ldg16(Zq + (size_t)xr[r] * 768 + it * 256 + (tid & 15) * 16) : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) rs = *reinterpret_cast<const uint2*>(S + tid * 24 + it * 8);
        if (tid < TT) rz = zr >= 0 ? *reinterpret_cast<const uint2*>(Zs + (size_t)zr * 24 + it * 8) : make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
    };
    float acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int r0 = warp * 16 + g;
    uint8_t* xsm = sm + E1_X;
    load(0);
#pragma unroll 1
    for (int it = 0; it < 3; it++) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; r++) {
            *reinterpret_cast<uint4*>(sm + ((tid >> 3) + 32 * r) * E1_WS + (tid & 7) * 16) = rw[r];
        }
#pragma unroll
        for (int r = 0; r < NC / 2; r++) {
            *reinterpret_cast<uint4*>(xsm + ((tid >> 4) + 16 * r) * E1_XS + (tid & 15) * 16) = rx[r];
        }
        if (tid < 128) reinterpret_cast<uint2*>(sm + E1_SW)[tid] = rs;
        if (tid < TT) reinterpret_cast<uint2*>(sm + E1_SX)[tid] = rz;
        __syncthreads();
        if (it + 1 < 3) load(it + 1);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            uint32_t sfa = 0u, sfb[NC];
            if (t < 2) sfa = lds32(sm + E1_SW + (r0 + 8 * t) * 8 + p * 4);
#pragma unroll
            for (int c = 0; c < NC; c++) sfb[c] = t == 0 ? lds32(sm + E1_SX + (c * 8 + g) * 8 + p * 4) : 0u;
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int b = p * 4 + q;
                const uint32_t u0 = lds32(sm + r0 * E1_WS + b * 16 + 4 * t), u1 = lds32(sm + (r0 + 8) * E1_WS + b * 16 + 4 * t);
                const uint32_t a[4] = {widen4(u0), widen4(u1), widen4(u0 >> 16), widen4(u1 >> 16)};
                const uint8_t* xp = xsm + g * E1_XS + b * 32 + 8 * t;
                if (NC > 8 && ntile > 8) mma8q<NC>(q, acc, a, xp, E1_XS, 4, sfa, sfb); else if (ntile > 4) mma8q<8>(q, acc, a, xp, E1_XS, 4, sfa, sfb); else if (ntile > 2) mma8q<4>(q, acc, a, xp, E1_XS, 4, sfa, sfb);
                else if (ntile > 1) mma8q<2>(q, acc, a, xp, E1_XS, 4, sfa, sfb); else mma8q<1>(q, acc, a, xp, E1_XS, 4, sfa, sfb);
            }
        }
    }
    __syncthreads();
    // activation (clamped squared ReLU, rounded to bf16), then FP8 per 32 outputs
    bf16* y = reinterpret_cast<bf16*>(xsm);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        if (c >= ntile) break;
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float v = acc[c][2 * hh + j] * 64.0f;
                float cl = 0.f;
                if (v > 0.f) cl = 16.0f * tanhf(v * 0.0625f);
                y[(c * 8 + 2 * t + j) * 136 + r0 + 8 * hh] = F2B(cl * cl);
            }
    }
    __syncthreads();
    for (int i4 = tid; i4 < cnt * 4; i4 += 256) {
        const int tok = i4 >> 2, gr = i4 & 3;
        const size_t q = (size_t)(start + tok);
        const uint32_t* yw = reinterpret_cast<const uint32_t*>(y + tok * 136 + gr * 32);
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

// ---------------------------------------------------------------- which of the 4096 activations a tile uses at all
// mask[tile][256] u16: bit c of word i = column 16 i + c is nonzero for some pair of the tile (all ones above maxc pairs). Stage 2 does not
// read the weights of unused columns: they would be multiplied by exact zeros, so the result is bit-identical.
// grid tiles, block 256
extern "C" __global__ void np_mask(const int* tl, const int* nt, const uint8_t* Aq, uint16_t* mask, int maxc) { PDL_ENTRY
    if ((int)blockIdx.x >= nt[0]) return;
    const int start = tl[3 * blockIdx.x + 1], cnt = tl[3 * blockIdx.x + 2], i = threadIdx.x;
    uint32_t m = 0xFFFFu;
    if (cnt <= maxc) {
        uint4 o = make_uint4(0, 0, 0, 0);
        for (int r = 0; r < cnt; r++) { const uint4 v = ldg16(Aq + (size_t)(start + r) * 4096 + i * 16); o.x |= v.x; o.y |= v.y; o.z |= v.z; o.w |= v.w; }
        const uint32_t w[4] = {o.x, o.y, o.z, o.w};
        m = 0u;
#pragma unroll
        for (int c = 0; c < 16; c++) m |= (((w[c >> 2] >> (8 * (c & 3))) & 0xFFu) ? 1u : 0u) << c;
    }
    mask[(size_t)blockIdx.x * 256 + i] = (uint16_t)m;
}

// ---------------------------------------------------------------- experts, stage 2 (4096 -> 768)
// Weights are stored by input column (w2_T [4096][384], s2_T [128][768]; see nm_tr_w2_to_tmp). A ring of E2_ST stages of 128 columns
// (packed weights and activations as stored) is filled E2_ST - 1 stages ahead, so no stage waits for DRAM; each stage is then widened
// and transposed into row order and multiplied.  O fp32 [pair][768].
// grid (6, tiles), block 256, dynamic shared memory NP_E2_SM
#ifndef E2_ST
#define E2_ST 4
#endif
// Shared-memory layout without bank conflicts: 144 bytes per widened weight row and 32 more after every 8 rows; 64 bytes per packed column
// and 16 more after every 4 columns. A warp transposes 32 columns x 32 rows, so its 32 words fall into 32 banks both ways.
constexpr int E2_RS = 144;
__device__ __forceinline__ int e2_row(int r) { return r * E2_RS + (r >> 3) * 32; }
__device__ __forceinline__ int e2_col(int c) { return c * 64 + (c >> 2) * 16; }
constexpr int E2_X = 128 * 64 + 32 * 16, E2_S = E2_X + TT * E2_RS, E2_XS = E2_S + 512, E2_STG = E2_XS + TT * 4;
constexpr int NP_E2_SM = E2_ST * E2_STG + 128 * E2_RS + 16 * 32 + 512;
static_assert(NP_E2_SM >= TT * 128 * 4, "output staging");
extern "C" __global__ void __launch_bounds__(256) np_e2(const ExpTab* tab, const int* tl, const int* nt, const int* prs, const uint8_t* Aq, const uint8_t* As, float* O, const uint16_t* mask) { PDL_ENTRY
    if ((int)blockIdx.y >= nt[0]) return;
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = tl[3 * blockIdx.y], start = tl[3 * blockIdx.y + 1], cnt = tl[3 * blockIdx.y + 2], nb = blockIdx.x * 128;
    const ExpTab tb = tab[e];
    const uint8_t* W = tb.w2 + nb / 2; const uint8_t* S = tb.s2 + nb;
    const int ntile = (cnt + 7) >> 3;
    const uint8_t* X = Aq + (size_t)start * 4096; const uint8_t* Xs = As + (size_t)start * 128;
    uint8_t* wr = sm + E2_ST * E2_STG;                                      // the current stage's weights by row
    uint8_t* cm = sm + NP_E2_SM - 512;                                      // columns in use
    reinterpret_cast<uint16_t*>(cm)[tid] = mask[(size_t)blockIdx.y * 256 + tid];
    __syncthreads();
    auto load = [&](int it, uint8_t* b) {
#pragma unroll
        for (int r = 0; r < 2; r++) { const int i = tid + 256 * r, c = it * 128 + (i >> 2); if ((cm[c >> 3] >> (c & 7)) & 1) cp16(b + e2_col(i >> 2) + (i & 3) * 16, W + (size_t)(it * 128 + (i >> 2)) * 384 + (i & 3) * 16); }
#pragma unroll
        for (int r = 0; r < TT / 32; r++) { const int i = tid + 256 * r; cp16(b + E2_X + (i >> 3) * E2_RS + (i & 7) * 16, X + (size_t)min(i >> 3, cnt - 1) * 4096 + it * 128 + (i & 7) * 16); }
        if (tid < 32) cp16(b + E2_S + tid * 16, S + (size_t)(it * 4 + (tid >> 3)) * 768 + (tid & 7) * 16);
        if (tid < TT) {
            const uint32_t d = (uint32_t)__cvta_generic_to_shared(b + E2_XS + tid * 4); const uint8_t* q = Xs + (size_t)min(tid, cnt - 1) * 128 + it * 4;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(q) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int r0 = warp * 16 + g;
#pragma unroll
    for (int q = 0; q < E2_ST - 1; q++) load(q, sm + q * E2_STG);
#pragma unroll 1
    for (int it = 0; it < 32; it++) {
        if (it + E2_ST - 1 <= 32) asm volatile("cp.async.wait_group %0;" :: "n"(E2_ST - 2) : "memory"); else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (it + E2_ST - 1 < 32) load(it + E2_ST - 1, sm + ((it + E2_ST - 1) % E2_ST) * E2_STG);
        const uint8_t* b = sm + (it % E2_ST) * E2_STG;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            uint32_t w[4], a[4], o[4];
            const int kq = (lane & 7) + 8 * ((warp >> 2) + 2 * r), rg = (lane >> 3) + 4 * (warp & 3), row = rg * 8;
#pragma unroll
            for (int j = 0; j < 4; j++) w[j] = lds32(b + e2_col(kq * 4 + j) + rg * 4);
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int j = 0; j < 4; j++) a[j] = widen4(h ? w[j] >> 16 : w[j]);
                tr4(a, o);
#pragma unroll
                for (int j = 0; j < 4; j++) *reinterpret_cast<uint32_t*>(wr + e2_row(row + 4 * h + j) + kq * 4) = o[j];
            }
        }
        __syncthreads();
        uint32_t sfa = 0u, sfb[NC];
        if (t < 2) { const uint8_t* q = b + E2_S + r0 + 8 * t; sfa = (uint32_t)q[0] | ((uint32_t)q[128] << 8) | ((uint32_t)q[256] << 16) | ((uint32_t)q[384] << 24); }
#pragma unroll
        for (int c = 0; c < NC; c++) sfb[c] = t == 0 ? lds32(b + E2_XS + (c * 8 + g) * 4) : 0u;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint8_t* pa = wr + e2_row(r0) + q * 32 + 4 * t; const uint8_t* pb = pa + 8 * E2_RS + 32;
            const uint32_t a[4] = {lds32(pa), lds32(pb), lds32(pa + 16), lds32(pb + 16)};
            const uint8_t* xp = b + E2_X + g * E2_RS + q * 32 + 4 * t;
            if (NC > 8 && ntile > 8) mma8q<NC>(q, acc, a, xp, E2_RS, 16, sfa, sfb); else if (ntile > 4) mma8q<8>(q, acc, a, xp, E2_RS, 16, sfa, sfb); else if (ntile > 2) mma8q<4>(q, acc, a, xp, E2_RS, 16, sfa, sfb);
            else if (ntile > 1) mma8q<2>(q, acc, a, xp, E2_RS, 16, sfa, sfb); else mma8q<1>(q, acc, a, xp, E2_RS, 16, sfa, sfb);
        }
    }
    __syncthreads();
    float* y = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int c = 0; c < NC; c++) {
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

// ---------------------------------------------------------------- trunk GEMM (engine/kernels/fp4_tile.h).  grid (ceil(M/128), ceil(N/128)), block 256
extern "C" __global__ void __launch_bounds__(256) np_t4(const uint8_t* W, const uint8_t* S, float gs, const bf16* X, int ldx, bf16* Y, int ldy, int N, int K, int M) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[]; fp4_tile_gemm(sm, W, S, gs, X, ldx, Y, ldy, N, K, M); }

// ---------------------------------------------------------------- GDP convolution + recurrence
// One block per (32 state rows of a head, group). Four worker warps run the recurrence: four threads hold 32 columns each
// of one state row in registers. REC_H helper warps prepare the next 16 tokens in the other half of a double buffer: the
// 4-tap convolution + SiLU of this head's keys, queries and values straight from the projections U (as nm_gdp_conv, so the
// 16896-wide convolved rows never go through memory), normalised keys/queries, gates.
// Operation order equals nm_gdp_conv + nm_gdp_rec9 (bit-identical): a dot product is 8 partial sums of 16 terms, added pairwise.
// YB fp32 [m][1536] = gated outputs before the per-head RMS norm (np_rec_norm).   grid (48, G), block 128 + 32 REC_H
#ifndef REC_H
#define REC_H 8
#endif
constexpr int RT = 16;        // tokens per buffer; REC_H helper warps prepare them
// keys and queries lie in pieces of 4 columns, those that the W threads of a state row read at the same time next to each other: laid out by columns they fall on the same
// memory banks and are read one after the other (twice the time of the whole recurrence for W = 4 or 8)
template <int W> __device__ __forceinline__ int rk_at(int q) { return q % (32 / W) * W + q / (32 / W); }
struct RecBuf { float4 k[RT][4][32]; float vv[RT][3][32]; float gt[RT][32]; float al[RT]; float sb[RT][3]; };
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu1(float x) { return x / (1.0f + expf(-x)); }
// the chip's own exponent and reciprocal (2^-22): far below the bf16 rounding that follows
__device__ __forceinline__ float ex2_hw(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_hw(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rsq_hw(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float silu_hw(float x) { return x * rcp_hw(1.f + ex2_hw(fmaxf(x, -80.f) * -1.44269504f)); }
__device__ __forceinline__ float red8s(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); x += __shfl_xor_sync(0xffffffffu, x, 4); return x; }
// One-go form (np_rec1), equal up to rounding: a token's four products with the state are taken together, S before the token, and corrected for the updates in between with the products of its
// keys (RecGram, by the helpers): d_j = a S k_j + sum over i < j of cf_i (k_i k_j), S = a S + sum cf_j k_j. A thread holds 16 columns of two state rows, so that a key is read once for both.
struct RecGram { float g[RT][8]; };                          // 0 1, 0 2, 1 2, 0 q, 1 q, 2 q
template <int W, bool ONE = false> __device__ __forceinline__ void rec(const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB, int ldab, const uint64_t* __restrict__ tails,
                                      const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate, float* __restrict__ YB,
                                      // save points inside the pass: the state after row cutr[i] (ascending, nc of them) also goes to cutd[i] + coff
                                      const int* __restrict__ cutr, const uint64_t* __restrict__ cutd, int nc, int coff, RecBuf* buf, RecGram* gram = nullptr) {
    const int h = blockIdx.x >> 1, gr = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, vb = (blockIdx.x & 1) * 32;
    const int r0 = gfirst[gr], cnt = gcnt[gr];
    constexpr int WW = ONE ? W / 2 : W;                      // warps with state rows
    if (warp >= WW) {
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
            for (int tt = warp - WW; tt < n; tt += REC_H) {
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
                for (int i = 0; i < 16; i++) { ac[i] = B2F(F2B(ONE ? silu_hw(ac[i]) : silu1(ac[i]))); nk = fmaf(ac[i], ac[i], nk); }
                const float rk = ONE ? rsq_hw(red8s(nk) + 1e-6f) : 1.0f / sqrtf(red8s(nk) + 1e-6f);
                float4* o = B.k[tt][j];
#pragma unroll
                for (int i = 0; i < 4; i++) o[rk_at<W>(cg * 4 + i)] = make_float4(ac[4 * i] * rk, ac[4 * i + 1] * rk, ac[4 * i + 2] * rk, ac[4 * i + 3] * rk);
                if (ONE) {
                    float e[3] = {0.f, 0.f, 0.f};
#pragma unroll
                    for (int q = 0; q < 3; q++) {
                        const bool up = q == 0 ? j & 1 : j >> 1;          // the partner has it the other way round
#pragma unroll
                        for (int i = 0; i < 8; i++) { const float a = ac[i], b = ac[i + 8], got = __shfl_xor_sync(0xffffffffu, up ? a : b, 8 * (q + 1)); e[q] = fmaf(up ? b : a, got, e[q]); }
                        e[q] *= rk * __shfl_xor_sync(0xffffffffu, rk, 8 * (q + 1)); e[q] += __shfl_xor_sync(0xffffffffu, e[q], 8 * (q + 1));
                    }
#pragma unroll
                    for (int q = 0; q < 3; q++) e[q] = red8s(e[q]);
                    float* G = gram[(c0 / RT) & 1].g[tt];
                    if (lane == 0) { G[0] = e[0]; G[1] = e[1]; G[3] = e[2]; } else if (lane == 8) { G[2] = e[2]; G[4] = e[1]; } else if (lane == 16) G[5] = e[0];
                }
#pragma unroll
                for (int q = 0; q < 3; q++) {
                    float a = 0.f;
#pragma unroll
                    for (int tap = 0; tap < 4; tap++) a = fmaf(rv[tap][q], fv[q][tap], a);
                    B.vv[tt][q][lane] = B2F(F2B(ONE ? silu_hw(a) : silu1(a)));
                }
                B.gt[tt][lane] = ONE ? silu_hw(gate) : silu1(gate);
            }
            if (warp == WW && lane < n) {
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
    if constexpr (ONE) {
        constexpr int N = 128 / W, F = N / 4, RW = 2;                // columns of a thread, in pieces of 4
        const int vl = (warp * 32 + lane) / W * RW, v = vb + vl, half = lane % W;
        float s[RW][N]; float4* S4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(gstate[gr]) + (size_t)h * 8192 + v * 128 + half * N);
#pragma unroll
        for (int i = 0; i < F * RW; i++) { const float4 f = S4[(i / F) * 32 + i % F]; float* z = s[i / F] + 4 * (i % F); z[0] = f.x; z[1] = f.y; z[2] = f.z; z[3] = f.w; }
        auto save = [&](float4* C4) {
#pragma unroll
            for (int i = 0; i < F * RW; i++) { const float* z = s[i / F] + 4 * (i % F); C4[(i / F) * 32 + i % F] = make_float4(z[0], z[1], z[2], z[3]); }
        };
        int ci = 0, nx = nc > 0 ? cutr[0] : -1;
        __syncthreads();
        for (int c0 = 0; c0 < cnt; c0 += RT) {
            const RecBuf& B = buf[(c0 / RT) & 1]; const RecGram& M = gram[(c0 / RT) & 1];
            const int n = min(RT, cnt - c0);
#pragma unroll 1
            for (int tt = 0; tt < n; tt++) {
                const float alpha = B.al[tt]; const float* g = M.g[tt]; float k[4][N], d[4 * RW];
#pragma unroll
                for (int j = 0; j < 4; j++) { const float4* k4 = B.k[tt][j] + half;
#pragma unroll
                    for (int i = 0; i < F; i++) { const float4 f = k4[i * W]; k[j][4 * i] = f.x; k[j][4 * i + 1] = f.y; k[j][4 * i + 2] = f.z; k[j][4 * i + 3] = f.w; } }
#pragma unroll
                for (int q = 0; q < 4 * RW; q++) d[q] = 0.f;
#pragma unroll
                for (int i = 0; i < N; i++)
#pragma unroll
                    for (int q = 0; q < RW; q++) { s[q][i] *= alpha;
#pragma unroll
                        for (int j = 0; j < 4; j++) d[4 * q + j] = fmaf(s[q][i], k[j][i], d[4 * q + j]); }
#pragma unroll
                for (int o = 1; o < W; o <<= 1)
#pragma unroll
                    for (int q = 0; q < 4 * RW; q++) d[q] += __shfl_xor_sync(0xffffffffu, d[q], o);
                float cf[RW][3]; const float b0 = B.sb[tt][0], b1 = B.sb[tt][1], b2 = B.sb[tt][2], g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3], g4 = g[4], g5 = g[5];
#pragma unroll
                for (int q = 0; q < RW; q++) { float* e = d + 4 * q;
                    const float c0_ = b0 * (B.vv[tt][0][vl + q] - e[0]);
                    const float c1_ = b1 * (B.vv[tt][1][vl + q] - fmaf(c0_, g0, e[1]));
                    const float c2_ = b2 * (B.vv[tt][2][vl + q] - fmaf(c1_, g2, fmaf(c0_, g1, e[2])));
                    e[3] = fmaf(c2_, g5, fmaf(c1_, g4, fmaf(c0_, g3, e[3]))); cf[q][0] = c0_; cf[q][1] = c1_; cf[q][2] = c2_;
                }
#pragma unroll
                for (int j = 0; j < 3; j++)
#pragma unroll
                    for (int q = 0; q < RW; q++)
#pragma unroll
                        for (int i = 0; i < N; i++) s[q][i] = fmaf(cf[q][j], k[j][i], s[q][i]);
                if (half < RW) { float o = d[3];
#pragma unroll
                    for (int q = 1; q < RW; q++) if (half == q) o = d[4 * q + 3];
                    YB[(size_t)(r0 + c0 + tt) * 1536 + h * 64 + v + half] = B2F(F2B(o * 0.08838834764831845f)) * B.gt[tt][vl + half]; }
                if (r0 + c0 + tt == nx) { save(reinterpret_cast<float4*>(reinterpret_cast<float*>(cutd[ci] + (uint64_t)coff) + (size_t)h * 8192 + v * 128 + half * N)); ci++; nx = ci < nc ? cutr[ci] : -1; }
            }
            __syncthreads();
        }
        save(S4);
        return;
    } else {
    constexpr int N = 128 / W, P = N / 16;                 // columns of a thread, its partial sums
    const int vl = (warp * 32 + lane) / W, v = vb + vl, half = lane % W;
    float s[N];
    float4* S4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(gstate[gr]) + (size_t)h * 8192 + v * 128 + half * N);
#pragma unroll
    for (int i = 0; i < N / 4; i++) { const float4 f = S4[i]; s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w; }
    int ci = 0, nx = nc > 0 ? cutr[0] : -1;
    __syncthreads();
    for (int c0 = 0; c0 < cnt; c0 += RT) {
        const RecBuf& B = buf[(c0 / RT) & 1];
        const int n = min(RT, cnt - c0);
#pragma unroll 1
        for (int tt = 0; tt < n; tt++) {
            const float alpha = B.al[tt];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float k[N], p[P];
                const float4* k4 = B.k[tt][j] + half;
#pragma unroll
                for (int i = 0; i < N / 4; i++) { const float4 f = k4[i * W]; k[4 * i] = f.x; k[4 * i + 1] = f.y; k[4 * i + 2] = f.z; k[4 * i + 3] = f.w; }
#pragma unroll
                for (int q = 0; q < P; q++) p[q] = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++)
#pragma unroll
                    for (int q = 0; q < P; q++) { if (j == 0) s[q * 16 + i] *= alpha; p[q] = fmaf(s[q * 16 + i], k[q * 16 + i], p[q]); }
                float d = P == 4 ? (p[0] + p[1]) + (p[2 % P] + p[3 % P]) : P == 2 ? p[0] + p[1 % P] : p[0];
#pragma unroll
                for (int o = 1; o < W; o <<= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                if (j < 3) {
                    const float cf = B.sb[tt][j] * (B.vv[tt][j][vl] - d);
#pragma unroll
                    for (int i = 0; i < N; i++) s[i] = fmaf(cf, k[i], s[i]);
                } else if (half == 0) {
                    const float o = B2F(F2B(d * 0.08838834764831845f));
                    YB[(size_t)(r0 + c0 + tt) * 1536 + h * 64 + v] = o * B.gt[tt][vl];
                }
            }
            if (r0 + c0 + tt == nx) {
                float4* C4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(cutd[ci] + (uint64_t)coff) + (size_t)h * 8192 + v * 128 + half * N);
#pragma unroll
                for (int i = 0; i < N / 4; i++) C4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
                ci++; nx = ci < nc ? cutr[ci] : -1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < N / 4; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    }
}
#define REC(N, W) extern "C" __global__ void __launch_bounds__(32 * (W + REC_H)) N(const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB, int ldab, const uint64_t* __restrict__ tails, const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv, const float* __restrict__ A_log, const float* __restrict__ dt_bias, const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate, float* __restrict__ YB,  const int* __restrict__ cutr, const uint64_t* __restrict__ cutd,  int nc, int coff) { PDL_ENTRY __shared__ __align__(16) RecBuf buf[2]; rec<W>(U, ldu, AB, ldab, tails, Wq, Wk, Wv, A_log, dt_bias, gfirst, gcnt, gstate, YB, cutr, cutd, nc, coff, buf); }
#define REC1(N, W) extern "C" __global__ void __launch_bounds__(32 * (W / 2 + REC_H)) N(const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB, int ldab, const uint64_t* __restrict__ tails, const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv, const float* __restrict__ A_log, const float* __restrict__ dt_bias, const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate, float* __restrict__ YB,  const int* __restrict__ cutr, const uint64_t* __restrict__ cutd,  int nc, int coff) { PDL_ENTRY __shared__ __align__(16) RecBuf buf[2]; __shared__ RecGram gram[2]; rec<W, true>(U, ldu, AB, ldab, tails, Wq, Wk, Wv, A_log, dt_bias, gfirst, gcnt, gstate, YB, cutr, cutd, nc, coff, buf, gram); }
// W threads share a state row, W warps the 32 rows of a block; the sums are added in the same order whatever W is
REC(np_rec, 4)
REC1(np_rec1, 8)
// per-head RMS norm (serial sum over the 64 values, products not fused, as in nm_gdp_rec9) and gain.  thread = (row, head).
// grid ceil(24 m / 256), block 256
// grid (ceil(24 * m * 16 / 256), 1), block 256: 16 threads per 64-float head (100% coalesced float4 loads + uint2 bf16 stores, 0 spills)
extern "C" __global__ void __launch_bounds__(256) np_rec_norm(const float* __restrict__ YB, const bf16* __restrict__ onw, bf16* __restrict__ Nn, int m) { PDL_ENTRY
    const int tid = threadIdx.x, lane16 = tid & 15, hw = (blockIdx.x << 4) | (tid >> 4);
    const int row = hw / 24, h = hw % 24;
    if (row >= m) return;
    const unsigned mask16 = 0xFFFFu << (tid & 16);
    const float4 f = reinterpret_cast<const float4*>(YB + (size_t)row * 1536 + h * 64)[lane16];
    float sq = __fmul_rn(f.x, f.x) + __fmul_rn(f.y, f.y) + __fmul_rn(f.z, f.z) + __fmul_rn(f.w, f.w);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) sq += __shfl_xor_sync(mask16, sq, d);
    const float rs = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
    const uint2 wu = reinterpret_cast<const uint2*>(onw + h * 64)[lane16];
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x * rs * w0.x, f.y * rs * w0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z * rs * w1.x, f.w * rs * w1.y);
    reinterpret_cast<uint2*>(Nn + (size_t)row * 1536 + h * 64)[lane16] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

// ---------------------------------------------------------------- indexer scores for one sequence
// S[r][s] = c * sum_h w[r][h] * relu(IQ[r][h] . IK[s]) for keys s < npad.  tile = 32 rows (128 head rows) x 128 keys.
// IQ bf16 [m][4][128], IK [npad][IKB bytes], KW [m][132] (weights at 128..131).  grid (npad/128, ceil(m/32)), block 256, smem NP_SC_SM
// Keys come from the cache as nm_ikput left them (IKB = 144 bytes: 128 E4M3 codes, scale); code * scale is exact in bf16.
constexpr int IKB = 144;
// 16 codes times their scale -> 16 bf16
__device__ __forceinline__ void ik_widen(uint8_t* d, const uint4 v, const float s) {
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 8; j++) { const float2 f = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u[j >> 1] >> (j & 1) * 16 & 0xFFFFu), __NV_E4M3)); reinterpret_cast<uint32_t*>(d)[j] = __byte_perm(__float_as_uint(f.x * s), __float_as_uint(f.y * s), 0x7632); }
}
constexpr int SC_RS = 272, NP_SC_SM = 2 * 128 * SC_RS;
template <class OUT>
__device__ __forceinline__ void score_tile(const bf16* __restrict__ IQ, const uint8_t* __restrict__ IK, const bf16* __restrict__ KW, int m, uint8_t* sm, float (*w4)[4], OUT put) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.y * 32, s0 = blockIdx.x * 128, nr = min(32, m - r0);
    uint8_t* qs = sm; uint8_t* ks = sm + 128 * SC_RS;
    for (int i = tid; i < 128 * 16; i += 256) {
        if ((i >> 6) < nr) cp16(qs + (i >> 4) * SC_RS + (i & 15) * 16, reinterpret_cast<const uint8_t*>(IQ + (size_t)r0 * 512) + (size_t)i * 16);
    }
    for (int i = tid; i < 128 * 8; i += 256) {
        const uint8_t* k = IK + (size_t)(s0 + (i >> 3)) * IKB;
        ik_widen(ks + (i >> 3) * SC_RS + (i & 7) * 32, reinterpret_cast<const uint4*>(k)[i & 7], *reinterpret_cast<const float*>(k + 128));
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
    float* y = reinterpret_cast<float*>(sm);        // [head row][128 keys + 4]
#pragma unroll
    for (int c = 0; c < 16; c++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++) y[(hr + 8 * hh) * 132 + c * 8 + 2 * t + j] = acc[c][2 * hh + j];
    __syncthreads();
    for (int i = tid; i < nr * 32; i += 256) {
        const int r = i >> 5, c4 = (i & 31) * 4;
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; q++) o[q] = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float4 d = *reinterpret_cast<const float4*>(y + (4 * r + h) * 132 + c4);
            const float w = w4[r][h];
            o[0] = fmaf(w, fmaxf(d.x, 0.f), o[0]); o[1] = fmaf(w, fmaxf(d.y, 0.f), o[1]); o[2] = fmaf(w, fmaxf(d.z, 0.f), o[2]); o[3] = fmaf(w, fmaxf(d.w, 0.f), o[3]);
        }
        constexpr float C = 0.044194173824159216f;
        put(r0 + r, s0 + c4, make_float4(o[0] * C, o[1] * C, o[2] * C, o[3] * C));     // a warp holds the 128 keys of one row
    }
}
extern "C" __global__ void __launch_bounds__(256) np_score(const bf16* __restrict__ IQ, const uint8_t* __restrict__ IK, const bf16* __restrict__ KW, float* __restrict__ S, int lds, int m) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float w4[32][4];
    score_tile(IQ, IK, KW, m, sm, w4, [&](int r, int c, const float4 v) { *reinterpret_cast<float4*>(S + (size_t)r * lds + c) = v; });
}
// the same, only if a key list of the pass did not fit (*bad)
extern "C" __global__ void __launch_bounds__(256) np_score_if(const bf16* __restrict__ IQ, const uint8_t* __restrict__ IK, const bf16* __restrict__ KW, float* __restrict__ S, int lds, int m, const int* __restrict__ bad) { PDL_ENTRY
    if (*bad == 0) return;
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float w4[32][4];
    score_tile(IQ, IK, KW, m, sm, w4, [&](int r, int c, const float4 v) { *reinterpret_cast<float4*>(S + (size_t)r * lds + c) = v; });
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

// ---- long contexts: the same selection without storing the score matrix.
//   1. np_pick copies one key out of every 16; np_score scores them; np_cut takes about the 192nd largest of a row's samples as its cut
//   2. np_score_cut scores all keys and appends (key, score) only where score >= cut (about 3072 of a row)
//   3. np_topk_list: exact top-2048 of the list, same output as nm_topk2. If a list holds >= 2048 keys the true top-2048 is inside it,
//      whatever the cut was; lists that are too short or too long raise `bad` and the caller runs the batch the plain way.
constexpr int LCAP = 5120;
__device__ __forceinline__ int pick_key(int i) { return i * 16 + (int)(((uint32_t)i * 2654435761u) >> 28); }
// grid ceil(ns / 16), block 256
extern "C" __global__ void np_pick(const uint4* __restrict__ IK, int npad, int ns, uint4* __restrict__ O) { PDL_ENTRY
    const int i = blockIdx.x * 16 + (threadIdx.x >> 4), q = threadIdx.x & 15;
    if (i >= ns || q >= IKB / 16) return;
    const int k = pick_key(i);
    O[(size_t)i * (IKB / 16) + q] = k < npad ? IK[(size_t)k * (IKB / 16) + q] : make_uint4(0, 0, 0, 0);
}
// cut[row] = a value with at least `want` valid samples at or above it, within 1/256 of the range twice refined.  grid m, block 256
extern "C" __global__ void np_cut(const float* __restrict__ S, int lds, int ns, const int* __restrict__ nk, int want, float* __restrict__ cut, int* __restrict__ cnt) { PDL_ENTRY
    __shared__ int h[256]; __shared__ float r_[2]; __shared__ float wm[8][2];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n = nk[row];
    const float* s = S + (size_t)row * lds;
    if (tid == 0) cnt[row] = 0;
    float lo = INFINITY, hi = -INFINITY;
    for (int i = tid; i < ns; i += 256) if (pick_key(i) < n) { const float x = s[i]; lo = fminf(lo, x); hi = fmaxf(hi, x); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, o)); hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, o)); }
    if (lane == 0) { wm[w][0] = lo; wm[w][1] = hi; }
    __syncthreads();
    for (int q = 0; q < 8; q++) { lo = fminf(lo, wm[q][0]); hi = fmaxf(hi, wm[q][1]); }
    int above = 0;
#pragma unroll 1
    for (int round = 0; round < 2; round++) {
        const float sc = 256.0f / fmaxf(hi - lo, 1e-30f);
        h[tid] = 0;
        __syncthreads();
        for (int i = tid; i < ns; i += 256) if (pick_key(i) < n) { const float x = s[i]; if (x >= lo && x <= hi) atomicAdd(&h[min(255, (int)((x - lo) * sc))], 1); }
        __syncthreads();
        if (tid == 0) {
            int b = 255, c = above;
            for (; b > 0; b--) { if (c + h[b] >= want) break; c += h[b]; }
            h[0] = c; r_[0] = lo + (float)b / sc; r_[1] = b == 255 ? hi : lo + (float)(b + 1) / sc;
        }
        __syncthreads();
        above = h[0]; lo = r_[0]; hi = r_[1];
        __syncthreads();
    }
    if (tid == 0) cut[row] = lo;
}
// One block: 128 rows x up to 4096 keys, keys streamed 64 at a time through two shared-memory halves, then widened to bf16. A warp owns 8 rows: their 32 head
// queries stay in registers as the B operand, ordered so that the four heads of a (row, key) pair end in the same thread.
// grid (ceil(m / 128), ceil(npad / 4096)), block 512, dynamic shared memory NP_SCC_SM
constexpr int SCC_T = 64, SCC_K = SCC_T * SC_RS, SCC_R = SCC_T * IKB, SCC_Y = 2 * SCC_R + SCC_K, NP_SCC_SM = SCC_Y + 16 * 8 * SCC_T * 4 + 128 * 16 + 128 * 8;
extern "C" __global__ void __launch_bounds__(512) np_score_cut(const bf16* __restrict__ IQ, const uint8_t* __restrict__ IK, const bf16* __restrict__ KW, const float* __restrict__ cut, const int* __restrict__ nk, int* __restrict__ cnt, uint2* __restrict__ L, int m, int npad) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.x * 128, s0 = blockIdx.y * 4096, nt = min(4096, npad - s0) / SCC_T, wr = r0 + warp * 8;
    float* y = reinterpret_cast<float*>(sm + SCC_Y) + warp * 8 * SCC_T;             // this warp's [8 rows][64 keys]
    float4* w4 = reinterpret_cast<float4*>(sm + SCC_Y + 16 * 8 * SCC_T * 4);
    float* th = reinterpret_cast<float*>(w4 + 128); int* nn = reinterpret_cast<int*>(th + 128);
    if (tid < 128) {
        const int r = r0 + tid; const bool in = r < m; const bf16* w = KW + (size_t)(in ? r : 0) * 132 + 128;
        w4[tid] = make_float4(B2F(w[0]), B2F(w[1]), B2F(w[2]), B2F(w[3])); th[tid] = in ? cut[r] : INFINITY; nn[tid] = in ? nk[r] : 0;
    }
    uint32_t q[4][16];                                                                  // [head][step, half]: row g of the warp
    {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(IQ + (size_t)min(wr + g, m - 1) * 512);
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int i = 0; i < 16; i++) q[h][i] = p[h * 64 + i * 4 + t];
    }
    auto fetch = [&](int k) {
        if (k < nt) {
            uint8_t* d = sm + (k & 1) * SCC_R; const uint8_t* src = IK + (size_t)(s0 + k * SCC_T) * IKB;
#pragma unroll
            for (int i = tid; i < SCC_T * (IKB / 16); i += 512) cp16(d + i * 16, src + i * 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    fetch(0);
    const bool on = wr < m;
#pragma unroll 1
    for (int k = 0; k < nt; k++) {
        fetch(k + 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        {
            const uint8_t* b = sm + (k & 1) * SCC_R + (tid >> 3) * IKB;
            ik_widen(sm + 2 * SCC_R + (tid >> 3) * SC_RS + (tid & 7) * 32, reinterpret_cast<const uint4*>(b)[tid & 7], *reinterpret_cast<const float*>(b + 128));
        }
        __syncthreads();
        if (on) {
            const uint8_t* ks = sm + 2 * SCC_R;
            const float4 wa = w4[warp * 8 + 2 * t], wb = w4[warp * 8 + 2 * t + 1];
#pragma unroll 1
            for (int st16 = 0; st16 < SCC_T / 16; st16++) {
                float c[4][4];
#pragma unroll
                for (int h = 0; h < 4; h++) c[h][0] = c[h][1] = c[h][2] = c[h][3] = 0.f;
                const uint8_t* pa = ks + (st16 * 16 + g) * SC_RS + 4 * t;
#pragma unroll
                for (int st = 0; st < 8; st++) {
                    const uint32_t a0 = lds32(pa + st * 32), a1 = lds32(pa + st * 32 + 8 * SC_RS), a2 = lds32(pa + st * 32 + 16), a3 = lds32(pa + st * 32 + 8 * SC_RS + 16);
#pragma unroll
                    for (int h = 0; h < 4; h++) mma16(c[h], a0, a1, a2, a3, q[h][2 * st], q[h][2 * st + 1]);
                }
                constexpr float C = 0.044194173824159216f;
                auto mix = [&](const float4 w, int i) {
                    float o = fmaf(w.x, fmaxf(c[0][i], 0.f), 0.f); o = fmaf(w.y, fmaxf(c[1][i], 0.f), o); o = fmaf(w.z, fmaxf(c[2][i], 0.f), o); return fmaf(w.w, fmaxf(c[3][i], 0.f), o) * C;
                };
                const int s = st16 * 16 + g;
                y[2 * t * SCC_T + s] = mix(wa, 0); y[(2 * t + 1) * SCC_T + s] = mix(wb, 1); y[2 * t * SCC_T + s + 8] = mix(wa, 2); y[(2 * t + 1) * SCC_T + s + 8] = mix(wb, 3);
            }
            __syncwarp();
            // 16 lanes per row, two rows at a time: count, reserve, append
            uint32_t mk[4]; int e[4], b[4]; const int l16 = lane & 15, hi = lane >> 4, s4 = s0 + k * SCC_T + l16 * 4;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int r = 2 * u + hi; const float4 v = *reinterpret_cast<const float4*>(y + r * SCC_T + l16 * 4);
                const float x = th[warp * 8 + r]; const int n = nn[warp * 8 + r];
                mk[u] = (uint32_t)(v.x >= x && s4 < n) | (uint32_t)(v.y >= x && s4 + 1 < n) << 1 | (uint32_t)(v.z >= x && s4 + 2 < n) << 2 | (uint32_t)(v.w >= x && s4 + 3 < n) << 3;
                e[u] = __popc(mk[u]);
#pragma unroll
                for (int d = 1; d < 16; d <<= 1) { const int z = __shfl_up_sync(0xffffffffu, e[u], d); if (l16 >= d) e[u] += z; }
                b[u] = 0;
                if (l16 == 15 && e[u]) b[u] = atomicAdd(cnt + wr + r, e[u]);
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int at = __shfl_sync(0xffffffffu, b[u], lane | 15) + e[u] - __popc(mk[u]);
                uint32_t z = mk[u]; const int r = 2 * u + hi;
                while (z) { const int i = __ffs(z) - 1; z &= z - 1u; if (at < LCAP) L[(size_t)(wr + r) * LCAP + at] = make_uint2((uint32_t)(s4 + i), __float_as_uint(y[r * SCC_T + l16 * 4 + i])); at++; }
            }
        }
        __syncthreads();
    }
}
// grid m, block 1024, dynamic shared memory 4 LCAP + 2 bitmaps of 32,768 bytes
constexpr int BMW = 8192;
extern "C" __global__ void __launch_bounds__(1024) np_topk_list(const uint2* __restrict__ L, const int* __restrict__ cnt, const int* __restrict__ nk, int* __restrict__ sel, int* __restrict__ bad) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int hist[2048]; __shared__ int ws[32]; __shared__ uint32_t lo_, hi_; __shared__ int above_; __shared__ uint32_t wlo[32], whi[32];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nkeys = nk[row], n = cnt[row];
    if (nkeys <= 2048) return;
    if (n < 2048 || n > LCAP || nkeys > BMW * 32) { if (tid == 0) atomicAdd(bad, 1); return; }
    uint32_t* key = reinterpret_cast<uint32_t*>(sm);
    uint32_t* bg_ = reinterpret_cast<uint32_t*>(sm) + LCAP; uint32_t* be_ = bg_ + BMW;
    const int nw = (nkeys + 31) >> 5;
    uint32_t l = 0xffffffffu, h = 0u;
    for (int i = tid; i < n; i += 1024) { const uint2 e = L[(size_t)row * LCAP + i]; const uint32_t k = okey(e.y); key[i] = k; l = min(l, k); h = max(h, k); }
    for (int i = tid; i < nw; i += 1024) { bg_[i] = 0u; be_[i] = 0u; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { l = min(l, __shfl_xor_sync(0xffffffffu, l, o)); h = max(h, __shfl_xor_sync(0xffffffffu, h, o)); }
    if (lane == 0) { wlo[w] = l; whi[w] = h; }
    __syncthreads();
    if (w == 0) {
        l = wlo[lane]; h = whi[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { l = min(l, __shfl_xor_sync(0xffffffffu, l, o)); h = max(h, __shfl_xor_sync(0xffffffffu, h, o)); }
        if (lane == 0) { lo_ = l; hi_ = h; }
    }
    __syncthreads();
    uint32_t lo = lo_, hi = hi_; int above = 0;      // count(key > hi) = above < 2048 <= count(key >= lo)
    while (lo < hi) {
        const int len = 32 - __clz(hi - lo), sh = len > 11 ? len - 11 : 0;
        hist[tid] = 0; hist[tid + 1024] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += 1024) { const uint32_t k = key[i]; if (k >= lo && k <= hi) atomicAdd(&hist[(k - lo) >> sh], 1); }
        __syncthreads();
        const int h0 = 2047 - (w * 64 + lane), h1 = h0 - 32;
        int p0 = hist[h0], p1 = hist[h1];
        const int c0 = p0, c1 = p1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int x0 = __shfl_up_sync(0xffffffffu, p0, d), x1 = __shfl_up_sync(0xffffffffu, p1, d); if (lane >= d) { p0 += x0; p1 += x1; } }
        p1 += __shfl_sync(0xffffffffu, p0, 31);
        if (lane == 31) ws[w] = p1;
        __syncthreads();
        int b = above;
        for (int q = 0; q < w; q++) b += ws[q];
        p0 += b; p1 += b;
        __syncthreads();
        const bool in0 = p0 >= 2048 && p0 - c0 < 2048, in1 = p1 >= 2048 && p1 - c1 < 2048;
        if (in0 || in1) { const uint32_t x = lo + ((uint32_t)(in0 ? h0 : h1) << sh); lo_ = x; hi_ = x + min(hi - x, (1u << sh) - 1u); above_ = in0 ? p0 - c0 : p1 - c1; }
        __syncthreads();
        lo = lo_; hi = hi_; above = above_;
        __syncthreads();
    }
    const int need_eq = 2048 - above;
    for (int i = tid; i < n; i += 1024) { const uint32_t k = key[i]; if (k >= lo) { const uint32_t x = L[(size_t)row * LCAP + i].x; atomicOr((k > lo ? bg_ : be_) + (x >> 5), 1u << (x & 31)); } }
    __syncthreads();
    int bg = 0, be = 0;
    int* o = sel + (size_t)row * 2048;
    for (int i0 = 0; i0 < nw; i0 += 1024) {          // 32 keys per thread, output in index order
        const int i = i0 + tid;
        uint32_t gw = i < nw ? bg_[i] : 0u, ew = i < nw ? be_[i] : 0u, any = gw | ew;
        int sg = __popc(gw), se = __popc(ew);
        const int ng = sg, ne = se;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int x0 = __shfl_up_sync(0xffffffffu, sg, d), x1 = __shfl_up_sync(0xffffffffu, se, d); if (lane >= d) { sg += x0; se += x1; } }
        if (lane == 31) ws[w] = sg | (se << 16);
        __syncthreads();
        int pg = bg, pe = be, ag = 0, ae = 0;
#pragma unroll
        for (int q = 0; q < 32; q++) { const int c = ws[q], cg = c & 0xFFFF, ce = c >> 16; if (q < w) { pg += cg; pe += ce; } ag += cg; ae += ce; }
        pg += sg - ng; pe += se - ne;
        while (any) {
            const int q = __ffs(any) - 1; any &= any - 1u;
            if ((gw >> q) & 1u) { o[pg + min(pe, need_eq)] = i * 32 + q; pg++; }
            else { if (pe < need_eq) o[pg + pe] = i * 32 + q; pe++; }
        }
        bg += ag; be += ae;
        __syncthreads();
    }
}

// Keys and values come as nm_kvput left them (KVB = 272 bytes: 256 E4M3 codes, two scales).
constexpr int KVB = 272;
__device__ __forceinline__ uint2 ldg8(const void* p) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint4 kv_widen(const uint2 v, const float s) {
    const uint32_t u[4] = {v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16}; uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { const float2 f = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u[j], __NV_E4M3)); o[j] = __byte_perm(__float_as_uint(f.x * s), __float_as_uint(f.y * s), 0x7632); }
    return make_uint4(o[0], o[1], o[2], o[3]);
}
// ---------------------------------------------------------------- attention for one sequence: one block per row, all 16 heads
// Row r attends to keys 0 .. nk-1, or to its 2048 selected keys, taken 1024 at a time: logits on the bf16 MMA (Q 16 heads x K 8
// keys), exp(l - max of the part) rounded to bf16 for the P.V product, and the two parts joined in fp32 by their maxima and sums.
// O bf16 [m][16][256].   grid m, block 512, dynamic shared memory NP_AT_SM
constexpr int AT_NK = 1024, AT_LS = AT_NK * 4 + 16, AT_VS = 80;
constexpr int NP_AT_SM = 16 * AT_LS + 256 * AT_VS + 32 * 4;
__device__ __forceinline__ int at_v(int r) { return r * AT_VS + (r >> 3) * 4; }     // a warp writes every 8th row at once: 32 banks
extern "C" __global__ void __launch_bounds__(512) np_attn(const bf16* __restrict__ Q, int ldq, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
                                                         const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int ix[AT_NK]; __shared__ float mxs[16][16]; __shared__ float hm[16], hs[16];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int na = nk[row]; const bool us = sel && na > 2048; const int ntot = us ? 2048 : na;
    uint8_t* vs = sm + 16 * AT_LS;
    float out[2][4] = {}, omx[2][2], osu[2][2] = {};       // running sums of P.V, and per head (c * 8 + 2 t + j) max and sum
    omx[0][0] = omx[0][1] = omx[1][0] = omx[1][1] = -INFINITY;
#pragma unroll 1
    for (int part = 0; part < ntot; part += AT_NK) {
        const int n = min(AT_NK, ntot - part);
        __syncthreads();
        for (int i = tid; i < n; i += 512) ix[i] = us ? sel[(size_t)row * 2048 + part + i] : part + i;
        __syncthreads();
        {
            // Load Q into registers only for the K-loop (from L1 cache on part 1) so 64 regs are free during the V-loop -> 0 spills!
            uint32_t qa[2][32];
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const uint4 v = ldg16(Q + (size_t)row * ldq + (g + 8 * hh) * 256 + (4 * i + t) * 8);
                    qa[hh][4 * i] = v.x; qa[hh][4 * i + 1] = v.y; qa[hh][4 * i + 2] = v.z; qa[hh][4 * i + 3] = v.w;
                }
            float m0 = -INFINITY, m1 = -INFINITY;
            for (int s0 = warp * 8; s0 < n; s0 += 128) {
                const size_t key = s0 + g < n ? ix[s0 + g] : ix[0];
                uint2 kc[8]; const uint8_t* kp = K + key * KVB; const uint2 ks = ldg8(kp + 256);
#pragma unroll
                for (int i = 0; i < 8; i++) kc[i] = ldg8(kp + (4 * i + t) * 8);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const uint4 kv = kv_widen(kc[i], __uint_as_float(i < 4 ? ks.x : ks.y));
                    mma16(c, qa[0][4 * i], qa[1][4 * i], qa[0][4 * i + 1], qa[1][4 * i + 1], kv.x, kv.y);
                    mma16(c, qa[0][4 * i + 2], qa[1][4 * i + 2], qa[0][4 * i + 3], qa[1][4 * i + 3], kv.z, kv.w);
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
        }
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
        uint2 va[4], vb[4]; float sa[4], sb[4];
        auto load_one = [&](int k0, int r) {
            const int s = k0 + (warp + 16 * r) * 2;
            va[r] = make_uint2(0, 0); sa[r] = 0.f; if (s < n) { const uint8_t* p = V + (size_t)ix[s] * KVB; va[r] = ldg8(p + lane * 8); sa[r] = __uint_as_float(ldg4(p + 256 + (lane >> 4) * 4)); }
            vb[r] = make_uint2(0, 0); sb[r] = 0.f; if (s + 1 < n) { const uint8_t* p = V + (size_t)ix[s + 1] * KVB; vb[r] = ldg8(p + lane * 8); sb[r] = __uint_as_float(ldg4(p + 256 + (lane >> 4) * 4)); }
        };
        float ac[2][4] = {};
#pragma unroll
        for (int r = 0; r < 4; r++) load_one(0, r);
#pragma unroll 1
        for (int k0 = 0; k0 < n; k0 += 128) {
#pragma unroll
            for (int r = 0; r < 4; r++) {           // 32 keys through shared memory at a time; widen 1 slot at a time (0 register spills)
                const uint4 ca = kv_widen(va[r], sa[r]), cb = kv_widen(vb[r], sb[r]);
                if (k0 + 128 < n) load_one(k0 + 128, r);
                __syncthreads();
                const uint32_t a[4] = {ca.x, ca.y, ca.z, ca.w}, b[4] = {cb.x, cb.y, cb.z, cb.w};
                uint8_t* d = vs + at_v(lane * 8) + warp * 4;
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    *reinterpret_cast<uint32_t*>(d + 2 * q * AT_VS) = (a[q] & 0xFFFFu) | (b[q] << 16);
                    *reinterpret_cast<uint32_t*>(d + (2 * q + 1) * AT_VS) = (a[q] >> 16) | (b[q] & 0xFFFF0000u);
                }
                __syncthreads();
#pragma unroll
                for (int st = 0; st < 2; st++) {
                    const uint8_t* pa = vs + at_v(warp * 16 + g) + st * 32 + 4 * t; const uint8_t* pa8 = pa + 8 * AT_VS + 4;
                    const uint32_t a0 = lds32(pa), a1 = lds32(pa8), a2 = lds32(pa + 16), a3 = lds32(pa8 + 16);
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

// ---------------------------------------------------------------- decode passes: trunk products (engine/kernels/fp4_decode.h).  grid (sum of blocks, 1), block 128
#define ND_G4(CT) extern "C" __global__ void __launch_bounds__(128) nd_g4_c##CT(const D4Args a, const bf16* X, int ldx, int K, int M) { PDL_ENTRY \
    __shared__ __align__(16) uint4 sW[3][64][D4_PC]; __shared__ __align__(16) uint4 sS[3][64 * D4_PC / 8]; fp4_decode<CT>(sW, sS, a, X, ldx, K, M); }
ND_G4(1) ND_G4(2) ND_G4(3) ND_G4(4)

// ---------------------------------------------------------------- decode passes: experts, stage 2 (4096 -> 768) for one (row, expert) pair
// Only columns with a nonzero activation are read (about one in six). The active columns are listed first, so that each warp keeps
// CH column reads in flight while it adds the previous CH. A warp owns every 8th block of 32 columns and adds its columns in
// ascending order, then the 8 warps' sums are added in order: the arithmetic of nm_dx2_sp, bit for bit.
// grid (2, P), block 256
__device__ __forceinline__ float2 e2m1f(uint32_t byte) {
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
extern "C" __global__ void __launch_bounds__(256) nd_e2(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    constexpr int CH = 8, NR = 384;
    __shared__ __align__(16) uint8_t sc[128 * NR]; __shared__ uint16_t lk[8][512 + CH], la[8][512 + CH]; __shared__ float red[8][NR];
    const int pid = prs[blockIdx.y], tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n0 = blockIdx.x * NR;
    const ExpTab t = tab[ids[pid]];
    const uint8_t* W = t.w2 + n0 / 2 + lane * 8; const uint8_t* S = t.s2 + n0;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)pid * 4096;
#pragma unroll
    for (int j = 0; j < 12; j++) { const int i = tid + 256 * j, b = i / 24; cp16(sc + i * 16, S + (size_t)b * 768 + (i % 24) * 16); }
    asm volatile("cp.async.commit_group;" ::: "memory");
    int cnt = 0;
    uint16_t av[16];
#pragma unroll
    for (int j = 0; j < 16; j++) av[j] = ap[(j * 8 + warp) * 32 + lane];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const bool nz = (av[j] & 0x7FFFu) != 0; const uint32_t m = __ballot_sync(0xffffffffu, nz);
        if (nz) { const int at = cnt + __popc(m & ((1u << lane) - 1u)); lk[warp][at] = (uint16_t)((j * 8 + warp) * 32 + lane); la[warp][at] = av[j]; }
        cnt += __popc(m);
    }
    __syncwarp();
    float acc[16], blk[16];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = blk[i] = 0.f;
    uint2 nx[CH];
    auto load = [&](int i0) {
#pragma unroll
        for (int c = 0; c < CH; c++) {
            nx[c] = make_uint2(0u, 0u);
            if (i0 + c < cnt && lane < 24) { const uint8_t* p = W + (size_t)lk[warp][i0 + c] * 384; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(nx[c].x), "=r"(nx[c].y) : "l"(p)); }
        }
    };
    load(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int cb = -1;
    auto flush = [&]() {
        if (cb < 0 || lane >= 24) return;
        const uint4 v = *reinterpret_cast<const uint4*>(sc + cb * NR + lane * 16); const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 16; i++) { acc[i] = fmaf(blk[i], __uint_as_float(((u[i >> 2] >> (8 * (i & 3))) & 0xFFu) << 23), acc[i]); blk[i] = 0.f; }
    };
    for (int i0 = 0; i0 < cnt; i0 += CH) {
        uint2 cw[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) cw[c] = nx[c];
        if (i0 + CH < cnt) load(i0 + CH);
#pragma unroll
        for (int c = 0; c < CH; c++) {
            if (i0 + c >= cnt) break;
            const int b = lk[warp][i0 + c] >> 5;
            if (b != cb) { flush(); cb = b; }
            const float x = __uint_as_float((uint32_t)la[warp][i0 + c] << 16);
#pragma unroll
            for (int q = 0; q < 8; q++) { const float2 f = e2m1f(((q < 4 ? cw[c].x : cw[c].y) >> (8 * (q & 3))) & 0xFFu); blk[2 * q] = fmaf(f.x, x, blk[2 * q]); blk[2 * q + 1] = fmaf(f.y, x, blk[2 * q + 1]); }
        }
    }
    flush();
    if (lane < 24)
#pragma unroll
        for (int i = 0; i < 16; i++) red[warp][lane * 16 + i] = acc[i];
    __syncthreads();
    for (int n = tid; n < NR; n += 256) {
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) s += red[g][n];
        O[(size_t)pid * 768 + n0 + n] = s;
    }
}
