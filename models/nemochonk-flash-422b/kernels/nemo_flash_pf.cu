// NemoChonk Flash prompt-reading (prefill) kernels: passes of more than 31 rows.
//   * routed experts: (expert, start, count <= 64) tiles grouped on the device; 128 output rows x 64 tokens per block, the 2-bit weights
//     are decoded once per warp for all 64 tokens. Same arithmetic and order as nf_tc_exp1_fp2 / nf_tc_exp2_fp2.
//   * trunk: NVFP4 weights decoded exactly to bf16 (E2M1 x E4M3 has at most 6 significant bits), activations stay bf16.
//   * GDP convolution + recurrence in one kernel, same operations in the same order as nf_gdp_conv + nf_gdp_rec.
//   * attention: every row reads only the keys it attends to (at most 2048); indexer scores on the tensor cores, exact top-2048.
// Every kernel writes a result that depends only on the row's own inputs, never on thread timing.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
constexpr int TT = 64;      // tokens per expert tile
constexpr int ML = 1536;    // latent width of the experts
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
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
__device__ __forceinline__ uint2 ldg8(const void* p) {
    uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v;
}
__device__ __forceinline__ uint32_t bfu(float f) { return (uint32_t)__bfloat16_as_ushort(F2B(f)); }

// ---------------------------------------------------------------- grouping of the P = 10 m (row, k) pairs by expert (id -1 = unused)
// est[e] = first sorted index of expert e (est[512] = pairs); tl[3 j] = (expert, start, count <= 64); nt[0] = tiles.  grid 1, block 1024
extern "C" __global__ void fp_tiles(const int* __restrict__ ids, int P, int* __restrict__ est, int* __restrict__ tl, int* __restrict__ nt) { PDL_ENTRY
    __shared__ int cnt[512];
    const int tid = threadIdx.x;
    if (tid < 512) cnt[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 1024) { const int e = ids[p]; if (e >= 0) atomicAdd(&cnt[e], 1); }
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
extern "C" __global__ void fp_fill(const int* __restrict__ ids, int P, const int* __restrict__ est, int* __restrict__ prs) { PDL_ENTRY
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


// ---------------------------------------------------------------- experts on H16-NVFP2-Dual-G64 weights
// weights [N][K/4] (2-bit codes: bit 0 = large level, bit 1 = sign), scales [N][K/64] (E4M3 magnitude, bit 7: large level 2.0 instead of 1.5)
// two codes in the low 4 bits -> two bf16; T = small level | large level << 16
__device__ __forceinline__ uint32_t dual2(uint32_t w, uint32_t T) {
    const uint32_t sel = 0x1010u + (w & 1u) * 0x22u + ((w >> 2) & 1u) * 0x2200u;
    return __byte_perm(T, 0u, sel) | ((w & 2u) << 14) | ((w & 8u) << 28);
}
__device__ __forceinline__ uint32_t dualT(uint32_t sb) {
    if (!sb) return 0u;
    const float sc = e4m3f(sb & 0x7Fu);
    return (__float_as_uint(0.5f * sc) >> 16) | __float_as_uint(((sb & 0x80u) ? 2.0f : 1.5f) * sc);
}
constexpr int EXS = 272;                        // bytes per token row in shared memory (128 bf16 + padding against bank conflicts)
// N token tiles x two k-steps: all loads first, then the products (no per-tile branch, so nothing waits on a single load)
template <int N>
__device__ __forceinline__ void mmaN(float (*acc)[4], const uint8_t* xp, const uint32_t (*a)[4]) {
    uint4 x[N];
#pragma unroll
    for (int c = 0; c < N; c++) x[c] = *reinterpret_cast<const uint4*>(xp + c * 8 * EXS);
#pragma unroll
    for (int c = 0; c < N; c++) mma16(acc[c], a[0][0], a[0][1], a[0][2], a[0][3], x[c].x, x[c].y);
#pragma unroll
    for (int c = 0; c < N; c++) mma16(acc[c], a[1][0], a[1][1], a[1][2], a[1][3], x[c].z, x[c].w);
}
// tile = 128 output rows x 64 tokens. 128 columns at a time: activations through shared memory, weights in registers; the next
// columns are requested before the current ones are multiplied.
// ST 1: X = rotated latents [m][1536] by row, out A bf16 [sorted pair][H] = H16(clamped squared ReLU).
// ST 2: X = A [sorted pair][H], out O fp32 [pair][1536].
template <int ST>
__device__ __forceinline__ void fp_exp(const uint64_t* __restrict__ tab, const int* __restrict__ tl, const int* __restrict__ nt, const int* __restrict__ prs,
                                       const bf16* __restrict__ X, void* __restrict__ Y, int H, uint8_t* sm) {
    if ((int)blockIdx.y >= nt[0]) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int e = tl[3 * blockIdx.y], start = tl[3 * blockIdx.y + 1], cnt = tl[3 * blockIdx.y + 2], nb = blockIdx.x * 128;
    const int K = ST == 1 ? ML : H, NN = ST == 1 ? H : ML;
    const uint8_t* W = reinterpret_cast<const uint8_t*>(tab[e * 6 + (ST == 1 ? 0 : 3)]);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(tab[e * 6 + (ST == 1 ? 1 : 4)]);
    const float gs = __uint_as_float((uint32_t)tab[e * 6 + (ST == 1 ? 2 : 5)]);
    const int ntile = (cnt + 7) >> 3, rA = nb + warp * 16 + g, rB = rA + 8;
    const uint8_t* WA = W + (size_t)rA * (K >> 2) + 4 * t; const uint8_t* WB = W + (size_t)rB * (K >> 2) + 4 * t;
    const uint8_t* SA = S + (size_t)rA * (K >> 6); const uint8_t* SB = S + (size_t)rB * (K >> 6);
    const bf16* xr[4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int tok = (tid >> 4) + 16 * r;
        xr[r] = tok < cnt ? X + (ST == 1 ? (size_t)(prs[start + tok] / 10) * ML : (size_t)(start + tok) * H) + (tid & 15) * 8 : nullptr;
    }
    uint4 rx[4]; uint32_t wa[2], wb[2], sa[2], sb[2];
    auto load = [&](int kb) {
#pragma unroll
        for (int r = 0; r < 4; r++) rx[r] = xr[r] && kb + (tid & 15) * 8 < K ? ldg16(xr[r] + kb) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const int k = kb + 64 * p;
            if (k < K) { wa[p] = ldg4(WA + (k >> 2)); wb[p] = ldg4(WB + (k >> 2)); sa[p] = SA[k >> 6]; sb[p] = SB[k >> 6]; }
            else { wa[p] = wb[p] = sa[p] = sb[p] = 0u; }
        }
    };
    float acc[8][4];
#pragma unroll
    for (int c = 0; c < 8; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    load(0);
#pragma unroll 1
    for (int kb = 0; kb < K; kb += 128) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; r++) *reinterpret_cast<uint4*>(sm + ((tid >> 4) + 16 * r) * EXS + (tid & 15) * 16) = rx[r];
        const uint32_t ca[2] = {wa[0], wa[1]}, cb[2] = {wb[0], wb[1]}, qa[2] = {sa[0], sa[1]}, qb[2] = {sb[0], sb[1]};
        __syncthreads();
        if (kb + 128 < K) load(kb + 128);
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const uint32_t TA = dualT(qa[p]), TB = dualT(qb[p]);
#pragma unroll
            for (int q = 0; q < 2; q++) {           // 16-byte loads spread the 32 lanes evenly over the shared-memory banks (8-byte ones do not)
                uint32_t a[2][4];
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const int sh = 16 * q + 8 * s;
                    a[s][0] = TA ? dual2(ca[p] >> sh, TA) : 0u; a[s][2] = TA ? dual2(ca[p] >> (sh + 4), TA) : 0u;
                    a[s][1] = TB ? dual2(cb[p] >> sh, TB) : 0u; a[s][3] = TB ? dual2(cb[p] >> (sh + 4), TB) : 0u;
                }
                const uint8_t* xp = sm + g * EXS + p * 128 + t * 32 + q * 16;
                if (ntile > 4) mmaN<8>(acc, xp, a); else if (ntile > 2) mmaN<4>(acc, xp, a); else if (ntile > 1) mmaN<2>(acc, xp, a); else mmaN<1>(acc, xp, a);
            }
        }
    }
    __syncthreads();
    const int r0 = warp * 16 + g;
    if (ST == 1) {
        bf16* y = reinterpret_cast<bf16*>(sm);              // [token][128]
#pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c >= ntile) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float u0 = fmaxf(0.f, 16.0f * tanhf(acc[c][j] * gs * 0.0625f)), u1 = fmaxf(0.f, 16.0f * tanhf(acc[c][2 + j] * gs * 0.0625f));
                const float v0 = B2F(F2B(u0 * u0)), v1 = B2F(F2B(u1 * u1));
                float a = v0 + v1, b = v0 - v1;             // normalised 16-point Walsh-Hadamard over the warp's 16 rows
#pragma unroll
                for (int q = 0; q < 3; q++) {
                    const float oa = __shfl_xor_sync(0xffffffffu, a, 4 << q), ob = __shfl_xor_sync(0xffffffffu, b, 4 << q);
                    a = ((g >> q) & 1) ? (oa - a) : (a + oa); b = ((g >> q) & 1) ? (ob - b) : (b + ob);
                }
                const int k = (c * 8 + 2 * t + j) * 128 + r0;
                y[k] = F2B(a * 0.25f); y[k + 8] = F2B(b * 0.25f);
            }
        }
        __syncthreads();
        bf16* A = reinterpret_cast<bf16*>(Y);
        for (int i = tid; i < cnt * 16; i += 256)
            *reinterpret_cast<uint4*>(A + (size_t)(start + (i >> 4)) * NN + nb + (i & 15) * 8) = reinterpret_cast<const uint4*>(y)[i];
    } else {
        float* y = reinterpret_cast<float*>(sm);
#pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c >= ntile) break;
#pragma unroll
            for (int j = 0; j < 2; j++) { const int k = (c * 8 + 2 * t + j) * 128 + r0; y[k] = acc[c][j] * gs; y[k + 8] = acc[c][2 + j] * gs; }
        }
        __syncthreads();
        float* O = reinterpret_cast<float*>(Y);
        for (int i = tid; i < cnt * 32; i += 256)
            *reinterpret_cast<uint4*>(O + (size_t)prs[start + (i >> 5)] * NN + nb + (i & 31) * 4) = reinterpret_cast<const uint4*>(y)[i];
    }
}
// grid (H/128, tiles), block 256, shared memory 64 * 272
extern "C" __global__ void __launch_bounds__(256) fp_e1(const uint64_t* tab, const int* tl, const int* nt, const int* prs, const bf16* Zh, bf16* A, int H) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[]; fp_exp<1>(tab, tl, nt, prs, Zh, A, H, sm); }
// grid (12, tiles), block 256, shared memory 64 * 128 * 4
extern "C" __global__ void __launch_bounds__(256) fp_e2(const uint64_t* tab, const int* tl, const int* nt, const int* prs, const bf16* A, float* O, int H) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[]; fp_exp<2>(tab, tl, nt, prs, A, O, H, sm); }

// ---------------------------------------------------------------- trunk GEMM: Y = bf16(g * W X), W NVFP4 [N][K/2] + E4M3 scales [N][K/16]
// tile 128 rows x 128 tokens (4 x 2 warps, each 32 rows x 64 tokens); 128 columns per stage, two stages in shared memory. Blocks walk 8
// token tiles across all weight tiles before the next 8, so the activations stay in L2.
// grid (ceil(M/128), ceil(N/128)), block 256
constexpr int T4_W = 128 * 80, T4_X = 128 * EXS, T4_ST = T4_W + T4_X, FP_T4_SM = 2 * T4_ST;
// four codes (16 bits) of one scale group -> bf16 pairs; hi / lo = the byte tables of the 8 magnitudes
__device__ __forceinline__ uint2 dec4(uint32_t c, uint2 hi, uint2 lo) {
    const uint32_t ix = c & 0x7777u;
    uint32_t h = __byte_perm(hi.x, hi.y, ix); const uint32_t l = __byte_perm(lo.x, lo.y, ix);
    h |= ((c & 0x8u) << 4) | ((c & 0x80u) << 8) | ((c & 0x800u) << 12) | ((c & 0x8000u) << 16);
    return make_uint2(__byte_perm(l, h, 0x5140), __byte_perm(l, h, 0x7362));
}
extern "C" __global__ void __launch_bounds__(256) fp_t4(const uint8_t* W, const uint8_t* S, float gs, const bf16* X, int ldx, bf16* Y, int ldy, int N, int K, int M) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, grp = bid / (8 * NB), fm = grp * 8, gm = min(8, MB - fm), rem = bid - grp * 8 * NB;
    const int m0 = (fm + rem % gm) * 128, n0 = (rem / gm) * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wr = warp & 3, wc = warp >> 2;
    const int nit = K / 128, ntok = min(128, M - m0), nr = min(128, N - n0), ntile = min(8, (ntok - wc * 64 + 7) >> 3);
    auto stage = [&](int it) {
        uint8_t* b = sm + (it & 1) * T4_ST;
        for (int i = tid; i < 128 * 4; i += 256) {
            const int r = min(i >> 2, nr - 1);
            cp16(b + (i >> 2) * 80 + (i & 3) * 16, W + (size_t)(n0 + r) * (K >> 1) + it * 64 + (i & 3) * 16);
        }
        if (tid < 128) {
            const uint32_t d = (uint32_t)__cvta_generic_to_shared(b + tid * 80 + 64);
            const uint8_t* q = S + (size_t)(n0 + min(tid, nr - 1)) * (K >> 4) + it * 8;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(q) : "memory");
        }
        for (int i = tid; i < 128 * 16; i += 256) {
            const int r = min(i >> 4, ntok - 1);
            cp16(b + T4_W + (i >> 4) * EXS + (i & 15) * 16, X + (size_t)(m0 + r) * ldx + it * 128 + (i & 15) * 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[2][8][4];
#pragma unroll
    for (int w = 0; w < 2; w++)
#pragma unroll
        for (int c = 0; c < 8; c++) acc[w][c][0] = acc[w][c][1] = acc[w][c][2] = acc[w][c][3] = 0.f;
    stage(0);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (it + 1 < nit) stage(it + 1);
        const uint8_t* b = sm + (it & 1) * T4_ST; const uint8_t* xb = b + T4_W + wc * 64 * EXS;
#pragma unroll
        for (int p = 0; p < 2; p++) {
            uint2 a[2][2][4];
#pragma unroll
            for (int w = 0; w < 2; w++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t* pr = b + (wr * 32 + w * 16 + g + 8 * h) * 80;
                    const float sc = e4m3f(pr[64 + p * 4 + t]);             // one scale per 16 columns = per lane
                    const uint32_t v1 = __float_as_uint(0.5f * sc), v2 = __float_as_uint(sc), v3 = __float_as_uint(1.5f * sc), v4 = __float_as_uint(2.0f * sc);
                    const uint32_t v5 = __float_as_uint(3.0f * sc), v6 = __float_as_uint(4.0f * sc), v7 = __float_as_uint(6.0f * sc);
                    const uint32_t p01 = v1 & 0xFFFF0000u, p23 = __byte_perm(v2, v3, 0x7632), p45 = __byte_perm(v4, v5, 0x7632), p67 = __byte_perm(v6, v7, 0x7632);
                    const uint2 lo = make_uint2(__byte_perm(p01, p23, 0x6420), __byte_perm(p45, p67, 0x6420)), hi = make_uint2(__byte_perm(p01, p23, 0x7531), __byte_perm(p45, p67, 0x7531));
                    const uint2 cw = *reinterpret_cast<const uint2*>(pr + p * 32 + t * 8);
                    a[w][h][0] = dec4(cw.x, hi, lo); a[w][h][1] = dec4(cw.x >> 16, hi, lo); a[w][h][2] = dec4(cw.y, hi, lo); a[w][h][3] = dec4(cw.y >> 16, hi, lo);
                }
#pragma unroll
            for (int q = 0; q < 2; q++) {
                uint4 x[8];
#pragma unroll
                for (int c = 0; c < 8; c++) x[c] = *reinterpret_cast<const uint4*>(xb + (c * 8 + g) * EXS + p * 128 + t * 32 + q * 16);
#pragma unroll
                for (int w = 0; w < 2; w++) {
#pragma unroll
                    for (int c = 0; c < 8; c++) mma16(acc[w][c], a[w][0][2 * q].x, a[w][1][2 * q].x, a[w][0][2 * q].y, a[w][1][2 * q].y, x[c].x, x[c].y);
#pragma unroll
                    for (int c = 0; c < 8; c++) mma16(acc[w][c], a[w][0][2 * q + 1].x, a[w][1][2 * q + 1].x, a[w][0][2 * q + 1].y, a[w][1][2 * q + 1].y, x[c].z, x[c].w);
                }
            }
        }
        __syncthreads();
    }
    bf16* y = reinterpret_cast<bf16*>(sm);                  // [token][128]
#pragma unroll
    for (int w = 0; w < 2; w++)
#pragma unroll
        for (int c = 0; c < 8; c++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 2; j++) y[(wc * 64 + c * 8 + 2 * t + j) * 128 + wr * 32 + w * 16 + g + 8 * h] = F2B(acc[w][c][2 * h + j] * gs);
    __syncthreads();
    for (int i = tid; i < ntok * 16; i += 256) if ((i & 15) * 8 < nr) *reinterpret_cast<uint4*>(Y + (size_t)(m0 + (i >> 4)) * ldy + n0 + (i & 15) * 8) = reinterpret_cast<const uint4*>(y)[i];
}

// ---------------------------------------------------------------- GDP convolution + recurrence
// One block per (32 state rows of a head, group). Two worker warps run the recurrence: threads 2i and 2i+1 hold columns 0..63 and
// 64..127 of one state row in registers. Two helper warps prepare the next 16 tokens in the other half of a double buffer: the
// 4-tap convolution + SiLU of this head's keys, queries and values straight from the projections U (as nf_gdp_conv, so the
// 28160-wide convolved rows never go through memory), normalised keys/queries, gates.
// Operation order equals nf_gdp_conv + nf_gdp_rec (bit-identical): a dot product is 8 partial sums of 16 terms, added pairwise.
// YB fp32 [m][2560] = gated outputs before the per-head RMS norm (fp_rec_norm).   grid (80, G), block 128
constexpr int RT = 16;
struct RecBuf { float k[RT][4][128]; float vv[RT][3][32]; float gt[RT][32]; float al[RT]; float sb[RT][3]; };
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu1(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float red8s(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); x += __shfl_xor_sync(0xffffffffu, x, 4); return x; }
extern "C" __global__ void __launch_bounds__(128) fp_rec(const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB, int ldab, const uint64_t* __restrict__ tails,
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
        const int c = (j < 3 ? 5120 + h * 384 + j * 128 : h * 128) + cg * 16, cv = 20480 + h * 192 + v;
        const bf16* wf = j < 3 ? Wk + (size_t)(c - 5120) * 4 : Wq + (size_t)c * 4;
        // row of U (or of the tail) that lies `back` tokens before token i of the group
        auto src = [&](int i, int back) { const int q = i - back; return q >= 0 ? U + (size_t)(r0 + q) * ldu : tail + (size_t)(3 + q) * 28160; };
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
            for (int tap = 0; tap < 4; tap++) fv[q][tap] = B2F(Wv[(size_t)(cv - 20480 + q * 64) * 4 + tap]);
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
                const float gate = B2F(U[(size_t)(r0 + c0 + tt) * ldu + 28160 + h * 64 + v]);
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
                const float rk = rsqrtf(red8s(nk) + 1e-6f);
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
                B.al[lane] = expf(fmaxf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))), -20.0f));
#pragma unroll
                for (int q = 0; q < 3; q++) B.sb[lane][q] = sigm(B2F(ab[40 + h * 3 + q]));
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
                    YB[(size_t)(r0 + c0 + tt) * 2560 + h * 64 + v] = o * B.gt[tt][vl];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 16; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
}
// per-head RMS norm (the sum order of nf_gdp_rec) and gain.  thread = (row, head).  grid ceil(40 m / 256), block 256
extern "C" __global__ void fp_rec_norm(const float* __restrict__ YB, const bf16* __restrict__ onw, bf16* __restrict__ Nn, int m) { PDL_ENTRY
    const int i = blockIdx.x * 256 + threadIdx.x, row = i / 40, h = i % 40;
    if (row >= m) return;
    const float4* y = reinterpret_cast<const float4*>(YB + (size_t)row * 2560 + h * 64);
    float x[64], q2[64];
#pragma unroll
    for (int q = 0; q < 16; q++) { const float4 f = y[q]; x[4 * q] = f.x; x[4 * q + 1] = f.y; x[4 * q + 2] = f.z; x[4 * q + 3] = f.w; }
#pragma unroll
    for (int q = 0; q < 64; q++) q2[q] = __fmul_rn(x[q], x[q]);
#pragma unroll
    for (int w = 32; w > 0; w >>= 1)
#pragma unroll
        for (int q = 0; q < w; q++) q2[q] = q2[q] + q2[q + w];
    const float rs = rsqrtf(q2[0] * 0.015625f + 1e-5f);
    bf16* d = Nn + (size_t)row * 2560 + h * 64;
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
// S[r][s] = c * sum_h w[r][h] * relu(IQ[r][h] . IK[s]) for keys s < npad.  tile = 16 rows (128 head rows) x 128 keys.
// IQ bf16 [m][8][128], IK bf16 [npad][128], KW [m][136] (weights at 128..135).  grid (npad/128, ceil(m/16)), block 256, smem NP_SC_SM
constexpr int SC_RS = 272, NP_SC_SM = 2 * 128 * SC_RS;
extern "C" __global__ void __launch_bounds__(256) fp_score(const bf16* __restrict__ IQ, const bf16* __restrict__ IK, const bf16* __restrict__ KW, float* __restrict__ S, int lds, int m) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ float w4[16][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.y * 16, s0 = blockIdx.x * 128, nr = min(16, m - r0);
    uint8_t* qs = sm; uint8_t* ks = sm + 128 * SC_RS;
    for (int i = tid; i < 128 * 16; i += 256) {
        if ((i >> 7) < nr) cp16(qs + (i >> 4) * SC_RS + (i & 15) * 16, reinterpret_cast<const uint8_t*>(IQ + (size_t)r0 * 1024) + (size_t)i * 16);
        cp16(ks + (i >> 4) * SC_RS + (i & 15) * 16, reinterpret_cast<const uint8_t*>(IK + (size_t)s0 * 128) + (size_t)i * 16);
    }
    if (tid < nr * 8) w4[tid >> 3][tid & 7] = B2F(KW[(size_t)(r0 + (tid >> 3)) * 136 + 128 + (tid & 7)]);
    cp_all();
    __syncthreads();
    float acc[16][4];
#pragma unroll
    for (int c = 0; c < 16; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
    const int hr = warp * 16 + g;
    if (warp * 2 < nr) {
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
        for (int h = 0; h < 8; h++) {
            const float4 d = *reinterpret_cast<const float4*>(y + (8 * r + h) * 128 + c4);
            const float w = w4[r][h];
            o[0] = fmaf(w, fmaxf(d.x, 0.f), o[0]); o[1] = fmaf(w, fmaxf(d.y, 0.f), o[1]); o[2] = fmaf(w, fmaxf(d.z, 0.f), o[2]); o[3] = fmaf(w, fmaxf(d.w, 0.f), o[3]);
        }
        constexpr float C = 0.03125f;
        *reinterpret_cast<float4*>(S + (size_t)(r0 + r) * lds + s0 + c4) = make_float4(o[0] * C, o[1] * C, o[2] * C, o[3] * C);
    }
}
// exact top-2048 of S[row][0 .. nk): same selection and output order as nf_topk (keys above the 2048th largest value, then the
// lowest-index keys equal to it; ascending). The threshold is found 11 + 11 + 10 bits at a time by counting keys per digit.
// grid m, block 1024
__device__ __forceinline__ uint32_t okey(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
extern "C" __global__ void fp_topk(const float* __restrict__ S, int lds, const int* __restrict__ nk, int* __restrict__ sel) { PDL_ENTRY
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

// ---------------------------------------------------------------- attention for one sequence: one block per row and 16 heads
// Row r attends to keys 0 .. nk-1, or to its 2048 selected keys, taken 1024 at a time: logits on the bf16 MMA (Q 16 heads x K 8
// keys), exp(l - max of the part) rounded to bf16 for the P.V product, and the two parts joined in fp32 by their maxima and sums.
// O bf16 [m][32][256].   grid (m, 2), block 512, dynamic shared memory NP_AT_SM
constexpr int AT_NK = 1024, AT_LS = AT_NK * 4 + 16, AT_VS = 80;
constexpr int NP_AT_SM = 16 * AT_LS + 256 * AT_VS;
extern "C" __global__ void __launch_bounds__(512) fp_attn(const bf16* __restrict__ Q, int ldq, const bf16* __restrict__ K, const bf16* __restrict__ V,
                                                         const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int ix[AT_NK]; __shared__ float mxs[16][16]; __shared__ float hm[16], hs[16];
    const int row = blockIdx.x, h16 = blockIdx.y * 4096, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int na = nk[row]; const bool us = sel && na > 2048; const int ntot = us ? 2048 : na;
    // a lane (g, t) holds dims 8 (4 i + t) .. +7 (i < 8) of heads g and g + 8, and the same dims of key g: the four lanes of
    // a key read 64 contiguous bytes per load, and both operands use the same order of the 256 dims
    uint32_t qa[2][32];
#pragma unroll
    for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint4 v = ldg16(Q + (size_t)row * ldq + h16 + (g + 8 * hh) * 256 + (4 * i + t) * 8);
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
    reinterpret_cast<uint4*>(O + (size_t)row * 8192 + h16)[tid] = reinterpret_cast<const uint4*>(ob)[tid];
}
