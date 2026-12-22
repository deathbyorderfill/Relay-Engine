// Decode-size products (1..32 rows) of several NVFP4 / bf16 matrices with one bf16 input, in one launch. Original work.
// NVFP4: 64 weight rows per block (4 warps x 16); every weight is read from DRAM once per pass, in contiguous runs of 256 bytes per row
// through a three-stage ring in shared memory: long runs with many of them in flight are what reaches GB10's memory rate.
// bf16 (small side matrices): 16 weight rows per block, a quarter of the columns per warp.
// A row's result does not depend on how many rows the pass has.
#pragma once
#include "fp4_tile.h"
struct D4Mat { const uint8_t* w; const uint8_t* s; void* y; float g; int n, b0, ldy, f32, fmt; };     // fmt 0 = bf16, 1 = NVFP4; f32: fp32 output
struct D4Args { D4Mat m[6]; int nm, pad; };
__device__ __forceinline__ uint4 d4_ldx(const bf16* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ void d4_out(const D4Mat& mt, int m, int n, float v) {
    const size_t at = (size_t)m * mt.ldy + n;
    if (mt.f32) reinterpret_cast<float*>(mt.y)[at] = v; else reinterpret_cast<bf16*>(mt.y)[at] = F2B(v);
}
__device__ __forceinline__ uint4 ldg16_(const void* p) {
    uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
constexpr int D4_RUN = 256, D4_PC = D4_RUN / 16;
// grid (sum of blocks, 1), block 128
template <int CT>
__device__ __forceinline__ void fp4_decode(uint4 (*sW)[64][D4_PC], uint4 (*sS)[64 * D4_PC / 8], const D4Args& a, const bf16* __restrict__ X, int ldx, int K, int M) {
    int i = 0; while (i + 1 < a.nm && (int)blockIdx.x >= a.m[i + 1].b0) i++;
    const D4Mat& mt = a.m[i];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, bl = blockIdx.x - mt.b0;
    float acc[CT][4]; const bf16* xc[CT]; bool any[CT];
#pragma unroll
    for (int c = 0; c < CT; c++) { acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f; any[c] = c * 8 < M; xc[c] = X + (size_t)min(c * 8 + g, M - 1) * ldx; }
    if (mt.fmt == 0) {
        const int n0 = bl * 16, kq = K / 4, k0 = warp * kq;
        const bf16* W = reinterpret_cast<const bf16*>(mt.w);
        const bf16* wa = W + (size_t)min(n0 + g, mt.n - 1) * K + 8 * t; const bf16* wb = W + (size_t)min(n0 + g + 8, mt.n - 1) * K + 8 * t;
#pragma unroll 4
        for (int k = k0; k < k0 + kq; k += 32) {
            const uint4 u = ldg16_(wa + k), v = ldg16_(wb + k);
#pragma unroll
            for (int c = 0; c < CT; c++) if (any[c]) {
                const uint4 x = d4_ldx(xc[c] + k + 8 * t);
                mma16(acc[c], u.x, v.x, u.y, v.y, x.x, x.y); mma16(acc[c], u.z, v.z, u.w, v.w, x.z, x.w);
            }
        }
        float (*p)[CT * 8][16] = reinterpret_cast<float (*)[CT * 8][16]>(sW);
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 2; j++) p[warp][c * 8 + 2 * t + j][g + 8 * h] = acc[c][2 * h + j];
        __syncthreads();
        for (int q = tid; q < CT * 8 * 16; q += 128) {
            const int m = q >> 4, n = n0 + (q & 15);
            if (m < M && n < mt.n) d4_out(mt, m, n, ((p[0][m][q & 15] + p[1][m][q & 15]) + (p[2][m][q & 15] + p[3][m][q & 15])) * mt.g);
        }
        return;
    }
    const int nb = bl * 64, n0 = nb + warp * 16, nk = K / (2 * D4_RUN);
    auto load = [&](int q) {
        uint4 (*w)[D4_PC] = sW[q % 3]; uint4* sc = sS[q % 3];
#pragma unroll
        for (int j = 0; j < 64 * D4_PC / 128; j++) { const int e = tid + 128 * j, r = e / D4_PC, c = e % D4_PC; cp16(&w[r][c], mt.w + (size_t)min(nb + r, mt.n - 1) * (K >> 1) + (size_t)q * D4_RUN + 16 * c); }
        cp16(&sc[tid], mt.s + (size_t)min(nb + tid / 2, mt.n - 1) * (K >> 4) + (size_t)q * (D4_RUN / 8) + 16 * (tid & 1));
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0);
    if (1 < nk) load(1); else asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (q + 2 < nk) load(q + 2); else asm volatile("cp.async.commit_group;" ::: "memory");
        const uint8_t* ra = reinterpret_cast<const uint8_t*>(sW[q % 3][warp * 16 + g]) + 16 * t; const uint8_t* rb = ra + 8 * D4_RUN;
        const uint8_t* ca = reinterpret_cast<const uint8_t*>(sS[q % 3]) + (warp * 16 + g) * (D4_RUN / 8) + 2 * t; const uint8_t* cb = ca + 8 * (D4_RUN / 8);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int k = q * 2 * D4_RUN + u * 128 + 32 * t;
            const uint4 A = *reinterpret_cast<const uint4*>(ra + 64 * u), B = *reinterpret_cast<const uint4*>(rb + 64 * u);
            const uint32_t sa = *reinterpret_cast<const uint16_t*>(ca + 8 * u), sb = *reinterpret_cast<const uint16_t*>(cb + 8 * u);
            const __nv_bfloat162 a0 = fp4_scale(sa & 0xffu), a1 = fp4_scale(sa >> 8), b0 = fp4_scale(sb & 0xffu), b1 = fp4_scale(sb >> 8);
            const uint2 wa[8] = {fp4_dec4(A.x, a0), fp4_dec4(A.x >> 16, a0), fp4_dec4(A.y, a0), fp4_dec4(A.y >> 16, a0), fp4_dec4(A.z, a1), fp4_dec4(A.z >> 16, a1), fp4_dec4(A.w, a1), fp4_dec4(A.w >> 16, a1)};
            const uint2 wb[8] = {fp4_dec4(B.x, b0), fp4_dec4(B.x >> 16, b0), fp4_dec4(B.y, b0), fp4_dec4(B.y >> 16, b0), fp4_dec4(B.z, b1), fp4_dec4(B.z >> 16, b1), fp4_dec4(B.w, b1), fp4_dec4(B.w >> 16, b1)};
#pragma unroll
            for (int c = 0; c < CT; c++) if (any[c]) {
                uint4 x[4];
#pragma unroll
                for (int j = 0; j < 4; j++) x[j] = d4_ldx(xc[c] + k + 8 * j);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    mma16(acc[c], wa[2 * j].x, wb[2 * j].x, wa[2 * j].y, wb[2 * j].y, x[j].x, x[j].y);
                    mma16(acc[c], wa[2 * j + 1].x, wb[2 * j + 1].x, wa[2 * j + 1].y, wb[2 * j + 1].y, x[j].z, x[j].w);
                }
            }
        }
        __syncthreads();
    }
    const float sc = mt.g * 1024.0f;                        // see fp4_dec4
#pragma unroll
    for (int c = 0; c < CT; c++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int j = 0; j < 2; j++) { const int n = n0 + g + 8 * h, m = c * 8 + 2 * t + j; if (n < mt.n && m < M) d4_out(mt, m, n, acc[c][2 * h + j] * sc); }
}
