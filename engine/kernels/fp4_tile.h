// Large-pass GEMM for prompts: exact NVFP4 weights x bf16 activations on the bf16 tensor cores, and the primitives it uses.
// Shared by the models' prefill kernel files; each instantiates its own entry point (dynamic shared memory: FP_T4_SM bytes).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
__device__ __forceinline__ float e4m3f(uint32_t b) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc) {
    const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(gsrc) : "memory");
}
constexpr int EXS = 272;                        // bytes per token row in shared memory (128 bf16 + padding against bank conflicts)

// ---------------------------------------------------------------- trunk GEMM: Y = bf16(g * W X), W NVFP4 [N][K/2] + E4M3 scales [N][K/16]
// tile 128 rows x 128 tokens (4 x 2 warps, each 32 rows x 64 tokens); 128 columns per stage, two stages in shared memory. Blocks walk 8
// token tiles across all weight tiles before the next 8, so the activations stay in L2.
// grid (ceil(M/128), ceil(N/128)), block 256
constexpr int T4_W = 128 * 80, T4_X = 128 * EXS, T4_ST = T4_W + T4_X, FP_T4_SM = 2 * T4_ST;
// An E2M1 code placed at bit 6 of a bf16 word reads as value * 2^-126 (subnormals included), so one packed multiply with scale * 2^116
// unpacks and scales two weights exactly (at most 7 significant bits); the caller's output scale takes the remaining 2^10.
__device__ __forceinline__ __nv_bfloat162 fp4_scale(uint8_t b) { const float s = e4m3f(b) * 0x1p116f; return __floats2bfloat162_rn(s, s); }
__device__ __forceinline__ uint2 fp4_dec4(uint32_t c, __nv_bfloat162 s) {       // bits 0..15 = codes 0..3 -> bf16 pairs (0,1) (2,3)
    const uint32_t x = ((c & 0xFu) << 6) | ((c & 0xF0u) << 18), y = ((c & 0xF00u) >> 2) | ((c & 0xF000u) << 10);
    const uint32_t u = (x & 0x01C001C0u) | ((x & 0x02000200u) << 6), v = (y & 0x01C001C0u) | ((y & 0x02000200u) << 6);
    const __nv_bfloat162 p = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u), s), q = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v), s);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&q));
}
__device__ __forceinline__ void fp4_tile_gemm(uint8_t* sm, const uint8_t* W, const uint8_t* S, float gs, const bf16* X, int ldx, bf16* Y, int ldy, int N, int K, int M) {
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
    gs *= 1024.0f;                                          // see fp4_dec4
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
                    const __nv_bfloat162 sc = fp4_scale(pr[64 + p * 4 + t]);  // one scale per 16 columns = per lane
                    const uint2 cw = *reinterpret_cast<const uint2*>(pr + p * 32 + t * 8);
                    a[w][h][0] = fp4_dec4(cw.x, sc); a[w][h][1] = fp4_dec4(cw.x >> 16, sc); a[w][h][2] = fp4_dec4(cw.y, sc); a[w][h][3] = fp4_dec4(cw.y >> 16, sc);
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
    bf16* y = reinterpret_cast<bf16*>(sm);                  // [token][128 + 8]
#pragma unroll
    for (int w = 0; w < 2; w++)
#pragma unroll
        for (int c = 0; c < 8; c++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int j = 0; j < 2; j++) y[(wc * 64 + c * 8 + 2 * t + j) * (EXS / 2) + wr * 32 + w * 16 + g + 8 * h] = F2B(acc[w][c][2 * h + j] * gs);
    __syncthreads();
    for (int i = tid; i < ntok * 16; i += 256) if ((i & 15) * 8 < nr) *reinterpret_cast<uint4*>(Y + (size_t)(m0 + (i >> 4)) * ldy + n0 + (i & 15) * 8) = reinterpret_cast<const uint4*>(y)[(i >> 4) * (EXS / 16) + (i & 15)];
}

