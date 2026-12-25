// Muse Glimmer's drafter: its best tokens without reading its whole output matrix. A first look scores every token roughly, from a few hundred
// numbers per token (src/glimmer_look.rs); these kernels keep the best few hundred of each position and score those exactly.
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
__device__ __forceinline__ float b2f(uint32_t x) { return __uint_as_float(x << 16); }

// The shortlist: as many tokens as fit in `keep`, by whole steps of 1/8 of their rough scores L [M][V], which nobody needs afterwards. grid M x 512
extern "C" __global__ void __launch_bounds__(512) gl_look(const uint32_t* L, int V, int keep, int* cnt, int* ids) { PDL_ENTRY
    constexpr int NB = 1024; __shared__ int hist[NB], cut, n, first; const int t = threadIdx.x, nw = V / 2; const size_t r = blockIdx.x; const uint32_t* x = L + r * nw; hist[t] = hist[t + 512] = 0; if (t == 0) first = NB; __syncthreads();
    auto bin = [](uint32_t v) { return min(max((int)((104.f - b2f(v)) * 8.f), 0), NB - 1); };        // scores from 104 down to -24
    for (int i = t; i < nw; i += 512) { const uint32_t v = x[i]; const int a = bin(v & 0xffffu), b = bin(v >> 16); atomicAdd(&hist[a], 1); atomicAdd(&hist[b], 1); }
    __syncthreads();
    if (hist[t]) atomicMin(&first, t); else if (hist[t + 512]) atomicMin(&first, t + 512);
    __syncthreads();
    if (t == 0) { int c = 0, b = first; for (; b < NB - 1 && c + hist[b] <= keep; b++) c += hist[b]; cut = b; n = 0; }
    __syncthreads();
    for (int i = t; i < nw; i += 512) { const uint32_t v = x[i]; if (bin(v & 0xffffu) < cut) ids[r * keep + atomicAdd(&n, 1)] = 2 * i; if (bin(v >> 16) < cut) ids[r * keep + atomicAdd(&n, 1)] = 2 * i + 1; }
    __syncthreads(); if (t == 0) cnt[r] = n;
    for (int i = t; i < nw / 32; i += 512) L2_DISCARD(x + i * 32);
}

// Exact scores of the shortlist: NVFP4 codes W [V][K / 2] and scales S [V][K / 16] in the checkpoint's order, K = 256 KQ. The last block of a position
// picks what the host gets, by the rule of gl_cands: every token in the bins (of 1/2) that hold the best `want`; if they are more than `cap`, one
// bin less as long as that leaves `least`. done [M]: zero between launches. grid (parts, M) x 256
constexpr int KQ = 26;
extern "C" __global__ void __launch_bounds__(256) gl_exact(const bf16* X, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, float gs, const int* cnt, const int* ids, int keep, float* val, int* done,
        int want, int least, int cap, int* ocnt, int* oid, float* oval) { PDL_ENTRY
    __shared__ float x[KQ * 256], lut[16], v[512]; __shared__ __align__(16) uint8_t sc[8][32 * 16]; __shared__ int hist[512], cut, last; __shared__ float top;
    const int t = threadIdx.x, l = t & 31, w = t >> 5, P = gridDim.x; const size_t r = blockIdx.y; const int n = cnt[r];
    for (int i = t; i < KQ * 256; i += 256) x[i] = __bfloat162float(X[r * KQ * 256 + i]);
    if (t < 16) { const float m[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f}; lut[t] = t < 8 ? m[t] : -m[t - 8]; } if (t == 0) last = 0;
    __syncthreads();
    for (int j = blockIdx.x + P * w; j < n; j += P * 8) {
        const size_t k = ids[r * keep + j]; const uint8_t* c = W + k * (KQ * 128); uint32_t q[KQ];
        if (l < KQ) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(sc[w] + l * 16)), "l"(S + k * (KQ * 16) + l * 16) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
        for (int i = 0; i < KQ; i++) asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(q[i]) : "l"(c + i * 128 + l * 4));
        asm volatile("cp.async.wait_group 0;" ::: "memory"); __syncwarp(); float a = 0.f;
#pragma unroll
        for (int i = 0; i < KQ; i++) { const float* y = x + i * 256 + l * 8; float b = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) b += lut[(q[i] >> (4 * e)) & 15] * y[e];
            a += b * b2f(((uint32_t)sc[w][i * 16 + (l >> 1)] << 4) + (120u << 7)); }              // E4M3 (never subnormal here) -> bf16
        __syncwarp();
#pragma unroll
        for (int s = 16; s; s >>= 1) a += __shfl_xor_sync(0xffffffffu, a, s);
        if (l == 0) val[r * keep + j] = a * gs;
    }
    __syncthreads(); if (t == 0) { __threadfence(); last = atomicAdd(done + r, 1) == P - 1; __threadfence(); } __syncthreads(); if (!last) return;
    if (t == 0) done[r] = 0; hist[t] = hist[t + 256] = 0;
    for (int i = t; i < 512; i += 256) v[i] = i < n ? *(volatile float*)(val + r * keep + i) : -INFINITY;
    { __shared__ float m[256]; m[t] = fmaxf(v[t], v[t + 256]); __syncthreads(); for (int k = 128; k > 0; k >>= 1) { if (t < k) m[t] = fmaxf(m[t], m[t + k]); __syncthreads(); } if (t == 0) top = m[0]; __syncthreads(); }
    for (int i = t; i < n; i += 256) { const float d = (top - v[i]) * 2.f; if (d < 511.f) atomicAdd(&hist[(int)d], 1); }
    __syncthreads();
    if (t == 0) { int c = 0, b = 0; for (; b < 511; b++) { if (c >= least && c + hist[b] > cap) { b--; break; } c += hist[b]; if (c >= want) break; } cut = b; last = 0; }
    __syncthreads();
    for (int i = t; i < n; i += 256) if ((top - v[i]) * 2.f < (float)(cut + 1)) { const int k = atomicAdd(&last, 1); if (k < cap) { oid[r * cap + k] = ids[r * keep + i]; oval[r * cap + k] = v[i]; } }
    __syncthreads(); if (t == 0) ocnt[r] = last;
}
