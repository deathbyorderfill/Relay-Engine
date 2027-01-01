// NemoChonk Nano, main body in trellis codes: rows of inputs, regrouping, products (nemo_fq.h)
#include "nemo_fq.h"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
// Rows of inputs: signs, Hadamard blocks of 128 or 512 columns, 8 bits. to = 0: one scale per row (sc, su: scale, sum), row by row; 1: one scale per row, in the blocks of bulk(), scales in Q;
// 2: one per 128 columns, row by row, scales and sums in Q [rows / 64][K / 128][64]. 1 and 2: scale * sum over the row in sc. grid M x 256, dynamic shared memory 4 K + 1024
extern "C" __global__ void __launch_bounds__(256) nb_in(const bf16* X, const uint32_t* S, int K, int B, uint8_t* A, float* sc, int* su, float2* Q, int to) { PDL_LAUNCH; PDL_WAIT;
    const int tid = threadIdx.x, r = blockIdx.x; const uint4* x = reinterpret_cast<const uint4*>(X + (size_t)r * K);
    // Register-only warp-shuffle fast path for B == 128, to == 2 (decode passes): 16 threads per 128-col block, 0 dynamic smem, bit-identical had<8>+had<16>.
    if (B == 128 && to == 2) {
        __shared__ float sb[128];
        const int lane16 = tid & 15, hw = tid >> 4, nblk = K >> 7;
        const unsigned mask16 = 0xFFFFu << (tid & 16);
        const float nb = 0.08838834764831845f;
        for (int b = hw; b < nblk; b += 16) {
            const int i = (b << 4) | lane16;
            const uint4 q = x[i]; const uint32_t s = S[i >> 2] >> (8 * (i & 3)); const uint32_t w[4] = {q.x, q.y, q.z, q.w}; float f[8];
#pragma unroll
            for (int j = 0; j < 4; j++) { const uint32_t y = w[j] ^ ((s >> (2 * j) & 1u) << 15) ^ ((s >> (2 * j + 1) & 1u) << 31); const float2 z = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y)); f[2 * j] = z.x; f[2 * j + 1] = z.y; }
            had<8>(f);
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
                for (int k = 0; k < 8; k++) { const float o = __shfl_xor_sync(mask16, f[k], d); f[k] = (lane16 & d) ? (o - f[k]) : (f[k] + o); }
            }
            float a = 1e-8f / nb;
#pragma unroll
            for (int k = 0; k < 8; k++) a = fmaxf(a, fabsf(f[k]));
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) a = fmaxf(a, __shfl_xor_sync(mask16, a, d));
            const float iv = 127.f / a;
            const int q0 = (int)rintf(f[0] * iv), q1 = (int)rintf(f[1] * iv), q2 = (int)rintf(f[2] * iv), q3 = (int)rintf(f[3] * iv);
            const int q4 = (int)rintf(f[4] * iv), q5 = (int)rintf(f[5] * iv), q6 = (int)rintf(f[6] * iv), q7 = (int)rintf(f[7] * iv);
            int sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
            const uint32_t o0 = (q0 & 255) | (q1 & 255) << 8 | (q2 & 255) << 16 | (uint32_t)q3 << 24;
            const uint32_t o1 = (q4 & 255) | (q5 & 255) << 8 | (q6 & 255) << 16 | (uint32_t)q7 << 24;
            *reinterpret_cast<uint2*>(A + (size_t)r * K + (b << 7) + (lane16 << 3)) = make_uint2(o0, o1);
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) sum += __shfl_xor_sync(mask16, sum, d);
            if (lane16 == 0) {
                const float scale = a * nb / 127.f;
                sb[b] = scale * (float)sum;
                Q[((size_t)(r >> 6) * nblk + b) * 64 + (r & 63)] = make_float2(scale, (float)sum);
            }
        }
        __syncthreads();
        if (tid == 0) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                for (int base = w * 4; base < nblk; base += 32) {
                    v0 += sb[base];
                    if (base + 1 < nblk) v1 += sb[base + 1];
                    if (base + 2 < nblk) v2 += sb[base + 2];
                    if (base + 3 < nblk) v3 += sb[base + 3];
                }
                t += (v0 + v2) + (v1 + v3);
            }
            sc[r] = t;
        }
        return;
    }
    // Register-only warp-shuffle fast path for B == 128, to == 1, K <= 4096 (prefill passes, 140/144 launches): 0 dynamic smem, 100% coalesced uint2 writes, bit-identical sc[r].
    if (B == 128 && to == 1 && K <= 4096) {
        __shared__ float sb[32], mxs[16];                // two arrays: a fast half-warp stores its sum while others still read the maxima
        const int lane16 = tid & 15, hw = tid >> 4, nblk = K >> 7;
        const unsigned mask16 = 0xFFFFu << (tid & 16);
        const float nb = 0.08838834764831845f;
        float fv[2][8];
        float mx = 0.f;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int b = hw + (it << 4);
            if (b >= nblk) break;
            const int i = (b << 4) | lane16;
            const uint4 q = x[i]; const uint32_t s = S[i >> 2] >> (8 * (i & 3)); const uint32_t w[4] = {q.x, q.y, q.z, q.w};
            float* f = fv[it];
#pragma unroll
            for (int j = 0; j < 4; j++) { const uint32_t y = w[j] ^ ((s >> (2 * j) & 1u) << 15) ^ ((s >> (2 * j + 1) & 1u) << 31); const float2 z = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y)); f[2 * j] = z.x; f[2 * j + 1] = z.y; }
            had<8>(f);
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
                for (int k = 0; k < 8; k++) { const float o = __shfl_xor_sync(mask16, f[k], d); f[k] = (lane16 & d) ? (o - f[k]) : (f[k] + o); }
            }
#pragma unroll
            for (int k = 0; k < 8; k++) mx = fmaxf(mx, fabsf(f[k]));
        }
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask16, mx, d));
        if (lane16 == 0) mxs[hw] = mx;
        __syncthreads();
        mx = 1e-8f / nb;
#pragma unroll
        for (int i = 0; i < 16; i++) mx = fmaxf(mx, mxs[i]);
        const float scale = mx * nb / 127.f, iv = 127.f / mx;
        if (tid == 0) reinterpret_cast<float*>(Q)[r] = scale;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int b = hw + (it << 4);
            if (b >= nblk) break;
            const float* f = fv[it];
            const int q0 = (int)rintf(f[0] * iv), q1 = (int)rintf(f[1] * iv), q2 = (int)rintf(f[2] * iv), q3 = (int)rintf(f[3] * iv);
            const int q4 = (int)rintf(f[4] * iv), q5 = (int)rintf(f[5] * iv), q6 = (int)rintf(f[6] * iv), q7 = (int)rintf(f[7] * iv);
            int sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
            const uint32_t o0 = (q0 & 255) | (q1 & 255) << 8 | (q2 & 255) << 16 | (uint32_t)q3 << 24;
            const uint32_t o1 = (q4 & 255) | (q5 & 255) << 8 | (q6 & 255) << 16 | (uint32_t)q7 << 24;
            uint8_t* at = A + ((size_t)(r >> 7) * nblk + b) * (2 * XT) + (r & 127) * XB + (lane16 << 3);
            *reinterpret_cast<uint2*>(at) = make_uint2(o0, o1);
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) sum += __shfl_xor_sync(mask16, sum, d);
            if (lane16 == 0) sb[b] = scale * (float)sum;
        }
        __syncthreads();
        if (tid == 0) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                const int base = w * 4;
                const float v0 = base < nblk ? sb[base] : 0.f;
                const float v1 = base + 1 < nblk ? sb[base + 1] : 0.f;
                const float v2 = base + 2 < nblk ? sb[base + 2] : 0.f;
                const float v3 = base + 3 < nblk ? sb[base + 3] : 0.f;
                t += (v0 + v2) + (v1 + v3);
            }
            sc[r] = t;
        }
        return;
    }
    float* sf = reinterpret_cast<float*>(sm); float* v = sf + 256;
    for (int i = tid; i < K / 8; i += 256) { const uint4 q = x[i]; const uint32_t s = S[i >> 2] >> (8 * (i & 3)); const uint32_t w[4] = {q.x, q.y, q.z, q.w}; float f[8];
#pragma unroll
        for (int j = 0; j < 4; j++) { const uint32_t y = w[j] ^ ((s >> (2 * j) & 1u) << 15) ^ ((s >> (2 * j + 1) & 1u) << 31); const float2 z = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y)); f[2 * j] = z.x; f[2 * j + 1] = z.y; }
        had<8>(f); reinterpret_cast<float4*>(v)[2 * i] = make_float4(f[0], f[1], f[2], f[3]); reinterpret_cast<float4*>(v)[2 * i + 1] = make_float4(f[4], f[5], f[6], f[7]); }
    __syncthreads();
    float mx = 0.f; const float nb = B == 128 ? 0.08838834764831845f : 0.04419417382415922f;
    for (int d = 8; d < B; d *= B == 128 && d == 8 ? 16 : 8) {
        const bool sixteen = B == 128, end = sixteen || d == 64;
        if (sixteen) for (int i = tid; i < K / 16; i += 256) { float f[16]; float* p = v + (i >> 3) * 128 + (i & 7);
#pragma unroll
            for (int j = 0; j < 16; j++) f[j] = p[8 * j];
            had<16>(f);
#pragma unroll
            for (int j = 0; j < 16; j++) { p[8 * j] = f[j]; mx = fmaxf(mx, fabsf(f[j])); } }
        else for (int i = tid; i < K / 8; i += 256) { float f[8]; float* p = v + i / d * d * 8 + i % d;
#pragma unroll
            for (int j = 0; j < 8; j++) f[j] = p[d * j];
            had<8>(f);
#pragma unroll
            for (int j = 0; j < 8; j++) { p[d * j] = f[j]; if (end) mx = fmaxf(mx, fabsf(f[j])); } }
        __syncthreads();
    }
    if (to) { float all = 0.f;
        if (to == 1) {
            for (int k = 16; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, k));
            if (!(tid & 31)) sf[tid >> 5] = mx; __syncthreads(); mx = 1e-8f / nb;
#pragma unroll
            for (int i = 0; i < 8; i++) mx = fmaxf(mx, sf[i]);
            if (tid == 0) reinterpret_cast<float*>(Q)[r] = mx * nb / 127.f; }
        for (int i = tid; i < (K / 16 + 255 & ~255); i += 256) { const float4* p = reinterpret_cast<const float4*>(v) + 4 * i; const bool in = i < K / 16; float a = to == 1 ? mx : 1e-8f / nb;
            if (in)
#pragma unroll
                for (int j = 0; j < 4; j++) { const float4 f = p[j]; a = fmaxf(a, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)))); }
            if (to == 2) for (int k = 4; k; k >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, k));          // 8 lanes hold a block
            const float iv = 127.f / a; int sum = 0; if (!in) continue; uint32_t o[4];
#pragma unroll
            for (int j = 0; j < 4; j++) { const float4 f = p[j]; const int q[4] = {(int)rintf(f.x * iv), (int)rintf(f.y * iv), (int)rintf(f.z * iv), (int)rintf(f.w * iv)}; sum += q[0] + q[1] + q[2] + q[3]; o[j] = (q[0] & 255) | (q[1] & 255) << 8 | (q[2] & 255) << 16 | (uint32_t)q[3] << 24; }
            const int b = i >> 3; uint8_t* at = to == 1 ? A + ((size_t)(r >> 7) * (K / 128) + b) * (2 * XT) + (r & 127) * XB : A + (size_t)r * K + b * 128; reinterpret_cast<uint4*>(at)[i & 7] = make_uint4(o[0], o[1], o[2], o[3]);
            for (int k = 4; k; k >>= 1) sum += __shfl_xor_sync(0xFFu << (tid & 24), sum, k);
            if (!(i & 7)) all += a * nb / 127.f * (float)sum; if (!(i & 7) && to == 2) Q[((size_t)(r >> 6) * (K / 128) + b) * 64 + (r & 63)] = make_float2(a * nb / 127.f, (float)sum); }
        for (int k = 16; k; k >>= 1) all += __shfl_xor_sync(~0u, all, k);
        __syncthreads(); if (!(tid & 31)) sf[tid >> 5] = all; __syncthreads();
        if (tid == 0) { float t = 0.f; for (int i = 0; i < 8; i++) t += sf[i]; sc[r] = t; }
        return;
    }
    for (int k = 16; k; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, k));
    if (!(tid & 31)) sf[tid >> 5] = mx; __syncthreads();
    mx = sf[0];
#pragma unroll
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, sf[i]);
    mx = fmaxf(mx, 1e-8f / nb); const float iv = 127.f / mx; int sum = 0;
    for (int i = tid; i < K / 16; i += 256) { uint32_t o[4]; const float4* p = reinterpret_cast<const float4*>(v) + 4 * i;
#pragma unroll
        for (int j = 0; j < 4; j++) { const float4 f = p[j]; const int q[4] = {(int)rintf(f.x * iv), (int)rintf(f.y * iv), (int)rintf(f.z * iv), (int)rintf(f.w * iv)}; sum += q[0] + q[1] + q[2] + q[3]; o[j] = (q[0] & 255) | (q[1] & 255) << 8 | (q[2] & 255) << 16 | (uint32_t)q[3] << 24; }
        *reinterpret_cast<uint4*>(A + (size_t)r * K + i * 16) = make_uint4(o[0], o[1], o[2], o[3]); }
    for (int k = 16; k; k >>= 1) sum += __shfl_xor_sync(~0u, sum, k);
    int* si = reinterpret_cast<int*>(sm); __syncthreads(); if (!(tid & 31)) si[tid >> 5] = sum; __syncthreads();
    if (tid == 0) { int s = 0; for (int i = 0; i < 8; i++) s += si[i]; su[r] = s; sc[r] = mx * nb / 127.f; }
}

// FITQ 2.0 file order (tiles [K / 16][N / 16][words]; P8: bytes [N][K]) -> groups. `at`: bytes from the start of a group to this matrix's part, `by`: bytes of a group. grid as gl_fq_pack
extern "C" __global__ void nb_pack(const uint32_t* W, int C, int N, int K, int rb, int at_, int by, uint8_t* D) {
    const int nk = K / 128, rt = blockIdx.x / nk, q = blockIdx.x % nk, tr = rb / 32, l = threadIdx.x, g = l >> 2, t = l & 3, LWS = lw(C), nw = 2 * LWS;
    uint32_t v[32] = {0}, f3[8] = {0};
    for (int u = 0; u < 8; u++) {
        const int h = u >> 2, tl = u >> 1 & 1, r = g + 8 * (u & 1); const size_t i = rt * 2 + h; if (i * 16 >= N) continue;
        if (C == P8) { for (int s = 0; s < 4; s++) v[4 * u + s] = W[((i * 16 + r) * K + q * 128 + 32 * t + 16 * tl + 4 * s) / 4]; continue; }
        const uint32_t* w = W + ((size_t)(q * 8 + 2 * t + tl) * (N / 16) + i) * nw;
        auto bits = [&](int at, int n) -> uint32_t { uint64_t x = (uint64_t)w[at >> 5] << 32 | ((at & 31) + n > 32 ? w[(at >> 5) + 1] : 0u); return (uint32_t)(x << (at & 31) >> (64 - n)); };
        if (C == T3P5 || C == F5P5) { const uint32_t c = bits(24 * r, 24); uint32_t* o = v + (C == F5P5 ? 16 : 8) + 3 * h; if ((u & 3) < 3) o[u & 3] |= c; else { o[0] |= c << 24; o[1] |= c >> 8 << 24; o[2] |= c >> 16 << 24; }
            if (C == T3P5) v[u] = w[12 + r]; else { v[2 * u] = w[12 + 2 * r]; v[2 * u + 1] = w[13 + 2 * r]; } }
        else if (C == F2P5 || C == F4P5) { v[u] = bits(40 * r + 8, 32); v[(C == F2P5 ? 8 : 16) + (u >> 2)] |= bits(40 * r, 8) << (8 * (u & 3)); if (C == F4P5) v[8 + u] = w[20 + r]; }
        else { v[u] = w[r];
            if (C == T4) v[8 + u] = w[16 + r];
            if (C == F6) { v[8 + 2 * u] = w[16 + 2 * r]; v[9 + 2 * u] = w[17 + 2 * r]; }
            if (C == F3) v[8 + (u >> 1)] |= (w[16 + (r >> 1)] >> (4 * (r & 1)) & M4) << (4 * (u & 1));
            if (C == T5) for (int s = 0; s < 4; s++) { const uint32_t* f = w + 16 + 3 * (r >> 1); const int e = (r & 1) * 4 + s;
                f3[(u & 1) * 4 + s] = e < 6 ? f[e >> 1] >> (3 * (e & 1)) & 0x07070707u : e == 6 ? (f[0] >> 6 & 0x03030303u) | (f[1] >> 4 & 0x04040404u) : (f[1] >> 7 & 0x01010101u) | (f[2] >> 5 & 0x06060606u); } }
        if (C == T5 && (u & 1)) { uint32_t* o = v + 8 + 3 * (u >> 1); const uint32_t a = f3[6], b = f3[7];
            o[0] = f3[0] | f3[1] << 3 | (a & 0x03030303u) << 6; o[1] = f3[2] | f3[3] << 3 | (a >> 2 & 0x01010101u) << 6 | (b & 0x01010101u) << 7; o[2] = f3[4] | f3[5] << 3 | (b >> 1 & 0x03030303u) << 6; }
    }
    uint32_t* d = reinterpret_cast<uint32_t*>(D + ((size_t)(rt / tr) * nk + q) * by + at_ + (rt % tr) * (LWS * 128));
    for (int j = 0; j < LWS; j++) { const int pc = j / 4, wide = pc < LWS / 4 ? 4 : 2; d[pc * 128 + l * wide + (j & 3)] = v[j]; }
}

// signed bytes -> bytes around 128, in place. grid n / 4096 x 256
#define G(C, CT) FQ(nb_##C##_c##CT, C, CT, false, C)
#define GS(C) G(C, 1) G(C, 2) G(C, 4) G(C, 6) G(C, 8) FB(nb_b##C, C, false, C) FB2(nb_w##C, C) FU(nb_u##C, C)
GS(1) GS(2) GS(3)

// Products of unpack()'s bytes: 128 rows x 256 outputs per block, 16 warps and a loading one; two stages of inputs (128 columns), three half stages of weights in shared memory.
// Blocks go through the outputs 16 row blocks (12.6 MB) at a time, so that the weights stay in the L2 while all rows go by. grid (ceil(M / 128), row blocks) x 544
constexpr int UXS = 2 * XT, USM = 2 * UXS + 3 * UW;
extern "C" __global__ void __launch_bounds__(544, 1) nb_d(const Args a, const uint8_t* W, const uint8_t* X, int K, int M, int PN) { PDL_LAUNCH; PDL_WAIT;
    __shared__ __align__(8) uint64_t bx[4], bw[6];      // arrived, then free again
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, pan = bid / (PN * MB), pn = min(PN, NB - pan * PN), re_ = bid - pan * PN * MB, grp = re_ / (8 * pn), fm = grp * 8, gm = min(8, MB - fm), rem = re_ - grp * 8 * pn;
    const int m0 = (fm + rem % gm) * 128, nb = pan * PN + rem / gm, nk = K / NC, tid = threadIdx.x, warp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3; int mi = 0; while (mi + 1 < a.nm && nb >= a.m[mi + 1].b0) mi++;
    const uint8_t* w = W + (size_t)nb * nk * 2 * UW; const uint8_t* xp = X + (size_t)(m0 >> 7) * nk * UXS;
    if (tid == 0) {
        for (int i = 0; i < 4; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sadr(&bx[i])), "r"(i < 2 ? 4 : 16) : "memory");
        for (int i = 0; i < 6; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sadr(&bw[i])), "r"(i < 3 ? 4 : 16) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    auto wait = [](uint64_t* b, int phase) { asm volatile("{\n .reg .pred p;\n W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W1;\n}" :: "r"(sadr(b)), "r"(phase & 1) : "memory"); };
    auto copy = [&](uint8_t* d, const uint8_t* p, uint32_t n, uint64_t* b) { const uint32_t br = sadr(b);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(br), "r"(n) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sadr(d)), "l"(p), "r"(n), "r"(br) : "memory"); };
    if (warp == 16) {
        if (l < 4) {
#pragma unroll 1
            for (int q = 0; q < 2 * nk; q++) {
                if (!(q & 1)) { const int k = q >> 1; if (k > 1) wait(&bx[2 + (k & 1)], (k - 2) >> 1); copy(sm + (k & 1) * UXS + l * (UXS / 4), xp + (size_t)k * UXS + l * (UXS / 4), UXS / 4, &bx[k & 1]); }
                const int s = q % 3; if (q > 2) wait(&bw[3 + s], q / 3 - 1); copy(sm + 2 * UXS + s * UW + l * (UW / 4), w + (size_t)q * UW + l * (UW / 4), UW / 4, &bw[s]);
            } }
        __syncthreads(); __syncthreads(); return; }
    int acc[16][4]; const int gp = warp >> 1, h = warp & 1;
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0;
#pragma unroll 1
    for (int q = 0; q < 2 * nk; q++) {
        const int k = q >> 1, tl = q & 1, s = q % 3;
        if (!tl) wait(&bx[k & 1], k >> 1);
        wait(&bw[s], q / 3);
        const uint4* wa = reinterpret_cast<const uint4*>(sm + 2 * UXS + s * UW + warp * 1024) + l; const uint4 a0 = wa[0], a1 = wa[32];
        __syncwarp(); if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sadr(&bw[3 + s])) : "memory");
        const uint8_t* xb = sm + (k & 1) * UXS + t * 32 + g * XB + tl * 16;
#pragma unroll
        for (int c0 = 0; c0 < 16; c0 += 4) {
            uint4 x[4];
#pragma unroll
            for (int c = 0; c < 4; c++) x[c] = *reinterpret_cast<const uint4*>(xb + (c0 + c) * 8 * XB);
#pragma unroll
            for (int c = 0; c < 4; c++) mma(acc[c0 + c], a0.x, a0.y, a0.z, a0.w, x[c].x, x[c].y);
#pragma unroll
            for (int c = 0; c < 4; c++) mma(acc[c0 + c], a1.x, a1.y, a1.z, a1.w, x[c].z, x[c].w);
        }
        if (tl) { __syncwarp(); if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sadr(&bx[2 + (k & 1)])) : "memory"); }
    }
    // as bulk16()
    const float* sr = reinterpret_cast<const float*>(a.q) + m0; const Mat& mt = a.m[mi]; const int nr = min(128, M - m0), rb = nb - mt.b0; bf16* ex = reinterpret_cast<bf16*>(sm);
    float rs[2];
#pragma unroll
    for (int i = 0; i < 2; i++) rs[i] = mt.rs[rb * NR + gp * 32 + g + 8 * (2 * h + i)];
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 16; c++)
#pragma unroll
        for (int e = 0; e < 2; e++) { const int m = c * 8 + 2 * t + e; if (m >= nr) continue; const float s = sr[m], ts = a.t[m0 + m];
#pragma unroll
            for (int i = 0; i < 2; i++) ex[m * NR + gp * 32 + g + 8 * (2 * h + i)] = __float2bfloat16_rn(fmaf(-((float)mt.ci + mt.cf), ts, __fmul_rn((float)acc[c][2 * i + e], s)) * rs[i]); }
    __syncthreads();
    for (int e = tid; e < nr * (NR / 8); e += 512) { const int m = e / (NR / 8), n = rb * NR + e % (NR / 8) * 8; if (n < mt.n) *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(mt.y) + (size_t)(m0 + m) * mt.ldy + n) = reinterpret_cast<const uint4*>(ex)[e]; }
}
static_assert(USM + 80 <= 99 * 1024 && 128 * NR * 2 <= USM, "nb_d");

// nm_act_q8 + nb_in for long passes: the activation, its 8-bit steps and the input rows of the next product in one go (nothing of it is needed later). K <= 4096, blocks of 128 columns; same bits.  grid M, block 256
__device__ __forceinline__ float e4m3_snap(float v) { const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); const __half_raw h = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3); return __half2float(*reinterpret_cast<const __half*>(&h)); }
__device__ __forceinline__ float pow2_ceil(float z) { return __uint_as_float((__float_as_uint(z) + 0x007FFFFFu) & 0x7F800000u); }
extern "C" __global__ void __launch_bounds__(256) nb_act(const bf16* X, const uint32_t* S, int K, uint8_t* A, float* sc, float2* Q) { PDL_LAUNCH; PDL_WAIT;
    const int tid = threadIdx.x, r = blockIdx.x; const uint4* x = reinterpret_cast<const uint4*>(X + (size_t)r * K);

        __shared__ float sb[32], mxs[16];                // two arrays: a fast half-warp stores its sum while others still read the maxima
        const int lane16 = tid & 15, hw = tid >> 4, nblk = K >> 7;
        const unsigned mask16 = 0xFFFFu << (tid & 16);
        const float nb = 0.08838834764831845f;
        float fv[2][8];
        float mx = 0.f;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int b = hw + (it << 4);
            if (b >= nblk) break;
            const int i = (b << 4) | lane16;
            float* f = fv[it]; const uint32_t s = S[i >> 2] >> (8 * (i & 3));
            {   const uint4 q = x[i]; const uint32_t w[4] = {q.x, q.y, q.z, q.w}; float am = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) { const float2 z = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j])); f[2 * j] = z.x; f[2 * j + 1] = z.y; }
#pragma unroll
                for (int j = 0; j < 8; j++) { const float cl = fmaxf(0.f, 16.0f * tanhf(f[j] * 0.0625f)); f[j] = B2F(F2B(cl * cl)); am = fmaxf(am, f[j]); }
                am = fmaxf(am, __shfl_xor_sync(~0u, am, 1)); am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
                const float s2 = pow2_ceil(am * (1.0f / 448.0f));
#pragma unroll
                for (int j = 0; j < 8; j++) { const float v = B2F(F2B(s2 == 0.f ? 0.f : e4m3_snap(f[j] * (1.0f / s2)) * s2)); f[j] = __uint_as_float(__float_as_uint(v) ^ (s >> j & 1u) << 31); }
            }
            had<8>(f);
#pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
                for (int k = 0; k < 8; k++) { const float o = __shfl_xor_sync(mask16, f[k], d); f[k] = (lane16 & d) ? (o - f[k]) : (f[k] + o); }
            }
#pragma unroll
            for (int k = 0; k < 8; k++) mx = fmaxf(mx, fabsf(f[k]));
        }
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask16, mx, d));
        if (lane16 == 0) mxs[hw] = mx;
        __syncthreads();
        mx = 1e-8f / nb;
#pragma unroll
        for (int i = 0; i < 16; i++) mx = fmaxf(mx, mxs[i]);
        const float scale = mx * nb / 127.f, iv = 127.f / mx;
        if (tid == 0) reinterpret_cast<float*>(Q)[r] = scale;
#pragma unroll
        for (int it = 0; it < 2; it++) {
            const int b = hw + (it << 4);
            if (b >= nblk) break;
            const float* f = fv[it];
            const int q0 = (int)rintf(f[0] * iv), q1 = (int)rintf(f[1] * iv), q2 = (int)rintf(f[2] * iv), q3 = (int)rintf(f[3] * iv);
            const int q4 = (int)rintf(f[4] * iv), q5 = (int)rintf(f[5] * iv), q6 = (int)rintf(f[6] * iv), q7 = (int)rintf(f[7] * iv);
            int sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
            const uint32_t o0 = (q0 & 255) | (q1 & 255) << 8 | (q2 & 255) << 16 | (uint32_t)q3 << 24;
            const uint32_t o1 = (q4 & 255) | (q5 & 255) << 8 | (q6 & 255) << 16 | (uint32_t)q7 << 24;
            uint8_t* at = A + ((size_t)(r >> 7) * nblk + b) * (2 * XT) + (r & 127) * XB + (lane16 << 3);
            *reinterpret_cast<uint2*>(at) = make_uint2(o0, o1);
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) sum += __shfl_xor_sync(mask16, sum, d);
            if (lane16 == 0) sb[b] = scale * (float)sum;
        }
        __syncthreads();
        if (tid == 0) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                const int base = w * 4;
                const float v0 = base < nblk ? sb[base] : 0.f;
                const float v1 = base + 1 < nblk ? sb[base + 1] : 0.f;
                const float v2 = base + 2 < nblk ? sb[base + 2] : 0.f;
                const float v3 = base + 3 < nblk ? sb[base + 3] : 0.f;
                t += (v0 + v2) + (v1 + v3);
            }
            sc[r] = t;
        }
        return;
}
// a row of 3072 in shared memory -> input rows of a product (what nb_in does for long passes); the caller has synced after filling it
__device__ __forceinline__ void nb_row3072_emit(const float* row, const uint32_t* S, int r, uint8_t* A, float* sc, float2* Q) {
    constexpr int K = 3072, nblk = 24;
    const int tid = threadIdx.x;
    if (tid >= 384) { __syncthreads(); __syncthreads(); return; }
    __shared__ float sb[32], mxs[24];
    const int lane16 = tid & 15, hw = tid >> 4;
    const unsigned mask16 = 0xFFFFu << (tid & 16);
    const float nb = 0.08838834764831845f;
    float f[8];
    const int b = hw, i = (b << 4) | lane16;
    const uint32_t s = S[i >> 2] >> (8 * (i & 3));
#pragma unroll
    for (int j = 0; j < 8; j++) f[j] = __uint_as_float(__float_as_uint(row[i * 8 + j]) ^ (s >> j & 1u) << 31);
    had<8>(f);
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; k++) { const float o = __shfl_xor_sync(mask16, f[k], d); f[k] = (lane16 & d) ? (o - f[k]) : (f[k] + o); }
    }
    float mx = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) mx = fmaxf(mx, fabsf(f[k]));
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask16, mx, d));
    if (lane16 == 0) mxs[hw] = mx;
    __syncthreads();
    mx = 1e-8f / nb;
#pragma unroll
    for (int k = 0; k < 24; k++) mx = fmaxf(mx, mxs[k]);
    const float scale = mx * nb / 127.f, iv = 127.f / mx;
    if (tid == 0) reinterpret_cast<float*>(Q)[r] = scale;
    const int q0 = (int)rintf(f[0] * iv), q1 = (int)rintf(f[1] * iv), q2 = (int)rintf(f[2] * iv), q3 = (int)rintf(f[3] * iv);
    const int q4 = (int)rintf(f[4] * iv), q5 = (int)rintf(f[5] * iv), q6 = (int)rintf(f[6] * iv), q7 = (int)rintf(f[7] * iv);
    int sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
    const uint32_t o0 = (q0 & 255) | (q1 & 255) << 8 | (q2 & 255) << 16 | (uint32_t)q3 << 24;
    const uint32_t o1 = (q4 & 255) | (q5 & 255) << 8 | (q6 & 255) << 16 | (uint32_t)q7 << 24;
    uint8_t* at = A + ((size_t)(r >> 7) * nblk + b) * (2 * XT) + (r & 127) * XB + (lane16 << 3);
    *reinterpret_cast<uint2*>(at) = make_uint2(o0, o1);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) sum += __shfl_xor_sync(mask16, sum, d);
    if (lane16 == 0) sb[b] = scale * (float)sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 6; w++) {
            const int base = w * 4;
            t += (sb[base] + sb[base + 2]) + (sb[base + 1] + sb[base + 3]);
        }
        sc[r] = t;
    }
}
// nm_write_read with one read + nb_in: the residual streams move on and the read goes straight into the input rows of the next product. K = 3072; same bits.  grid M, block 1024
extern "C" __global__ void __launch_bounds__(1024) nb_wr(bf16* __restrict__ R, const bf16* __restrict__ U, float w0, float w1, float w2, float r0, float r1, float r2, const bf16* __restrict__ W, float a0, float a1, float a2,
                                                          const uint32_t* S, uint8_t* A, float* sc, float2* Q) { PDL_LAUNCH; PDL_WAIT;
    __shared__ float row[3072], wpart[32]; const int tid = threadIdx.x, r = blockIdx.x;
    {   bf16* q = R + (size_t)r * 9216; const bf16* u = U + (size_t)r * 3072; float mx[3], sq = 0.f;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int i = tid + 1024 * c; const float v = B2F(u[i]);
            const bf16 x0 = F2B(v * w0 + B2F(q[i]) * r0), x1 = F2B(v * w1 + B2F(q[3072 + i]) * r1), x2 = F2B(v * w2 + B2F(q[6144 + i]) * r2);
            q[i] = x0; q[3072 + i] = x1; q[6144 + i] = x2;
            float t = a0 * B2F(x0); t += a1 * B2F(x1); t += a2 * B2F(x2); t = B2F(F2B(t)); mx[c] = t; sq += t * t;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        if ((tid & 31) == 0) wpart[tid >> 5] = sq;
        __syncthreads();
        float t = 0.f; for (int k = 0; k < 32; k++) t += wpart[k];
        const float rs = 1.0f / sqrtf(t / 3072.0f + 1e-5f);
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int i = tid + 1024 * c; const float v = B2F(F2B(mx[c] * rs * B2F(W[i]))); float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
            const float s2 = pow2_ceil(am * (1.0f / 448.0f)); row[i] = B2F(F2B(s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2));
        }
        __syncthreads();
    }
    nb_row3072_emit(row, S, r, A, sc, Q);
}
// np_rec_norm + nb_in for the output product of a state layer (K = 1536 = 24 heads x 64); same bits.  grid M, block 384
extern "C" __global__ void __launch_bounds__(384) nb_rec_norm(const float* __restrict__ YB, const bf16* __restrict__ onw,
                                                              const uint32_t* __restrict__ S, uint8_t* __restrict__ A, float* __restrict__ sc, float2* __restrict__ Q) { PDL_LAUNCH; PDL_WAIT;
    __shared__ float row[1536], sb[16], mxs[12];
    const int tid = threadIdx.x, r = blockIdx.x, lane16 = tid & 15, hw = tid >> 4;
    const unsigned mask16 = 0xFFFFu << (tid & 16);
    {
        const float4 f = reinterpret_cast<const float4*>(YB + (size_t)r * 1536 + hw * 64)[lane16];
        float sq = __fmul_rn(f.x, f.x) + __fmul_rn(f.y, f.y) + __fmul_rn(f.z, f.z) + __fmul_rn(f.w, f.w);
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) sq += __shfl_xor_sync(mask16, sq, d);
        const float rs = rsqrtf(sq * (1.0f / 64.0f) + 1e-5f);
        const uint2 wu = reinterpret_cast<const uint2*>(onw + hw * 64)[lane16];
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        float* d = row + hw * 64 + lane16 * 4;
        d[0] = B2F(F2B(f.x * rs * w0.x)); d[1] = B2F(F2B(f.y * rs * w0.y));
        d[2] = B2F(F2B(f.z * rs * w1.x)); d[3] = B2F(F2B(f.w * rs * w1.y));
    }
    __syncthreads();
    if (tid >= 192) { __syncthreads(); __syncthreads(); return; }
    constexpr int nblk = 12;
    const float nb = 0.08838834764831845f;
    const int b = hw, i = (b << 4) | lane16;
    const uint32_t s = S[i >> 2] >> (8 * (i & 3));
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; j++) f[j] = __uint_as_float(__float_as_uint(row[i * 8 + j]) ^ (s >> j & 1u) << 31);
    had<8>(f);
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; k++) { const float o = __shfl_xor_sync(mask16, f[k], d); f[k] = (lane16 & d) ? (o - f[k]) : (f[k] + o); }
    }
    float mx = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) mx = fmaxf(mx, fabsf(f[k]));
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mask16, mx, d));
    if (lane16 == 0) mxs[hw] = mx;
    __syncthreads();
    mx = 1e-8f / nb;
#pragma unroll
    for (int k = 0; k < 12; k++) mx = fmaxf(mx, mxs[k]);
    const float scale = mx * nb / 127.f, iv = 127.f / mx;
    if (tid == 0) reinterpret_cast<float*>(Q)[r] = scale;
    const int q0 = (int)rintf(f[0] * iv), q1 = (int)rintf(f[1] * iv), q2 = (int)rintf(f[2] * iv), q3 = (int)rintf(f[3] * iv);
    const int q4 = (int)rintf(f[4] * iv), q5 = (int)rintf(f[5] * iv), q6 = (int)rintf(f[6] * iv), q7 = (int)rintf(f[7] * iv);
    int sum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
    const uint32_t o0 = (q0 & 255) | (q1 & 255) << 8 | (q2 & 255) << 16 | (uint32_t)q3 << 24;
    const uint32_t o1 = (q4 & 255) | (q5 & 255) << 8 | (q6 & 255) << 16 | (uint32_t)q7 << 24;
    uint8_t* at = A + ((size_t)(r >> 7) * nblk + b) * (2 * XT) + (r & 127) * XB + (lane16 << 3);
    *reinterpret_cast<uint2*>(at) = make_uint2(o0, o1);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) sum += __shfl_xor_sync(mask16, sum, d);
    if (lane16 == 0) sb[b] = scale * (float)sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 3; w++) {
            const int base = w * 4;
            t += (sb[base] + sb[base + 2]) + (sb[base + 1] + sb[base + 3]);
        }
        sc[r] = t;
    }
}
// block write (U, U2 may be 0) + read of the next state layer straight into its input rows, and a second read (W1 may be 0) into Y1; same bits.  grid M, block 1024
extern "C" __global__ void __launch_bounds__(1024) nb_wr2(bf16* __restrict__ R, const bf16* __restrict__ U, const bf16* __restrict__ U2,
                                                           float w0, float w1, float w2, float r0, float r1, float r2,
                                                           const bf16* __restrict__ W0, float a0, float a1, float a2,
                                                           const bf16* __restrict__ W1, float b0, float b1, float b2, bf16* __restrict__ Y1,
                                                           const uint32_t* S, uint8_t* A, float* sc, float2* Q) { PDL_LAUNCH; PDL_WAIT;
    __shared__ float row[3072], wpart0[32], wpart1[32]; const int tid = threadIdx.x, r = blockIdx.x;
    {   bf16* q = R + (size_t)r * 9216; const bf16* u = U + (size_t)r * 3072; const bf16* u2 = U2 ? U2 + (size_t)r * 3072 : nullptr;
        float mx0[3], mx1[3], sq0 = 0.f, sq1 = 0.f;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int i = tid + 1024 * c; float v = B2F(u[i]); if (u2) v += B2F(u2[i]);
            const bf16 x0 = F2B(v * w0 + B2F(q[i]) * r0), x1 = F2B(v * w1 + B2F(q[3072 + i]) * r1), x2 = F2B(v * w2 + B2F(q[6144 + i]) * r2);
            q[i] = x0; q[3072 + i] = x1; q[6144 + i] = x2;
            float t0 = a0 * B2F(x0); t0 += a1 * B2F(x1); t0 += a2 * B2F(x2); t0 = B2F(F2B(t0)); mx0[c] = t0; sq0 += t0 * t0;
            if (W1) { float t1 = b0 * B2F(x0); t1 += b1 * B2F(x1); t1 += b2 * B2F(x2); t1 = B2F(F2B(t1)); mx1[c] = t1; sq1 += t1 * t1; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { sq0 += __shfl_xor_sync(~0u, sq0, o); if (W1) sq1 += __shfl_xor_sync(~0u, sq1, o); }
        if ((tid & 31) == 0) { wpart0[tid >> 5] = sq0; if (W1) wpart1[tid >> 5] = sq1; }
        __syncthreads();
        float t0 = 0.f, t1 = 0.f; for (int k = 0; k < 32; k++) { t0 += wpart0[k]; if (W1) t1 += wpart1[k]; }
        const float rs0 = 1.0f / sqrtf(t0 / 3072.0f + 1e-5f);
        const float rs1 = W1 ? 1.0f / sqrtf(t1 / 3072.0f + 1e-5f) : 0.f;
        bf16* y1 = Y1 ? Y1 + (size_t)r * 3072 : nullptr;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int i = tid + 1024 * c;
            row[i] = B2F(F2B(mx0[c] * rs0 * B2F(W0[i])));
            if (W1) y1[i] = F2B(mx1[c] * rs1 * B2F(W1[i]));
        }
        __syncthreads();
    }
    nb_row3072_emit(row, S, r, A, sc, Q);
}
