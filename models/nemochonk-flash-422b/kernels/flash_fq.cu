// NemoChonk Flash (as on Nano), main body in trellis codes: rows of inputs, regrouping, products (flash_fq.h)
#include "flash_fq.h"
// Rows of inputs: signs, Hadamard blocks of 128 or 512 columns, 8 bits. to = 0: one scale per row (sc, su: scale, sum), row by row; 1: one scale per row, in the blocks of bulk(), scales in Q;
// 2: one per 128 columns, row by row, scales and sums in Q [rows / 64][K / 128][64]. 1 and 2: scale * sum over the row in sc. grid M x 256, dynamic shared memory 4 K + 1024
extern "C" __global__ void __launch_bounds__(256) nb_in(const bf16* X, const uint32_t* S, int K, int B, uint8_t* A, float* sc, int* su, float2* Q, int to) { PDL_LAUNCH; PDL_WAIT;
    float* sf = reinterpret_cast<float*>(sm); float* v = sf + 256; const int tid = threadIdx.x, r = blockIdx.x; const uint4* x = reinterpret_cast<const uint4*>(X + (size_t)r * K);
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
#define GS(C) G(C, 1) G(C, 2) G(C, 4) G(C, 6) G(C, 8) FB(nb_b##C, C, false, C)
GS(1) GS(2) GS(3)
