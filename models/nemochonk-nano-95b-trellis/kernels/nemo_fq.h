#pragma once
// NemoChonk Nano, main body (from models/muse-glimmer-30b/kernels/glimmer_fq.h, with a row stride for the outputs): trellis codes 1.0 and 2.0 (trellis codes t3, t3p5, t4, t5, t6; fq2 .. fq6) x 8-bit rows. Written from the format specification (FORMAT.md v1.0.5, (c) 2026 Morrowmake, CC BY 4.0,
// https://github.com/Morrowmake/fitq); the bits are the checkpoint's own, only their order changes.
// Group = 256 rows (8 warps x 32) x 128 columns. Lane 4 g + t of a warp owns rows g, g + 8, g + 16, g + 24 and columns 32 t .. 32 t + 31, that is 8 units (h, tile, half): row h * 16 + g + 8 * half of
// the 16 x 16 tile 2 t + tile. A unit = 16 weights = 4 decoder steps; the state of its first steps reaches into the row above (tail-biting: row 0 into row 15), which the lane gets from its neighbour.
// Lane words (16 bytes at a time, [piece][lane]):
//   t4, t5, t6: coarse[8], then fine: t4 [8], t5 [4 pairs of halves][3], t6 [8][2]      t3p5: fine[8], coarse 24 bits x 8 in 6 words      t3: last 32 bits of the row [8], first 16 bits [8 / 2]
//   fq2: coarse[8]   fq2p5: last 32 of the 40 coarse bits [8], first 8 bits [8 / 4]   fq3: coarse[8], fine [4 pairs]   fq4p5: last 32 bits [8], fine[8], first 8 bits [8 / 4]   fq5p5: fine[8][2], coarse 24 bits x 8
//   fq6: coarse[8], fine[8][2]   P8: [8][4 steps]
// Groups of an MLP pair hold gate (warps 0-3) and up (warps 4-7), each in its own code.
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
enum { T3 = 0, T3P5 = 1, T4 = 2, T5 = 3, T6 = 4, F2 = 5, F2P5 = 6, F3 = 7, F4P5 = 8, F5P5 = 9, F6 = 10, P8 = 11 };      // FITQ 2.0: fq3p5, fq4, fq5 are T3P5, T4, T5; P8: a byte per weight
constexpr int NT = 256, XS = 3, EXR = 16, NR = 256, NC = 128;
__host__ __device__ constexpr int lw(int C) { return C == F2 ? 8 : C == F2P5 ? 10 : C == T3 || C == F3 ? 12 : C == T3P5 ? 14 : C == T4 ? 16 : C == F4P5 ? 18 : C == T5 ? 20 : C == F5P5 ? 22 : C == P8 ? 32 : 24; }         // words per lane
struct Mat { const uint8_t* w; void* y; const float* rs; int n, b0, f32, had; float cf; int ci; int ldy, pad; };      // rs: [n rounded up to 256] unit * row scale (* 1 / sqrt 128), then as many output signs; centre = ci + cf
struct Args { Mat m[2 + 2]; int nm, n; uint32_t* used; float4* part; uint32_t* cnt; const float2* q; const float* t; };         // q: [K / 128][64] scale and sum of every block of 128 inputs (decode passes; for bulk() the scale of every row); t: per row of inputs, scale * sum over all blocks
__device__ __forceinline__ float rnd(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint4 ld16(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ld8(const void* p) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ void cpx(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void mma(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern __shared__ __align__(16) uint8_t sm[];
constexpr uint32_t M4 = 0x0F0F0F0Fu;
__device__ __forceinline__ uint32_t k0(int s) { return s == 0 ? 0xA4B0A0D3u : s == 1 ? 0x56A38BFBu : s == 2 ? 0x67BC822Du : 0xED744423u; }
__device__ __forceinline__ uint32_t k1(int s) { return s == 0 ? 0xCA260199u : s == 1 ? 0xE0A3BAE7u : s == 2 ? 0x30541CA5u : 0x6764AA37u; }
__device__ __forceinline__ uint32_t k2(int s) { return s == 0 ? 0x229C08B7u : s == 1 ? 0x1721C301u : s == 2 ? 0x1CBE79B1u : 0xEF93FDEDu; }
template <int C> struct LW { uint32_t w[lw(C)]; };
template <int C> __device__ __forceinline__ void load(LW<C>& v, const uint8_t* group, int wp, int l) {
    const uint8_t* p = group + wp * (lw(C) * 128);                 // group: where warp 0 would be if all warps had this code
#pragma unroll
    for (int j = 0; j < lw(C) / 4; j++) { const uint4 x = ld16(p + 512 * j + 16 * l); v.w[4 * j] = x.x; v.w[4 * j + 1] = x.y; v.w[4 * j + 2] = x.z; v.w[4 * j + 3] = x.w; }
    if (lw(C) & 2) { const uint2 x = ld8(p + 512 * (lw(C) / 4) + 8 * l); v.w[(lw(C) & ~3)] = x.x; v.w[(lw(C) & ~3) + 1] = x.y; }
}
// coarse word of unit u: what the unit below needs as its past
template <int C> __device__ __forceinline__ uint32_t coarse(const LW<C>& v, int u) {
    if (C != T3P5 && C != F5P5) return v.w[u];
    const uint32_t* w = v.w + (C == F5P5 ? 16 : 8) + 3 * (u >> 2); return (u & 3) < 3 ? w[u & 3] & 0xFFFFFFu : (w[0] >> 24) | (w[1] >> 24 << 8) | (w[2] >> 24 << 16);
}
// the four values of step s of unit u, one per byte; p, c: coarse words of the row above and of the unit
template <int C> __device__ __forceinline__ uint32_t step(const LW<C>& v, int u, int s, uint32_t p, uint32_t c) {
    uint32_t x;
    if (C == T3) {
        const uint32_t a = (u & 1 ? v.w[8 + (u >> 1)] >> 16 : v.w[8 + (u >> 1)] & 0xFFFFu);
        x = s == 0 ? p << 12 | a >> 4 : s == 1 ? p << 24 | a << 8 | c >> 24 : s == 2 ? a << 20 | c >> 12 : c;
        x *= k2(s); return (x & 0x87878787u) * 0x11u + x;
    }
    if (C == P8) return v.w[4 * u + s];
    if (C == F5P5) {
        x = (s == 0 ? p << 6 | c >> 18 : s == 1 ? p << 12 | c >> 12 : s == 2 ? p << 18 | c >> 6 : c) & 0xFFFFFFu; const uint32_t a = x * k0(s), b = x * k1(s);
        return 3 * ((a & M4) + (a >> 4 & M4) + (b & M4)) + 4 * (v.w[2 * u + (s >> 1)] >> (4 * (s & 1)) & M4);
    }
    if (C == F2P5 || C == F4P5) {
        const uint32_t e = v.w[(C == F2P5 ? 8 : 16) + (u >> 2)] >> (8 * (u & 3)) & 255u;
        x = s == 0 ? p << 10 | e << 2 | c >> 30 : s == 1 ? p << 20 | e << 12 | c >> 20 : s == 2 ? p << 30 | e << 22 | c >> 10 : c;
        const uint32_t a = x * k0(s), b = x * k1(s), q = (a & M4) + (a >> 4 & M4) + (b & M4);
        return C == F2P5 ? q : q + ((s == 0 ? v.w[8 + u] << 2 : v.w[8 + u] >> (2 * s - 2)) & 0x0C0C0C0Cu);
    }
    if (C == F3) {
        x = s == 3 ? c : __funnelshift_l(c, p, 8 * (s + 1)); x *= k0(s); const int e = (u & 1) * 4 + s; const uint32_t f = v.w[8 + (u >> 1)];
        return (x & M4) + (x >> 4 & M4) + ((e < 3 ? f << (3 - e) : f >> (e - 3)) & 0x08080808u);
    }
    if (C == T3P5) {
        x = (s == 0 ? p << 6 | c >> 18 : s == 1 ? p << 12 | c >> 12 : s == 2 ? p << 18 | c >> 6 : c) & 0xFFFFFFu; x *= k0(s);
        return (x & M4) + (x >> 4 & M4) + ((s == 0 ? v.w[u] << 2 : v.w[u] >> (2 * s - 2)) & 0x0C0C0C0Cu);
    }
    x = s == 3 ? c : __funnelshift_l(c, p, 8 * (s + 1));
    const uint32_t a = x * k0(s), b = x * k1(s), q = (a & M4) + (a >> 4 & M4) + (b & M4);
    if (C == F2) return q;
    if (C == F6) return 3 * (q + (b >> 4 & M4)) + 4 * (v.w[8 + 2 * u + (s >> 1)] >> (4 * (s & 1)) & M4);
    if (C == T4) return q + ((s == 0 ? v.w[8 + u] << 2 : v.w[8 + u] >> (2 * s - 2)) & 0x0C0C0C0Cu);
    if (C == T5) {
        const uint32_t* f = v.w + 8 + 3 * (u >> 1); const int e = (u & 1) * 4 + s;
        const uint32_t y = e < 6 ? f[e >> 1] >> (3 * (e & 1)) & 0x07070707u : e == 6 ? (f[0] >> 6 & 0x03030303u) | (f[1] >> 4 & 0x04040404u) : (f[1] >> 7 & 0x01010101u) | (f[2] >> 5 & 0x06060606u);
        return 4 * q + 7 * y;
    }
    return 4 * q + 3 * (v.w[8 + 2 * u + (s >> 1)] >> (4 * (s & 1)) & M4);
}
// Prompt passes: whole-number sums of one group after the other
template <int C, int CT, class FX> __device__ __forceinline__ void sums(int (&acc)[2][CT][4], const LW<C>& v, int l, FX&& xs) {
    const int up = (l - 4) & 31; const bool top = l < 4;
#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
        uint4 x[CT];
#pragma unroll
        for (int c = 0; c < CT; c++) x[c] = xs(c, tl);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int u = 4 * h + 2 * tl; const uint32_t c0 = C == P8 ? 0u : coarse<C>(v, u), c1 = C == P8 ? 0u : coarse<C>(v, u + 1), s0 = C == P8 ? 0u : __shfl_sync(~0u, c0, up), s1 = C == P8 ? 0u : __shfl_sync(~0u, c1, up), p0 = top ? s1 : s0, p1 = top ? s0 : s1;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint32_t a0 = step<C>(v, u, 2 * j, p0, c0), a1 = step<C>(v, u + 1, 2 * j, p1, c1), a2 = step<C>(v, u, 2 * j + 1, p0, c0), a3 = step<C>(v, u + 1, 2 * j + 1, p1, c1);
#pragma unroll
                for (int c = 0; c < CT; c++) mma(acc[h][c], a0, a1, a2, a3, j ? x[c].z : x[c].x, j ? x[c].w : x[c].y);
            }
        }
    }
}
// The same for one half (16 outputs) of the group; a row of inputs is held only while it is used
template <int C, int CT, int h, class FX> __device__ __forceinline__ void sums1(int (&acc)[CT][4], const LW<C>& v, int l, FX&& xs) {
    const int up = (l - 4) & 31; const bool top = l < 4;
#pragma unroll
    for (int tl = 0; tl < 2; tl++) {
        const int u = 4 * h + 2 * tl; const uint32_t c0 = C == P8 ? 0u : coarse<C>(v, u), c1 = C == P8 ? 0u : coarse<C>(v, u + 1), s0 = C == P8 ? 0u : __shfl_sync(~0u, c0, up), s1 = C == P8 ? 0u : __shfl_sync(~0u, c1, up), p0 = top ? s1 : s0, p1 = top ? s0 : s1;
        uint32_t a[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) { a[j][0] = step<C>(v, u, 2 * j, p0, c0); a[j][1] = step<C>(v, u + 1, 2 * j, p1, c1); a[j][2] = step<C>(v, u, 2 * j + 1, p0, c0); a[j][3] = step<C>(v, u + 1, 2 * j + 1, p1, c1); }
#pragma unroll
        for (int c0_ = 0; c0_ < CT; c0_ += 4) {
            uint4 x[4];
#pragma unroll
            for (int c = 0; c < 4; c++) x[c] = xs(c0_ + c, tl);
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int c = 0; c < 4; c++) mma(acc[c0_ + c], a[j][0], a[j][1], a[j][2], a[j][3], j ? x[c].z : x[c].x, j ? x[c].w : x[c].y);
        }
    }
}
// One group of weights times CT x 8 rows of inputs. The whole-number sums of a block of columns go into the sums of the row times the scale of the inputs (finish() takes the centre of the weights off).
// They start at the bits of the float 1.5 * 2^23, so that they are read as floats: |sum| <= 128 * 127 * 255 < 2^22;
// one half of the warp's rows after the other, so that only half of the whole numbers are alive: with all of them the decode kernels no longer fit on an SM beside gl_ahead, which then never ends.
// xs: inputs; q: scales of two rows of inputs
template <int C, int CT, class FX, class FQ_> __device__ __forceinline__ void work(float (&fa)[2][CT][4], const LW<C>& v, int l, FX&& xs, FQ_&& q) {
    const int up = (l - 4) & 31; const bool top = l < 4;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int ia[CT][4];
#pragma unroll
        for (int c = 0; c < CT; c++) ia[c][0] = ia[c][1] = ia[c][2] = ia[c][3] = 0x4B400000;
#pragma unroll
        for (int tl = 0; tl < 2; tl++) {
            const int u = 4 * h + 2 * tl; const uint32_t c0 = C == P8 ? 0u : coarse<C>(v, u), c1 = C == P8 ? 0u : coarse<C>(v, u + 1), s0 = C == P8 ? 0u : __shfl_sync(~0u, c0, up), s1 = C == P8 ? 0u : __shfl_sync(~0u, c1, up), p0 = top ? s1 : s0, p1 = top ? s0 : s1;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint32_t a0 = step<C>(v, u, 2 * j, p0, c0), a1 = step<C>(v, u + 1, 2 * j, p1, c1), a2 = step<C>(v, u, 2 * j + 1, p0, c0), a3 = step<C>(v, u + 1, 2 * j + 1, p1, c1);
#pragma unroll
                for (int c = 0; c < CT; c++) { const uint2 x = xs(c, tl, j); mma(ia[c], a0, a1, a2, a3, x.x, x.y); }
            }
        }
#pragma unroll
        for (int c = 0; c < CT; c++) { const float2 s = q(c); float* f = fa[h][c]; const int* i = ia[c]; constexpr float Z = 12582912.f;
            f[0] = fmaf(__int_as_float(i[0]) - Z, s.x, f[0]); f[1] = fmaf(__int_as_float(i[1]) - Z, s.y, f[1]); f[2] = fmaf(__int_as_float(i[2]) - Z, s.x, f[2]); f[3] = fmaf(__int_as_float(i[3]) - Z, s.y, f[3]); }
    }
}
// Hadamard transform (not normalised) of 8 or 16 values
template <int N> __device__ __forceinline__ void had(float* v) {
#pragma unroll
    for (int b = 1; b < N; b *= 2)
#pragma unroll
        for (int i = 0; i < N; i++) if (!(i & b)) { const float x = v[i], y = v[i + b]; v[i] = x + y; v[i + b] = x - y; }
}
template <int CT> struct SB { uint4 x[XS][CT][2][32]; uint4 q[XS][CT][4]; float ex[EXR][NR]; uint32_t flag; };
template <int CT, bool MLP> __device__ __forceinline__ void finish(float (&ex)[EXR][NR], const float (&acc)[2][CT][4], const Args& a, const Mat& mt, int b, int M, int first = 0) {
    const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5, g = l >> 2, t = l & 3; const Mat& mq = MLP ? a.m[wp >> 2] : mt; const int r0 = MLP ? b * 128 - (wp >> 2) * 128 : b * NR, np = (mt.n + 255) & ~255;
    float rs[4];
#pragma unroll
    for (int i = 0; i < 4; i++) rs[i] = mq.rs[r0 + wp * 32 + g + 8 * i];
    for (int m0 = 0; m0 < M; m0 += EXR) {
        const int m1 = min(M, m0 + EXR); __syncthreads();
#pragma unroll
        for (int c = 0; c < CT; c++) if (c * 8 >= m0 && c * 8 < m1)
#pragma unroll
            for (int e = 0; e < 2; e++) { const int m = c * 8 + 2 * t + e; if (m >= m1) continue; const float ct = ((float)mq.ci + mq.cf) * a.t[first + m];
#pragma unroll
                for (int i = 0; i < 4; i++) ex[m - m0][wp * 32 + g + 8 * i] = (acc[i >> 1][c][2 * (i & 1) + e] - ct) * rs[i]; }
        __syncthreads();
        if (mt.had) {                                         // back through the output rotation: blocks of 128 rows, bits 0-3, then 4-6
            const int e = tid >> 4, i = tid & 15; float v[16]; float4* p = reinterpret_cast<float4*>(&ex[e][i * 16]);
#pragma unroll
            for (int k = 0; k < 4; k++) { const float4 f = p[k]; v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w; }
            had<16>(v);
#pragma unroll
            for (int k = 0; k < 4; k++) p[k] = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 16; k++) v[k] = ex[e][k * 16 + i];
            had<8>(v); had<8>(v + 8);
#pragma unroll
            for (int k = 0; k < 16; k++) ex[e][k * 16 + i] = v[k] * (MLP ? a.m[k >> 3].rs[np + b * 128 + (k & 7) * 16 + i] : mt.rs[np + b * NR + k * 16 + i]);
            __syncthreads();
        }
        const float* o = &ex[0][0];
        if (MLP) {
            for (int e = tid; e < (m1 - m0) * 16; e += NT) {
                const int m = m0 + (e >> 4), n = (e & 15) * 8; const float* G = o + (e >> 4) * NR + n; const float* U = G + 128; uint32_t z[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float g0 = rnd(G[2 * u]), g1 = rnd(G[2 * u + 1]), u0 = rnd(U[2 * u]), u1 = rnd(U[2 * u + 1]);
                    const __nv_bfloat162 p = __floats2bfloat162_rn(rnd(g0 / (1.f + expf(-g0))) * u0, rnd(g1 / (1.f + expf(-g1))) * u1); z[u] = *reinterpret_cast<const uint32_t*>(&p);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(mt.y) + (size_t)(first + m) * mt.n + b * 128 + n) = make_uint4(z[0], z[1], z[2], z[3]);
            }
        } else if (mt.f32) {
            for (int e = tid; e < (m1 - m0) * (NR / 4); e += NT) { const int m = m0 + e / (NR / 4), n = b * NR + e % (NR / 4) * 4; if (n < mt.n) *reinterpret_cast<uint4*>(reinterpret_cast<float*>(mt.y) + (size_t)(first + m) * mt.ldy + n) = reinterpret_cast<const uint4*>(o)[e]; }
        } else {
            for (int e = tid; e < (m1 - m0) * (NR / 8); e += NT) { const int m = m0 + e / (NR / 8), n = b * NR + e % (NR / 8) * 8; if (n >= mt.n) continue; const float* f = o + e * 8; uint32_t z[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { const __nv_bfloat162 p = __floats2bfloat162_rn(f[2 * u], f[2 * u + 1]); z[u] = *reinterpret_cast<const uint32_t*>(&p); }
                *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(mt.y) + (size_t)(first + m) * mt.ldy + n) = make_uint4(z[0], z[1], z[2], z[3]); }
        }
    }
}
// Decode passes, 1..64 rows: as gemme() in glimmer_t32.cu (one run of groups per block, row blocks that two runs share are finished by whoever comes last), but with whole-number sums inside a block of columns.
template <int A, int B> struct LW2 { union { LW<A> a; LW<B> b; }; __device__ LW2() {} };
template <int C, int CT, bool MLP, int CU = C> __device__ __forceinline__ void gemm(SB<CT>& sb, const Args& a, const uint8_t* X, int K, int M) {
    PDL_LAUNCH;
    constexpr int BYTES = (lw(C) + lw(CU)) * 512;
    const int nk = K / NC, jb = blockIdx.x, L = a.n / (int)gridDim.x, R = a.n % (int)gridDim.x, u0 = jb * L + min(jb, R), u1 = u0 + L + (jb < R);
    const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5;
    LW2<C, CU> r[3];
    auto get = [&](LW2<C, CU>& v, int u) { const uint8_t* p = a.m[0].w + (size_t)u * BYTES; if (C == CU || wp < 4) load<C>(v.a, p, wp, l); else load<CU>(v.b, p + (lw(C) - lw(CU)) * 512, wp, l); };
#pragma unroll
    for (int j = 0; j < 3; j++) get(r[j], min(u0 + j, u1 - 1));
    PDL_WAIT;
    int rb = u0 / nk, qx = u0 % nk, mi = 0;
    auto matrix = [&]() { if (!MLP) while (mi + 1 < a.nm && rb >= a.m[mi + 1].b0) mi++; };
    auto loadx = [&](int u) {
        if (u < u1) {
#pragma unroll
            for (int j = 0; j < (CT * 64 + NT - 1) / NT; j++) { const int e = tid + j * NT, m = e >> 3, p = e & 7; if (e < CT * 64) cpx(&sb.x[(u - u0) % XS][m >> 3][p & 1][(m & 7) * 4 + (p >> 1)], X + (size_t)min(m, M - 1) * K + qx * NC + p * 16); }
            if (tid < CT * 4) cpx(&sb.q[(u - u0) % XS][tid >> 2][tid & 3], a.q + (size_t)qx * 64 + 2 * tid);
            if (++qx == nk) qx = 0; }
        asm volatile("cp.async.commit_group;" ::: "memory"); };
    float acc[2][CT][4];
    auto zero = [&]() {
#pragma unroll
        for (int i = 0; i < 2 * CT; i++) acc[i / CT][i % CT][0] = acc[i / CT][i % CT][1] = acc[i / CT][i % CT][2] = acc[i / CT][i % CT][3] = 0.f; };
    auto go = [&](const LW2<C, CU>& v, int u) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        loadx(u + 2);
        const auto& xs = sb.x[(u - u0) % XS]; auto xf = [&](int c, int tl, int j) { return reinterpret_cast<const uint2*>(&xs[c][tl][l])[j]; };
        const auto& sq = sb.q[(u - u0) % XS]; auto qf = [&](int c) { const float* e = reinterpret_cast<const float*>(&sq[c][l & 3]); return make_float2(e[0], e[2]); };
        if (C == CU || wp < 4) work<C, CT>(acc, v.a, l, xf, qf); else work<CU, CT>(acc, v.b, l, xf, qf);
        if (tid == 0 && a.used) atomicAdd(a.used, (uint32_t)(BYTES / 128)); };
    auto job = [&](int u) { return u < R * (L + 1) ? u / (L + 1) : R + (u - R * (L + 1)) / L; };
    auto slot = [&](int j) { return a.part + (size_t)((2 * j + ((j * L + min(j, R)) / nk != rb)) * 2 * CT) * NT + tid; };
    matrix(); zero(); loadx(u0); loadx(u0 + 1);
    int u = u0, ph = 0;
    for (;;) {
        const int pe = min(u1, (rb + 1) * nk);
#pragma unroll 1
        for (;;) {
            if (ph == 0) { go(r[0], u); if (u + 3 < u1) get(r[0], u + 3); ph = 1; if (++u == pe) break; }
            if (ph == 1) { go(r[1], u); if (u + 3 < u1) get(r[1], u + 3); ph = 2; if (++u == pe) break; }
            go(r[2], u); if (u + 3 < u1) get(r[2], u + 3); ph = 0; if (++u == pe) break;
        }
        const int j0 = job(rb * nk), j1 = job(rb * nk + nk - 1); bool last = j0 == j1;
        if (!last) {
            float4* o = slot(jb);
            // A row must get the same bits whatever shares the pass. Two runs: x + y = y + x, whoever comes last adds the other's sums to its own. More: every run leaves its sums, the last one adds all in order
            const bool two = j1 - j0 == 1;
            if (two) { __syncthreads(); if (tid == 0) sb.flag = *(volatile uint32_t*)(a.cnt + rb) == 1u; __syncthreads(); last = sb.flag; }
            if (!last) {
#pragma unroll
                for (int i = 0; i < 2 * CT; i++) { const float* p = acc[i / CT][i % CT]; o[i * NT] = make_float4(p[0], p[1], p[2], p[3]); }
                __threadfence(); __syncthreads(); if (tid == 0) sb.flag = atomicAdd(a.cnt + rb, 1u) == (uint32_t)(j1 - j0); __syncthreads(); last = sb.flag;
            }
            if (last) {
                __threadfence(); if (tid == 0) a.cnt[rb] = 0; if (!two) zero();
#pragma unroll 1
                for (int j = j0; j <= j1; j++) if (!two || j != jb) { const float4* q = slot(j);
#pragma unroll
                    for (int i = 0; i < 2 * CT; i++) { const float4 p = q[i * NT]; float* c = acc[i / CT][i % CT]; c[0] += p.x; c[1] += p.y; c[2] += p.z; c[3] += p.w; } }
                __syncthreads();
            }
        }
        if (last) finish<CT, MLP>(sb.ex, acc, a, a.m[mi], rb - a.m[mi].b0, M);
        if (u == u1) break;
        rb++; matrix(); zero();
    }
}
// Prompt passes: the same groups x 64 tokens per block, two stages in shared memory, filled by the copy engine of the SM from a ninth warp. For that the rows of inputs lie in blocks: tiles of
// 128 rows, in them blocks of 128 columns, in those the rows XB = 144 bytes apart. grid (ceil(M / 64), row blocks of all matrices) x 288, dynamic shared memory 2 * (64 XB + 24576).
// The inputs have one scale per row here (Args::q: a float per row): one per 128 columns costs prompts 11-25 % of their speed, and what is written comes from decode passes
constexpr int XB = 144, XT = 64 * XB;
__device__ __forceinline__ uint32_t sadr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int C> __device__ __forceinline__ void fetch(LW<C>& v, const uint8_t* p, int l) {          // as load(), from shared memory
    const uint4* wb = reinterpret_cast<const uint4*>(p);
#pragma unroll
    for (int j = 0; j < lw(C) / 4; j++) { const uint4 x = wb[32 * j + l]; v.w[4 * j] = x.x; v.w[4 * j + 1] = x.y; v.w[4 * j + 2] = x.z; v.w[4 * j + 3] = x.w; }
    if (lw(C) & 2) { const uint2 x = reinterpret_cast<const uint2*>(wb + 32 * (lw(C) / 4))[l]; v.w[lw(C) & ~3] = x.x; v.w[(lw(C) & ~3) + 1] = x.y; }
}
template <int C, bool MLP, int CU = C> __device__ __forceinline__ void bulk(const Args& a, const uint8_t* X, int K, int M) { PDL_LAUNCH; PDL_WAIT;
    constexpr int WP = lw(C) * 128, WU = lw(CU) * 128, GR = 4 * (WP + WU), BST = XT + GR;
    __shared__ __align__(8) uint64_t bar[4];             // 0, 1: the stage has arrived; 2, 3: its place is free again
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, grp = bid / (16 * NB), fm = grp * 16, gm = min(16, MB - fm), rem = bid - grp * 16 * NB;
    const int m0 = (fm + rem % gm) * 64, nb = rem / gm, nk = K / NC, tid = threadIdx.x, warp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3; int mi = 0; if (!MLP) while (mi + 1 < a.nm && nb >= a.m[mi + 1].b0) mi++;
    const uint8_t* w = a.m[0].w + (size_t)nb * nk * GR; const uint8_t* xp = X + ((size_t)(m0 >> 7) * nk * 2 + (m0 >> 6 & 1)) * XT;
    if (tid == 0) { for (int i = 0; i < 4; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sadr(&bar[i])), "r"(8) : "memory"); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    auto stage = [&](int q) {                                // threads 0-3 of the loading warp a quarter of the token rows each, 4-7 the weights of two warps each
        if (l >= 8) return; uint8_t* b = sm + (q & 1) * BST; const uint32_t br = sadr(&bar[q & 1]), i = l & 3, n = l < 4 ? XT / 4 : 2 * (i < 2 ? WP : WU), of = l < 4 ? i * (XT / 4) : i < 2 ? i * 2 * WP : 4 * WP + (i - 2) * 2 * WU, dst = sadr(b + (l < 4 ? 0 : XT) + of);
        const uint8_t* src = (l < 4 ? xp + (size_t)q * 2 * XT : w + (size_t)q * GR) + of;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(br), "r"(n) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(br) : "memory"); };
    auto wait = [](uint64_t* b, int phase) { asm volatile("{\n .reg .pred p;\n W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W1;\n}" :: "r"(sadr(b)), "r"(phase & 1) : "memory"); };
    // the barriers of finish() count all threads of the block
    if (warp == 8) {
#pragma unroll 1
        for (int q = 0; q < nk; q++) { if (q > 1) wait(&bar[2 + (q & 1)], (q - 2) >> 1); stage(q); }
        const int ns = 1 + (min(64, M - m0) + EXR - 1) / EXR * (a.m[mi].had ? 4 : 2); for (int i = 0; i < ns; i++) __syncthreads(); return; }
    int acc[2][8][4]; float re[2][8][4];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i >> 3][i & 7][0] = acc[i >> 3][i & 7][1] = acc[i >> 3][i & 7][2] = acc[i >> 3][i & 7][3] = 0;
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        wait(&bar[q & 1], q >> 1);
        const uint8_t* b = sm + (q & 1) * BST; const uint8_t* xb = b + t * 32; auto xf = [&](int c, int tl) { return *reinterpret_cast<const uint4*>(xb + (c * 8 + g) * XB + tl * 16); };
        if (C == CU || warp < 4) { LW<C> v; fetch<C>(v, b + XT + warp * WP, l); sums<C, 8>(acc, v, l, xf); }
        else { LW<CU> v; fetch<CU>(v, b + XT + 4 * WP + (warp - 4) * WU, l); sums<CU, 8>(acc, v, l, xf); }
        __syncwarp(); if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sadr(&bar[2 + (q & 1)])) : "memory");
    }
    const float* sr = reinterpret_cast<const float*>(a.q) + m0;
#pragma unroll
    for (int c = 0; c < 8; c++) { const int m = c * 8 + 2 * t; const float s0 = m < M - m0 ? sr[m] : 0.f, s1 = m + 1 < M - m0 ? sr[m + 1] : 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) { const int* i = acc[h][c]; float* f = re[h][c]; f[0] = (float)i[0] * s0; f[1] = (float)i[1] * s1; f[2] = (float)i[2] * s0; f[3] = (float)i[3] * s1; } }
    __syncthreads();
    finish<8, MLP>(*reinterpret_cast<float (*)[EXR][NR]>(sm), re, a, a.m[mi], nb - a.m[mi].b0, min(64, M - m0), m0);
}
// The same work for more than 64 rows: 128 rows per block (weights are read and taken apart half as often) and 16 warps, a warp takes one half (16 outputs) of a group (with two warps
// per quarter of an SM, taking weights apart and multiplying wait for each other). Same bits as bulk().
// bf16 results only, no output rotation, one code. block 544
template <int C> __device__ __forceinline__ void bulk16(const Args& a, const uint8_t* X, int K, int M) { PDL_LAUNCH; PDL_WAIT;
    constexpr int WP = lw(C) * 128, GR = 8 * WP, XH = 2 * XT, BST = XH + GR;            // 128 rows
    __shared__ __align__(8) uint64_t bar[4];             // 0, 1: the stage has arrived; 2, 3: its place is free again
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, grp = bid / (8 * NB), fm = grp * 8, gm = min(8, MB - fm), rem = bid - grp * 8 * NB;
    const int m0 = (fm + rem % gm) * 128, nb = rem / gm, nk = K / NC, tid = threadIdx.x, warp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3; int mi = 0; while (mi + 1 < a.nm && nb >= a.m[mi + 1].b0) mi++;
    const uint8_t* w = a.m[0].w + (size_t)nb * nk * GR; const uint8_t* xp = X + ((size_t)(m0 >> 7) * nk * 2 + (m0 >> 6 & 1)) * XT;
    if (tid == 0) { for (int i = 0; i < 4; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sadr(&bar[i])), "r"(i < 2 ? 8 : 16) : "memory"); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    auto stage = [&](int q) {                                // threads 0-3 of the loading warp a quarter of the token rows each, 4-7 the weights of two warps each
        if (l >= 8) return; uint8_t* b = sm + (q & 1) * BST; const uint32_t br = sadr(&bar[q & 1]), i = l & 3, n = l < 4 ? XH / 4 : 2 * WP, of = l < 4 ? i * (XH / 4) : i * 2 * WP, dst = sadr(b + (l < 4 ? 0 : XH) + of);
        const uint8_t* src = (l < 4 ? xp + (size_t)q * 2 * XT : w + (size_t)q * GR) + of;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(br), "r"(n) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(br) : "memory"); };
    auto wait = [](uint64_t* b, int phase) { asm volatile("{\n .reg .pred p;\n W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W1;\n}" :: "r"(sadr(b)), "r"(phase & 1) : "memory"); };
    if (warp == 16) {
#pragma unroll 1
        for (int q = 0; q < nk; q++) { if (q > 1) wait(&bar[2 + (q & 1)], (q - 2) >> 1); stage(q); }
        __syncthreads(); __syncthreads(); return; }
    int acc[16][4]; const int gp = warp >> 1, h = warp & 1;
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0;
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        wait(&bar[q & 1], q >> 1);
        const uint8_t* b = sm + (q & 1) * BST; const uint8_t* xb = b + t * 32; auto xf = [&](int c, int tl) { return *reinterpret_cast<const uint4*>(xb + (c * 8 + g) * XB + tl * 16); };
        LW<C> v; fetch<C>(v, b + XH + gp * WP, l);
        if (h) sums1<C, 16, 1>(acc, v, l, xf); else sums1<C, 16, 0>(acc, v, l, xf);
        __syncwarp(); if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sadr(&bar[2 + (q & 1)])) : "memory");
    }
    // as finish(): results as bf16 through shared memory, all rows at once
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
// 224 registers: 2 warps of 32 threads per quarter of an SM leave room for one warp of gl_ahead (56 registers) in each. Without it the two wait for each other, 0.1 s per pass
#define FQ(NAME, C, CT, MLP, CU) extern "C" __global__ void __maxnreg__(224) NAME(const Args a, const uint8_t* X, int K, int M) { gemm<C, CT, MLP, CU>(*reinterpret_cast<SB<CT>*>(sm), a, X, K, M); }
#define FB(NAME, C, MLP, CU) extern "C" __global__ void __launch_bounds__(288) NAME(const Args a, const uint8_t* X, int K, int M) { bulk<C, MLP, CU>(a, X, K, M); }
#define FB2(NAME, C) extern "C" __global__ void __launch_bounds__(544) NAME(const Args a, const uint8_t* X, int K, int M) { bulk16<C>(a, X, K, M); }
// Long prompt passes: a matrix is taken apart once per pass, one byte per weight in the order in which the products take them, and multiplied from there. Same bits as bulk16().
// Half stage = 256 outputs x 64 columns: [16 warps][2][32 lanes] of 16 bytes.
constexpr int UW = 16384;
// grid (groups of all matrices of the launch) x 256
template <int C> __device__ __forceinline__ void unpack(const uint8_t* W, uint8_t* D) { PDL_LAUNCH; PDL_WAIT;
    const int tid = threadIdx.x, wp = tid >> 5, l = tid & 31, up = (l - 4) & 31; const bool top = l < 4;
    LW<C> v; load<C>(v, W + (size_t)blockIdx.x * (lw(C) * 1024), wp, l); uint8_t* d = D + (size_t)blockIdx.x * (2 * UW);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int tl = 0; tl < 2; tl++) {
            const int u = 4 * h + 2 * tl; const uint32_t c0 = coarse<C>(v, u), c1 = coarse<C>(v, u + 1), s0 = __shfl_sync(~0u, c0, up), s1 = __shfl_sync(~0u, c1, up), p0 = top ? s1 : s0, p1 = top ? s0 : s1;
#pragma unroll
            for (int j = 0; j < 2; j++)
                *reinterpret_cast<uint4*>(d + tl * UW + ((wp * 2 + h) * 2 + j) * 512 + l * 16) = make_uint4(step<C>(v, u, 2 * j, p0, c0), step<C>(v, u + 1, 2 * j, p1, c1), step<C>(v, u, 2 * j + 1, p0, c0), step<C>(v, u + 1, 2 * j + 1, p1, c1));
        }
}
#define FU(NAME, C) extern "C" __global__ void __launch_bounds__(256) NAME(const uint8_t* W, uint8_t* D) { unpack<C>(W, D); }
