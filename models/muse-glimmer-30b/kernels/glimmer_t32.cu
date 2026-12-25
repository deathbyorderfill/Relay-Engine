// Muse Glimmer: NVFP4 weights x bf16 rows from regrouped weights, and the regrouping itself. The codes and scales are the checkpoint's own, only their order changes: a tile = 32 weight
// rows x 128 columns, contiguous: codes [4][32 lanes] 16 B, then the scales. Lane 4 g + t owns rows g, g + 8, g + 16, g + 24 and columns
// 32 t .. 32 t + 31. A group = 256 rows (8 tiles) x 128 columns; groups of one row block follow each other in memory.
// Scales (E4M3 bytes, 8 per lane): where all of a matrix lie within 64 steps they are stored exactly as 6-bit distances from the smallest
// (S6: words [32 lanes] 4 B, then [32 lanes] 2 B: 2240 bytes per tile), else as they are ([32 lanes] 8 B: 2304 bytes).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
constexpr int NW = 8, XS = 3;                                // warps per block; activation steps held in shared memory
__host__ __device__ constexpr int tb(bool s6) { return s6 ? 2240 : 2304; }       // bytes per tile
struct Mat { const uint8_t* w; void* y; float g; int n, b0, f32, lo, pad; };  // b0 = first block; f32 = float output; lo = smallest scale byte (S6)
// used: lines of 128 B consumed so far (gl_ahead follows it), or null. For even work: n = groups in all, part = room for the sums of cut row blocks,
// cnt = pieces done of every row block, all zero between launches
struct Args { Mat m[4]; int nm, n; uint32_t* used; float4* part; uint32_t* cnt; uint8_t* dead; int dn, pad; };     // dn lines from dead on: done with once this kernel runs
struct WT { uint4 c[4]; uint2 s; };
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rnd(float x) { return b2f(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint4 ld16(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ uint2 ld8(const void* p) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ void cpx(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
// An E2M1 code placed at bit 6 of a bf16 word reads as value * 2^-126 (subnormals included), so one packed multiply with scale * 2^116
// unpacks and scales two weights exactly (at most 7 significant bits); the output scale takes the remaining 2^10.
// Scale number y (0..7) of a lane as a pair of bf16 scale * 2^116: E4M3 and bf16 differ by a shift and an exponent offset.
template <bool S6> __device__ __forceinline__ __nv_bfloat162 scale(uint2 s, int y, uint32_t lo) {
    uint32_t v;
    if (S6) v = (y < 5 ? s.x >> (6 * y) : y == 5 ? (s.x >> 30) | (s.y << 2) : s.y >> (6 * y - 32)) & 63u; else v = ((y < 4 ? s.x : s.y) >> (8 * (y & 3))) & 255u;
    v = ((v + (S6 ? lo : 0u)) << 4) + (236u << 7); v |= v << 16; return *reinterpret_cast<const __nv_bfloat162*>(&v);
}
__device__ __forceinline__ uint2 ld6(const uint8_t* p, int l) { uint2 v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v.x) : "l"(p + 4 * l)); asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=r"(v.y) : "l"(p + 128 + 2 * l)); return v; }
__device__ __forceinline__ void dec4(uint32_t c, __nv_bfloat162 s, uint32_t& r0, uint32_t& r1) {        // bits 0..15 = codes 0..3
    const uint32_t x = ((c & 0xFu) << 6) | ((c & 0xF0u) << 18), y = ((c & 0xF00u) >> 2) | ((c & 0xF000u) << 10);
    const uint32_t u = (x & 0x01C001C0u) | ((x & 0x02000200u) << 6), v = (y & 0x01C001C0u) | ((y & 0x02000200u) << 6);
    const __nv_bfloat162 p = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&u), s), q = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&v), s);
    r0 = *reinterpret_cast<const uint32_t*>(&p); r1 = *reinterpret_cast<const uint32_t*>(&q);
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// ---- decode passes, 1..64 rows (CT = rows / 8 rounded up): every weight is read from DRAM once per pass, straight into registers, with two steps in
// flight. The groups of all matrices of a launch follow each other in memory (group u = row block u / nk, columns u % nk) and are cut into one run per
// block of the grid, equal up to one group, so that every SM is busy until the end. A run may start and end inside a row block: the block that is done
// with its piece last adds the sums of all pieces in column order and finishes the row block. The cuts are the same for every M, and the sum of one
// output runs over the columns in the same order, so a row's result does not depend on the pass it is in.
// MLP: tiles 0-3 are gate rows, 4-7 up rows, and the block writes bf16(bf16(silu(gate)) * up) of its 128 rows.
constexpr int EXR = 16;                                       // rows that change hands at a time
// Weight formats. ROWS x COLS weights = one group of BYTES; H: accumulators of 16 weight rows per warp; P: 16-byte pieces of activations per lane and 8 rows
template <bool S6> struct Q4 {                                // NVFP4 tiles as above
    static constexpr int ROWS = 256, COLS = 128, BYTES = NW * tb(S6), H = 2, P = 4; using T = WT;
    static __device__ __forceinline__ void load(T& v, const uint8_t* group, int wp, int l) { const uint8_t* p = group + wp * tb(S6);
#pragma unroll
        for (int j = 0; j < 4; j++) v.c[j] = ld16(p + 512 * j + 16 * l);
        v.s = S6 ? ld6(p + 2048, l) : ld8(p + 2048 + 8 * l); }
    template <int CT> static __device__ __forceinline__ void step(float (&acc)[H][CT][4], const T& v, const uint4 (&xs)[CT][P][32], int l, uint32_t lo) {
#pragma unroll
        for (int j = 0; j < 4; j++) {                        // 8 columns per lane at a time
            uint4 x[CT];
#pragma unroll
            for (int c = 0; c < CT; c++) x[c] = xs[c][j][l];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t ca = reinterpret_cast<const uint32_t*>(&v.c[2 * h])[j], cb = reinterpret_cast<const uint32_t*>(&v.c[2 * h + 1])[j];
                const __nv_bfloat162 sa = scale<S6>(v.s, 4 * h + (j >> 1), lo), sb = scale<S6>(v.s, 4 * h + 2 + (j >> 1), lo);
                uint32_t A[2][4];
                dec4(ca, sa, A[0][0], A[0][2]); dec4(ca >> 16, sa, A[1][0], A[1][2]); dec4(cb, sb, A[0][1], A[0][3]); dec4(cb >> 16, sb, A[1][1], A[1][3]);
#pragma unroll
                for (int c = 0; c < CT; c++) mma(acc[h][c], A[0][0], A[0][1], A[0][2], A[0][3], x[c].x, x[c].y);
#pragma unroll
                for (int c = 0; c < CT; c++) mma(acc[h][c], A[1][0], A[1][1], A[1][2], A[1][3], x[c].z, x[c].w);
            }
        } }
};
struct B16 {                                                  // bf16: [warp: 16 rows][row g or g + 8, 8 columns each][lane 4 g + t] 16 B; lane t owns columns 16 t .. 16 t + 15
    static constexpr int ROWS = 128, COLS = 64, BYTES = 16384, H = 1, P = 2; struct T { uint4 c[2][2]; };
    static __device__ __forceinline__ void load(T& v, const uint8_t* group, int wp, int l) {
#pragma unroll
        for (int j = 0; j < 4; j++) v.c[j >> 1][j & 1] = ld16(group + wp * 2048 + 512 * j + 16 * l); }
    template <int CT> static __device__ __forceinline__ void step(float (&acc)[H][CT][4], const T& v, const uint4 (&xs)[CT][P][32], int l, uint32_t) {
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int j = 0; j < 2; j++) { const uint4 x = xs[c][j][l]; mma(acc[0][c], v.c[0][j].x, v.c[1][j].x, v.c[0][j].y, v.c[1][j].y, x.x, x.y); mma(acc[0][c], v.c[0][j].z, v.c[1][j].z, v.c[0][j].w, v.c[1][j].w, x.z, x.w); } }
};
template <int CT, class F> struct SB { uint4 x[XS][CT][F::P][32]; float ex[EXR][F::ROWS]; uint32_t flag; };
template <int CT, class F, bool MLP>
__device__ __forceinline__ void finish(float (&ex)[EXR][F::ROWS], const float (&acc)[F::H][CT][4], const Args& a, const Mat& mt, int b, int M) {
    constexpr int NT = NW * 32, NR = F::ROWS; const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5, g = l >> 2, t = l & 3; const float sc = (MLP ? a.m[wp >> 2].g : mt.g) * (F::H == 2 ? 1024.f : 1.f); const float* o = &ex[0][0];
    for (int m0 = 0; m0 < M; m0 += EXR) {
        const int m1 = min(M, m0 + EXR); __syncthreads();
#pragma unroll
        for (int h = 0; h < F::H; h++)
#pragma unroll
            for (int c = 0; c < CT; c++)
#pragma unroll
                for (int u = 0; u < 4; u++) { const int m = c * 8 + 2 * t + (u & 1), n = wp * 16 * F::H + h * 16 + g + 8 * (u >> 1); if (m >= m0 && m < m1) ex[m - m0][n] = acc[h][c][u] * sc; }
        __syncthreads();
        if (MLP) {
            for (int e = tid; e < (m1 - m0) * 16; e += NT) {
                const int m = m0 + (e >> 4), n = (e & 15) * 8; const float* G = o + (e >> 4) * NR + n; const float* U = G + 128; uint32_t z[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const float g0 = rnd(G[2 * u]), g1 = rnd(G[2 * u + 1]), u0 = rnd(U[2 * u]), u1 = rnd(U[2 * u + 1]);
                    const __nv_bfloat162 p = __floats2bfloat162_rn(rnd(g0 / (1.f + expf(-g0))) * u0, rnd(g1 / (1.f + expf(-g1))) * u1); z[u] = *reinterpret_cast<const uint32_t*>(&p);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(mt.y) + (size_t)m * mt.n + b * 128 + n) = make_uint4(z[0], z[1], z[2], z[3]);
            }
        } else if (mt.f32) {
            for (int e = tid; e < (m1 - m0) * (NR / 4); e += NT) { const int m = m0 + e / (NR / 4), n = b * NR + e % (NR / 4) * 4; if (n < mt.n) *reinterpret_cast<uint4*>(reinterpret_cast<float*>(mt.y) + (size_t)m * mt.n + n) = reinterpret_cast<const uint4*>(o)[e]; }
        } else {
            for (int e = tid; e < (m1 - m0) * (NR / 8); e += NT) { const int m = m0 + e / (NR / 8), n = b * NR + e % (NR / 8) * 8; if (n >= mt.n) continue; const float* f = o + e * 8; uint32_t z[4];
#pragma unroll
                for (int u = 0; u < 4; u++) { const __nv_bfloat162 p = __floats2bfloat162_rn(f[2 * u], f[2 * u + 1]); z[u] = *reinterpret_cast<const uint32_t*>(&p); }
                *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(mt.y) + (size_t)m * mt.n + n) = make_uint4(z[0], z[1], z[2], z[3]); }
        }
    }
}
template <int CT, class F, bool MLP>
__device__ __forceinline__ void gemme(SB<CT, F>& sb, const Args& a, const bf16* X, int K, int M) {
    PDL_LAUNCH;
    constexpr int NT = NW * 32, NC = F::COLS, XP = NC / 8, H = F::H;                                                    // XP: 16-byte pieces per row of activations and group
    const int nk = K / NC, jb = blockIdx.x, L = a.n / (int)gridDim.x, R = a.n % (int)gridDim.x;                        // the first R runs have L + 1 groups, the others L
    const int u0 = jb * L + min(jb, R), u1 = u0 + L + (jb < R);
    const int tid = threadIdx.x, l = tid & 31, wp = tid >> 5;
    typename F::T r[3];
    auto load = [&](typename F::T& v, int u) { F::load(v, a.m[0].w + (size_t)u * F::BYTES, wp, l); };
#pragma unroll
    for (int j = 0; j < 3; j++) load(r[j], min(u0 + j, u1 - 1));
    PDL_WAIT;
    for (int i = jb * NT + tid; i < a.dn; i += gridDim.x * NT) L2_DISCARD(a.dead + (size_t)i * 128);
    int rb = u0 / nk, qx = u0 % nk, mi = 0; uint32_t lo;       // row block at work, columns of the next group whose activations are fetched, matrix
    auto matrix = [&]() { if (!MLP) while (mi + 1 < a.nm && rb >= a.m[mi + 1].b0) mi++; lo = a.m[MLP ? wp >> 2 : mi].lo; };
    auto loadx = [&](int u) {
        if (u < u1) {
#pragma unroll
            for (int j = 0; j < (CT * 8 * XP + NT - 1) / NT; j++) { const int e = tid + j * NT, m = e / XP, p = e % XP; if (e < CT * 8 * XP) cpx(&sb.x[(u - u0) % XS][m >> 3][p % F::P][(m & 7) * 4 + p / F::P], X + (size_t)min(m, M - 1) * K + qx * NC + p * 8); }
            if (++qx == nk) qx = 0; }
        asm volatile("cp.async.commit_group;" ::: "memory"); };
    float acc[H][CT][4];
    auto zero = [&]() {
#pragma unroll
        for (int h = 0; h < H; h++)
#pragma unroll
            for (int c = 0; c < CT; c++) acc[h][c][0] = acc[h][c][1] = acc[h][c][2] = acc[h][c][3] = 0.f; };
    auto work = [&](const typename F::T& v, int u) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        loadx(u + 2);
        F::template step<CT>(acc, v, sb.x[(u - u0) % XS], l, lo);
        if (tid == 0 && a.used) atomicAdd(a.used, (uint32_t)(F::BYTES / 128)); };
    auto job = [&](int u) { return u < R * (L + 1) ? u / (L + 1) : R + (u - R * (L + 1)) / L; };                       // the run that group u is in
    auto slot = [&](int j) { return a.part + (size_t)((2 * j + ((j * L + min(j, R)) / nk != rb)) * H * CT) * NT + tid; };    // where run j leaves its sums of this row block
    matrix(); zero(); loadx(u0); loadx(u0 + 1);
    int u = u0, ph = 0;
    for (;;) {
        const int pe = min(u1, (rb + 1) * nk);                // this run's piece of the row block ends here
#pragma unroll 1
        for (;;) {
            if (ph == 0) { work(r[0], u); if (u + 3 < u1) load(r[0], u + 3); ph = 1; if (++u == pe) break; }
            if (ph == 1) { work(r[1], u); if (u + 3 < u1) load(r[1], u + 3); ph = 2; if (++u == pe) break; }
            work(r[2], u); if (u + 3 < u1) load(r[2], u + 3); ph = 0; if (++u == pe) break;
        }
        const int j0 = job(rb * nk), j1 = job(rb * nk + nk - 1); bool last = j0 == j1;
        if (!last) {                                          // cut row block: whoever comes last finishes it
            __syncthreads(); if (tid == 0) sb.flag = *(volatile uint32_t*)(a.cnt + rb) == (uint32_t)(j1 - j0); __syncthreads(); last = sb.flag;
            if (!last) {
                float4* o = slot(jb);
#pragma unroll
                for (int h = 0; h < H; h++)
#pragma unroll
                    for (int c = 0; c < CT; c++) o[(h * CT + c) * NT] = make_float4(acc[h][c][0], acc[h][c][1], acc[h][c][2], acc[h][c][3]);
                __threadfence(); __syncthreads(); if (tid == 0) sb.flag = atomicAdd(a.cnt + rb, 1u) == (uint32_t)(j1 - j0); __syncthreads(); last = sb.flag;
            }
            if (last) {
                __threadfence(); if (tid == 0) a.cnt[rb] = 0;
#pragma unroll
                for (int h = 0; h < H; h++) { float4 v[CT];
#pragma unroll 1
                    for (int j = j0; j <= j1; j++) { float4 p[CT]; const float4* o = slot(j);
                        if (j == jb)
#pragma unroll
                            for (int c = 0; c < CT; c++) p[c] = make_float4(acc[h][c][0], acc[h][c][1], acc[h][c][2], acc[h][c][3]);
                        else
#pragma unroll
                            for (int c = 0; c < CT; c++) p[c] = o[(h * CT + c) * NT];
                        if (j == j0)
#pragma unroll
                            for (int c = 0; c < CT; c++) v[c] = p[c];
                        else
#pragma unroll
                            for (int c = 0; c < CT; c++) { v[c].x += p[c].x; v[c].y += p[c].y; v[c].z += p[c].z; v[c].w += p[c].w; }
                    }
#pragma unroll
                    for (int c = 0; c < CT; c++) { acc[h][c][0] = v[c].x; acc[h][c][1] = v[c].y; acc[h][c][2] = v[c].z; acc[h][c][3] = v[c].w; }
                }
                __syncthreads();
                for (int j = j0; j <= j1; j++) if (j != jb) for (int i = tid; i < CT * 32 * H; i += NT) L2_DISCARD(reinterpret_cast<const uint8_t*>(slot(j) - tid) + i * 128);
            }
        }
        if (last) finish<CT, F, MLP>(sb.ex, acc, a, a.m[mi], rb - a.m[mi].b0, M);
        if (u == u1) break;
        rb++; matrix(); zero();
    }
}
// grid runs (at most a.n) x 256, dynamic shared memory 6144 CT + 16400 (bf16 weights: 3072 CT + 8208)
#define T32E(NAME, CT, F, MLP) extern "C" __global__ void __launch_bounds__(256) NAME(const Args a, const bf16* X, int K, int M) { extern __shared__ __align__(16) uint8_t sm[]; gemme<CT, F, MLP>(*reinterpret_cast<SB<CT, F>*>(sm), a, X, K, M); }
#define T32F(CT) T32E(gl_t32e_c##CT, CT, Q4<false>, false) T32E(gl_t32me_c##CT, CT, Q4<false>, true) T32E(gl_t32se_c##CT, CT, Q4<true>, false) T32E(gl_t32mse_c##CT, CT, Q4<true>, true)
T32F(1) T32F(2) T32F(4) T32F(5) T32F(6) T32F(7) T32F(8)
T32E(gl_b16_c2, 2, B16, false) T32E(gl_b16_c4, 4, B16, false) T32E(gl_b16_c8, 8, B16, false)
// bf16 [N][K] -> groups of 128 rows x 64 columns (B16). Rows past N are zero. grid (ceil(N / 128) * K / 64) x 256
extern "C" __global__ void gl_b16_pack(const uint4* W, int N, int K, uint4* D) {
    const int nk = K / 64, rb = blockIdx.x / nk, q = blockIdx.x % nk, x = threadIdx.x;
    for (int i = x; i < 1024; i += 256) { const int l = i & 31, j = i >> 5 & 3, wp = i >> 7, n = rb * 128 + wp * 16 + 8 * (j >> 1) + (l >> 2); D[(size_t)blockIdx.x * 1024 + i] = n < N ? W[(size_t)n * (K / 8) + q * 8 + 2 * (l & 3) + (j & 1)] : make_uint4(0, 0, 0, 0); }
}

// smallest and largest of nw * 4 scale bytes. out starts as (255, 0). grid B x 256
extern "C" __global__ void gl_t32_span(const uint8_t* S, size_t n, unsigned* out) {
    unsigned lo = 255, hi = 0; for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { lo = min(lo, (unsigned)S[i]); hi = max(hi, (unsigned)S[i]); }
    atomicMin(out, lo); atomicMax(out + 1, hi);
}
// codes [N][K/2] + scales [N][K/16] -> tiles. rb = weight rows per group (256, or 128 when two matrices share the groups: tiles t0 .. t0 + 3);
// lo >= 0: 6-bit scales from lo up. Rows past N have zero codes. grid (ceil(N / rb) * rb / 32 * K / 128) x 256
extern "C" __global__ void gl_t32_pack(const uint8_t* W, const uint8_t* S, int N, int K, int rb, int t0, int lo, uint8_t* D) {
    const int nk = K / 128, rt = blockIdx.x / nk, q = blockIdx.x % nk, tr = rb / 32, x = threadIdx.x; uint8_t* d = D + (((size_t)(rt / tr) * nk + q) * 8 + t0 + rt % tr) * tb(lo >= 0);
    for (int i = x; i < 2048; i += 256) { const int l = (i & 511) >> 4, n = rt * 32 + 8 * (i >> 9) + (l >> 2); d[i] = n < N ? W[(size_t)n * (K / 2) + (q * 128 + 32 * (l & 3)) / 2 + (i & 15)] : 0; }
    auto sc = [&](int l, int y) -> uint32_t { const int n = rt * 32 + 8 * (y >> 1) + (l >> 2); return n < N ? S[(size_t)n * (K / 16) + q * 8 + 2 * (l & 3) + (y & 1)] : max(lo, 0); };
    if (lo < 0) { d[2048 + x] = (uint8_t)sc(x >> 3, x & 7); return; }
    if (x < 32) { uint64_t v = 0; for (int y = 0; y < 8; y++) v |= (uint64_t)((sc(x, y) - lo) & 63u) << (6 * y); reinterpret_cast<uint32_t*>(d + 2048)[x] = (uint32_t)v; reinterpret_cast<uint16_t*>(d + 2176)[x] = (uint16_t)(v >> 32); }
}

// Prompt passes from the same tiles: 128 weight rows x 128 tokens per block (4 x 2 warps, each 32 rows x 64 tokens), 128 columns per stage, two
// stages in shared memory. Sums run in the order of gemm(), so a prompt pass and a decode pass give the same bits. rb, t0: see gl_t32_pack.
// grid (ceil(M / 128), ceil(N / 128)) x 256, dynamic shared memory 2 * (4 * 2304 + 128 * 272)
constexpr int PXS = 272, PX = 128 * PXS;                     // 272: padding against bank conflicts
// R (quality tests only): bit 0 = weights, bit 1 = activations rounded to the 4 significant bits of FP8 E4M3 (nearest, ties to even)
__device__ __forceinline__ uint32_t rnd8(uint32_t w) { return (w + 0x00070007u + ((w >> 4) & 0x00010001u)) & 0xFFF0FFF0u; }
template <bool S6, int R = 0, int AB = 0> __device__ __forceinline__ void prompt(const uint8_t* W, int rb, int t0, uint32_t lo, float gs, const bf16* X, bf16* Y, int N, int K, int M) { PDL_LAUNCH; PDL_WAIT;
    constexpr int TB = tb(S6), PW = 4 * TB, PST = PW + PX;
    extern __shared__ __align__(16) uint8_t sm[];
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, grp = bid / (8 * NB), fm = grp * 8, gm = min(8, MB - fm), rem = bid - grp * 8 * NB;
    const int m0 = (fm + rem % gm) * 128, n0 = (rem / gm) * 128;
    const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, wr = warp & 3, wc = warp >> 2;
    const int nk = K / 128, ntok = min(128, M - m0), nr = min(128, N - n0);
    const uint8_t* w = W + ((size_t)(n0 / rb) * nk * 8 + t0 + (rb == 256 ? (n0 >> 7 & 1) * 4 : 0)) * TB;
    auto stage = [&](int q) {
        uint8_t* b = sm + (q & 1) * PST;
        if (AB & 32) q &= 1; if (!(AB & 16) || q < 2) for (int i = tid; i < PW / 16; i += 256) cpx(b + 16 * i, w + (size_t)q * 8 * TB + 16 * i);
        if (!(AB & 8) || q < 2) for (int i = tid; i < 128 * 16; i += 256) cpx(b + PW + (i >> 4) * PXS + (i & 15) * 16, X + (size_t)(m0 + min(i >> 4, ntok - 1)) * K + q * 128 + (i & 15) * 8);
        asm volatile("cp.async.commit_group;" ::: "memory"); };
    float acc[2][8][4];
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 8; c++) acc[h][c][0] = acc[h][c][1] = acc[h][c][2] = acc[h][c][3] = 0.f;
    stage(0);
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (q + 1 < nk && (!(AB & 1) || q < 1)) stage(q + 1);
        const uint8_t* b = sm + (q & 1) * PST;
        const uint4* cw = reinterpret_cast<const uint4*>(b + wr * TB) + l; const uint8_t* sp = b + wr * TB + 2048; const uint2 s = S6 ? make_uint2(reinterpret_cast<const uint32_t*>(sp)[l], reinterpret_cast<const uint16_t*>(sp + 128)[l]) : reinterpret_cast<const uint2*>(sp)[l]; const uint8_t* xb = b + PW + wc * 64 * PXS + t * 64;
        const uint4 cc[4] = {cw[0], cw[32], cw[64], cw[96]};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 x[8];
#pragma unroll
            for (int c = 0; c < 8; c++) { x[c] = *reinterpret_cast<const uint4*>(xb + (c * 8 + g) * PXS + j * 16); if (R & 2) x[c] = make_uint4(rnd8(x[c].x), rnd8(x[c].y), rnd8(x[c].z), rnd8(x[c].w)); }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t ca = reinterpret_cast<const uint32_t*>(&cc[2 * h])[j], cb = reinterpret_cast<const uint32_t*>(&cc[2 * h + 1])[j];
                const __nv_bfloat162 sa = scale<S6>(s, 4 * h + (j >> 1), lo), sb = scale<S6>(s, 4 * h + 2 + (j >> 1), lo);
                uint32_t A[2][4];
                if (AB & 2) { for (int i = 0; i < 8; i++) A[i >> 2][i & 3] = (i & 1 ? cb : ca) + i; } else { dec4(ca, sa, A[0][0], A[0][2]); dec4(ca >> 16, sa, A[1][0], A[1][2]); dec4(cb, sb, A[0][1], A[0][3]); dec4(cb >> 16, sb, A[1][1], A[1][3]); }
                if (R & 1) for (int i = 0; i < 8; i++) A[i >> 2][i & 3] = rnd8(A[i >> 2][i & 3]);
#pragma unroll
                for (int c = 0; c < 8; c++) mma(acc[h][c], A[0][0], A[0][1], A[0][2], A[0][3], x[c].x, x[c].y);
#pragma unroll
                for (int c = 0; c < 8; c++) mma(acc[h][c], A[1][0], A[1][1], A[1][2], A[1][3], x[c].z, x[c].w);
            }
        }
        if (!(AB & 4)) __syncthreads();
    }
    if (AB & 4) __syncthreads();
    bf16* y = reinterpret_cast<bf16*>(sm); gs *= 1024.f;     // [token][128 + 8]
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 8; c++)
#pragma unroll
            for (int u = 0; u < 4; u++) y[(wc * 64 + c * 8 + 2 * t + (u & 1)) * (PXS / 2) + wr * 32 + h * 16 + g + 8 * (u >> 1)] = __float2bfloat16_rn(acc[h][c][u] * gs);
    __syncthreads();
    for (int i = tid; i < ntok * 16; i += 256) if ((i & 15) * 8 < nr) *reinterpret_cast<uint4*>(Y + (size_t)(m0 + (i >> 4)) * N + n0 + (i & 15) * 8) = reinterpret_cast<const uint4*>(y)[(i >> 4) * (PXS / 16) + (i & 15)];
}
#define PROMPT(NAME, S6) extern "C" __global__ void __launch_bounds__(256) NAME(const uint8_t* W, int rb, int t0, int lo, float gs, const bf16* X, bf16* Y, int N, int K, int M) { prompt<S6>(W, rb, t0, lo, gs, X, Y, N, K, M); }
PROMPT(gl_t32_prompt, false) PROMPT(gl_t32s_prompt, true)
#define PROMPTR(NAME, S6, R) extern "C" __global__ void __launch_bounds__(256) NAME(const uint8_t* W, int rb, int t0, int lo, float gs, const bf16* X, bf16* Y, int N, int K, int M) { prompt<S6, R>(W, rb, t0, lo, gs, X, Y, N, K, M); }
PROMPTR(gl_t32_prompt_r2, false, 2) PROMPTR(gl_t32s_prompt_r2, true, 2) PROMPTR(gl_t32_prompt_r3, false, 3) PROMPTR(gl_t32s_prompt_r3, true, 3)

// Prompt passes: 128 weight rows x 128 tokens per block (4 x 2 warps, each 32 rows x 64 tokens), 128 columns per stage, two stages in shared memory. The copy
// engine of the SM fills them (one bulk copy per token row and per weight tile), so that the copies stay out of the way of the warps' own loads.
// Same sums in the same order as prompt(): same bits. Up to 4 matrices per launch (rb = 256), or MLP: rows 0-63 of a block are gate, 64-127 up of the same
// outputs, and it writes bf16(bf16(silu(gate)) * up). grid (ceil(M / 128), row blocks of all matrices) x 256, dynamic shared memory BSM
constexpr int BST = PX + 4 * 2304, BSM = 2 * BST;
__device__ __forceinline__ uint32_t sadr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <bool S6, bool MLP, int AB = 0> __device__ __forceinline__ void bulk(const Args& a, const bf16* X, int K, int M) { PDL_LAUNCH; PDL_WAIT;
    constexpr int TB = tb(S6);
    extern __shared__ __align__(16) uint8_t sm[]; __shared__ __align__(8) uint64_t bar[4];             // 0, 1: the stage has arrived; 2, 3: its place is free again
    const int MB = gridDim.x, NB = gridDim.y, bid = blockIdx.x + blockIdx.y * MB, grp = bid / (8 * NB), fm = grp * 8, gm = min(8, MB - fm), rem = bid - grp * 8 * NB;
    const int m0 = (fm + rem % gm) * 128, nb = rem / gm; int mi = 0; if (!MLP) while (mi + 1 < a.nm && nb >= a.m[mi + 1].b0) mi++;
    const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, wr = warp & 3, wc = warp >> 2;
    const Mat& mt = a.m[MLP ? wr >> 1 : mi]; const uint32_t lo = mt.lo; const float gs = mt.g * 1024.f;
    const int nk = K / 128, ntok = min(128, M - m0), rb = nb - a.m[mi].b0, n0 = rb * (MLP ? 64 : 128), N = a.m[mi].n;
    const uint8_t* w = a.m[mi].w + (size_t)(rb >> 1) * nk * 8 * TB;
    if (tid == 0) { for (int i = 0; i < 4; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sadr(&bar[i])), "r"(8) : "memory"); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(X) + (size_t)(m0 / 128) * nk * PX;
    auto stage = [&](int q) {                                // threads 0-3 of the loading warp a quarter of the token rows each, 4-7 a weight tile each
        if (l >= 8) return; uint8_t* b = sm + (q & 1) * BST; const uint32_t br = sadr(&bar[q & 1]); const int i = l & 3;
        const uint8_t* src = l < 4 ? xp + (size_t)q * PX + i * (PX / 4) : w + ((size_t)q * 8 + (MLP ? (rb & 1) * 2 + (i & 1) + (i >> 1) * 4 : (rb & 1) * 4 + i)) * TB;
        const uint32_t dst = sadr(b + (l < 4 ? i * (PX / 4) : PX + i * TB)), n = l < 4 ? PX / 4 : TB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(br), "r"(n) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(br) : "memory"); };
    float acc[2][8][4];
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 8; c++) acc[h][c][0] = acc[h][c][1] = acc[h][c][2] = acc[h][c][3] = 0.f;
    auto wait = [](uint64_t* b, int phase) { asm volatile("{\n .reg .pred p;\n W1: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W1;\n}" :: "r"(sadr(b)), "r"(phase & 1) : "memory"); };
    if (warp == 8) {
#pragma unroll 1
        for (int q = 0; q < nk; q++) { if (q > 1) wait(&bar[2 + (q & 1)], (q - 2) >> 1); stage(q); }
        __syncthreads(); __syncthreads(); return; }
#pragma unroll 1
    for (int q = 0; q < nk; q++) {
        wait(&bar[q & 1], q >> 1);
        const uint8_t* b = sm + (q & 1) * BST; const uint8_t* xb = b + wc * 64 * PXS + t * 64; const uint8_t* wb = b + PX + wr * TB;
        const uint4* cw = reinterpret_cast<const uint4*>(wb) + l; const uint8_t* sp = wb + 2048;
        const uint2 s = S6 ? make_uint2(reinterpret_cast<const uint32_t*>(sp)[l], reinterpret_cast<const uint16_t*>(sp + 128)[l]) : reinterpret_cast<const uint2*>(sp)[l];
        const uint4 cc[4] = {cw[0], cw[32], cw[64], cw[96]};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 x[8];
#pragma unroll
            for (int c = 0; c < 8; c++) x[c] = *reinterpret_cast<const uint4*>(xb + (c * 8 + g) * PXS + j * 16);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t ca = reinterpret_cast<const uint32_t*>(&cc[2 * h])[j], cb = reinterpret_cast<const uint32_t*>(&cc[2 * h + 1])[j];
                const __nv_bfloat162 sa = scale<S6>(s, 4 * h + (j >> 1), lo), sb = scale<S6>(s, 4 * h + 2 + (j >> 1), lo);
                uint32_t A[2][4];
                dec4(ca, sa, A[0][0], A[0][2]); dec4(ca >> 16, sa, A[1][0], A[1][2]); dec4(cb, sb, A[0][1], A[0][3]); dec4(cb >> 16, sb, A[1][1], A[1][3]);
#pragma unroll
                for (int c = 0; c < 8; c++) mma(acc[h][c], A[0][0], A[0][1], A[0][2], A[0][3], x[c].x, x[c].y);
#pragma unroll
                for (int c = 0; c < 8; c++) mma(acc[h][c], A[1][0], A[1][1], A[1][2], A[1][3], x[c].z, x[c].w);
            }
        }
        if (l == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sadr(&bar[2 + (q & 1)])) : "memory");
    }
    __syncthreads();
    bf16* y = reinterpret_cast<bf16*>(sm);                   // [token][128 + 8]
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 8; c++)
#pragma unroll
            for (int u = 0; u < 4; u++) y[(wc * 64 + c * 8 + 2 * t + (u & 1)) * (PXS / 2) + wr * 32 + h * 16 + g + 8 * (u >> 1)] = __float2bfloat16_rn(acc[h][c][u] * gs);
    __syncthreads();
    const int np = MLP ? 8 : 16, nr = min(np * 8, N - n0); bf16* Y = reinterpret_cast<bf16*>(a.m[mi].y);
    for (int i = tid; i < ntok * np; i += 256) { const int tk = i / np, c = (i % np) * 8; if (c >= nr) continue;
        const uint4* p = reinterpret_cast<const uint4*>(y + tk * (PXS / 2) + c); uint4 v = p[0];
        if (MLP) { const uint4 up = p[8]; uint32_t* o = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
            for (int j = 0; j < 4; j++) { const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&v)[j]), u = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&up)[j]);
                const __nv_bfloat162 r = __floats2bfloat162_rn(rnd(f.x / (1.f + expf(-f.x))) * u.x, rnd(f.y / (1.f + expf(-f.y))) * u.y); o[j] = *reinterpret_cast<const uint32_t*>(&r); } }
        // the activations go straight into the blocks that the next multiply reads
        if (MLP) *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(Y) + ((size_t)(m0 >> 7) * (N / 128) + (rb >> 1)) * PX + tk * PXS + ((rb & 1) * 64 + c) * 2) = v;
        else *reinterpret_cast<uint4*>(Y + (size_t)(m0 + tk) * N + n0 + c) = v; }
}
#define BULK(NAME, S6, MLP) extern "C" __global__ void __launch_bounds__(288) NAME(const Args a, const bf16* X, int K, int M) { bulk<S6, MLP>(a, X, K, M); }
BULK(gl_t32_wide, false, false) BULK(gl_t32s_wide, true, false) BULK(gl_t32m_wide, false, true) BULK(gl_t32ms_wide, true, true)

#define PROMPTA(AB) extern "C" __global__ void __launch_bounds__(256) gl_t32_prompt_a##AB(const uint8_t* W, int rb, int t0, int lo, float gs, const bf16* X, bf16* Y, int N, int K, int M) { prompt<false, 0, AB>(W, rb, t0, lo, gs, X, Y, N, K, M); }
PROMPTA(1) PROMPTA(2) PROMPTA(3) PROMPTA(4) PROMPTA(5) PROMPTA(6) PROMPTA(7) PROMPTA(8) PROMPTA(16) PROMPTA(32)
