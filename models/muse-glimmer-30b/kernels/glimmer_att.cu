// Muse Glimmer: attention of a decode pass (draft trees, 1..64 rows per slot) in one launch per layer: Q/K norms, rotary positions, K/V store and
// attention. gl_attn_red (glimmer.cu) then merges the splits. Original work.
//
// Rows of one slot: the pending token at position P, then the nodes of its draft tree. Byte d of a row's path is the node it has at position
// P + 1 + d (255: none). Keys are read in tiles of 32 by absolute position; tile t belongs to split t % ns and a split adds its tiles in order,
// so a row's result does not depend on the rows it shares a pass with. Keys of the pass itself are computed in place by the blocks that need them.
// Queries (3.87) and keys are normalised, so a score lies within +-3.87 sqrt(128) = 43.8 and its exponential fits a float as it is: the weights
// need no running maximum, and a split's partial result is a plain sum.
// grid (KV heads, row blocks, splits) x 256: 8 rows x 16 query heads per block, one warp per row.
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
#define RND(x) B2F(F2B(x))
constexpr int NKV = 2, NQ = 32, HPK = 16, PL = 64, PT = 132;             // KV heads, query heads, queries per KV head, path bytes per row, floats per partial
struct AttArgs {
    const bf16 *Q, *K, *V; bf16 *KC, *VC; const int* rpos; const int4* blk; const int2* own; const uint8_t* path; const float2* tab;
    float* tmp; int cap, win, rope; float qs; uint32_t* used;            // used: lines of 128 B consumed so far (gl_ahead follows it), or null
    uint8_t* dead; int dn;                                               // dn lines from dead on are done with once this kernel runs (the input of Q, K, V)
};                                                                       // blk = (first row, rows, slot, P); own = (first row of the slot, its rows)
// a key or value is read once per pass: its line in L2 is free for others afterwards
__device__ __forceinline__ void cp16(void* d, const void* s, uint64_t once) { asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s), "l"(once) : "memory"); }
__device__ __forceinline__ uint32_t pk(float a, float b) { const __nv_bfloat162 x = __floats2bfloat162_rn(a, b); return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float2 un(uint32_t x) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x)); }
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// sin and cos of every row's position, once per pass. grid rows x 64
extern "C" __global__ void gl_rope(const int* rpos, const float* __restrict__ inv_freq, float2* tab) { PDL_ENTRY
    float s, c; sincosf((float)rpos[blockIdx.x] * inv_freq[threadIdx.x], &s, &c); tab[blockIdx.x * 64 + threadIdx.x] = make_float2(s, c);
}
constexpr int BC = 32, STG = 3;                                          // keys per tile; tiles held in shared memory
struct yes { static constexpr bool value = true; }; struct no { static constexpr bool value = false; };
#ifndef KS
#define KS 32
#endif
#ifndef PER_SM
#define PER_SM 1
#endif
constexpr int WR = 16;                                                   // 16-byte pieces of a 128-value row; piece p of row k lies at p ^ (k & 7): no bank conflicts
extern "C" __global__ void __maxnreg__(216) gl_att(const AttArgs a) { PDL_LAUNCH;
    __shared__ __align__(16) uint4 sm[STG][2][BC][WR];                   // [stage][K, V][key][piece]; the pass's own keys take two stages: [K, V][64 rows]
    const int kh = blockIdx.x, sp = blockIdx.z, ns = gridDim.z, tid = threadIdx.x, w = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3;
    const int4 bk = a.blk[blockIdx.y];
    const int P = bk.w, k0 = a.win ? max(0, P + 1 - a.win) : 0, t0 = k0 / BC, tp = P / BC;
    const int tf = t0 + ((sp - t0) % ns + ns) % ns;                      // first tile of this split
    const bf16* kc = a.KC + ((size_t)bk.z * a.cap * NKV + kh) * 128; const bf16* vc = a.VC + ((size_t)bk.z * a.cap * NKV + kh) * 128;
    uint64_t once; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(once));
    auto load = [&](int st, int tl) {                                    // committed keys of tile tl (positions < P)
        const int kb = tl * BC, cn = min(BC, P - kb);
#pragma unroll
        for (int j = 0; j < 2 * BC * WR / 256; j++) {
            const int i = tid + j * 256, kv = i / (BC * WR), kk = i / WR % BC, pc = i % WR;
            if (kk < cn) cp16(&sm[st][kv][kk][pc ^ (kk & 7)], (kv ? vc : kc) + (size_t)(kb + kk) * NKV * 128 + pc * 8, once);
        }
        asm volatile("cp.async.commit_group;" ::: "memory"); };
    // tiles before the one that holds P are complete and were stored by earlier passes: their loads may start while the previous kernel still runs
    if (tf < tp) load(0, tf); else asm volatile("cp.async.commit_group;" ::: "memory");
    if (tf + ns < tp) load(1, tf + ns); else asm volatile("cp.async.commit_group;" ::: "memory");
    PDL_WAIT;
    { const int nb = gridDim.x * gridDim.y * gridDim.z, b = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x; for (int i = b * 256 + tid; i < a.dn; i += nb * 256) L2_DISCARD(a.dead + (size_t)i * 128); }
    const int2 own = a.own[blockIdx.y];
    const bool has = w < bk.y; const int r = bk.x + (has ? w : 0), p = a.rpos[r], lo = a.win ? max(0, p + 1 - a.win) : 0;
    const uint8_t* path = a.path + r * PL;
    // queries of this warp: row r, heads kh * 16 + g and + 8; lane t has values 16 s + 2 t, + 1, + 8, + 9
    uint32_t qa[8][4];
    {
        float f[8][2][4]; float ss[2] = {0.f, 0.f};
        const uint32_t* q = reinterpret_cast<const uint32_t*>(a.Q + (size_t)(r * NQ + kh * HPK) * 128);
#pragma unroll
        for (int s = 0; s < 8; s++)
#pragma unroll
            for (int h = 0; h < 2; h++) { const uint32_t* b = q + (g + 8 * h) * 64 + s * 8 + t; const float2 x = un(b[0]), y = un(b[4]); f[s][h][0] = x.x; f[s][h][1] = x.y; f[s][h][2] = y.x; f[s][h][3] = y.y; ss[h] += (x.x * x.x + x.y * x.y) + (y.x * y.x + y.y * y.y); }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            ss[h] += __shfl_xor_sync(~0u, ss[h], 1); ss[h] += __shfl_xor_sync(~0u, ss[h], 2); const float ri = 1.0f / sqrtf(ss[h] / 128.f + 1e-5f);
#pragma unroll
            for (int s = 0; s < 8; s++)
#pragma unroll
                for (int j = 0; j < 4; j++) f[s][h][j] = RND(RND(f[s][h][j] * ri) * a.qs);
        }
        if (a.rope) {
            const float2* tb = a.tab + r * 64;
#pragma unroll
            for (int s = 0; s < 4; s++)
#pragma unroll
                for (int j = 0; j < 4; j++) { const float2 sc = tb[s * 16 + 2 * t + (j & 1) + 8 * (j >> 1)];
#pragma unroll
                    for (int h = 0; h < 2; h++) { const float x = f[s][h][j], y = f[s + 4][h][j]; f[s][h][j] = x * sc.y - y * sc.x; f[s + 4][h][j] = y * sc.y + x * sc.x; } }
        }
#pragma unroll
        for (int s = 0; s < 8; s++) { qa[s][0] = pk(f[s][0][0], f[s][0][1]); qa[s][1] = pk(f[s][1][0], f[s][1][1]); qa[s][2] = pk(f[s][0][2], f[s][0][3]); qa[s][3] = pk(f[s][1][2], f[s][1][3]); }
    }
    float o[16][4], lr[2] = {0.f, 0.f};
#pragma unroll
    for (int n = 0; n < 16; n++) { o[n][0] = 0.f; o[n][1] = 0.f; o[n][2] = 0.f; o[n][3] = 0.f; }
    const uint4* ownk = &sm[STG - 2][0][0][0]; const uint4* ownv = ownk + 64 * WR;
    // one tile, KS keys at a time: keys and values in stage st. tail = the tile holds positions from P on, mask = a row may not see all of it
    auto tile = [&](int st, int kb, auto tail_, auto mask_) {
        constexpr bool tail = decltype(tail_)::value, mask = decltype(mask_)::value;
        if (!has) return;
        const uint4* K0 = &sm[st][0][0][0]; const uint4* V0 = &sm[st][1][0][0];
        // where this warp finds key kb + kr, or a row it masks anyway: the address of piece 0 and the piece order (row & 7)
        auto at = [&](const uint4* c, const uint4* n, int kr, int& x) -> uint32_t {
            const uint4* b = c + kr * WR; x = kr & 7;
            if constexpr (tail) { const int d = kb + kr - P; if (d >= 0) { const int q = d == 0 ? 0 : (d <= PL ? path[d - 1] + 1 : 256), e = q < 64 ? q : 0; b = n + e * WR; x = e & 7; } }
            return (uint32_t)__cvta_generic_to_shared(b); };
#pragma unroll
        for (int h = 0; h < BC / KS; h++) {
            float sc[KS / 8][4]; uint32_t ka[KS / 8]; int kx[KS / 8]; const int hf = (l >> 3) & 1;
#pragma unroll
            for (int n = 0; n < KS / 8; n++) { sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f; ka[n] = at(K0, ownk, h * KS + n * 8 + (l & 7), kx[n]); }
#pragma unroll
            for (int s = 0; s < 8; s++)
#pragma unroll
                for (int n = 0; n < KS / 8; n++) {
                    uint32_t b0, b1; const uint32_t ad = ka[n] + (((s * 2 + hf) ^ kx[n]) << 4);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(ad));
                    mma(sc[n], qa[s], b0, b1);
                }
            constexpr float S = 0.08838834764831845f * 1.4426950408889634f;  // 1 / sqrt(128), and exp(x) = 2^(x log2 e)
            uint32_t pa[KS / 16][4];
#pragma unroll
            for (int s = 0; s < KS / 16; s++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int n = 2 * s + j; bool ok[2] = {true, true};
                    if constexpr (mask) { const int kp = kb + h * KS + n * 8 + 2 * t; ok[0] = kp >= lo && kp <= p; ok[1] = kp + 1 >= lo && kp + 1 <= p; }
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        float x = ex2(sc[n][2 * i] * S), y = ex2(sc[n][2 * i + 1] * S); if constexpr (mask) { x = ok[0] ? x : 0.f; y = ok[1] ? y : 0.f; }
                        const uint32_t u = pk(x, y); pa[s][2 * j + i] = u; lr[i] += __uint_as_float(u << 16) + __uint_as_float(u & 0xffff0000u);
                    }
                }
#pragma unroll
            for (int s = 0; s < KS / 16; s++) {
                int vx; const uint32_t va = at(V0, ownv, h * KS + s * 16 + (l & 15), vx);
#pragma unroll
                for (int n = 0; n < 16; n++) {
                    uint32_t b0, b1; const uint32_t ad = va + ((n ^ vx) << 4);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(ad));
                    mma(o[n], pa[s], b0, b1);
                }
            }
        } };
    const int lm = a.win ? P + PL + 1 - a.win : 0;                       // from here on every row of the pass sees every committed key
    int st = 0, tl = tf; const bool count = a.used && tid == 0 && bk.x == own.x;      // the first row block of a slot counts, each KV head half a tile
    for (; tl < tp; tl += ns, st = st == STG - 1 ? 0 : st + 1) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const int nx = tl + 2 * ns; if (nx < tp) load(st == 0 ? 2 : st - 1, nx); else asm volatile("cp.async.commit_group;" ::: "memory");
        if (tl * BC < lm) tile(st, tl * BC, no(), yes()); else tile(st, tl * BC, no(), no());
        if (count) atomicAdd(a.used, BC * NKV * 512u / NKV / 128u);
        __syncthreads();
    }
    int deep = 0; for (int i = 0; i < own.y; i++) deep = max(deep, a.rpos[own.x + i] - P);
    const int te = (P + deep) / BC;                                      // last tile with keys of this pass
    if (tl <= te) {
        // keys and values of the pass itself: norm, rotary, into shared memory; one warp per row
        for (int i = w; i < own.y; i += 8) {
            const int rr = own.x + i; float v[4]; float ss = 0.f; const bf16* k = a.K + (size_t)(rr * NKV + kh) * 128; const bf16* vv = a.V + (size_t)(rr * NKV + kh) * 128;
#pragma unroll
            for (int j = 0; j < 4; j++) { v[j] = B2F(k[l + 32 * j]); ss += v[j] * v[j]; }
#pragma unroll
            for (int q = 16; q > 0; q >>= 1) ss += __shfl_xor_sync(~0u, ss, q);
            const float ri = 1.0f / sqrtf(ss / 128.f + 1e-5f);
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = RND(v[j] * ri);
            if (a.rope)
#pragma unroll
                for (int j = 0; j < 2; j++) { const float2 sc = a.tab[rr * 64 + l + 32 * j]; const float x = v[j], y = v[j + 2]; v[j] = x * sc.y - y * sc.x; v[j + 2] = y * sc.y + x * sc.x; }
#pragma unroll
            for (int j = 0; j < 4; j++) { const int d = l + 32 * j, e = (i * WR + ((d >> 3) ^ (i & 7))) * 8 + (d & 7);
                reinterpret_cast<bf16*>(const_cast<uint4*>(ownk))[e] = F2B(v[j]); reinterpret_cast<bf16*>(const_cast<uint4*>(ownv))[e] = vv[d]; }
        }
        for (; tl <= te; tl += ns) {
            load(0, tl); asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (tl == tp && bk.x == own.x)                               // one block per slot and KV head stores them
                for (int i = tid; i < own.y * WR; i += 256) { const int k = i / WR, pc = i % WR; const size_t e = (size_t)(P + k) * NKV * 128 + pc * 8;
                    *reinterpret_cast<uint4*>(const_cast<bf16*>(kc) + e) = ownk[k * WR + (pc ^ (k & 7))]; *reinterpret_cast<uint4*>(const_cast<bf16*>(vc) + e) = ownv[k * WR + (pc ^ (k & 7))]; }
            tile(0, tl * BC, yes(), yes());
            if (count && tl == tp) atomicAdd(a.used, BC * NKV * 512u / NKV / 128u);
            __syncthreads();
        }
    }
    // partials: (0, sum of the weights, o[128]) per row, head and split
    if (has)
#pragma unroll
        for (int i = 0; i < 2; i++) {
            lr[i] += __shfl_xor_sync(~0u, lr[i], 1); lr[i] += __shfl_xor_sync(~0u, lr[i], 2); float* d = a.tmp + ((size_t)(r * NQ + kh * HPK + g + 8 * i) * ns + sp) * PT;
            if (t == 0) { d[0] = 0.f; d[1] = lr[i]; }
#pragma unroll
            for (int n = 0; n < 16; n++) *reinterpret_cast<float2*>(d + 4 + n * 8 + 2 * t) = make_float2(o[n][2 * i], o[n][2 * i + 1]);
        }
}
