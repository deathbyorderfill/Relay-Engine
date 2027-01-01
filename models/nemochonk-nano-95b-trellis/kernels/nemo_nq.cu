// NemoChonk Nano: routed experts in our own arrangement of the FITQ 2.0 trellis codes (written from the format specification, FORMAT.md v2.0, (c) 2026 Morrowmake, CC BY 4.0).
// An expert's record: off1[256], off2[256] (u32: code << 24 | place in units of 16 bytes), s1[4096], s2[4096] (fp16, scale of a neuron x 256), then the codes.
//   * Neurons are sorted by importance; each group of 16 has its own code (0 .. 6 bits) in both matrices.
//   * W1 (768 -> 4096): group = 48 sequences, one per tile of 16 neurons x 16 inputs. W2 (4096 -> 768): group = 16 strips of 3 sequences, one strip per neuron, so that a neuron at zero is never read.
//   * A sequence is 256 weights: a ring of coarse bits (32 v bytes in all), then planes of fine bits.
// Inputs are whole numbers (one scale per 128 columns), neurons are not rounded. The rotations of inputs and outputs are folded into the down and up projections.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
constexpr int REC_S1 = 2048, REC_S2 = REC_S1 + 8192;
struct NqTab { const uint8_t* rec; };
__device__ __forceinline__ void cp16nq(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void cp8nq(void* d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void mma_i8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifndef B2F
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)
#endif
// codes 1 .. 11 = 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6 bits
constexpr uint32_t M4 = 0x0F0F0F0Fu;
__host__ __device__ constexpr int bytes_of(int c) { return c == 11 ? 192 : 16 * c; }                                      // of one sequence
__host__ __device__ constexpr int V_of(int c) { return c == 1 ? 16 : c <= 3 ? 8 : 4; }                                    // weights per step
__host__ __device__ constexpr int K_of(int c) { return c == 3 ? 12 : c == 5 || c == 9 ? 10 : c == 7 ? 6 : 8; }             // coarse bits per step
__host__ __device__ constexpr int F_of(int c) { return c == 6 ? 1 : c >= 7 && c <= 9 ? 2 : c == 10 ? 3 : c == 11 ? 4 : 0; }  // fine bits per weight
__device__ __forceinline__ float2 cu_of(int c) {                                                                         // centre, unit
    switch (c) {
        case 1: return make_float2(1.5f, 0.7529288530349731f);    case 2: return make_float2(7.5f, 0.20955482125282288f);  case 3: return make_float2(15.f, 0.15032513439655304f);
        case 4: return make_float2(22.5f, 0.1252448558807373f);   case 5: return make_float2(22.5f, 0.13025465607643127f); case 6: return make_float2(19.f, 0.14904826879501343f);
        case 7: return make_float2(21.f, 0.14546477794647217f);   case 8: return make_float2(28.5f, 0.12019883841276169f); case 9: return make_float2(28.5f, 0.12347698956727982f);
        case 10: return make_float2(114.5f, 0.033017490059137344f); case 11: return make_float2(120.f, 0.0354977548122406f); default: return make_float2(0.f, 0.f);
    }
}
__device__ __forceinline__ uint32_t k0(int s) { return s == 0 ? 0xA4B0A0D3u : s == 1 ? 0x56A38BFBu : s == 2 ? 0x67BC822Du : 0xED744423u; }
__device__ __forceinline__ uint32_t k1(int s) { return s == 0 ? 0xCA260199u : s == 1 ? 0xE0A3BAE7u : s == 2 ? 0x30541CA5u : 0x6764AA37u; }
// coarse window that ends with step t of the ring at w
template <int C> __device__ __forceinline__ uint32_t window(const uint32_t* w, int t) {
    constexpr int K = K_of(C), NW = 256 / V_of(C) * K / 32;
    const int e = (t + 1) * K, i = (e - 1) >> 5, r = e - 32 * i;
    const uint32_t lo = w[i], hi = w[i == 0 ? NW - 1 : i - 1], x = __funnelshift_rc(lo, hi, 32 - r);
    return C == 7 ? x & 0xFFFFFFu : x;
}
// the eight weights 8 h .. 8 h + 7 (h = 0 .. 31) of the sequence at w, one per byte
template <int C> __device__ __forceinline__ uint2 eight(const uint32_t* w, int h) {
    if (C == 1) { const int t = h >> 1; const uint32_t a = window<C>(w, t) * k0(t & 3) >> (4 * (h & 1)); return make_uint2(a & 0x03030303u, a >> 2 & 0x03030303u); }
    if (C == 2) { const uint32_t a = window<C>(w, h) * k0(h & 3); return make_uint2(a & M4, a >> 4 & M4); }
    if (C == 3) { const uint32_t x = window<C>(w, h), a = x * k0(h & 3), b = x * k1(h & 3); return make_uint2((a & M4) + (a >> 4 & M4), (b & M4) + (b >> 4 & M4)); }
    uint32_t o[2];
    const uint32_t* f = w + 256 / 4 * K_of(C) / 32;
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int t = 2 * h + j, p = (h & 1) * 2 + j; const uint32_t x = window<C>(w, t), a = x * k0(p); uint32_t q = (a & M4) + (a >> 4 & M4);
        if (C != 6 && C != 7) { const uint32_t b = x * k1(p); q += b & M4; if (C == 11) q += b >> 4 & M4; }
        if (C == 6) q += (f[t >> 3] >> (t & 7) & 0x01010101u) << 3;
        if (F_of(C) == 2) q += (f[t >> 2] >> (2 * p) & 0x03030303u) << 2;
        if (C == 11) q = 3 * q + 4 * (f[t >> 1] >> (4 * j) & M4);
        if (C == 10) {
            const uint32_t* g = f + 3 * (t >> 3); const int s = t & 7;
            const uint32_t y = s < 6 ? g[s >> 1] >> (3 * (s & 1)) & 0x07070707u : s == 6 ? (g[0] >> 6 & 0x03030303u) | (g[1] >> 4 & 0x04040404u) : (g[1] >> 7 & 0x01010101u) | (g[2] >> 5 & 0x06060606u);
            q = 4 * q + 7 * y;
        }
        o[j] = q;
    }
    return make_uint2(o[0], o[1]);
}
template <int N> struct IC { static constexpr int value = N; };
template <class F> __device__ __forceinline__ void with_code(int c, F&& f) {
    switch (c) {
        case 1: f(IC<1>()); break;  case 2: f(IC<2>()); break;  case 3: f(IC<3>()); break;  case 4: f(IC<4>()); break;
        case 5: f(IC<5>()); break;  case 6: f(IC<6>()); break;  case 7: f(IC<7>()); break;  case 8: f(IC<8>()); break;
        case 9: f(IC<9>()); break;  case 10: f(IC<10>()); break; case 11: f(IC<11>()); break; default: break;
    }
}

// ---------------------------------------------------------------- inputs -> whole numbers: Xq [m][768], Xs [m][8]: scales of the 6 blocks of 128, [6] = sum over all columns x scale.  grid m, block 192
extern "C" __global__ void nq_x(const bf16* __restrict__ Z, int8_t* __restrict__ Xq, float* __restrict__ Xs) { PDL_ENTRY
    __shared__ float su[6];
    const int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const uint2 v = reinterpret_cast<const uint2*>(Z + (size_t)m * 768)[tid]; const uint32_t u[2] = {v.x, v.y};
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = __uint_as_float((i & 1) ? u[i >> 1] & 0xFFFF0000u : u[i >> 1] << 16);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, o));
    const float s = fmaxf(a, 1e-20f) * (1.f / 127.f), inv = 1.f / s;
    uint32_t p = 0; int t = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) { const int q = max(-127, min(127, __float2int_rn(x[i] * inv))); p |= ((uint32_t)q & 255u) << (8 * i); t += q; }
    reinterpret_cast<uint32_t*>(Xq + (size_t)m * 768)[tid] = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(~0u, t, o);
    if (l == 0) { Xs[(size_t)m * 8 + w] = s; su[w] = (float)t * s; }
    __syncthreads();
    if (tid == 0) Xs[(size_t)m * 8 + 6] = ((((su[0] + su[1]) + su[2]) + su[3]) + su[4]) + su[5];
}

// ---------------------------------------------------------------- stage 1: A[pair][4096] = act(W1 x) for the pairs of an entry (expert, start, count <= 8 CT)
// grid (64 / NW, entries), block 32 NW: warp w of block b takes the groups NW b + w + 64 j. The codes come in thirds of a group (256 inputs), three buffers, two on their way while one is multiplied.
constexpr int E1_ST = 3, E1_B = 16 * 192, X_ROW = 832;    // rows 64 bytes off a multiple of 128 and every other pair 8 further: 8 rows x 4 tiles touch each bank once
__device__ __forceinline__ int xrow(int m) { return m * X_ROW + (m >> 1 & 1) * 8; }
__host__ __device__ constexpr int NW_of(int CT) { return CT <= 2 ? 8 : 4; }                                                // warps of a block (at most 99 KB of shared memory)
template <int CT> struct E1 { uint8_t w[NW_of(CT)][E1_ST][E1_B]; uint8_t x[CT * 8 * X_ROW]; float xs[CT * 8][8]; bf16 out[NW_of(CT)][CT * 8][16]; };
template <int CT> __device__ __forceinline__ void e1(E1<CT>& sm, const NqTab* tab, const int* ent, const int* nexp, const int* prs, const int8_t* Xq, const float* Xs, bf16* A, uint16_t* Mk) {
    constexpr int NW = NW_of(CT), NT = NW * 32;
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec); const __half* s1 = reinterpret_cast<const __half*>(rec + REC_S1);
    {   // inputs: TP threads per token, all copies on their way at once
        constexpr int TP = NT / (CT * 8); const int m = tid / TP, c0 = tid % TP;
        if (m < cnt) {
            const size_t row = prs[st + m] / 10; const uint2* x = reinterpret_cast<const uint2*>(Xq + row * 768); uint8_t* d = sm.x + xrow(m);
#pragma unroll
            for (int c = c0; c < c0 + 96; c += TP) cp8nq(d + c * 8, x + c);
            float v[(8 + TP - 1) / TP];
#pragma unroll
            for (int i = 0; i < (8 + TP - 1) / TP; i++) v[i] = c0 + i * TP < 8 ? Xs[row * 8 + c0 + i * TP] : 0.f;
#pragma unroll
            for (int i = 0; i < (8 + TP - 1) / TP; i++) if (c0 + i * TP < 8) sm.xs[m][c0 + i * TP] = v[i];
        } else {
#pragma unroll
            for (int c = c0; c < 8; c += TP) sm.xs[m][c] = 0.f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const int n0 = blockIdx.x * NW + wp;
    uint32_t of[4]; __half sg[4][2];
#pragma unroll
    for (int j = 0; j < 4; j++) { of[j] = off[n0 + 64 * j]; sg[j][0] = s1[(n0 + 64 * j) * 16 + g]; sg[j][1] = s1[(n0 + 64 * j) * 16 + g + 8]; }
    auto load = [&](int q) {
        if (q < 12) {
            const int jq = q / 3; const uint32_t o = jq == 0 ? of[0] : jq == 1 ? of[1] : jq == 2 ? of[2] : of[3]; const int by = (o >> 24) ? bytes_of(o >> 24) : 0;                                  // 16 sequences
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + (q % 3) * 16 * by; uint8_t* d = sm.w[wp][q % E1_ST];
            for (int i = l; i < by; i += 32) cp16nq(d + 16 * i, s + 16 * i);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0); load(1);
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();
    const int no = (cnt + 7) >> 3;
    float fa[CT][4];
#pragma unroll 1
    for (int q = 0; q < 12; q++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
        load(q + 2);
        const int j = q / 3, th = q % 3, code = (j == 0 ? of[0] : j == 1 ? of[1] : j == 2 ? of[2] : of[3]) >> 24; const uint8_t* b = sm.w[wp][q % E1_ST];
        if (th == 0)
#pragma unroll
            for (int c = 0; c < CT; c++) fa[c][0] = fa[c][1] = fa[c][2] = fa[c][3] = 0.f;
        with_code(code, [&](auto ic) {
            constexpr int C = decltype(ic)::value, BY = bytes_of(C);
#pragma unroll 1
            for (int h = 0; h < 2; h++) {                                      // a block of 128 columns: two rounds of 4 tiles
                int ia[CT][4];
#pragma unroll
                for (int c = 0; c < CT; c++) ia[c][0] = ia[c][1] = ia[c][2] = ia[c][3] = 0;
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const int tile = 8 * h + 4 * s + t; const uint32_t* w = reinterpret_cast<const uint32_t*>(b + tile * BY); const int col = (th * 16 + tile) * 16;
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const uint2 lo = eight<C>(w, 2 * g + k), hi = eight<C>(w, 2 * (g + 8) + k);
#pragma unroll
                        for (int c = 0; c < CT; c++) if (CT <= 2 || c < no) { const uint2 x = *reinterpret_cast<const uint2*>(sm.x + xrow(c * 8 + g) + col + 8 * k); mma_i8(ia[c], lo.x, hi.x, lo.y, hi.y, x.x, x.y); }
                    }
                }
#pragma unroll
                for (int c = 0; c < CT; c++) { const float a = sm.xs[c * 8 + 2 * t][2 * th + h], d = sm.xs[c * 8 + 2 * t + 1][2 * th + h]; fa[c][0] = fmaf((float)ia[c][0], a, fa[c][0]); fa[c][1] = fmaf((float)ia[c][1], d, fa[c][1]); fa[c][2] = fmaf((float)ia[c][2], a, fa[c][2]); fa[c][3] = fmaf((float)ia[c][3], d, fa[c][3]); }
            }
        });
        if (th < 2) continue;
        const int n = (n0 + 64 * j) * 16; const float2 cu = cu_of(code); const __half h0 = j == 0 ? sg[0][0] : j == 1 ? sg[1][0] : j == 2 ? sg[2][0] : sg[3][0], h1 = j == 0 ? sg[0][1] : j == 1 ? sg[1][1] : j == 2 ? sg[2][1] : sg[3][1];
        const float sa = __half2float(h0) * (cu.y * (1.f / 256.f)), sb = __half2float(h1) * (cu.y * (1.f / 256.f)); uint32_t mk = 0;
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float h = code ? (fa[c][i] - cu.x * sm.xs[c * 8 + 2 * t + (i & 1)][6]) * (i < 2 ? sa : sb) : 0.f, y = fmaxf(0.f, 16.f * tanhf(h * 0.0625f));
                sm.out[wp][c * 8 + 2 * t + (i & 1)][g + (i < 2 ? 0 : 8)] = __float2bfloat16_rn(y * y);
                if (y > 0.f && c * 8 + 2 * t + (i & 1) < cnt) mk |= 1u << (g + (i < 2 ? 0 : 8));
            }
        if (Mk) { const uint32_t v = __reduce_or_sync(~0u, mk); if (l == 0) Mk[(size_t)blockIdx.y * 256 + (n >> 4)] = (uint16_t)v; }
        __syncwarp();
        for (int i = l; i < cnt * 2; i += 32) *reinterpret_cast<uint4*>(A + (size_t)prs[st + (i >> 1)] * 4096 + n + (i & 1) * 8) = *reinterpret_cast<const uint4*>(&sm.out[wp][i >> 1][(i & 1) * 8]);
        __syncwarp();
    }
}
extern __shared__ __align__(16) uint8_t nq_sm[];
struct E1_8 : E1<8> { uint32_t mkh[4][2]; };
// 8-warp (256-thread) prefill stage 1 for CT = 8 (64 tokens/tile): half 0 runs h=0 (tiles 0..7), half 1 runs h=1 (tiles 8..15) -> 0 duplicate decode, 2x warps/SM
extern "C" __global__ void __launch_bounds__(256, 1) nq_e1_8(const NqTab* tab, const int* ent, const int* nexp, const int* prs, const int8_t* Xq, const float* Xs, bf16* A, uint16_t* Mk) { PDL_ENTRY
    E1_8& sm = *reinterpret_cast<E1_8*>(nq_sm);
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int tid = threadIdx.x, wp = tid >> 5, w4 = wp & 3, half = wp >> 2, l = tid & 31, g = l >> 2, t = l & 3;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec); const __half* s1 = reinterpret_cast<const __half*>(rec + REC_S1);
    {   // 256 threads / 64 tokens = 4 threads per token
        const int m = tid >> 2, c0 = tid & 3;
        if (m < cnt) {
            const size_t row = prs[st + m] / 10; const uint2* x = reinterpret_cast<const uint2*>(Xq + row * 768); uint8_t* d = sm.x + xrow(m);
#pragma unroll
            for (int c = c0; c < c0 + 96; c += 4) cp8nq(d + c * 8, x + c);
            sm.xs[m][c0] = Xs[row * 8 + c0]; sm.xs[m][c0 + 4] = Xs[row * 8 + c0 + 4];
        } else {
            sm.xs[m][c0] = 0.f; sm.xs[m][c0 + 4] = 0.f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const int n0 = blockIdx.x * 4 + w4, l64 = (half << 5) | l;
    uint32_t of[4]; __half sg[4][2];
#pragma unroll
    for (int j = 0; j < 4; j++) { of[j] = off[n0 + 64 * j]; sg[j][0] = s1[(n0 + 64 * j) * 16 + g]; sg[j][1] = s1[(n0 + 64 * j) * 16 + g + 8]; }
    auto load = [&](int q) {
        if (q < 12) {
            const int jq = q / 3; const uint32_t o = jq == 0 ? of[0] : jq == 1 ? of[1] : jq == 2 ? of[2] : of[3]; const int by = (o >> 24) ? bytes_of(o >> 24) : 0;
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + (q % 3) * 16 * by; uint8_t* d = sm.w[w4][q % E1_ST];
            for (int i = l64; i < by; i += 64) cp16nq(d + 16 * i, s + 16 * i);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0); load(1);
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();
    const int no = (cnt + 7) >> 3;
    float fa[8][4];
#pragma unroll 1
    for (int q = 0; q < 12; q++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        load(q + 2);
        const int j = q / 3, th = q % 3, code = (j == 0 ? of[0] : j == 1 ? of[1] : j == 2 ? of[2] : of[3]) >> 24; const uint8_t* b = sm.w[w4][q % E1_ST];
        if (th == 0)
#pragma unroll
            for (int c = 0; c < 8; c++) fa[c][0] = fa[c][1] = fa[c][2] = fa[c][3] = 0.f;
        with_code(code, [&](auto ic) {
            constexpr int C = decltype(ic)::value, BY = bytes_of(C);
            int ia[8][4];
#pragma unroll
            for (int c = 0; c < 8; c++) ia[c][0] = ia[c][1] = ia[c][2] = ia[c][3] = 0;
#pragma unroll
            for (int s = 0; s < 2; s++) {
                const int tile = 8 * half + 4 * s + t; const uint32_t* w = reinterpret_cast<const uint32_t*>(b + tile * BY); const int col = (th * 16 + tile) * 16;
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const uint2 lo = eight<C>(w, 2 * g + k), hi = eight<C>(w, 2 * (g + 8) + k);
#pragma unroll
                    for (int c = 0; c < 8; c++) if (c < no) { const uint2 x = *reinterpret_cast<const uint2*>(sm.x + xrow(c * 8 + g) + col + 8 * k); mma_i8(ia[c], lo.x, hi.x, lo.y, hi.y, x.x, x.y); }
                }
            }
#pragma unroll
            for (int c = 0; c < 8; c++) { const int cm = c * 8 + 2 * t; const float a = sm.xs[cm][2 * th + half], d = sm.xs[cm + 1][2 * th + half]; fa[c][0] = fmaf((float)ia[c][0], a, fa[c][0]); fa[c][1] = fmaf((float)ia[c][1], d, fa[c][1]); fa[c][2] = fmaf((float)ia[c][2], a, fa[c][2]); fa[c][3] = fmaf((float)ia[c][3], d, fa[c][3]); }
        });
        if (th < 2) continue;
        // Exchange partial sums across h=0 and h=1 using sm.out[w4] (2048 B = 512 floats = 4 chunks x 32 lanes x 4 floats)
        float* tmp = reinterpret_cast<float*>(&sm.out[w4][0][0]);
        if (half == 1) {
#pragma unroll
            for (int c = 0; c < 4; c++) { const int o = (c * 32 + l) * 4; tmp[o] = fa[c][0]; tmp[o + 1] = fa[c][1]; tmp[o + 2] = fa[c][2]; tmp[o + 3] = fa[c][3]; }
        }
        __syncthreads();
        if (half == 0) {
#pragma unroll
            for (int c = 0; c < 4; c++) { const int o = (c * 32 + l) * 4; fa[c][0] += tmp[o]; fa[c][1] += tmp[o + 1]; fa[c][2] += tmp[o + 2]; fa[c][3] += tmp[o + 3]; }
        }
        __syncthreads();
        if (half == 0) {
#pragma unroll
            for (int c = 0; c < 4; c++) { const int o = (c * 32 + l) * 4; tmp[o] = fa[4 + c][0]; tmp[o + 1] = fa[4 + c][1]; tmp[o + 2] = fa[4 + c][2]; tmp[o + 3] = fa[4 + c][3]; }
        }
        __syncthreads();
        if (half == 1) {
#pragma unroll
            for (int c = 0; c < 4; c++) { const int o = (c * 32 + l) * 4; fa[4 + c][0] += tmp[o]; fa[4 + c][1] += tmp[o + 1]; fa[4 + c][2] += tmp[o + 2]; fa[4 + c][3] += tmp[o + 3]; }
        }
        __syncthreads();
        const int n = (n0 + 64 * j) * 16; const float2 cu = cu_of(code); const __half h0 = j == 0 ? sg[0][0] : j == 1 ? sg[1][0] : j == 2 ? sg[2][0] : sg[3][0], h1 = j == 0 ? sg[0][1] : j == 1 ? sg[1][1] : j == 2 ? sg[2][1] : sg[3][1];
        const float sa = __half2float(h0) * (cu.y * (1.f / 256.f)), sb = __half2float(h1) * (cu.y * (1.f / 256.f)); uint32_t mk = 0;
        const int c_off = half * 4;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float* fv = half == 0 ? fa[c] : fa[4 + c];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int m = (c_off + c) * 8 + 2 * t + (i & 1);
                const float h = code ? (fv[i] - cu.x * sm.xs[m][6]) * (i < 2 ? sa : sb) : 0.f, y = fmaxf(0.f, 16.f * tanhf(h * 0.0625f));
                sm.out[w4][m][g + (i < 2 ? 0 : 8)] = __float2bfloat16_rn(y * y);
                if (y > 0.f && m < cnt) mk |= 1u << (g + (i < 2 ? 0 : 8));
            }
        }
        if (Mk) { const uint32_t v = __reduce_or_sync(~0u, mk); if (l == 0) sm.mkh[w4][half] = v; }
        __syncwarp();
        const int m_lo = half * 32, m_hi = min(cnt, m_lo + 32);
        for (int i = l; i < max(0, m_hi - m_lo) * 2; i += 32) {
            const int rm = m_lo + (i >> 1);
            *reinterpret_cast<uint4*>(A + (size_t)prs[st + rm] * 4096 + n + (i & 1) * 8) = *reinterpret_cast<const uint4*>(&sm.out[w4][rm][(i & 1) * 8]);
        }
        if (Mk) { __syncthreads(); if (half == 0 && l == 0) Mk[(size_t)blockIdx.y * 256 + (n >> 4)] = (uint16_t)(sm.mkh[w4][0] | sm.mkh[w4][1]); }
    }
}
#define NQ_E1(CT) extern "C" __global__ void nq_e1_##CT(const NqTab* tab, const int* ent, const int* nexp, const int* prs, const int8_t* Xq, const float* Xs, bf16* A, uint16_t* Mk) { PDL_ENTRY e1<CT>(*reinterpret_cast<E1<CT>*>(nq_sm), tab, ent, nexp, prs, Xq, Xs, A, Mk); }
NQ_E1(1) NQ_E1(2) NQ_E1(4)
static_assert(sizeof(E1<1>) <= 82 * 1024 && sizeof(E1<2>) <= 90 * 1024 && sizeof(E1<4>) <= 68 * 1024 && sizeof(E1_8) <= 99 * 1024, "NQ_KERNELS in nemo.rs");

// ---------------------------------------------------------------- stage 2: O[pair][768] = W2 a, reading only the strips of neurons that are not zero
// A warp takes every 8th block of 32 neurons in rising order; four strips are on their way while it adds the four before; the 8 sums are added in order.  grid (P, 1), block 256
// Bytes become floats without a conversion (those run at a fraction of the normal rate): M + w is put together from the bits, M x goes out again with the centre.
__host__ __device__ constexpr float M_of(int c) { return c >= 10 ? 256.f : 128.f; }                                        // the weights of codes 10 and 11 need all 8 bits
template <int C> __device__ __forceinline__ float mw(uint32_t u, int i) {
    if (C >= 10) return __uint_as_float(0x43800000u | (u >> (8 * i) & 255u) << 15);
    return __uint_as_float(__byte_perm(u, 0x43000000u, i == 0 ? 0x7044 : i == 1 ? 0x7144 : i == 2 ? 0x7244 : 0x7344));
}
constexpr int E2_CH = 4, E2_B = 3 * 192;
template <int CH> struct E2T { union { uint8_t w[8][2 * CH][E2_B]; float red[8][256]; }; uint16_t k[8][512], a[8][512]; uint32_t off[256]; __half s2[4096]; };
template <int CH> __device__ __forceinline__ void e2_full(E2T<CH>& sm, const NqTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) {
    const int pid = prs[blockIdx.x], tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const uint8_t* rec = tab[ids[pid]].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)pid * 4096;
    int cnt = 0; uint16_t av[16]; bool on[16];
#pragma unroll
    for (int j = 0; j < 16; j++) av[j] = ap[(j * 8 + wp) * 32 + l];
    { const uint32_t o = off[tid]; const uint4 a = reinterpret_cast<const uint4*>(s2)[tid], b = reinterpret_cast<const uint4*>(s2)[tid + 256]; sm.off[tid] = o; reinterpret_cast<uint4*>(sm.s2)[tid] = a; reinterpret_cast<uint4*>(sm.s2)[tid + 256] = b; }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) on[j] = (av[j] & 0x7FFFu) != 0 && (sm.off[((j * 8 + wp) * 32 + l) >> 4] >> 24) != 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const uint32_t m = __ballot_sync(~0u, on[j]);
        if (on[j]) { const int at = cnt + __popc(m & ((1u << l) - 1u)); sm.k[wp][at] = (uint16_t)((j * 8 + wp) * 32 + l); sm.a[wp][at] = av[j]; }
        cnt += __popc(m);
    }
    __syncwarp();
    auto load = [&](int i0) {
#pragma unroll
        for (int c = 0; c < CH; c++) if (i0 + c < cnt) {
            const int n = sm.k[wp][i0 + c]; const uint32_t o = sm.off[n >> 4]; const int by = 3 * bytes_of(o >> 24);
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + (n & 15) * by; uint8_t* d = sm.w[wp][(i0 + c) % (2 * CH)];
            for (int i = l * 16; i < by; i += 512) cp16nq(d + i, s + i);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[3][8], ctr = 0.f;
#pragma unroll
    for (int i = 0; i < 24; i++) acc[i >> 3][i & 7] = 0.f;
    load(0);
#pragma unroll 1
    for (int i0 = 0; i0 < cnt; i0 += CH) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        load(i0 + CH);
#pragma unroll 1
        for (int c = 0; c < CH; c++) {
            if (i0 + c >= cnt) break;
            const int n = sm.k[wp][i0 + c], code = sm.off[n >> 4] >> 24; const float2 cu = cu_of(code);
            const float x = __uint_as_float((uint32_t)sm.a[wp][i0 + c] << 16) * __half2float(sm.s2[n]) * (cu.y * (1.f / 256.f)); ctr = fmaf(x, cu.x + M_of(code), ctr);
            const uint8_t* b = sm.w[wp][(i0 + c) % (2 * CH)];
            with_code(code, [&](auto ic) {
                constexpr int C = decltype(ic)::value;
#pragma unroll
                for (int r = 0; r < 3; r++) {
                    const uint2 v = eight<C>(reinterpret_cast<const uint32_t*>(b + r * bytes_of(C)), l); const uint32_t u[2] = {v.x, v.y};
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[r][i] = fmaf(mw<C>(u[i >> 2], i & 3), x, acc[r][i]);
                }
            });
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int r = 0; r < 3; r++) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) sm.red[wp][l * 8 + i] = acc[r][i] - ctr;
        __syncthreads();
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) s += sm.red[g][tid];
        O[(size_t)pid * 768 + r * 256 + tid] = s;
    }
}
extern "C" __global__ void __launch_bounds__(256) nq_e2(const NqTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    e2_full<4>(*reinterpret_cast<E2T<4>*>(nq_sm), tab, ids, prs, A, O);
}
extern "C" __global__ void __launch_bounds__(256, 2) nq_e2_c2(const NqTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    e2_full<2>(*reinterpret_cast<E2T<2>*>(nq_sm), tab, ids, prs, A, O);
}
// 3-way output-split stage 2 for small M (P <= 32): grid (P, 3), block 256, 37 KB smem -> 2 blocks/SM = 96 concurrent blocks on GB10
struct E2S { union { uint8_t w[8][2 * E2_CH][192]; float red[8][256]; }; uint16_t k[8][512], a[8][512]; uint32_t off[256]; __half s2[4096]; };
extern "C" __global__ void __launch_bounds__(256, 2) nq_e2_s3(const NqTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    E2S& sm = *reinterpret_cast<E2S*>(nq_sm);
    const int pid = prs[blockIdx.x], r = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const uint8_t* rec = tab[ids[pid]].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)pid * 4096;
    int cnt = 0; uint16_t av[16]; bool on[16];
#pragma unroll
    for (int j = 0; j < 16; j++) av[j] = ap[(j * 8 + wp) * 32 + l];
    { const uint32_t o = off[tid]; const uint4 a = reinterpret_cast<const uint4*>(s2)[tid], b = reinterpret_cast<const uint4*>(s2)[tid + 256]; sm.off[tid] = o; reinterpret_cast<uint4*>(sm.s2)[tid] = a; reinterpret_cast<uint4*>(sm.s2)[tid + 256] = b; }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 16; j++) on[j] = (av[j] & 0x7FFFu) != 0 && (sm.off[((j * 8 + wp) * 32 + l) >> 4] >> 24) != 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const uint32_t m = __ballot_sync(~0u, on[j]);
        if (on[j]) { const int at = cnt + __popc(m & ((1u << l) - 1u)); sm.k[wp][at] = (uint16_t)((j * 8 + wp) * 32 + l); sm.a[wp][at] = av[j]; }
        cnt += __popc(m);
    }
    __syncwarp();
    auto load = [&](int i0) {
#pragma unroll
        for (int c = 0; c < E2_CH; c++) if (i0 + c < cnt) {
            const int n = sm.k[wp][i0 + c]; const uint32_t o = sm.off[n >> 4]; const int by = bytes_of(o >> 24);
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + ((n & 15) * 3 + r) * by; uint8_t* d = sm.w[wp][(i0 + c) % (2 * E2_CH)];
            if (l * 16 < by) cp16nq(d + l * 16, s + l * 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[8], ctr = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    load(0);
#pragma unroll 1
    for (int i0 = 0; i0 < cnt; i0 += E2_CH) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        load(i0 + E2_CH);
#pragma unroll 1
        for (int c = 0; c < E2_CH; c++) {
            if (i0 + c >= cnt) break;
            const int n = sm.k[wp][i0 + c], code = sm.off[n >> 4] >> 24; const float2 cu = cu_of(code);
            const float x = __uint_as_float((uint32_t)sm.a[wp][i0 + c] << 16) * __half2float(sm.s2[n]) * (cu.y * (1.f / 256.f)); ctr = fmaf(x, cu.x + M_of(code), ctr);
            const uint8_t* b = sm.w[wp][(i0 + c) % (2 * E2_CH)];
            with_code(code, [&](auto ic) {
                constexpr int C = decltype(ic)::value;
                const uint2 v = eight<C>(reinterpret_cast<const uint32_t*>(b), l); const uint32_t u[2] = {v.x, v.y};
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] = fmaf(mw<C>(u[i >> 2], i & 3), x, acc[i]);
            });
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) sm.red[wp][l * 8 + i] = acc[i] - ctr;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int g = 0; g < 8; g++) s += sm.red[g][tid];
    O[(size_t)pid * 768 + r * 256 + tid] = s;
}
static_assert(sizeof(E2T<4>) <= 62 * 1024 && sizeof(E2T<2>) <= 44 * 1024 && sizeof(E2S) <= 38 * 1024, "NQ_KERNELS in nemo.rs");

// ---------------------------------------------------------------- stage 2 for prompts: a tile (expert, start, count <= 64) decodes every strip once
// nq_list: the neurons that are not zero for some token of the tile, in runs of one code padded to 16, cut into windows of 32; their values x scale as whole numbers 0 .. 255 with one
// scale per token and 32 windows.  Lst [tile][LMAX] u16 (0xFFFF = padding), Lw [tile] windows, Xp: tile at (start + 8 tile) LMAX bytes: [window][R = count rounded up to 8][32], Sc [start + 8 tile + token][8]: 5 scales, [7] = centre sum.
constexpr int LMAX = 4096 + 11 * 32, SEG = 32;             // 136 + windows; runs are padded to 16, the end to 32
__device__ __forceinline__ void st_cs_u8(uint8_t* p, uint8_t v) { asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(p), "r"((uint32_t)v) : "memory"); }
struct NL { uint16_t k[LMAX]; float s2f[4096]; float cx[256]; };
template <bool PAIRS> __device__ __forceinline__ void list_t(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const bf16* __restrict__ A, const uint16_t* __restrict__ Mk, uint16_t* __restrict__ Lst, int* __restrict__ Lw, uint8_t* __restrict__ Xp, float* __restrict__ Sc) {
    NL& sm = *reinterpret_cast<NL*>(nq_sm);
    const int j = blockIdx.x; if (j >= *nexp) return;
    const int lb = PAIRS ? ((threadIdx.x >> 2 & 3) * 2 + (threadIdx.x >> 4 & 1)) * 4 + (threadIdx.x & 3) : threadIdx.x & 31;                 // place of this lane's neuron in a row
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31;       // 256 threads
    if (cnt == 0) return;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const int code = off[tid] >> 24; const uint32_t f = code ? Mk[(size_t)j * 256 + tid] : 0;                    // thread: a group of 16 neurons
    const float2 cu = cu_of(code);
    const float gcy = cu.y * (1.f / 256.f);
    sm.cx[tid] = cu.x;
    {   // precompute s2[n] * (cu.y / 256) once per tile (16 neurons per thread)
        const uint4 a = reinterpret_cast<const uint4*>(s2)[2 * tid], b = reinterpret_cast<const uint4*>(s2)[2 * tid + 1];
        const __half* ha = reinterpret_cast<const __half*>(&a); const __half* hb = reinterpret_cast<const __half*>(&b);
        float* dst = sm.s2f + tid * 16;
#pragma unroll
        for (int i = 0; i < 8; i++) { dst[i] = __half2float(ha[i]) * gcy; dst[8 + i] = __half2float(hb[i]) * gcy; }
    }
    __syncthreads();
    // place of this group's neurons: runs by falling code, groups in order
    __shared__ int c8[8]; int at = 0, mine = 0;
#pragma unroll 1
    for (int c = 11; c >= 1; c--) {
        int v = code == c ? __popc(f) : 0, pre = 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, v, o); if (l >= o) v += u; }      // sums up to and with this lane
        if (l == 31) c8[wp] = v;
        __syncthreads();
        int all = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) { if (w < wp) pre += c8[w]; all += c8[w]; }
        if (code == c) mine = at + pre + v - __popc(f);
        const int end = at + all, to = (end + 15) & ~15;
        for (int i = end; i < to; i++) if (i - end == tid) sm.k[i] = 0xFFFF;
        at = to;
        __syncthreads();
    }
    for (int i = 0; i < 16; i++) if (f >> i & 1) sm.k[mine + __popc(f & ((1u << i) - 1u))] = (uint16_t)(tid * 16 + i);
    const int tot = (at + 31) & ~31; if (at < tot && tid < 16) sm.k[at + tid] = 0xFFFF;
    __syncthreads();
    const int nwin = tot >> 5;
    if (tid == 0) Lw[j] = nwin;
    for (int i = tid; i < tot; i += 256) Lst[(size_t)j * LMAX + i] = sm.k[i];
    const int R = (cnt + 7) & ~7; const size_t b0 = (size_t)(st + 8 * j); uint8_t* X = Xp + b0 * LMAX;
    for (int m = wp; m < R; m += 8) {                                                                          // a warp per token
        if (m >= cnt) {
            for (int w = 0; w < nwin; w++) st_cs_u8(X + (size_t)w * R * 32 + m * 32 + lb, 0);
            if (l < 8) Sc[(b0 + m) * 8 + l] = 0.f;
            continue;
        }
        const bf16* a = A + (size_t)prs[st + m] * 4096; float ctr = 0.f;
        for (int w0 = 0, g = 0; w0 < nwin; w0 += SEG, g++) {
            const int nw = min(SEG, nwin - w0); float mx = 0.f, v[SEG];
            if (nw == SEG) {
#pragma unroll
                for (int w = 0; w < SEG; w++) {
                    const int n = sm.k[(w0 + w) * 32 + l];
                    float val = 0.f;
                    if (n != 0xFFFF) { val = __bfloat162float(__ldg(&a[n])) * sm.s2f[n]; mx = fmaxf(mx, val); }
                    v[w] = val;
                }
            } else {
#pragma unroll
                for (int w = 0; w < SEG; w++) {
                    float val = 0.f;
                    if (w < nw) {
                        const int n = sm.k[(w0 + w) * 32 + l];
                        if (n != 0xFFFF) { val = __bfloat162float(__ldg(&a[n])) * sm.s2f[n]; mx = fmaxf(mx, val); }
                    }
                    v[w] = val;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
            const float s = fmaxf(mx, 1e-20f) * (1.f / 255.f), inv = 1.f / s;
            float cseg = 0.f;
            if (nw == SEG) {
#pragma unroll
                for (int w = 0; w < SEG; w++) {
                    const int n = sm.k[(w0 + w) * 32 + l], q = min(255, __float2int_rn(v[w] * inv));
                    st_cs_u8(X + (size_t)(w0 + w) * R * 32 + m * 32 + lb, (uint8_t)q);
                    if (n != 0xFFFF) cseg = fmaf((float)q, sm.cx[n >> 4], cseg);
                }
            } else {
#pragma unroll
                for (int w = 0; w < SEG; w++) if (w < nw) {
                    const int n = sm.k[(w0 + w) * 32 + l], q = min(255, __float2int_rn(v[w] * inv));
                    st_cs_u8(X + (size_t)(w0 + w) * R * 32 + m * 32 + lb, (uint8_t)q);
                    if (n != 0xFFFF) cseg = fmaf((float)q, sm.cx[n >> 4], cseg);
                }
            }
            ctr = fmaf(cseg, s, ctr);
            if (l == 0) Sc[(b0 + m) * 8 + g] = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ctr += __shfl_xor_sync(~0u, ctr, o);
        if (l == 0) Sc[(b0 + m) * 8 + 7] = ctr;
    }
}
extern "C" __global__ void __launch_bounds__(256) nq_list(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const bf16* __restrict__ A, const uint16_t* __restrict__ Mk, uint16_t* __restrict__ Lst, int* __restrict__ Lw, uint8_t* __restrict__ Xp, float* __restrict__ Sc) { PDL_ENTRY list_t<false>(tab, ent, nexp, prs, A, Mk, Lst, Lw, Xp, Sc); }
extern "C" __global__ void __launch_bounds__(256) nq_list2(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const bf16* __restrict__ A, const uint16_t* __restrict__ Mk, uint16_t* __restrict__ Lst, int* __restrict__ Lw, uint8_t* __restrict__ Xp, float* __restrict__ Sc) { PDL_ENTRY list_t<true>(tab, ent, nexp, prs, A, Mk, Lst, Lw, Xp, Sc); }
__device__ __forceinline__ void mma_u8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tr4nq(const uint32_t* a, uint32_t* o) {
    const uint32_t t0 = __byte_perm(a[0], a[1], 0x5140), t1 = __byte_perm(a[0], a[1], 0x7362), t2 = __byte_perm(a[2], a[3], 0x5140), t3 = __byte_perm(a[2], a[3], 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410); o[1] = __byte_perm(t0, t2, 0x7632); o[2] = __byte_perm(t1, t3, 0x5410); o[3] = __byte_perm(t1, t3, 0x7632);
}
// grid (3, tiles), block 256 (8 warps): half 0 processes even windows w=0,2,4..., half 1 processes odd windows w=1,3,5... (0 duplicate decode, 2x warps/SM)
struct E2P { uint8_t w[4][32][192]; uint8_t x[4][64][32]; float o[64][256]; uint32_t off[256]; uint8_t c[4][2]; };
extern "C" __global__ void __launch_bounds__(256, 1) nq_e2p(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const uint16_t* __restrict__ Lst, const int* __restrict__ Lw, const uint8_t* __restrict__ Xp, const float* __restrict__ Sc, float* __restrict__ O) { PDL_ENTRY
    E2P& sm = *reinterpret_cast<E2P*>(nq_sm);
    const int j = blockIdx.y, r = blockIdx.x; if (j >= *nexp) return;
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2];
    const int tid = threadIdx.x, wp = tid >> 5, w4 = wp & 3, half = wp >> 2, tid4 = (w4 << 5) | (tid & 31);
    const int l = tid & 31, g = l >> 2, t = l & 3, R = (cnt + 7) & ~7, no = R >> 3, nw = Lw[j], h = 8 * w4 + g;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const uint16_t* L = Lst + (size_t)j * LMAX; const size_t b0 = (size_t)(st + 8 * j); const uint8_t* X = Xp + b0 * LMAX;
    for (int i = tid; i < R * 256; i += 256) sm.o[i >> 8][i & 255] = 0.f;
    sm.off[tid] = off[tid];
    int la = half < nw ? L[half * 32 + l] : 0;
    int lb = (2 + half) < nw ? L[(2 + half) * 32 + l] : 0;
    __syncthreads();
    auto load_pair = [&](int w0) {
        const int w = w0 + half;
        if (w < nw) {
            const int s = ((w0 & 2) | half); const int n = la;
            if (n != 0xFFFF) {
                const uint32_t of = sm.off[n >> 4]; const int by = bytes_of(of >> 24); const uint8_t* p = rec + ((size_t)(of & 0xFFFFFFu) << 4) + ((n & 15) * 3 + r) * by;
                for (int i = w4 * 16; i < by; i += 64) cp16nq(sm.w[s][l] + i, p + i);
            }
            if (w4 == 0 && (l & 15) == 0) sm.c[s][l >> 4] = n == 0xFFFF ? 0 : sm.off[n >> 4] >> 24;
            for (int i = tid4; i < R * 2; i += 128) cp16nq(sm.x[s][i >> 1] + 16 * (i & 1), X + (size_t)w * R * 32 + i * 16);
        }
        la = lb; lb = (w0 + 4 + half) < nw ? L[(w0 + 4 + half) * 32 + l] : 0;
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_pair(0);
    int c[8][4][4];
#pragma unroll
    for (int i = 0; i < 128; i++) c[i >> 4][i >> 2 & 3][i & 3] = 0;
#pragma unroll 1
    for (int w0 = 0; w0 < nw; w0 += 2) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_pair(w0 + 2);
        const int w = w0 + half;
        if (w < nw) {
            const int s = ((w0 & 2) | half); uint32_t a[4][4];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                uint32_t lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
                with_code(sm.c[s][k], [&](auto ic) {
                    constexpr int C = decltype(ic)::value;
#pragma unroll
                    for (int i = 0; i < 4; i++) { const uint2 v = eight<C>(reinterpret_cast<const uint32_t*>(sm.w[s][16 * k + 4 * t + i]), h); lo[i] = v.x; hi[i] = v.y; }
                });
                uint32_t p[4], q[4]; tr4nq(lo, p); tr4nq(hi, q);
#pragma unroll
                for (int i = 0; i < 4; i++) { a[i][2 * k] = p[i]; a[i][2 * k + 1] = q[i]; }
            }
#pragma unroll
            for (int n = 0; n < 8; n++) if (n < no) {
                const uint32_t* x = reinterpret_cast<const uint32_t*>(sm.x[s][n * 8 + g]); const uint32_t x0 = x[t], x1 = x[4 + t];
#pragma unroll
                for (int i = 0; i < 4; i++) mma_u8(c[n][i], a[i][0], a[i][1], a[i][2], a[i][3], x0, x1);
            }
        }
        if ((w0 & (SEG - 1)) == SEG - 2 || w0 + 2 >= nw) {
            const int seg = w0 / SEG;
            if (half == 0) {
#pragma unroll
                for (int n = 0; n < 8; n++) if (n < no)
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const int m = n * 8 + 2 * t + k; const float f = Sc[(b0 + m) * 8 + seg];
#pragma unroll
                        for (int i = 0; i < 4; i++) { sm.o[m][8 * h + i] += (float)c[n][i][k] * f; sm.o[m][8 * h + i + 4] += (float)c[n][i][2 + k] * f; c[n][i][k] = 0; c[n][i][2 + k] = 0; }
                    }
            }
            __syncthreads();
            if (half == 1) {
#pragma unroll
                for (int n = 0; n < 8; n++) if (n < no)
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const int m = n * 8 + 2 * t + k; const float f = Sc[(b0 + m) * 8 + seg];
#pragma unroll
                        for (int i = 0; i < 4; i++) { sm.o[m][8 * h + i] += (float)c[n][i][k] * f; sm.o[m][8 * h + i + 4] += (float)c[n][i][2 + k] * f; c[n][i][k] = 0; c[n][i][2 + k] = 0; }
                    }
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < cnt; m++) {
        const float ct = Sc[(b0 + m) * 8 + 7]; float* o = O + (size_t)prs[st + m] * 768 + r * 256;
        o[tid] = sm.o[m][tid] - ct;
    }
}
static_assert(sizeof(E2P) <= 98 * 1024 && sizeof(NL) <= 27 * 1024 && (LMAX / 32 + SEG - 1) / SEG <= 7, "NQ_KERNELS in nemo.rs");

// ================================================================ prompts: tiles of up to 128 tokens, 16 warps per block, sums in registers; a weight is decoded once for all tokens of its tile.
// Stage 1 hands its neurons to stage 2 as whole numbers: no list, no pass over the activations in between.
// np_tiles with T2.  grid 1, block 1024
constexpr int T2 = 128;
extern "C" __global__ void nq_tiles(const int* __restrict__ ids, int P, int* __restrict__ est, int* __restrict__ tl, int* __restrict__ nt) { PDL_ENTRY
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
            for (int o = 0; o < c; o += T2, j++) {
                const int n = min(T2, c - o);
                tl[3 * j] = e; tl[3 * j + 1] = s + o; tl[3 * j + 2] = n;
            }
            s += c;
        }
        est[512] = s; nt[0] = j;
    }
}
constexpr int T3 = 256;                                // tiles of the chain nq_tiles2 -> nq_p1b -> nq_p2b
// pairs sorted by expert, and their tiles, in three steps. The counters start at zero and are zeroed again by nq_tiles2.
// est buffer layout: [0..512] = est[513], [513..1024] = cnt[512] (zeroed on exit of nq_tiles2), [1025..1536] = work[512] scatter cursors.
// 1. grid (32, 1), block 256
extern "C" __global__ void __launch_bounds__(256) nq_hist(const int* __restrict__ ids, int P, int* __restrict__ est) { PDL_ENTRY
    __shared__ int cnt[512];
    const int tid = threadIdx.x;
    cnt[tid] = 0; cnt[tid + 256] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int p = blockIdx.x * 256 + tid; p < P; p += stride) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    int* gcnt = est + 513;
    const int c0 = cnt[tid], c1 = cnt[tid + 256];
    if (c0) atomicAdd(&gcnt[tid], c0);
    if (c1) atomicAdd(&gcnt[tid + 256], c1);
}
// 2. grid (1, 1), block 512
extern "C" __global__ void __launch_bounds__(512) nq_tiles2(int* __restrict__ est, int* __restrict__ tl, int* __restrict__ nt) { PDL_ENTRY
    __shared__ int ws[16], wt[16];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    int* gcnt = est + 513; int* work = est + 1025;
    const int c = gcnt[e]; gcnt[e] = 0;               // self-reset for next layer
    const int nte = (c + T3 - 1) / T3;
    int ps = c, pt = nte;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int xs = __shfl_up_sync(0xffffffffu, ps, d), xt = __shfl_up_sync(0xffffffffu, pt, d);
        if (lane >= d) { ps += xs; pt += xt; }
    }
    if (lane == 31) { ws[w] = ps; wt[w] = pt; }
    __syncthreads();
    if (w == 0 && lane < 16) {
        int bs = ws[lane], bt = wt[lane];
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int xs = __shfl_up_sync(0xffffu, bs, d), xt = __shfl_up_sync(0xffffu, bt, d);
            if (lane >= d) { bs += xs; bt += xt; }
        }
        ws[lane] = bs; wt[lane] = bt;
    }
    __syncthreads();
    const int prev_s = w ? ws[w - 1] : 0, prev_t = w ? wt[w - 1] : 0;
    const int s = prev_s + ps - c, j0 = prev_t + pt - nte;
    est[e] = s; work[e] = s;
    if (e == 511) { est[512] = prev_s + ps; nt[0] = prev_t + pt; }
    for (int o = 0, j = j0; o < c; o += T3, j++) {
        tl[3 * j] = e; tl[3 * j + 1] = s + o; tl[3 * j + 2] = min(T3, c - o);
    }
}
// 3. grid (ceil(P / 256), 1), block 256: single-pass scatter reading ids once
extern "C" __global__ void __launch_bounds__(256) nq_fill(const int* __restrict__ ids, int P, int* __restrict__ est, int* __restrict__ prs) { PDL_ENTRY
    const int p = blockIdx.x * 256 + threadIdx.x;
    if (p >= P) return;
    int* work = est + 1025;
    prs[atomicAdd(&work[ids[p]], 1)] = p;
}
constexpr int X2_ROW = 144;                                // rows 4 words apart from a multiple of 32: 8 rows x 4 pieces of 16 bytes touch each bank four times
constexpr int DW = 144;                                    // words between the parts of two warps (16 off a multiple of 32)
__device__ __forceinline__ float i2f(int v) { return __int_as_float(0x4B400000 + v) - 12582912.f; }                       // exact below 2^22
// X [start + 16 tile][4096] of a tile: [window of 32 neurons][R = count rounded up to 16][32] u8, words 0 4 1 5 2 6 3 7, value x scale of the neuron in W2 / Sc.  Sc [tile][16 runs of 256 neurons][128 tokens][2]: scale, sum of centres.
__device__ __forceinline__ float bf_round(float v) { const uint32_t u = __float_as_uint(v); return __uint_as_float((u + 0x7FFFu + (u >> 16 & 1u)) & 0xFFFF0000u); }
// 32 values per lane (token 8 (i >> 1) + 2 t + (i & 1)), eight lanes g with the same tokens: afterwards every lane holds 4 finished ones, from place at() on
template <class T, class F> __device__ __forceinline__ void fold8(T* v, int l, F f) {
#pragma unroll
    for (int o = 16, h = 16; o >= 4; o >>= 1, h >>= 1)
#pragma unroll
        for (int i = 0; i < h; i++) { const bool up = l & o; const T r = __shfl_xor_sync(~0u, up ? v[i] : v[i + h], o); v[i] = f(up ? v[i + h] : v[i], r); }
}
constexpr int MXS = 132;                               // floats: rows of 16-byte words, warps on other banks
struct E1X { uint8_t w[16][2][8 * 192]; uint8_t x[2][T2 * X2_ROW]; float xs[T2][8]; float mx[16][MXS]; float sc[T2]; __half s2[16][4][16]; };
__device__ __forceinline__ float tanh_hw(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }       // off by 2^-11 at most, far below the 8 bits the value ends up in
template <bool BIG> __device__ __forceinline__ void p1_body(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const int8_t* __restrict__ Xq, const float* __restrict__ Xs, uint8_t* __restrict__ X, float* __restrict__ Sc, uint16_t* __restrict__ Mk) {
    E1X& sm = *reinterpret_cast<E1X*>(nq_sm);
    if ((int)blockIdx.y >= *nexp) return;
    const int bx = blockIdx.x & 3, hf = blockIdx.x >> 2, all = ent[3 * blockIdx.y + 2], e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1] + hf * T2, cnt = min(all - hf * T2, T2), tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3;
    if (BIG && cnt <= 0) return;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec); const __half* s1 = reinterpret_cast<const __half*>(rec + REC_S1); const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const int n0 = bx * 16 + wp, no = (cnt + 7) >> 3, R = (all + 15) & ~15;
    uint32_t code2 = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) { const int n = n0 + 64 * j; code2 |= off[256 + n] >> 24 << (8 * j); }
    if (l < 8) {
#pragma unroll
        for (int j = 0; j < 4; j++) reinterpret_cast<uint32_t*>(sm.s2[wp][j])[l] = reinterpret_cast<const uint32_t*>(s2 + (n0 + 64 * j) * 16)[l];
    }
    int xr[2];
#pragma unroll
    for (int i = 0; i < 2; i++) { const int m = (tid >> 3) + 64 * i; xr[i] = m < cnt ? prs[st + m] / 10 : -1; }
    {   const int m = tid >> 2, c = tid & 3;
        if (m < cnt) { const size_t row = prs[st + m] / 10; const float a = Xs[row * 8 + c], b = Xs[row * 8 + c + 4]; sm.xs[m][c] = a; sm.xs[m][c + 4] = b; } else { sm.xs[m][c] = 0.f; sm.xs[m][c + 4] = 0.f; }
    }
    uint8_t* const Y = X + (size_t)(st - hf * T2 + 16 * blockIdx.y) * 4096 + hf * T2 * 32;
    auto load = [&](int q) {
        if (q < 24) {
            const int jq = q / 6, c = q % 6; const uint32_t o = off[n0 + 64 * jq]; const int by = (o >> 24) ? bytes_of(o >> 24) : 0;            // 8 sequences
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + c * 8 * by; uint8_t* d = sm.w[wp][q & 1];
            for (int i = l; i < by >> 1; i += 32) cp16nq(d + 16 * i, s + 16 * i);
#pragma unroll
            for (int i = 0; i < 2; i++) if (xr[i] >= 0) cp16nq(sm.x[q & 1] + ((tid >> 3) + 64 * i) * X2_ROW + (tid & 7) * 16, reinterpret_cast<const uint8_t*>(Xq) + (size_t)xr[i] * 768 + (tid & 7) * 16 + c * 128);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0);
    float fa[16][4];
#pragma unroll 1
    for (int q = 0; q < 24; q++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load(q + 1);
        const int j = q / 6, c6 = q % 6, code = off[n0 + 64 * j] >> 24; const uint8_t* b = sm.w[wp][q & 1];
        if (c6 == 0)
#pragma unroll
            for (int c = 0; c < 16; c++) fa[c][0] = fa[c][1] = fa[c][2] = fa[c][3] = 0.f;
        if (code) {
            uint32_t a[4][4];
            with_code(code, [&](auto ic) {
                constexpr int C = decltype(ic)::value, BY = bytes_of(C);
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const uint32_t* w = reinterpret_cast<const uint32_t*>(b + (4 * s + t) * BY);
#pragma unroll
                    for (int k = 0; k < 2; k++) { const uint2 lo = eight<C>(w, 2 * g + k), hi = eight<C>(w, 2 * (g + 8) + k); a[2 * s + k][0] = lo.x; a[2 * s + k][1] = hi.x; a[2 * s + k][2] = lo.y; a[2 * s + k][3] = hi.y; }
                }
            });
            const uint8_t* x = sm.x[q & 1] + g * X2_ROW + t * 16; const float* xs = sm.xs[2 * t] + c6;
#pragma unroll
            for (int c = 0; c < 16; c++) if (c < no) {
                int ia[4] = {0, 0, 0, 0};
                const uint4 v0 = *reinterpret_cast<const uint4*>(x + c * 8 * X2_ROW);
                const uint4 v1 = *reinterpret_cast<const uint4*>(x + c * 8 * X2_ROW + 64);
                mma_i8(ia, a[0][0], a[0][1], a[0][2], a[0][3], v0.x, v0.y);
                mma_i8(ia, a[1][0], a[1][1], a[1][2], a[1][3], v0.z, v0.w);
                mma_i8(ia, a[2][0], a[2][1], a[2][2], a[2][3], v1.x, v1.y);
                mma_i8(ia, a[3][0], a[3][1], a[3][2], a[3][3], v1.z, v1.w);
                const float p = xs[c * 64], r = xs[c * 64 + 8]; float* f = fa[c];
                f[0] = fmaf(i2f(ia[0]), p, f[0]); f[1] = fmaf(i2f(ia[1]), r, f[1]); f[2] = fmaf(i2f(ia[2]), p, f[2]); f[3] = fmaf(i2f(ia[3]), r, f[3]);
            }
        }
        if (c6 < 5) continue;
        const int grp = n0 + 64 * j, seg = bx + 4 * j; const float2 cu = cu_of(code), cv = cu_of(code2 >> (8 * j) & 255u);
        const __half h0 = s1[grp * 16 + g], h1 = s1[grp * 16 + g + 8];
        const float sa = code ? __half2float(h0) * (cu.y * (1.f / 256.f)) : 0.f, sb = code ? __half2float(h1) * (cu.y * (1.f / 256.f)) : 0.f;
        const float ta = __half2float(sm.s2[wp][j][g]) * (cv.y * (1.f / 256.f)), tb = __half2float(sm.s2[wp][j][g + 8]) * (cv.y * (1.f / 256.f));
        uint32_t mk = 0;
        {   float mx[32];
#pragma unroll
            for (int c = 0; c < 16; c++) {
                if (c < no)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int m = c * 8 + 2 * t + (i & 1);
                        const float h = (fa[c][i] - cu.x * sm.xs[m][6]) * (i < 2 ? sa : sb), y = fmaxf(0.f, 16.f * (BIG ? tanh_hw(h * 0.0625f) : tanhf(h * 0.0625f)));
                        fa[c][i] = m < cnt ? (BIG ? y * y : bf_round(y * y)) * (i < 2 ? ta : tb) : 0.f;
                        if (fa[c][i] > 0.f) mk |= 1u << (g + (i < 2 ? 0 : 8));
                    }
                mx[2 * c] = fmaxf(fa[c][0], fa[c][2]); mx[2 * c + 1] = fmaxf(fa[c][1], fa[c][3]);
            }
            // the largest value of every token over the 256 neurons of the block
            fold8(mx, l, [](float a, float b) { return fmaxf(a, b); });
#pragma unroll
            for (int i = 0; i < 4; i++) { const int o = (l & 28) + i; sm.mx[wp][(o >> 1) * 8 + 2 * t + (o & 1)] = mx[i]; }
        }
        mk = __reduce_or_sync(~0u, mk); if (l == 0) Mk[(BIG ? (size_t)blockIdx.y * 512 + hf * 256 : (size_t)blockIdx.y * 256) + grp] = (uint16_t)mk;
        __syncthreads();
        {   const int m = tid >> 2; float v = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) v = fmaxf(v, sm.mx[(tid & 3) * 4 + i][m]);
            v = fmaxf(v, __shfl_xor_sync(~0u, v, 1)); v = fmaxf(v, __shfl_xor_sync(~0u, v, 2));
            if ((tid & 3) == 0) { v = fmaxf(v, 1e-20f) * (1.f / 255.f); sm.sc[m] = BIG ? __int_as_float((__float_as_int(v) + 0x7FFFFF) & 0x7F800000) : v; }        // BIG: powers of two
        }
        __syncthreads();
        // whole numbers; 16 tokens at a time go out in rows of 16 bytes
        {   int su[32]; uint8_t* out = reinterpret_cast<uint8_t*>(sm.mx[wp]);
#pragma unroll
            for (int c2 = 0; c2 < 16; c2 += 2) {
                if (c2 >= no) { su[2 * c2] = su[2 * c2 + 1] = su[2 * c2 + 2] = su[2 * c2 + 3] = 0; continue; }
#pragma unroll
                for (int d = 0; d < 2; d++)
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const int m = (c2 + d) * 8 + 2 * t + i; const float inv = 1.f / sm.sc[m];
                        const int a = __float_as_int(fa[c2 + d][i] * inv + 12582912.f) & 0x3FFFFF, b = __float_as_int(fa[c2 + d][2 + i] * inv + 12582912.f) & 0x3FFFFF, a8 = min(a, 255), b8 = min(b, 255);
                        out[(m & 15) * 16 + g] = (uint8_t)a8; out[(m & 15) * 16 + g + 8] = (uint8_t)b8; su[2 * (c2 + d) + i] = a8 + b8;
                    }
                __syncwarp();
                // word i of the row of token m: every other word of the window's row
#pragma unroll
                for (int i = 0; i < 2; i++) *reinterpret_cast<uint32_t*>(Y + ((size_t)(grp >> 1) * R + c2 * 8 + (l >> 2) + 8 * i) * 32 + 8 * t + 4 * (grp & 1)) = reinterpret_cast<const uint32_t*>(out)[l + 32 * i];
                __syncwarp();
            }
            fold8(su, l, [](int a, int b) { return a + b; });
#pragma unroll
            for (int i = 0; i < 4; i++) { const int o = (l & 28) + i; sm.mx[wp][(o >> 1) * 8 + 2 * t + (o & 1)] = i2f(su[i]) * cv.x; }
        }
        __syncthreads();
        {   const int m = tid >> 2; float v = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) v += sm.mx[(tid & 3) * 4 + i][m];
            v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2);
            if ((tid & 3) == 0) { const float s = sm.sc[m]; *reinterpret_cast<float2*>(Sc + (((size_t)blockIdx.y * 16 + seg) * (BIG ? T3 : T2) + hf * T2 + m) * 2) = make_float2(s, v * s); }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(512, 1) nq_p1(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const int8_t* __restrict__ Xq, const float* __restrict__ Xs, uint8_t* __restrict__ X, float* __restrict__ Sc, uint16_t* __restrict__ Mk) { PDL_ENTRY p1_body<false>(tab, ent, nexp, prs, Xq, Xs, X, Sc, Mk); }
extern "C" __global__ void __launch_bounds__(512, 1) nq_p1b(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const int8_t* __restrict__ Xq, const float* __restrict__ Xs, uint8_t* __restrict__ X, float* __restrict__ Sc, uint16_t* __restrict__ Mk) { PDL_ENTRY p1_body<true>(tab, ent, nexp, prs, Xq, Xs, X, Sc, Mk); }
// stage 2.  grid (6, tiles), block 512, 128 outputs, up to 128 tokens: warp w takes 16 outputs (w & 7) and 64 tokens (w >> 3). Windows of 32 neurons go by in pairs, those without a
// neuron that is on are left out. A pair is decoded into shared memory in the shape the products take, then multiplied; two more pairs are on their way.
constexpr int S3 = 6;
struct E2X { uint8_t w[S3][8 * 784]; uint8_t x[S3][T2][32]; uint32_t d[4][8 * DW]; uint32_t off[256]; uint16_t mk[256]; uint8_t win[128]; int pc[4]; float2 f[16][T2]; };
extern "C" __global__ void __launch_bounds__(512, 1) nq_p2(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const uint8_t* __restrict__ Xp, const float* __restrict__ Sc, const uint16_t* __restrict__ Mk, float* __restrict__ O) { PDL_ENTRY
    E2X& sm = *reinterpret_cast<E2X*>(nq_sm);
    const int j = blockIdx.y; if (j >= *nexp) return;
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, no = (cnt + 7) >> 3, R = (cnt + 15) & ~15, r = blockIdx.x >> 1, hb = blockIdx.x & 1, og = wp & 7, th = wp >> 3, mine = min(8, no - 8 * th);
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const uint8_t* X = Xp + (size_t)(st + 16 * j) * 4096;
    // scales of all runs, 4 lanes of 16 bytes per 8 tokens
#pragma unroll
    for (int i = 0; i < 2; i++) if (((tid & 63) * 2 % T2) < R) cp16nq(&sm.f[(tid >> 6) + 8 * i][(tid & 63) * 2], Sc + (((size_t)j * 16 + (tid >> 6) + 8 * i) * T2 + (tid & 63) * 2) * 2);
    if (tid < 256) { const uint32_t o = off[tid]; const uint16_t k = Mk[(size_t)j * 256 + tid]; const bool on = k && (o >> 24); sm.off[tid] = on ? o : 0u; sm.mk[tid] = on ? k : 0; }
    __syncthreads();
    if (tid < 128) {
        const bool on = (sm.mk[2 * tid] | sm.mk[2 * tid + 1]) != 0; const uint32_t b = __ballot_sync(~0u, on);
        if (l == 0) sm.pc[wp] = __popc(b);
        __syncthreads();
        int at = __popc(b & ((1u << l) - 1u));
#pragma unroll
        for (int i = 0; i < 3; i++) if (i < wp) at += sm.pc[i];
        if (on) sm.win[at] = (uint8_t)tid;
    } else __syncthreads();
    __syncthreads();
    const int nw = sm.pc[0] + sm.pc[1] + sm.pc[2] + sm.pc[3];
    auto loadw = [&](int w0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int w = w0 + i;
            if (w >= nw) continue;
            const int s = w % S3, wn = sm.win[w], q = wn * 2 + (l >> 4); const uint32_t of = sm.off[q];
            if (of && (sm.mk[q] >> (l & 15) & 1)) {
                const int by = bytes_of(of >> 24); const uint8_t* p = rec + ((size_t)(of & 0xFFFFFFu) << 4) + ((l & 15) * 3 + r) * by; uint8_t* d = sm.w[s] + (l >> 2) * 784 + (l & 3) * 192;
                if ((wp >> 1) * 16 < by && (wp & 1) == i) cp16nq(d + (wp >> 1) * 16, p + (wp >> 1) * 16);
                if ((wp >> 1) * 16 + 128 < by && (wp & 1) == i) cp16nq(d + (wp >> 1) * 16 + 128, p + (wp >> 1) * 16 + 128);
            }
        }
    };
    auto loadx = [&](int w0) {
        const int w = w0 + (tid >> 8), m = tid & 127, k = tid >> 7 & 1;
        if (w < nw && m < R) cp16nq(sm.x[w % S3][m] + 16 * k, X + ((size_t)sm.win[w] * R + m) * 32 + 16 * k);
    };
    auto commit = [&]() { asm volatile("cp.async.commit_group;" ::: "memory"); };
    // warp: window (bit 0), half k of its neurons (bit 1), outputs (bit 2), neurons 0 1 or 2 3 of a word (bit 3)
    auto decode = [&](int w0) {
        const int w = w0 + (wp & 1);
        if (w >= nw) return;
        const int s = w % S3, k = wp >> 1 & 1, h = g + 8 * (wp >> 2 & 1), i0 = wp >> 3 << 1; const uint8_t* b = sm.w[s] + (4 * k + t) * 784 + i0 * 192;
        uint32_t lo[2] = {0, 0}, hi[2] = {0, 0};
        with_code(sm.off[sm.win[w] * 2 + k] >> 24, [&](auto ic) {
            constexpr int C = decltype(ic)::value;
#pragma unroll
            for (int i = 0; i < 2; i++) { const uint2 u = eight<C>(reinterpret_cast<const uint32_t*>(b + i * 192), h + 16 * hb); lo[i] = u.x; hi[i] = u.y; }
        });
        uint16_t* d = reinterpret_cast<uint16_t*>(sm.d[w & 3] + (h >> 1) * DW + 4 * t + (h & 1) + 2 * k) + (i0 >> 1);
        const uint32_t u[4] = {__byte_perm(lo[0], lo[1], 0x5140), __byte_perm(lo[0], lo[1], 0x7362), __byte_perm(hi[0], hi[1], 0x5140), __byte_perm(hi[0], hi[1], 0x7362)};
#pragma unroll
        for (int i = 0; i < 4; i++) { d[64 * i] = (uint16_t)u[i]; d[64 * i + 32] = (uint16_t)(u[i] >> 16); }
    };
    // a pair is decoded while the one before it is multiplied: one meeting of the threads per pair
    loadw(0); commit(); loadw(2); loadx(0); commit();
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    loadw(4); loadx(2); commit();
    decode(0);
    int c[8][4]; float o[8][4];
#pragma unroll
    for (int i = 0; i < 32; i++) { c[i >> 2][i & 3] = 0; o[i >> 2][i & 3] = 0.f; }
    // the sums of a run of 256 neurons, times its scale; put off until the next pair is decoded, so that nobody waits for the products
    int due = -1;
    auto flush = [&](int seg) {
        const float2* f = &sm.f[seg][th * 64 + 2 * t];
#pragma unroll
        for (int n = 0; n < 8; n++) if (n < mine) {
            const float4 v = *reinterpret_cast<const float4*>(f + n * 8);
#pragma unroll
            for (int i = 0; i < 4; i++) { o[n][i] += (float)c[n][i] * ((i & 1) ? v.z : v.x) - ((i & 1) ? v.w : v.y); c[n][i] = 0; }
        }
    };
#pragma unroll 1
    for (int w0 = 0; w0 < nw; w0 += 2) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        loadw(w0 + 6); loadx(w0 + 4); commit();
        if (due >= 0) { flush(due); due = -1; }
#pragma unroll
        for (int i = 0; i < 2; i++) if (w0 + i < nw) {
            const int w = w0 + i, seg = sm.win[w] >> 3;
            const uint4 a = *reinterpret_cast<const uint4*>(sm.d[w & 3] + og * DW + 4 * l); const uint8_t* x = sm.x[w % S3][th * 64 + g] + 8 * t;
#pragma unroll
            for (int n = 0; n < 8; n += 4) if (n < mine) {
                uint2 v[4];
#pragma unroll
                for (int i = 0; i < 4; i++) v[i] = *reinterpret_cast<const uint2*>(x + (n + i) * 256);
#pragma unroll
                for (int i = 0; i < 4; i++) mma_u8(c[n + i], a.x, a.y, a.z, a.w, v[i].x, v[i].y);
            }
            if (w + 1 == nw || (sm.win[w + 1] >> 3) != seg) { if (i == 0 && w + 1 < nw) flush(seg); else due = seg; }
        }
        decode(w0 + 2);
    }
    if (due >= 0) flush(due);
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 8; n++) if (n < mine)
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int m = th * 64 + n * 8 + 2 * t + i; if (m >= cnt) continue;
            float* y = O + (size_t)prs[st + m] * 768 + blockIdx.x * 128 + og * 16 + g;
            y[0] = o[n][i]; y[8] = o[n][2 + i];
        }
}
// stage 2 for tiles of up to 256 tokens.  grid (6, tiles), block 512. Two shapes with the same number of sums: up to 128 tokens a block takes 256 outputs (three blocks a tile), so that the strips are read once;
// above that 128 outputs. The scales of a token's 16 runs are powers of two: one set of whole numbers is enough, shifted when the next run has another unit (sums that would not fit then go out first).
constexpr int S4 = 4, X4 = 6;                            // strips are free once decoded, tokens only after the products
struct E2Y { uint8_t w[S4][8 * 784]; uint32_t d[4][16 * DW]; uint8_t x[X4][T2][32]; uint8_t sh[16][T3]; float ct[T3], fs[T3]; uint32_t rare[16]; uint16_t tk[T3]; uint32_t off[256]; uint16_t mk[256]; uint8_t win[128]; int pc[4]; };
struct E2Z { uint8_t w[S4][8 * 784]; uint32_t d[4][8 * DW]; uint8_t x[X4][T3][32]; uint8_t sh[16][T3]; float ct[T3], fs[T3]; uint32_t rare[16]; uint16_t tk[T3]; uint32_t off[256]; uint16_t mk[256]; uint8_t win[128]; int pc[4]; };
template <bool BIG, class SM> __device__ __forceinline__ void p2_body(SM& sm, const uint8_t* rec, int j, int st, int cnt, const int* prs, const uint8_t* Xp, const float* Sc, const uint16_t* Mk, bf16* O, float* Pk) {
    constexpr int TT = BIG ? T3 : T2;
    const int tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, no = (cnt + 7) >> 3, R = (cnt + 15) & ~15, r = BIG ? blockIdx.x >> 1 : blockIdx.x, hb = blockIdx.x & 1, og = BIG ? wp & 7 : wp, th = BIG ? wp >> 3 : 0, mine = no - th * 16;
    const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + 256; const uint8_t* X = Xp + (size_t)(st + 16 * j) * 4096;
    {   // the centre's share, and by how much the sums have to move at the start of every run (160 + new unit - old unit), a token to two threads; a silent run keeps the unit before it.
        // Twice the centre's share is the most the sums can be: runs where they might not fit after the move (or it is a far one) are rare and handled apart.
        const int m = tid >> 1, k = (tid & 1) * 8; int e[8], last = -100; float c = 0.f, y[8]; uint32_t rare = 0;
        if (m < cnt) {
#pragma unroll
            for (int i = 0; i < 8; i++) { const float2 f = *reinterpret_cast<const float2*>(Sc + (((size_t)j * 16 + k + i) * T3 + m) * 2); e[i] = (int)(__float_as_uint(f.x) >> 23) - 127; if (e[i] < -60) e[i] = -100; else last = e[i]; c += f.y; y[i] = f.y; }
        }
        const int o = __shfl_xor_sync(~0u, last, 1); const float oc = __shfl_xor_sync(~0u, c, 1); int u = k ? o : -100; float b = k ? oc : 0.f;
        if (m < cnt) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int d = 0; if (e[i] > -100) { if (u > -100) d = e[i] - u; u = e[i]; if (d > 31 || (d < 0 && b * 2.002f >= __uint_as_float((uint32_t)(u + 32 + 127) << 23))) rare |= 1u << (k + i); }
                sm.sh[k + i][m] = (uint8_t)(160 + d); b += y[i];
            }
        }
        if (k) { sm.fs[m] = u > -100 ? __uint_as_float((uint32_t)(u + 127) << 23) : 0.f; sm.ct[m] = m < cnt ? c + oc : 0.f; }
        const uint32_t both = rare | __shfl_xor_sync(~0u, rare, 1); if (k) sm.tk[m] = (uint16_t)both;
        rare = __reduce_or_sync(~0u, rare); if (l == 0) sm.rare[wp] = rare;
    }
    if (tid < 256) { const uint32_t o = off[tid]; const uint16_t* q = Mk + (size_t)j * 512 + tid; const uint16_t k = q[0] | (BIG ? q[256] : 0); const bool on = k && (o >> 24); sm.off[tid] = on ? o : 0u; sm.mk[tid] = on ? k : 0; }
    __syncthreads();
    if (tid < 128) {
        const bool on = (sm.mk[2 * tid] | sm.mk[2 * tid + 1]) != 0; const uint32_t b = __ballot_sync(~0u, on);
        if (l == 0) sm.pc[wp] = __popc(b);
        __syncthreads();
        int at = __popc(b & ((1u << l) - 1u));
#pragma unroll
        for (int i = 0; i < 3; i++) if (i < wp) at += sm.pc[i];
        if (on) sm.win[at] = (uint8_t)tid;
    } else __syncthreads();
    __syncthreads();
    const int nw = sm.pc[0] + sm.pc[1] + sm.pc[2] + sm.pc[3];
    auto load = [&](int w0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int w = w0 + i; if (w >= nw) continue;
            const int s = w % S4, wn = sm.win[w], q = wn * 2 + (l >> 4); const uint32_t of = sm.off[q];
            if ((wp & 1) == i && of && (sm.mk[q] >> (l & 15) & 1)) {
                const int by = bytes_of(of >> 24), o = (wp >> 1) * 16; const uint8_t* p = rec + ((size_t)(of & 0xFFFFFFu) << 4) + ((l & 15) * 3 + r) * by; uint8_t* d = sm.w[s] + (l >> 2) * 784 + (l & 3) * 192;
                if (o < by) cp16nq(d + o, p + o);
                if (o + 128 < by) cp16nq(d + o + 128, p + o + 128);
            }
        }
        // two windows x TT rows x 32 bytes
#pragma unroll
        for (int i = 0; i < (BIG ? 2 : 1); i++) { const int w = w0 + (tid >> 8), k = tid & 255, m = (k >> 1) + 128 * i; if (w < nw && m < R) cp16nq(sm.x[w % X4][m] + 16 * (k & 1), X + ((size_t)sm.win[w] * R + m) * 32 + 16 * (k & 1)); }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto decode = [&](int w0) {                     // warp: window (bit 0), half k of its neurons (bit 1), outputs (bit 2), neurons 0 1 or 2 3 of a word (bit 3)
        const int w = w0 + (wp & 1); if (w >= nw) return;
        const int s = w % S4, k = wp >> 1 & 1, h = g + 8 * (wp >> 2 & 1), i0 = wp >> 3 << 1; const uint8_t* b = sm.w[s] + (4 * k + t) * 784 + i0 * 192;
        uint32_t lo[2][2] = {{0, 0}, {0, 0}}, hi[2][2] = {{0, 0}, {0, 0}};
        with_code(sm.off[sm.win[w] * 2 + k] >> 24, [&](auto ic) {
            constexpr int C = decltype(ic)::value;
#pragma unroll
            for (int q = 0; q < (BIG ? 1 : 2); q++)
#pragma unroll
                for (int i = 0; i < 2; i++) { const uint2 u = eight<C>(reinterpret_cast<const uint32_t*>(b + i * 192), h + 16 * (BIG ? hb : q)); lo[q][i] = u.x; hi[q][i] = u.y; }
        });
#pragma unroll
        for (int q = 0; q < (BIG ? 1 : 2); q++) {
            uint16_t* d = reinterpret_cast<uint16_t*>(sm.d[w & 3] + ((h >> 1) + 8 * q) * DW + 4 * t + (h & 1) + 2 * k) + (i0 >> 1);
            const uint32_t u[4] = {__byte_perm(lo[q][0], lo[q][1], 0x5140), __byte_perm(lo[q][0], lo[q][1], 0x7362), __byte_perm(hi[q][0], hi[q][1], 0x5140), __byte_perm(hi[q][0], hi[q][1], 0x7362)};
#pragma unroll
            for (int i = 0; i < 4; i++) { d[64 * i] = (uint16_t)u[i]; d[64 * i + 32] = (uint16_t)(u[i] >> 16); }
        }
    };
    load(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    load(2); decode(0);
    uint32_t rare = 0;
    for (int i = 0; i < 16; i++) rare |= sm.rare[i];
    if (rare) {                                     // a token's sums go out before such a run: the centre's share up to there, and what is left for the end
        const int end = nw ? sm.win[nw - 1] >> 3 : 0; float k = 0.f;
        if (tid < cnt) {
#pragma unroll 1
            for (int z = 0; z < 16; z++) { if (z <= end && (sm.tk[tid] >> z & 1)) { Pk[((size_t)j * 16 + z) * T3 + tid] = k; k = 0.f; } k += Sc[(((size_t)j * 16 + z) * T3 + tid) * 2 + 1]; }
            if (sm.tk[tid] & ((2u << end) - 1u)) sm.ct[tid] = k;      // the others keep their sum to the last bit, whoever shares the tile
        }
        __syncthreads();
    }
    int c[16][4], run = 0; uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 64; i++) c[i >> 2][i & 3] = 0;
#pragma unroll 1
    for (int w0 = 0; w0 < nw; w0 += 2) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load(w0 + 4);
#pragma unroll
        for (int i = 0; i < 2; i++) if (w0 + i < nw) {
            const int w = w0 + i, seg = sm.win[w] >> 3;
            if (seg != run) {
#pragma unroll 1
                for (int a = run + 1; a <= seg; a++) {
                    const uint8_t* q = sm.sh[a] + th * 128 + 2 * t;
                    if (rare >> a & 1) {
#pragma unroll
                        for (int n = 0; n < 16; n++) if (n < mine)
#pragma unroll
                            for (int i = 0; i < 2; i++) {
                                const int m = th * 128 + n * 8 + 2 * t + i; if (m >= cnt || !(sm.tk[m] >> a & 1)) continue;
                                float f = sm.fs[m];
#pragma unroll 1
                                for (int z = 15; z >= a; z--) f *= __uint_as_float((uint32_t)(127 - ((int)sm.sh[z][m] - 160)) << 23);
                                bf16* y = O + (size_t)prs[st + m] * 768 + r * 256 + (BIG ? hb * 128 : 0) + og * 16 + g; const bool had = out >> (2 * n + i) & 1; const float k = Pk[((size_t)j * 16 + a) * T3 + m];
                                y[0] = F2B((had ? B2F(y[0]) : 0.f) + ((float)(uint32_t)c[n][i] * f - k)); y[8] = F2B((had ? B2F(y[8]) : 0.f) + ((float)(uint32_t)c[n][i + 2] * f - k)); out |= 1u << (2 * n + i); c[n][i] = c[n][i + 2] = 0;
                            }
                    }
#pragma unroll
                    for (int n = 0; n < 16; n++) if (n < mine) {
                        const uint32_t v = *reinterpret_cast<const uint16_t*>(q + n * 8), v0 = v & 63, v1 = v >> 8 & 63;       // c * 2^32 >> (32 + d)
                        c[n][0] = (int)(uint32_t)(((uint64_t)(uint32_t)c[n][0] << 32) >> v0); c[n][2] = (int)(uint32_t)(((uint64_t)(uint32_t)c[n][2] << 32) >> v0);
                        c[n][1] = (int)(uint32_t)(((uint64_t)(uint32_t)c[n][1] << 32) >> v1); c[n][3] = (int)(uint32_t)(((uint64_t)(uint32_t)c[n][3] << 32) >> v1);
                    }
                }
                run = seg;
            }
            const uint4 a = *reinterpret_cast<const uint4*>(sm.d[w & 3] + og * DW + 4 * l); const uint8_t* x = sm.x[w % X4][th * 128 + g] + 8 * t;
#pragma unroll
            for (int n = 0; n < 16; n += 4) if (n < mine) {
                uint2 v[4];
#pragma unroll
                for (int q = 0; q < 4; q++) v[q] = *reinterpret_cast<const uint2*>(x + (n + q) * 256);
#pragma unroll
                for (int q = 0; q < 4; q++) mma_u8(c[n + q], a.x, a.y, a.z, a.w, v[q].x, v[q].y);
            }
        }
        decode(w0 + 2);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll
    for (int n = 0; n < 16; n++) if (n < mine)
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int m = th * 128 + n * 8 + 2 * t + i; const bool in = m < cnt; float a = 0.f, b = 0.f;
            bf16* y = O + (size_t)(in ? prs[st + m] : 0) * 768 + r * 256 + (BIG ? hb * 128 : 0) + og * 16;
            if (in) {
                float s = sm.fs[m]; const bool had = out >> (2 * n + i) & 1; const float k = sm.ct[m];
#pragma unroll 1
                for (int z = 15; z > run; z--) s *= __uint_as_float((uint32_t)(127 - ((int)sm.sh[z][m] - 160)) << 23);
                a = (float)(uint32_t)c[n][i] * s - k + (had ? B2F(y[g]) : 0.f); b = (float)(uint32_t)c[n][2 + i] * s - k + (had ? B2F(y[g + 8]) : 0.f);
            }
            // two outputs in a word: a warp then writes whole 32 bytes of a token (halves would have to be read first)
            const float got = __shfl_xor_sync(~0u, (g & 1) ? a : b, 4), lo = (g & 1) ? got : a, hi = (g & 1) ? b : got;
            if (in) *reinterpret_cast<uint32_t*>(y + ((g & 1) ? g + 7 : g)) = (uint32_t)__bfloat16_as_ushort(F2B(lo)) | (uint32_t)__bfloat16_as_ushort(F2B(hi)) << 16;
        }
}
extern "C" __global__ void __launch_bounds__(512, 1) nq_p2b(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const uint8_t* __restrict__ Xp, const float* __restrict__ Sc, const uint16_t* __restrict__ Mk, bf16* __restrict__ O, float* __restrict__ Pk) { PDL_ENTRY
    const int j = blockIdx.y; if (j >= *nexp) return;
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2];
    if (cnt > T2) p2_body<true>(*reinterpret_cast<E2Z*>(nq_sm), tab[e].rec, j, st, cnt, prs, Xp, Sc, Mk, O, Pk);
    else if (blockIdx.x < 3) p2_body<false>(*reinterpret_cast<E2Y*>(nq_sm), tab[e].rec, j, st, cnt, prs, Xp, Sc, Mk, O, Pk);
}
// nm_combine_norm for the outputs of nq_p2b, which are bf16.  grid m, block 256
extern "C" __global__ void __launch_bounds__(256) nq_comb(const bf16* __restrict__ O, const float* __restrict__ wts, const bf16* __restrict__ W, bf16* __restrict__ Y) { PDL_ENTRY
    __shared__ float wpart[8]; const size_t r = blockIdx.x; const int tid = threadIdx.x; float v3[3] = {0.f, 0.f, 0.f}, s = 0.f;
#pragma unroll
    for (int k = 0; k < 10; k++) { const float w = wts[r * 10 + k];
#pragma unroll
        for (int c = 0; c < 3; c++) v3[c] = fmaf(w, B2F(O[(r * 10 + k) * 768 + tid + 256 * c]), v3[c]); }
#pragma unroll
    for (int c = 0; c < 3; c++) { v3[c] = B2F(F2B(v3[c])); s += v3[c] * v3[c]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if ((tid & 31) == 0) wpart[tid >> 5] = s;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) t += wpart[i];
    const float rs = 1.0f / sqrtf(t / 768.0f + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; c++) { const int i = tid + 256 * c; Y[r * 768 + i] = F2B(v3[c] * rs * B2F(W[i])); }
}
static_assert(sizeof(E2Y) <= 99 * 1024 && sizeof(E2Z) <= 99 * 1024, "NQ_KERNELS in nemo.rs");
static_assert(sizeof(E1X) <= 99 * 1024 && sizeof(E2X) <= 97 * 1024, "NQ_KERNELS in nemo.rs");
