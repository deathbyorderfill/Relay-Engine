// NemoChonk Flash: routed experts in our own arrangement of the FITQ 2.0 trellis codes (written from the format specification, FORMAT.md v2.0, (c) 2026 Morrowmake, CC BY 4.0).
// An expert's record: off1[448], off2[448] (u32: code << 24 | place in units of 16 bytes), s1[7168], s2[7168] (fp16, scale of a neuron x 256), then the codes.
//   * Neurons are sorted by importance; each group of 16 has its own code (0 .. 6 bits) in both matrices.
//   * W1 (1536 -> 7168): group = 96 sequences, one per tile of 16 neurons x 16 inputs. W2 (7168 -> 1536): group = 16 strips of 6 sequences, one strip per neuron, so that a neuron at zero is never read.
//   * A sequence is 256 weights: a ring of coarse bits (32 v bytes in all), then planes of fine bits.
// Inputs are whole numbers (one scale per 128 columns), neurons are not rounded. The rotations of inputs and outputs are folded into the down and up projections.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
constexpr int KL = 1536, NE = 7168, NG = NE / 16, NB = KL / 128, XS = 16;                    // latent width, neurons, groups, input blocks, floats of a row of scales ([NB] = sum over all columns x scale)
constexpr int REC_S1 = NG * 8, REC_S2 = REC_S1 + NE * 2;
struct NqTab { const uint8_t* rec; };
__device__ __forceinline__ void cp16nq(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void cp8nq(void* d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory"); }
__device__ __forceinline__ void mma_i8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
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

// ---------------------------------------------------------------- inputs -> whole numbers: Xq [m][KL], Xs [m][XS].  grid m, block 384
extern "C" __global__ void nqf_x(const bf16* __restrict__ Z, int8_t* __restrict__ Xq, float* __restrict__ Xs) { PDL_ENTRY
    __shared__ float su[NB];
    const int m = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const uint2 v = reinterpret_cast<const uint2*>(Z + (size_t)m * KL)[tid]; const uint32_t u[2] = {v.x, v.y};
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
    reinterpret_cast<uint32_t*>(Xq + (size_t)m * KL)[tid] = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(~0u, t, o);
    if (l == 0) { Xs[(size_t)m * XS + w] = s; su[w] = (float)t * s; }
    __syncthreads();
    if (tid == 0) { float t = 0.f; for (int i = 0; i < NB; i++) t += su[i]; Xs[(size_t)m * XS + NB] = t; }
}

// ---------------------------------------------------------------- stage 1: A[pair][NE] = act(W1 x) for the pairs of an entry (expert, start, count <= 8 CT)
// grid (64 / NW, entries), block 32 NW: warp w of block b takes the groups NW b + w + 64 j (j = 0 .. 6). The codes come in sixths of a group (256 inputs), three buffers, two on their way while one is multiplied.
constexpr int E1_ST = 3, E1_B = 16 * 192, X_ROW = KL + 64;    // rows 64 bytes off a multiple of 128 and every other pair 8 further: 8 rows x 4 tiles touch each bank once
// CT = 8: the inputs do not fit, 256 columns at a time travel with the codes, each row turned by xrot so that 8 rows x 4 tiles meet no bank twice
__device__ __forceinline__ int xrot(int m) { return (m & 1) * 64 + (m >> 1 & 1) * 8; }
__device__ __forceinline__ int xrow(int m) { return m * X_ROW + (m >> 1 & 1) * 8; }
__device__ __forceinline__ uint32_t sel7(const uint32_t* o, int j) { uint32_t v = o[0];
#pragma unroll
    for (int i = 1; i < 7; i++) if (j == i) v = o[i];
    return v; }
__host__ __device__ constexpr int NW_of(int CT) { return CT == 1 ? 8 : 4; }                                                // warps of a block (a block may have at most 99 KB)
template <int CT> struct E1 { uint8_t w[NW_of(CT)][E1_ST][E1_B]; uint8_t x[CT == 8 ? 3 * 64 * 256 : CT * 8 * X_ROW]; float xs[CT * 8][XS]; bf16 out[NW_of(CT)][CT * 8][16]; };
template <int CT> __device__ __forceinline__ void e1(E1<CT>& sm, const NqTab* tab, const int* ent, const int* nexp, const int* prs, const int8_t* Xq, const float* Xs, bf16* A, uint16_t* Mk) {
    constexpr int NW = NW_of(CT), NT = NW * 32;
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec); const __half* s1 = reinterpret_cast<const __half*>(rec + REC_S1);
    {   // inputs: TP threads per token, all copies on their way at once
        constexpr int TP = NT / (CT * 8); const int m = tid / TP, c0 = tid % TP;
        if (m < cnt) {
            const size_t row = prs[st + m] / 10; const uint2* x = reinterpret_cast<const uint2*>(Xq + row * KL); uint8_t* d = sm.x + (CT < 8 ? xrow(m) : 0);
#pragma unroll
            for (int c = c0; c < c0 + KL / 8; c += TP) if (CT < 8) cp8nq(d + c * 8, x + c);
            float v[(XS + TP - 1) / TP];
#pragma unroll
            for (int i = 0; i < (XS + TP - 1) / TP; i++) v[i] = c0 + i * TP < XS ? Xs[row * XS + c0 + i * TP] : 0.f;
#pragma unroll
            for (int i = 0; i < (XS + TP - 1) / TP; i++) if (c0 + i * TP < XS) sm.xs[m][c0 + i * TP] = v[i];
        } else {
#pragma unroll
            for (int c = c0; c < XS; c += TP) sm.xs[m][c] = 0.f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const int n0 = blockIdx.x * NW + wp;
    uint32_t of[7]; __half sg[7][2];
#pragma unroll
    for (int j = 0; j < 7; j++) { of[j] = off[n0 + 64 * j]; sg[j][0] = s1[(n0 + 64 * j) * 16 + g]; sg[j][1] = s1[(n0 + 64 * j) * 16 + g + 8]; }
    const int xr = CT == 8 && (tid >> 1) < cnt ? prs[st + (tid >> 1)] / 10 : 0;
    auto load = [&](int q) {
        if (q < 42) {
            const uint32_t o = sel7(of, q / 6); const int by = (o >> 24) ? bytes_of(o >> 24) : 0;                                  // 16 sequences
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + (q % 6) * 16 * by; uint8_t* d = sm.w[wp][q % E1_ST];
            for (int i = l; i < by; i += 32) cp16nq(d + 16 * i, s + 16 * i);
            if (CT == 8) {                                                       // two threads a row, 128 bytes each
                const int m = tid >> 1;
                if (m < cnt) {
                    const uint8_t* x = reinterpret_cast<const uint8_t*>(Xq) + (size_t)xr * KL + (q % 6) * 256 + (tid & 1) * 128; uint8_t* y = sm.x + ((q % 3) * 64 + m) * 256; const int ro = xrot(m) + (tid & 1) * 128;
#pragma unroll
                    for (int i = 0; i < 16; i++) cp8nq(y + ((8 * i + ro) & 255), x + 8 * i);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0); load(1);
    asm volatile("cp.async.wait_group 2;" ::: "memory");
    __syncthreads();
    const int no = (cnt + 7) >> 3;
    float fa[CT][4];
#pragma unroll 1
    for (int q = 0; q < 42; q++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        if (CT == 8) __syncthreads(); else __syncwarp();
        load(q + 2);
        const int j = q / 6, th = q % 6, code = sel7(of, j) >> 24; const uint8_t* b = sm.w[wp][q % E1_ST];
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
                        for (int c = 0; c < CT; c++) if (CT <= 2 || c < no) { const uint2 x = *reinterpret_cast<const uint2*>(sm.x + (CT < 8 ? xrow(c * 8 + g) + col + 8 * k : ((q % 3) * 64 + c * 8 + g) * 256 + ((tile * 16 + 8 * k + xrot(c * 8 + g)) & 255))); mma_i8(ia[c], lo.x, hi.x, lo.y, hi.y, x.x, x.y); }
                    }
                }
#pragma unroll
                for (int c = 0; c < CT; c++) { const float a = sm.xs[c * 8 + 2 * t][2 * th + h], d = sm.xs[c * 8 + 2 * t + 1][2 * th + h]; fa[c][0] = fmaf((float)ia[c][0], a, fa[c][0]); fa[c][1] = fmaf((float)ia[c][1], d, fa[c][1]); fa[c][2] = fmaf((float)ia[c][2], a, fa[c][2]); fa[c][3] = fmaf((float)ia[c][3], d, fa[c][3]); }
            }
        });
        if (th < 5) continue;
        const int n = (n0 + 64 * j) * 16; const float2 cu = cu_of(code); __half h0 = sg[0][0], h1 = sg[0][1];
#pragma unroll
        for (int i = 1; i < 7; i++) if (j == i) { h0 = sg[i][0]; h1 = sg[i][1]; }
       
        const float sa = __half2float(h0) * (cu.y * (1.f / 256.f)), sb = __half2float(h1) * (cu.y * (1.f / 256.f)); uint32_t mk = 0;
#pragma unroll
        for (int c = 0; c < CT; c++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float h = code ? (fa[c][i] - cu.x * sm.xs[c * 8 + 2 * t + (i & 1)][NB]) * (i < 2 ? sa : sb) : 0.f, y = fmaxf(0.f, 16.f * tanhf(h * 0.0625f));
                sm.out[wp][c * 8 + 2 * t + (i & 1)][g + (i < 2 ? 0 : 8)] = __float2bfloat16_rn(y * y);
                if (y > 0.f && c * 8 + 2 * t + (i & 1) < cnt) mk |= 1u << (g + (i < 2 ? 0 : 8));
            }
        if (Mk) { const uint32_t v = __reduce_or_sync(~0u, mk); if (l == 0) Mk[(size_t)blockIdx.y * NG + (n >> 4)] = (uint16_t)v; }
        __syncwarp();
        for (int i = l; i < cnt * 2; i += 32) *reinterpret_cast<uint4*>(A + (size_t)prs[st + (i >> 1)] * NE + n + (i & 1) * 8) = *reinterpret_cast<const uint4*>(&sm.out[wp][i >> 1][(i & 1) * 8]);
        __syncwarp();
    }
}
extern __shared__ __align__(16) uint8_t nqf_sm[];
#define NQ_E1(CT) extern "C" __global__ void nqf_e1_##CT(const NqTab* tab, const int* ent, const int* nexp, const int* prs, const int8_t* Xq, const float* Xs, bf16* A, uint16_t* Mk) { PDL_ENTRY e1<CT>(*reinterpret_cast<E1<CT>*>(nqf_sm), tab, ent, nexp, prs, Xq, Xs, A, Mk); }
NQ_E1(1) NQ_E1(2) NQ_E1(4) NQ_E1(8)
static_assert(sizeof(E1<1>) <= 90 * 1024 && sizeof(E1<2>) <= 66 * 1024 && sizeof(E1<4>) <= 96 * 1024 && sizeof(E1<8>) <= 97 * 1024, "NQ_KERNELS in flash.rs");

// ---------------------------------------------------------------- stage 2: O[pair][KL] = W2 a, reading only the strips of neurons that are not zero
// A warp takes every 8th block of 32 neurons in rising order; four strips are on their way while it adds the four before; the 8 sums are added in order.  grid (P, 2), block 256: block y makes the outputs 768 y .. +767
// Bytes become floats without a conversion (those run at a fraction of the normal rate): M + w is put together from the bits, M x goes out again with the centre.
__host__ __device__ constexpr float M_of(int c) { return c >= 10 ? 256.f : 128.f; }                                        // the weights of codes 10 and 11 need all 8 bits
template <int C> __device__ __forceinline__ float mw(uint32_t u, int i) {
    if (C >= 10) return __uint_as_float(0x43800000u | (u >> (8 * i) & 255u) << 15);
    return __uint_as_float(__byte_perm(u, 0x43000000u, i == 0 ? 0x7044 : i == 1 ? 0x7144 : i == 2 ? 0x7244 : 0x7344));
}
#ifndef CH
#define CH 6
#endif
constexpr int E2_CH = CH, E2_B = 3 * 192;
struct E2 { union { uint8_t w[8][2 * E2_CH][E2_B]; float red[8][768]; }; uint16_t k[8][NE / 8], a[8][NE / 8]; uint32_t off[NG]; __half s2[NE]; };
extern "C" __global__ void __launch_bounds__(256) nqf_e2(const NqTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    E2& sm = *reinterpret_cast<E2*>(nqf_sm);
    { const int* q = ent + 3 * (*nexp - 1); if ((int)blockIdx.x >= q[1] + q[2]) return; }                                  // pairs left out by the router
    const int pid = prs[blockIdx.x], half = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, l = tid & 31;
    const uint8_t* rec = tab[ids[pid]].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + NG; const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)pid * NE;
    int cnt = 0; uint16_t av[NE / 256]; bool on[NE / 256];
#pragma unroll
    for (int j = 0; j < NE / 256; j++) av[j] = ap[(j * 8 + wp) * 32 + l];
    for (int i = tid; i < NG; i += 256) sm.off[i] = off[i];
    for (int i = tid; i < NE / 8; i += 256) reinterpret_cast<uint4*>(sm.s2)[i] = reinterpret_cast<const uint4*>(s2)[i];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NE / 256; j++) on[j] = (av[j] & 0x7FFFu) != 0 && (sm.off[((j * 8 + wp) * 32 + l) >> 4] >> 24) != 0;
#pragma unroll
    for (int j = 0; j < NE / 256; j++) {
        const uint32_t m = __ballot_sync(~0u, on[j]);
        if (on[j]) { const int at = cnt + __popc(m & ((1u << l) - 1u)); sm.k[wp][at] = (uint16_t)((j * 8 + wp) * 32 + l); sm.a[wp][at] = av[j]; }
        cnt += __popc(m);
    }
    __syncwarp();
    auto load = [&](int i0) {
#pragma unroll
        for (int c = 0; c < E2_CH; c++) if (i0 + c < cnt) {
            const int n = sm.k[wp][i0 + c]; const uint32_t o = sm.off[n >> 4]; const int by = 3 * bytes_of(o >> 24);
            const uint8_t* s = rec + ((size_t)(o & 0xFFFFFFu) << 4) + ((n & 15) * 2 + half) * by; uint8_t* d = sm.w[wp][(i0 + c) % (2 * E2_CH)];
            for (int i = l * 16; i < by; i += 512) cp16nq(d + i, s + i);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[3][8], ctr = 0.f;
#pragma unroll
    for (int i = 0; i < 24; i++) acc[i >> 3][i & 7] = 0.f;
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
#pragma unroll
                for (int r = 0; r < 3; r++) {
                    const uint2 v = eight<C>(reinterpret_cast<const uint32_t*>(b + r * bytes_of(C)), l); const uint32_t u[2] = {v.x, v.y};
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[r][i] = fmaf(mw<C>(u[i >> 2], i & 3), x, acc[r][i]);
                }
            });
        }
    }
    __syncthreads();                                                              // the sums take the place of the codes
#pragma unroll
    for (int i = 0; i < 24; i++) sm.red[wp][(i >> 3) * 256 + l * 8 + (i & 7)] = acc[i >> 3][i & 7] - ctr;
    __syncthreads();
    for (int n = tid; n < 768; n += 256) {
        float s = 0.f;
#pragma unroll
        for (int g = 0; g < 8; g++) s += sm.red[g][n];
        O[(size_t)pid * KL + half * 768 + n] = s;
    }
}
static_assert(sizeof(E2) <= 98 * 1024, "NQ_KERNELS in flash.rs");

// ---------------------------------------------------------------- stage 2 for prompts: a tile (expert, start, count <= 64) decodes every strip once
// nqf_list: the neurons that are not zero for some token of the tile, in runs of one code padded to 16, cut into windows of 32; their values x scale as whole numbers 0 .. 255 with one
// scale per token and 32 windows.  Lst [tile][LMAX] u16 (0xFFFF = padding), Lw [tile] windows, Xp: tile at (start + 8 tile) LMAX bytes: [window][R = count rounded up to 8][32], Sc [start + 8 tile + token][SC]: 8 scales, [SC - 1] = centre sum.
constexpr int LMAX = NE + 11 * 32, SEG = 32, SC = 16;       // runs are padded to 16, the end to 32
struct NL { uint8_t code[NG]; uint16_t k[LMAX]; __half s2[NE]; };
constexpr int NLW = NG / 32;
extern "C" __global__ void nqf_list(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const bf16* __restrict__ A, const uint16_t* __restrict__ Mk, uint16_t* __restrict__ Lst, int* __restrict__ Lw, uint8_t* __restrict__ Xp, float* __restrict__ Sc) { PDL_ENTRY
    NL& sm = *reinterpret_cast<NL*>(nqf_sm);
    const int j = blockIdx.x; if (j >= *nexp) return;
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31;       // 448 threads
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + NG; const __half* s2 = reinterpret_cast<const __half*>(rec + REC_S2);
    const int code = off[tid] >> 24; const uint32_t f = code ? Mk[(size_t)j * NG + tid] : 0;                    // thread: a group of 16 neurons
    { const uint4 a = reinterpret_cast<const uint4*>(s2)[tid], b = reinterpret_cast<const uint4*>(s2)[tid + NG]; reinterpret_cast<uint4*>(sm.s2)[tid] = a; reinterpret_cast<uint4*>(sm.s2)[tid + NG] = b; }
    sm.code[tid] = (uint8_t)code;
    __syncthreads();
    // place of this group's neurons: runs by falling code, groups in order
    __shared__ int c8[NLW]; int at = 0, mine = 0;
#pragma unroll 1
    for (int c = 11; c >= 1; c--) {
        int v = code == c ? __popc(f) : 0, pre = 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, v, o); if (l >= o) v += u; }      // sums up to and with this lane
        if (l == 31) c8[wp] = v;
        __syncthreads();
        int all = 0;
#pragma unroll
        for (int w = 0; w < NLW; w++) { if (w < wp) pre += c8[w]; all += c8[w]; }
        if (code == c) mine = at + pre + v - __popc(f);
        const int end = at + all, to = (end + 15) & ~15;
        for (int i = end; i < to; i++) if (i - end == tid) sm.k[i] = 0xFFFF;
        at = to;
        __syncthreads();
    }
    for (int i = 0; i < 16; i++) if (f >> i & 1) sm.k[mine + __popc(f & ((1u << i) - 1u))] = (uint16_t)(tid * 16 + i);
    const int tot = (at + 31) & ~31; if (at < tot && tid < 16) sm.k[at + tid] = 0xFFFF;
    __syncthreads();
    if (tid == 0) Lw[j] = tot >> 5;
    for (int i = tid; i < tot; i += NG) Lst[(size_t)j * LMAX + i] = sm.k[i];
    const int R = (cnt + 7) & ~7; const size_t b0 = (size_t)(st + 8 * j); uint8_t* X = Xp + b0 * LMAX;
    for (int m = wp; m < R; m += NLW) {                                                                          // a warp per token
        const bf16* a = A + (size_t)prs[st + min(m, cnt - 1)] * NE; float ctr = 0.f; const bool real = m < cnt;
        for (int w0 = 0, g = 0; w0 * 32 < tot; w0 += SEG, g++) {
            const int nw = min(SEG, (tot >> 5) - w0); float mx = 0.f, v[SEG];
#pragma unroll
            for (int w = 0; w < SEG; w++) { v[w] = 0.f; if (w < nw && real) { const int n = sm.k[(w0 + w) * 32 + l]; if (n != 0xFFFF) v[w] = __bfloat162float(a[n]); } }
#pragma unroll
            for (int w = 0; w < SEG; w++) if (w < nw && real) { const int n = sm.k[(w0 + w) * 32 + l]; if (n != 0xFFFF) { v[w] *= __half2float(sm.s2[n]) * (cu_of(sm.code[n >> 4]).y * (1.f / 256.f)); mx = fmaxf(mx, v[w]); } }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
            const float s = fmaxf(mx, 1e-20f) * (1.f / 255.f), inv = 1.f / s;
#pragma unroll
            for (int w = 0; w < SEG; w++) if (w < nw) { const int n = sm.k[(w0 + w) * 32 + l], q = min(255, __float2int_rn(v[w] * inv)); X[(size_t)(w0 + w) * R * 32 + m * 32 + l] = (uint8_t)q; if (n != 0xFFFF) ctr = fmaf((float)q * s, cu_of(sm.code[n >> 4]).x, ctr); }
            if (l == 0) Sc[(b0 + m) * SC + g] = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ctr += __shfl_xor_sync(~0u, ctr, o);
        if (l == 0) Sc[(b0 + m) * SC + SC - 1] = ctr;
    }
}
__device__ __forceinline__ void mma_u8(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tr4nq(const uint32_t* a, uint32_t* o) {
    const uint32_t t0 = __byte_perm(a[0], a[1], 0x5140), t1 = __byte_perm(a[0], a[1], 0x7362), t2 = __byte_perm(a[2], a[3], 0x5140), t3 = __byte_perm(a[2], a[3], 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410); o[1] = __byte_perm(t0, t2, 0x7632); o[2] = __byte_perm(t1, t3, 0x5410); o[3] = __byte_perm(t1, t3, 0x7632);
}
// grid (6, tiles), block 128: block r makes the outputs 256 r .. +255; a warp takes 64 of them, a lane the eights 8 warp + (lane >> 2) of the strips 4 (lane & 3) .. +3 and 16 more
struct E2P { uint8_t w[3][32][192]; uint8_t x[3][64][32]; float o[64][256]; uint32_t off[NG]; uint8_t c[3][2]; };
extern "C" __global__ void nqf_e2p(const NqTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ nexp, const int* __restrict__ prs, const uint16_t* __restrict__ Lst, const int* __restrict__ Lw, const uint8_t* __restrict__ Xp, const float* __restrict__ Sc, float* __restrict__ O) { PDL_ENTRY
    E2P& sm = *reinterpret_cast<E2P*>(nqf_sm);
    const int j = blockIdx.y, r = blockIdx.x; if (j >= *nexp) return;
    const int e = ent[3 * j], st = ent[3 * j + 1], cnt = ent[3 * j + 2], tid = threadIdx.x, wp = tid >> 5, l = tid & 31, g = l >> 2, t = l & 3, R = (cnt + 7) & ~7, no = R >> 3, nw = Lw[j], h = 8 * wp + g;
    const uint8_t* rec = tab[e].rec; const uint32_t* off = reinterpret_cast<const uint32_t*>(rec) + NG; const uint16_t* L = Lst + (size_t)j * LMAX; const size_t b0 = (size_t)(st + 8 * j); const uint8_t* X = Xp + b0 * LMAX;
    for (int i = tid; i < R * 256; i += 128) sm.o[i >> 8][i & 255] = 0.f;
    for (int i = tid; i < NG; i += 128) sm.off[i] = off[i];
    int la = nw > 0 ? L[l] : 0, lb = nw > 1 ? L[32 + l] : 0, lc = nw > 2 ? L[64 + l] : 0;                    // the list is read three windows ahead
    __syncthreads();
    auto load = [&](int w) {
        if (w < nw) {
            const int s = w % 3, n = la;
            if (n != 0xFFFF) {
                const uint32_t of = sm.off[n >> 4]; const int by = bytes_of(of >> 24); const uint8_t* p = rec + ((size_t)(of & 0xFFFFFFu) << 4) + ((n & 15) * 6 + r) * by;
                for (int i = wp * 16; i < by; i += 64) cp16nq(sm.w[s][l] + i, p + i);
            }
            if (wp == 0 && (l & 15) == 0) sm.c[s][l >> 4] = n == 0xFFFF ? 0 : sm.off[n >> 4] >> 24;
            for (int i = tid; i < R * 2; i += 128) cp16nq(sm.x[s][i >> 1] + 16 * (i & 1), X + (size_t)w * R * 32 + i * 16);
        }
        la = lb; lb = lc; lc = w + 3 < nw ? L[(w + 3) * 32 + l] : 0;
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0); load(1);
    int c[8][4][4];
#pragma unroll
    for (int i = 0; i < 128; i++) c[i >> 4][i >> 2 & 3][i & 3] = 0;
#pragma unroll 1
    for (int w = 0; w < nw; w++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        load(w + 2);
        const int s = w % 3; uint32_t a[4][4];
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
        if (w % SEG == SEG - 1 || w == nw - 1) {
#pragma unroll
            for (int n = 0; n < 8; n++) if (n < no)
#pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int m = n * 8 + 2 * t + k; const float f = Sc[(b0 + m) * SC + w / SEG];
#pragma unroll
                    for (int i = 0; i < 4; i++) { sm.o[m][8 * h + i] += (float)c[n][i][k] * f; sm.o[m][8 * h + i + 4] += (float)c[n][i][2 + k] * f; c[n][i][k] = 0; c[n][i][2 + k] = 0; }
                }
        }
        __syncthreads();
    }
    for (int m = 0; m < cnt; m++) {
        const float ct = Sc[(b0 + m) * SC + SC - 1]; float* o = O + (size_t)prs[st + m] * KL + r * 256;
        o[tid] = sm.o[m][tid] - ct; o[tid + 128] = sm.o[m][tid + 128] - ct;
    }
}
static_assert(sizeof(E2P) <= 91 * 1024 && sizeof(NL) <= 31 * 1024 && (LMAX / 32 + SEG - 1) / SEG < SC, "NQ_KERNELS in flash.rs");
