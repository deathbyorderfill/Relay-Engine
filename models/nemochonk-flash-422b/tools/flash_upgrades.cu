// GPU overlay quantizer for NemoChonk-Flash-422B speed upgrades:
//   1. BF16 -> MXFP8 (tc::MX8 format: U8 E4M3 codes + U8 E8M0 block-32 scales) for gate.weight & indexer.wq_b
//   2. BF16 -> H16-LM3-Dual-G32 (3.25 bpw bit-sliced 512-chunk 3-bit Lloyd-Max + dual codebook) for trunk
//      Codebook A (bit7=0): +-{0.2451, 0.7560, 1.3440, 2.1520}
//      Codebook B (bit7=1): +-{0.2150, 0.6900, 1.3400, 2.6000}
//   3. Reuses fq_bf16_to_nvfp4_g16 (chunked for 262k x 5632 output.weight NVFP4 screened head!)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

__constant__ float c_e4m3[126];
__constant__ float c_e2m1_pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
__constant__ float c_lm3A[4] = {0.2451f, 0.7560f, 1.3440f, 2.1520f};
__constant__ float c_lm3B[4] = {0.2150f, 0.6900f, 1.3400f, 2.6000f};

static bool g_init = false;
static void init_e4m3() {
    if (g_init) return;
    float h[126];
    for (int b = 1; b <= 126; ++b) {
        int e = (b >> 3) & 0xF, m = b & 7;
        h[b - 1] = (e == 0) ? ((float)m / 8.0f) * ldexpf(1.0f, -6) : (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
    }
    cudaMemcpyToSymbol(c_e4m3, h, sizeof(h));
    g_init = true;
}

__device__ __forceinline__ float b2f(uint16_t u) { return __bfloat162float(__ushort_as_bfloat16(u)); }

struct Ws {
    uint8_t* d_in = nullptr; size_t cap_in = 0;
    float*   d_wr = nullptr; size_t cap_wr = 0;
    uint8_t* d_ow = nullptr; size_t cap_ow = 0;
    uint8_t* d_os = nullptr; size_t cap_os = 0;
    uint32_t* d_amax = nullptr;
    double*   d_stats = nullptr;
    unsigned long long* d_cbB = nullptr;
    void ensure(size_t ci, size_t cw, size_t co, size_t cs) {
        if (!d_amax)  cudaMalloc(&d_amax, 4);
        if (!d_stats) cudaMalloc(&d_stats, 16);
        if (!d_cbB)   cudaMalloc(&d_cbB, 8);
        if (ci > cap_in) { cudaFree(d_in); cudaMalloc(&d_in, ci); cap_in = ci; }
        if (cw > cap_wr) { cudaFree(d_wr); cudaMalloc(&d_wr, cw); cap_wr = cw; }
        if (co > cap_ow) { cudaFree(d_ow); cudaMalloc(&d_ow, co); cap_ow = co; }
        if (cs > cap_os) { cudaFree(d_os); cudaMalloc(&d_os, cs); cap_os = cs; }
    }
};
static Ws g_ws;

// ---------------------------------------------------------------- 1. BF16 -> MXFP8 (tc::MX8 block-32 E8M0)
__global__ void k_bf16_to_mx8(const uint16_t* __restrict__ W, uint8_t* __restrict__ C, uint8_t* __restrict__ S,
                              int64_t nblk, double* __restrict__ st) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t blk = (int64_t)blockIdx.x * 4 + wid;
    if (blk >= nblk) return;
    float v = b2f(W[blk * 32 + lane]);
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    float sc = 0.0f;
    uint8_t e8 = 0;
    if (am > 0.0f) {
        float raw = am / 448.0f;
        uint32_t bits = __float_as_uint(raw);
        bits = (bits + 0x007FFFFFu) & 0x7F800000u; // pow2_ceil
        int exp = (int)((bits >> 23) & 0xFF);
        if (exp < 1) exp = 1;
        if (exp > 254) exp = 254;
        e8 = (uint8_t)exp;
        sc = ldexpf(1.0f, exp - 127);
    }
    __nv_fp8_storage_t q = (sc > 0.0f) ? __nv_cvt_float_to_fp8(v / sc, __NV_SATFINITE, __NV_E4M3) : 0;
    C[blk * 32 + lane] = (uint8_t)q;
    if (lane == 0) S[blk] = e8;
    float r = __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3))) * sc;
    float e = (v - r) * (v - r), sg = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        e += __shfl_xor_sync(0xffffffffu, e, o);
        sg += __shfl_xor_sync(0xffffffffu, sg, o);
    }
    if (lane == 0) { atomicAdd(&st[0], (double)e); atomicAdd(&st[1], (double)sg); }
}

// ---------------------------------------------------------------- 2. BF16 -> H16-LM3-Dual-G32 (3.25 bpw bit-sliced 512-chunks)
__global__ void k_bf16_h16_amax(const uint16_t* __restrict__ W, float* __restrict__ Wr, uint32_t* __restrict__ d_amax, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx < total) ? b2f(W[idx]) : 0.0f;
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, mask, 16);
        v = (threadIdx.x & mask) ? (o - v) : (v + o);
    }
    v *= 0.25f;
    if (idx < total) Wr[idx] = v;
    float av = (idx < total) ? fabsf(v) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = av;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        for (int i = 0; i < 8; i++) bm = fmaxf(bm, sm[i]);
        if (bm > 0.0f) atomicMax(d_amax, __float_as_uint(bm));
    }
}

// 1 warp per 32-element block (grid = ceil(nblk/4), block = 128).
// Outputs bit-sliced codes into chunk-of-512 layout:
//   row_bytes = (K/512) * 192; chunk ch (512 elems = 16 blocks of 32 = 32 lanes x 16 elems):
//   plane 0 (bit0): bytes [0..63] (32 x uint16_t, one uint16_t per 16-elem half-block!)
//   plane 1 (bit1): bytes [64..127]
//   plane 2 (sign): bytes [128..191]
__global__ void k_quant_lm3_dual_g32(
    const float* __restrict__ Wr, uint8_t* __restrict__ out_c, uint8_t* __restrict__ out_s,
    float g, int64_t N, int64_t K, double* __restrict__ d_stats, unsigned long long* __restrict__ d_cbB
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t nblk = N * (K / 32);
    int64_t blk = (int64_t)blockIdx.x * 4 + wid;
    __shared__ float sv[4][32];
    __shared__ float sa[4][32];
    __shared__ double se[4], ss[4];
    __shared__ uint32_t scb[4];
    if (lane == 0) { se[wid] = 0.0; ss[wid] = 0.0; scb[wid] = 0; }

    if (blk < nblk) {
        int64_t row = blk / (K / 32);
        int64_t b_in_row = blk % (K / 32); // 0 .. K/32 - 1
        int64_t ch = b_in_row >> 4;        // chunk of 512
        int b_in_ch = (int)(b_in_row & 15);// 0..15 (each block-32 is 2 half-blocks of 16 -> lanes 2*b and 2*b+1!)

        float v = Wr[blk * 32 + lane];
        float a = fabsf(v);
        sv[wid][lane] = v;
        sa[wid][lane] = a;
        __syncwarp();

        float bmax = a, bsig = v * v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, o));
            bsig += __shfl_xor_sync(0xffffffffu, bsig, o);
        }

        uint8_t* ch_base = out_c + row * ((K / 512) * 192) + ch * 192;
        uint16_t* p0 = reinterpret_cast<uint16_t*>(ch_base);
        uint16_t* p1 = reinterpret_cast<uint16_t*>(ch_base + 64);
        uint16_t* p2 = reinterpret_cast<uint16_t*>(ch_base + 128);

        if (bmax == 0.0f) {
            if (lane < 2) {
                p0[b_in_ch * 2 + lane] = 0;
                p1[b_in_ch * 2 + lane] = 0;
                p2[b_in_ch * 2 + lane] = 0;
            }
            if (lane == 0) out_s[blk] = 0;
        } else {
            float best_err = 1e38f; int best_si = 0, best_cb = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int si = lane + k * 32;
                if (si < 126) {
                    float s = c_e4m3[si] * g;
                    float a0 = c_lm3A[0]*s, a1 = c_lm3A[1]*s, a2 = c_lm3A[2]*s, a3 = c_lm3A[3]*s;
                    float ma0 = 0.5f*(a0+a1), ma1 = 0.5f*(a1+a2), ma2 = 0.5f*(a2+a3);
                    float b0 = c_lm3B[0]*s, b1 = c_lm3B[1]*s, b2 = c_lm3B[2]*s, b3 = c_lm3B[3]*s;
                    float mb0 = 0.5f*(b0+b1), mb1 = 0.5f*(b1+b2), mb2 = 0.5f*(b2+b3);
                    float eA = 0.0f, eB = 0.0f;
#pragma unroll 4
                    for (int i = 0; i < 32; ++i) {
                        float x = sa[wid][i];
                        float qA = (x < ma1) ? ((x < ma0) ? a0 : a1) : ((x < ma2) ? a2 : a3);
                        float dA = x - qA; eA = fmaf(dA, dA, eA);
                        float qB = (x < mb1) ? ((x < mb0) ? b0 : b1) : ((x < mb2) ? b2 : b3);
                        float dB = x - qB; eB = fmaf(dB, dB, eB);
                    }
                    if (eA < best_err) { best_err = eA; best_si = si; best_cb = 0; }
                    if (eB < best_err) { best_err = eB; best_si = si; best_cb = 1; }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float oe = __shfl_xor_sync(0xffffffffu, best_err, o);
                int os = __shfl_xor_sync(0xffffffffu, best_si, o);
                int oc = __shfl_xor_sync(0xffffffffu, best_cb, o);
                if (oe < best_err || (oe == best_err && (os < best_si || (os == best_si && oc < best_cb)))) {
                    best_err = oe; best_si = os; best_cb = oc;
                }
            }
            float bs = c_e4m3[best_si] * g;
            const float* cb = best_cb ? c_lm3B : c_lm3A;
            float m0 = 0.5f*(cb[0]+cb[1])*bs, m1 = 0.5f*(cb[1]+cb[2])*bs, m2 = 0.5f*(cb[2]+cb[3])*bs;
            uint32_t idx = (a < m1) ? ((a < m0) ? 0u : 1u) : ((a < m2) ? 2u : 3u);
            uint32_t b0_bit = idx & 1u;
            uint32_t b1_bit = (idx >> 1) & 1u;
            uint32_t sg_bit = (v < 0.0f) ? 1u : 0u;
            uint32_t m_b0 = __ballot_sync(0xffffffffu, b0_bit != 0);
            uint32_t m_b1 = __ballot_sync(0xffffffffu, b1_bit != 0);
            uint32_t m_sg = __ballot_sync(0xffffffffu, sg_bit != 0);
            if (lane == 0) {
                p0[b_in_ch * 2 + 0] = (uint16_t)(m_b0 & 0xFFFFu);
                p0[b_in_ch * 2 + 1] = (uint16_t)(m_b0 >> 16);
                p1[b_in_ch * 2 + 0] = (uint16_t)(m_b1 & 0xFFFFu);
                p1[b_in_ch * 2 + 1] = (uint16_t)(m_b1 >> 16);
                p2[b_in_ch * 2 + 0] = (uint16_t)(m_sg & 0xFFFFu);
                p2[b_in_ch * 2 + 1] = (uint16_t)(m_sg >> 16);
                out_s[blk] = (uint8_t)((best_cb << 7) | (best_si + 1));
                se[wid] = (double)best_err;
                ss[wid] = (double)bsig;
                scb[wid] = (uint32_t)best_cb;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double e = se[0]+se[1]+se[2]+se[3], sg = ss[0]+ss[1]+ss[2]+ss[3];
        uint32_t c = scb[0]+scb[1]+scb[2]+scb[3];
        if (e > 0.0) atomicAdd(&d_stats[0], e);
        if (sg > 0.0) atomicAdd(&d_stats[1], sg);
        if (c > 0) atomicAdd(d_cbB, (unsigned long long)c);
    }
}

// ---------------------------------------------------------------- 3. Chunked NVFP4 G16 for giant output.weight [262144, 5632]
__global__ void k_amax_bf16(const uint16_t* __restrict__ W, uint32_t* __restrict__ d_amax, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float av = (idx < n) ? fabsf(b2f(W[idx])) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = av;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.0f;
        for (int i = 0; i < 8; i++) bm = fmaxf(bm, sm[i]);
        if (bm > 0.0f) atomicMax(d_amax, __float_as_uint(bm));
    }
}
__device__ __forceinline__ uint8_t e2m1_c(float r) {
    if (r < 1.25f) return (r < 0.25f) ? 0u : ((r < 0.75f) ? 1u : 2u);
    if (r < 2.5f)  return (r < 1.75f) ? 3u : 4u;
    return (r < 3.5f) ? 5u : ((r < 5.0f) ? 6u : 7u);
}
__global__ void k_nvfp4_g16(const uint16_t* __restrict__ W, uint8_t* __restrict__ Q4, uint8_t* __restrict__ SC,
                            float g, int64_t nblk, double* __restrict__ st) {
    int hw = threadIdx.x >> 4, l16 = threadIdx.x & 15;
    int64_t blk = (int64_t)blockIdx.x * 8 + hw;
    __shared__ float sv[8][16], sa[8][16];
    __shared__ double se[8], ss[8];
    if (l16 == 0) { se[hw] = 0.0; ss[hw] = 0.0; }
    if (blk < nblk) {
        float v = b2f(W[blk * 16 + l16]), a = fabsf(v);
        sv[hw][l16] = v; sa[hw][l16] = a;
        __syncwarp();
        float bm = a, sg = v * v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, o, 16));
            sg += __shfl_xor_sync(0xffffffffu, sg, o, 16);
        }
        if (bm == 0.0f) {
            if (l16 < 8) Q4[blk * 8 + l16] = 0;
            if (l16 == 0) SC[blk] = 0;
        } else {
            float be = 1e38f; int bsi = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                int si = l16 + k * 16;
                if (si < 126) {
                    float s = c_e4m3[si] * g, inv = 1.0f / s, er = 0.0f;
#pragma unroll 4
                    for (int i = 0; i < 16; i++) {
                        float x = sa[hw][i];
                        float q = c_e2m1_pos[e2m1_c(x * inv)] * s;
                        float d = x - q; er = fmaf(d, d, er);
                    }
                    if (er < be) { be = er; bsi = si; }
                }
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                float oe = __shfl_xor_sync(0xffffffffu, be, o, 16);
                int os = __shfl_xor_sync(0xffffffffu, bsi, o, 16);
                if (oe < be || (oe == be && os < bsi)) { be = oe; bsi = os; }
            }
            if (l16 < 8) {
                float inv = 1.0f / (c_e4m3[bsi] * g);
                float x0 = sv[hw][2*l16], x1 = sv[hw][2*l16+1];
                uint8_t c0 = e2m1_c(fabsf(x0)*inv) | (x0 < 0.0f ? 8u : 0u);
                uint8_t c1 = e2m1_c(fabsf(x1)*inv) | (x1 < 0.0f ? 8u : 0u);
                Q4[blk * 8 + l16] = (uint8_t)(c0 | (c1 << 4));
            }
            if (l16 == 0) { SC[blk] = (uint8_t)(bsi + 1); se[hw] = (double)be; ss[hw] = (double)sg; }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double e = 0.0, sg = 0.0;
        for (int i = 0; i < 8; i++) { e += se[i]; sg += ss[i]; }
        if (e > 0.0) atomicAdd(&st[0], e);
        if (sg > 0.0) atomicAdd(&st[1], sg);
    }
}

extern "C" {

int up_bf16_to_mx8(const uint16_t* h_w, int64_t N, int64_t K, uint8_t* h_c, uint8_t* h_s, double* h_err, double* h_sig) {
    init_e4m3();
    int64_t tot = N * K;
    g_ws.ensure((size_t)(tot * 2), 16, (size_t)tot, (size_t)(tot / 32));
    cudaMemcpy(g_ws.d_in, h_w, (size_t)(tot * 2), cudaMemcpyHostToDevice);
    cudaMemset(g_ws.d_stats, 0, 16);
    int64_t nblk = tot / 32;
    k_bf16_to_mx8<<<(unsigned int)((nblk + 3) / 4), 128>>>((const uint16_t*)g_ws.d_in, g_ws.d_ow, g_ws.d_os, nblk, g_ws.d_stats);
    cudaMemcpy(h_c, g_ws.d_ow, (size_t)tot, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, g_ws.d_os, (size_t)(tot / 32), cudaMemcpyDeviceToHost);
    double st[2] = {0, 0}; cudaMemcpy(st, g_ws.d_stats, 16, cudaMemcpyDeviceToHost);
    *h_err = st[0]; *h_sig = st[1];
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int up_bf16_to_lm3_dual_g32(const uint16_t* h_w, int64_t N, int64_t K, uint8_t* h_c, uint8_t* h_s, float* h_g,
                            double* h_err, double* h_sig, uint64_t* h_cbB) {
    init_e4m3();
    if ((K & 511) != 0) return -1;
    int64_t tot = N * K;
    size_t sz_in = (size_t)(tot * 2), sz_wr = (size_t)(tot * 4);
    size_t sz_oc = (size_t)(N * (K / 512) * 192), sz_os = (size_t)(tot / 32);
    g_ws.ensure(sz_in, sz_wr, sz_oc, sz_os);
    cudaMemcpy(g_ws.d_in, h_w, sz_in, cudaMemcpyHostToDevice);
    cudaMemset(g_ws.d_amax, 0, 4);
    cudaMemset(g_ws.d_stats, 0, 16);
    cudaMemset(g_ws.d_cbB, 0, 8);
    k_bf16_h16_amax<<<(unsigned int)((tot + 255) / 256), 256>>>((const uint16_t*)g_ws.d_in, g_ws.d_wr, g_ws.d_amax, tot);
    uint32_t amu = 0; cudaMemcpy(&amu, g_ws.d_amax, 4, cudaMemcpyDeviceToHost);
    float am; memcpy(&am, &amu, 4);
    float g = (am > 0.0f) ? (am / (448.0f * 2.6000f)) : 1.0f;
    *h_g = g;
    int64_t nblk = tot / 32;
    k_quant_lm3_dual_g32<<<(unsigned int)((nblk + 3) / 4), 128>>>(g_ws.d_wr, g_ws.d_ow, g_ws.d_os, g, N, K, g_ws.d_stats, g_ws.d_cbB);
    cudaMemcpy(h_c, g_ws.d_ow, sz_oc, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, g_ws.d_os, sz_os, cudaMemcpyDeviceToHost);
    double st[2] = {0, 0}; unsigned long long cb = 0;
    cudaMemcpy(st, g_ws.d_stats, 16, cudaMemcpyDeviceToHost);
    cudaMemcpy(&cb, g_ws.d_cbB, 8, cudaMemcpyDeviceToHost);
    *h_err = st[0]; *h_sig = st[1]; *h_cbB = (uint64_t)cb;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int up_bf16_to_nvfp4_chunked(const uint16_t* h_w, int64_t N, int64_t K, uint8_t* h_q4, uint8_t* h_sc, float* h_g,
                             double* h_err, double* h_sig) {
    init_e4m3();
    const int64_t cr = 32768;
    // Pass 1: global amax
    uint32_t best_u = 0;
    for (int64_t r0 = 0; r0 < N; r0 += cr) {
        int64_t rn = (r0 + cr <= N) ? cr : (N - r0);
        int64_t tot = rn * K;
        g_ws.ensure((size_t)(tot * 2), 16, 16, 16);
        cudaMemcpy(g_ws.d_in, h_w + r0 * K, (size_t)(tot * 2), cudaMemcpyHostToDevice);
        cudaMemset(g_ws.d_amax, 0, 4);
        k_amax_bf16<<<(unsigned int)((tot + 255) / 256), 256>>>((const uint16_t*)g_ws.d_in, g_ws.d_amax, tot);
        uint32_t u = 0; cudaMemcpy(&u, g_ws.d_amax, 4, cudaMemcpyDeviceToHost);
        if (u > best_u) best_u = u;
    }
    float am; memcpy(&am, &best_u, 4);
    float g = (am > 0.0f) ? exp2f(ceilf(log2f(am / (6.0f * 448.0f)))) : 1.0f;
    *h_g = g;
    double te = 0.0, ts = 0.0;
    for (int64_t r0 = 0; r0 < N; r0 += cr) {
        int64_t rn = (r0 + cr <= N) ? cr : (N - r0);
        int64_t tot = rn * K;
        g_ws.ensure((size_t)(tot * 2), 16, (size_t)(tot / 2), (size_t)(tot / 16));
        cudaMemcpy(g_ws.d_in, h_w + r0 * K, (size_t)(tot * 2), cudaMemcpyHostToDevice);
        cudaMemset(g_ws.d_stats, 0, 16);
        int64_t nblk = tot / 16;
        k_nvfp4_g16<<<(unsigned int)((nblk + 7) / 8), 128>>>((const uint16_t*)g_ws.d_in, g_ws.d_ow, g_ws.d_os, g, nblk, g_ws.d_stats);
        cudaMemcpy(h_q4 + r0 * (K / 2), g_ws.d_ow, (size_t)(tot / 2), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc + r0 * (K / 16), g_ws.d_os, (size_t)(tot / 16), cudaMemcpyDeviceToHost);
        double st[2] = {0, 0}; cudaMemcpy(st, g_ws.d_stats, 16, cudaMemcpyDeviceToHost);
        te += st[0]; ts += st[1];
    }
    *h_err = te; *h_sig = ts;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

} // extern "C"
