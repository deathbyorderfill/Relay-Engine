#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

__constant__ float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
__constant__ float c_e2m1_pos[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};
__constant__ float c_e4m3[126]; // positive E4M3 bytes 1..126

static bool g_inited = false;

static void init_tables() {
    if (g_inited) return;
    float h_e4m3[126];
    for (int b = 1; b <= 126; ++b) {
        int e = (b >> 3) & 0xF;
        int m = b & 0x7;
        h_e4m3[b - 1] = (e == 0)
            ? ((float)m / 8.0f) * ldexpf(1.0f, -6)
            : (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
    }
    cudaMemcpyToSymbol(c_e4m3, h_e4m3, sizeof(h_e4m3));
    g_inited = true;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

// Persistent scratch workspace to avoid per-tensor cudaMalloc overhead
struct Workspace {
    uint8_t*  d_in_u8   = nullptr; size_t cap_in_u8   = 0;
    uint8_t*  d_sc_u8   = nullptr; size_t cap_sc_u8   = 0;
    float*    d_wrot    = nullptr; size_t cap_wrot    = 0;
    uint8_t*  d_out_w   = nullptr; size_t cap_out_w   = 0;
    uint8_t*  d_out_s   = nullptr; size_t cap_out_s   = 0;
    uint32_t* d_amax    = nullptr;
    double*   d_stats   = nullptr; // [err_sum, sig_sum]
    unsigned long long* d_cbB = nullptr;

    void ensure(size_t in_u8, size_t sc_u8, size_t wrot_bytes, size_t out_w, size_t out_s) {
        if (!d_amax)  cudaMalloc(&d_amax, sizeof(uint32_t));
        if (!d_stats) cudaMalloc(&d_stats, 2 * sizeof(double));
        if (!d_cbB)   cudaMalloc(&d_cbB, sizeof(unsigned long long));
        if (in_u8 > cap_in_u8)       { cudaFree(d_in_u8); cudaMalloc(&d_in_u8, in_u8); cap_in_u8 = in_u8; }
        if (sc_u8 > cap_sc_u8)       { cudaFree(d_sc_u8); cudaMalloc(&d_sc_u8, sc_u8); cap_sc_u8 = sc_u8; }
        if (wrot_bytes > cap_wrot)   { cudaFree(d_wrot);  cudaMalloc(&d_wrot, wrot_bytes); cap_wrot = wrot_bytes; }
        if (out_w > cap_out_w)       { cudaFree(d_out_w); cudaMalloc(&d_out_w, out_w); cap_out_w = out_w; }
        if (out_s > cap_out_s)       { cudaFree(d_out_s); cudaMalloc(&d_out_s, out_s); cap_out_s = out_s; }
    }
};

static Workspace g_ws;

// -----------------------------------------------------------------------------
// 1. MXFP4 -> H_16 -> NVFP2 Dual-Codebook E2M1 ({0.5,1.5} / {0.5,2.0}) Block-64
// -----------------------------------------------------------------------------
__global__ void k_mxfp4_dequant_h16_amax(
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ s_mxfp4,
    float* __restrict__ w_rot,
    uint32_t* __restrict__ d_amax,
    int64_t total_elems
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (idx < total_elems) {
        uint8_t b = w_mxfp4[idx >> 1];
        int nib = (idx & 1) ? (b >> 4) : (b & 0xF);
        int sb = (int)s_mxfp4[idx >> 5];
        v = c_e2m1[nib] * ldexpf(1.0f, sb - 127);
    }
    // Exact 16-point normalized Walsh-Hadamard along K (half-warp butterfly, exact 1/4)
    #pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, mask, 16);
        v = (threadIdx.x & mask) ? (o - v) : (v + o);
    }
    v *= 0.25f;
    if (idx < total_elems) {
        w_rot[idx] = v;
    }
    float av = (idx < total_elems) ? fabsf(v) : 0.0f;
    // Warp reduce amax
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
    }
    __shared__ float s_wmax[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) s_wmax[wid] = av;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) bmax = fmaxf(bmax, s_wmax[i]);
        if (bmax > 0.0f) atomicMax(d_amax, __float_as_uint(bmax));
    }
}

__global__ void k_quant_nvfp2_dual_g64(
    const float* __restrict__ w_rot,
    uint8_t* __restrict__ out_w,
    uint8_t* __restrict__ out_s,
    float g,
    int64_t num_blocks,
    double* __restrict__ d_stats,
    unsigned long long* __restrict__ d_cbB
) {
    // 4 warps per block = 128 threads; each warp handles one 64-element block
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t blk = (int64_t)blockIdx.x * 4 + wid;

    __shared__ float smem_v[4][64];
    __shared__ float smem_a[4][64];
    __shared__ double s_err[4];
    __shared__ double s_sig[4];
    __shared__ uint32_t s_cbB[4];

    if (lane == 0) { s_err[wid] = 0.0; s_sig[wid] = 0.0; s_cbB[wid] = 0; }

    if (blk < num_blocks) {
        const float* base = w_rot + blk * 64;
        float v0 = base[lane];
        float v1 = base[lane + 32];
        float a0 = fabsf(v0);
        float a1 = fabsf(v1);
        smem_v[wid][lane] = v0;
        smem_v[wid][lane + 32] = v1;
        smem_a[wid][lane] = a0;
        smem_a[wid][lane + 32] = a1;
        __syncwarp();

        float bmax = fmaxf(a0, a1);
        float bsig = v0 * v0 + v1 * v1;
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
            bsig += __shfl_xor_sync(0xffffffffu, bsig, mask);
        }

        if (bmax == 0.0f) {
            if (lane < 16) out_w[blk * 16 + lane] = 0;
            if (lane == 0) out_s[blk] = 0;
        } else {
            float best_err = 1e38f;
            int best_si = 0;
            int best_cb = 0;

            // Each lane evaluates up to 4 candidate E4M3 scales (0..125)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int si = lane + k * 32;
                if (si < 126) {
                    float s = c_e4m3[si] * g;
                    float lo   = 0.5f * s;
                    float hiA  = 1.5f * s;
                    float midA = 1.0f * s;
                    float hiB  = 2.0f * s;
                    float midB = 1.25f * s;

                    float errA = 0.0f;
                    float errB = 0.0f;
                    #pragma unroll 4
                    for (int i = 0; i < 64; ++i) {
                        float a = smem_a[wid][i];
                        float qA = (a >= midA) ? hiA : lo;
                        float dA = a - qA;
                        errA = fmaf(dA, dA, errA);
                        float qB = (a >= midB) ? hiB : lo;
                        float dB = a - qB;
                        errB = fmaf(dB, dB, errB);
                    }
                    if (errA < best_err) { best_err = errA; best_si = si; best_cb = 0; }
                    if (errB < best_err) { best_err = errB; best_si = si; best_cb = 1; }
                }
            }

            // Warp butterfly reduce to find global (best_err, best_si, best_cb)
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                float oe = __shfl_xor_sync(0xffffffffu, best_err, mask);
                int   os = __shfl_xor_sync(0xffffffffu, best_si, mask);
                int   oc = __shfl_xor_sync(0xffffffffu, best_cb, mask);
                if (oe < best_err || (oe == best_err && (os < best_si || (os == best_si && oc < best_cb)))) {
                    best_err = oe; best_si = os; best_cb = oc;
                }
            }

            if (lane < 16) {
                float best_s = c_e4m3[best_si] * g;
                float mid = best_cb ? (1.25f * best_s) : (1.0f * best_s);
                uint8_t packed = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float x = smem_v[wid][4 * lane + j];
                    uint8_t code = (x < 0.0f ? 2u : 0u) | (fabsf(x) >= mid ? 1u : 0u);
                    packed |= (uint8_t)(code << (2 * j));
                }
                out_w[blk * 16 + lane] = packed;
            }
            if (lane == 0) {
                out_s[blk] = (uint8_t)((best_cb << 7) | (best_si + 1));
                s_err[wid] = (double)best_err;
                s_sig[wid] = (double)bsig;
                s_cbB[wid] = (uint32_t)best_cb;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        double e = s_err[0] + s_err[1] + s_err[2] + s_err[3];
        double sg = s_sig[0] + s_sig[1] + s_sig[2] + s_sig[3];
        uint32_t cb = s_cbB[0] + s_cbB[1] + s_cbB[2] + s_cbB[3];
        if (e > 0.0) atomicAdd(&d_stats[0], e);
        if (sg > 0.0) atomicAdd(&d_stats[1], sg);
        if (cb > 0) atomicAdd(d_cbB, (unsigned long long)cb);
    }
}

// -----------------------------------------------------------------------------
// 2. BF16 -> Exhaustive-MSE NVFP4 Block-16 (exact nemo.rs q4codes/q4scales/q4g)
// -----------------------------------------------------------------------------
__global__ void k_bf16_amax(const uint16_t* __restrict__ w_bf16, uint32_t* __restrict__ d_amax, int64_t n_elems) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float av = (idx < n_elems) ? fabsf(bf16_to_f32(w_bf16[idx])) : 0.0f;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
    }
    __shared__ float s_wmax[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) s_wmax[wid] = av;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) bmax = fmaxf(bmax, s_wmax[i]);
        if (bmax > 0.0f) atomicMax(d_amax, __float_as_uint(bmax));
    }
}

__device__ __forceinline__ uint8_t e2m1_mag_code(float a, float s, float& q_out) {
    float inv_s = 1.0f / s;
    float r = a * inv_s;
    uint8_t c;
    if (r < 1.25f) {
        c = (r < 0.25f) ? 0u : ((r < 0.75f) ? 1u : 2u);
    } else if (r < 2.5f) {
        c = (r < 1.75f) ? 3u : 4u;
    } else {
        c = (r < 3.5f) ? 5u : ((r < 5.0f) ? 6u : 7u);
    }
    q_out = c_e2m1_pos[c] * s;
    return c;
}

__global__ void k_quant_nvfp4_g16(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ out_q4,
    uint8_t* __restrict__ out_sc,
    float g,
    int64_t num_blocks,
    double* __restrict__ d_stats
) {
    // 8 half-warps per block = 128 threads; each half-warp handles one 16-element block
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int64_t blk = (int64_t)blockIdx.x * 8 + hw;

    __shared__ float smem_v[8][16];
    __shared__ float smem_a[8][16];
    __shared__ double s_err[8];
    __shared__ double s_sig[8];

    if (l16 == 0) { s_err[hw] = 0.0; s_sig[hw] = 0.0; }

    if (blk < num_blocks) {
        float v = bf16_to_f32(w_bf16[blk * 16 + l16]);
        float a = fabsf(v);
        smem_v[hw][l16] = v;
        smem_a[hw][l16] = a;
        __syncwarp();

        float bmax = a;
        float bsig = v * v;
        #pragma unroll
        for (int mask = 8; mask >= 1; mask >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask, 16));
            bsig += __shfl_xor_sync(0xffffffffu, bsig, mask, 16);
        }

        if (bmax == 0.0f) {
            if (l16 < 8) out_q4[blk * 8 + l16] = 0;
            if (l16 == 0) out_sc[blk] = 0;
        } else {
            float best_err = 1e38f;
            int best_si = 0;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int si = l16 + k * 16;
                if (si < 126) {
                    float s = c_e4m3[si] * g;
                    float inv_s = 1.0f / s;
                    float err = 0.0f;
                    #pragma unroll 4
                    for (int i = 0; i < 16; ++i) {
                        float x = smem_a[hw][i];
                        float r = x * inv_s;
                        float q;
                        if (r < 1.25f) {
                            q = (r < 0.25f) ? 0.0f : ((r < 0.75f) ? 0.5f : 1.0f);
                        } else if (r < 2.5f) {
                            q = (r < 1.75f) ? 1.5f : 2.0f;
                        } else {
                            q = (r < 3.5f) ? 3.0f : ((r < 5.0f) ? 4.0f : 6.0f);
                        }
                        float d = x - q * s;
                        err = fmaf(d, d, err);
                    }
                    if (err < best_err) { best_err = err; best_si = si; }
                }
            }

            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                float oe = __shfl_xor_sync(0xffffffffu, best_err, mask, 16);
                int   os = __shfl_xor_sync(0xffffffffu, best_si, mask, 16);
                if (oe < best_err || (oe == best_err && os < best_si)) {
                    best_err = oe; best_si = os;
                }
            }

            if (l16 < 8) {
                float best_s = c_e4m3[best_si] * g;
                float x0 = smem_v[hw][2 * l16];
                float x1 = smem_v[hw][2 * l16 + 1];
                float qtmp;
                uint8_t c0 = e2m1_mag_code(fabsf(x0), best_s, qtmp) | (x0 < 0.0f ? 8u : 0u);
                uint8_t c1 = e2m1_mag_code(fabsf(x1), best_s, qtmp) | (x1 < 0.0f ? 8u : 0u);
                out_q4[blk * 8 + l16] = (uint8_t)(c0 | (c1 << 4));
            }
            if (l16 == 0) {
                out_sc[blk] = (uint8_t)(best_si + 1);
                s_err[hw] = (double)best_err;
                s_sig[hw] = (double)bsig;
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        double e = 0.0, sg = 0.0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { e += s_err[i]; sg += s_sig[i]; }
        if (e > 0.0) atomicAdd(&d_stats[0], e);
        if (sg > 0.0) atomicAdd(&d_stats[1], sg);
    }
}

// -----------------------------------------------------------------------------
// 3. BF16 -> Block-64 FP8 E4M3 with BF16 scales (8.25 bpw for embeddings/head)
// -----------------------------------------------------------------------------
__global__ void k_quant_fp8_g64(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ out_fp8,
    uint16_t* __restrict__ out_sc_bf16,
    int64_t num_blocks,
    double* __restrict__ d_stats
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t blk = (int64_t)blockIdx.x * 4 + wid;

    __shared__ double s_err[4];
    __shared__ double s_sig[4];
    if (lane == 0) { s_err[wid] = 0.0; s_sig[wid] = 0.0; }

    if (blk < num_blocks) {
        int64_t base = blk * 64;
        float v0 = bf16_to_f32(w_bf16[base + lane]);
        float v1 = bf16_to_f32(w_bf16[base + lane + 32]);
        float bmax = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, mask));
        }
        __nv_bfloat16 sc_bf = __float2bfloat16(bmax > 0.0f ? (bmax / 448.0f) : 0.0f);
        float sc_f = __bfloat162float(sc_bf);
        float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

        __nv_fp8_storage_t q0 = __nv_cvt_float_to_fp8(v0 * inv_s, __NV_SATFINITE, __NV_E4M3);
        __nv_fp8_storage_t q1 = __nv_cvt_float_to_fp8(v1 * inv_s, __NV_SATFINITE, __NV_E4M3);
        out_fp8[base + lane] = (uint8_t)q0;
        out_fp8[base + lane + 32] = (uint8_t)q1;
        if (lane == 0) out_sc_bf16[blk] = __bfloat16_as_ushort(sc_bf);

        // Exact dequant error
        __half_raw hr0 = __nv_cvt_fp8_to_halfraw(q0, __NV_E4M3);
        __half_raw hr1 = __nv_cvt_fp8_to_halfraw(q1, __NV_E4M3);
        float r0 = __half2float(*reinterpret_cast<const __half*>(&hr0)) * sc_f;
        float r1 = __half2float(*reinterpret_cast<const __half*>(&hr1)) * sc_f;
        float e = (v0 - r0) * (v0 - r0) + (v1 - r1) * (v1 - r1);
        float sg = v0 * v0 + v1 * v1;
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            e += __shfl_xor_sync(0xffffffffu, e, mask);
            sg += __shfl_xor_sync(0xffffffffu, sg, mask);
        }
        if (lane == 0) { s_err[wid] = (double)e; s_sig[wid] = (double)sg; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double e = s_err[0] + s_err[1] + s_err[2] + s_err[3];
        double sg = s_sig[0] + s_sig[1] + s_sig[2] + s_sig[3];
        if (e > 0.0) atomicAdd(&d_stats[0], e);
        if (sg > 0.0) atomicAdd(&d_stats[1], sg);
    }
}

extern "C" {

int fq_mxfp4_to_nvfp2_h16_g64(
    const uint8_t* h_w_mxfp4,
    const uint8_t* h_s_mxfp4,
    int64_t N, int64_t K,
    uint8_t* h_out_w,
    uint8_t* h_out_s,
    float* h_out_g,
    double* h_err_sum,
    double* h_sig_sum,
    uint64_t* h_cbB_cnt
) {
    init_tables();
    if ((K & 63) != 0) return -1;
    int64_t total = N * K;
    size_t sz_in_w = (size_t)(total / 2);
    size_t sz_in_s = (size_t)(total / 32);
    size_t sz_wrot = (size_t)(total * sizeof(float));
    size_t sz_out_w = (size_t)(total / 4);
    size_t sz_out_s = (size_t)(total / 64);

    g_ws.ensure(sz_in_w, sz_in_s, sz_wrot, sz_out_w, sz_out_s);
    cudaMemcpy(g_ws.d_in_u8, h_w_mxfp4, sz_in_w, cudaMemcpyHostToDevice);
    cudaMemcpy(g_ws.d_sc_u8, h_s_mxfp4, sz_in_s, cudaMemcpyHostToDevice);
    cudaMemset(g_ws.d_amax, 0, sizeof(uint32_t));
    cudaMemset(g_ws.d_stats, 0, 2 * sizeof(double));
    cudaMemset(g_ws.d_cbB, 0, sizeof(unsigned long long));

    int64_t grid1 = (total + 255) / 256;
    k_mxfp4_dequant_h16_amax<<<(unsigned int)grid1, 256>>>(g_ws.d_in_u8, g_ws.d_sc_u8, g_ws.d_wrot, g_ws.d_amax, total);

    uint32_t h_amax_u = 0;
    cudaMemcpy(&h_amax_u, g_ws.d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    float amax;
    memcpy(&amax, &h_amax_u, sizeof(float));
    float g = (amax > 0.0f) ? (amax / (448.0f * 2.0f)) : 1.0f;
    *h_out_g = g;

    int64_t nblk = total / 64;
    int64_t grid2 = (nblk + 3) / 4;
    k_quant_nvfp2_dual_g64<<<(unsigned int)grid2, 128>>>(g_ws.d_wrot, g_ws.d_out_w, g_ws.d_out_s, g, nblk, g_ws.d_stats, g_ws.d_cbB);

    cudaMemcpy(h_out_w, g_ws.d_out_w, sz_out_w, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_s, g_ws.d_out_s, sz_out_s, cudaMemcpyDeviceToHost);
    double stats[2] = {0.0, 0.0};
    unsigned long long cbB = 0;
    cudaMemcpy(stats, g_ws.d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&cbB, g_ws.d_cbB, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    *h_err_sum = stats[0];
    *h_sig_sum = stats[1];
    *h_cbB_cnt = (uint64_t)cbB;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int fq_bf16_to_nvfp4_g16(
    const uint16_t* h_w_bf16,
    int64_t N, int64_t K,
    uint8_t* h_out_q4,
    uint8_t* h_out_sc,
    float* h_out_g,
    double* h_err_sum,
    double* h_sig_sum
) {
    init_tables();
    if ((K & 15) != 0) return -1;
    int64_t total = N * K;
    size_t sz_in = (size_t)(total * 2);
    size_t sz_q4 = (size_t)(total / 2);
    size_t sz_sc = (size_t)(total / 16);

    g_ws.ensure(sz_in, 16, 16, sz_q4, sz_sc);
    cudaMemcpy(g_ws.d_in_u8, h_w_bf16, sz_in, cudaMemcpyHostToDevice);
    cudaMemset(g_ws.d_amax, 0, sizeof(uint32_t));
    cudaMemset(g_ws.d_stats, 0, 2 * sizeof(double));

    int64_t grid1 = (total + 255) / 256;
    k_bf16_amax<<<(unsigned int)grid1, 256>>>((const uint16_t*)g_ws.d_in_u8, g_ws.d_amax, total);

    uint32_t h_amax_u = 0;
    cudaMemcpy(&h_amax_u, g_ws.d_amax, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    float amax;
    memcpy(&amax, &h_amax_u, sizeof(float));
    float g = (amax > 0.0f) ? exp2f(ceilf(log2f(amax / (6.0f * 448.0f)))) : 1.0f;
    *h_out_g = g;

    int64_t nblk = total / 16;
    int64_t grid2 = (nblk + 7) / 8;
    k_quant_nvfp4_g16<<<(unsigned int)grid2, 128>>>((const uint16_t*)g_ws.d_in_u8, g_ws.d_out_w, g_ws.d_out_s, g, nblk, g_ws.d_stats);

    cudaMemcpy(h_out_q4, g_ws.d_out_w, sz_q4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_sc, g_ws.d_out_s, sz_sc, cudaMemcpyDeviceToHost);
    double stats[2] = {0.0, 0.0};
    cudaMemcpy(stats, g_ws.d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    *h_err_sum = stats[0];
    *h_sig_sum = stats[1];
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int fq_bf16_to_fp8_g64(
    const uint16_t* h_w_bf16,
    int64_t N, int64_t K,
    uint8_t* h_out_fp8,
    uint16_t* h_out_sc_bf16,
    double* h_err_sum,
    double* h_sig_sum
) {
    init_tables();
    if ((K & 63) != 0) return -1;
    // Process in chunks of up to 32768 rows so giant [262144, 5632] embeddings stay < 400 MB VRAM
    const int64_t chunk_rows = 32768;
    double tot_err = 0.0, tot_sig = 0.0;
    for (int64_t r0 = 0; r0 < N; r0 += chunk_rows) {
        int64_t rn = (r0 + chunk_rows <= N) ? chunk_rows : (N - r0);
        int64_t total = rn * K;
        size_t sz_in = (size_t)(total * 2);
        size_t sz_fp8 = (size_t)total;
        size_t sz_sc = (size_t)((total / 64) * 2);
        g_ws.ensure(sz_in, 16, 16, sz_fp8, sz_sc);

        cudaMemcpy(g_ws.d_in_u8, h_w_bf16 + r0 * K, sz_in, cudaMemcpyHostToDevice);
        cudaMemset(g_ws.d_stats, 0, 2 * sizeof(double));

        int64_t nblk = total / 64;
        int64_t grid = (nblk + 3) / 4;
        k_quant_fp8_g64<<<(unsigned int)grid, 128>>>((const uint16_t*)g_ws.d_in_u8, g_ws.d_out_w, (uint16_t*)g_ws.d_out_s, nblk, g_ws.d_stats);

        cudaMemcpy(h_out_fp8 + r0 * K, g_ws.d_out_w, sz_fp8, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_sc_bf16 + r0 * (K / 64), g_ws.d_out_s, sz_sc, cudaMemcpyDeviceToHost);
        double stats[2] = {0.0, 0.0};
        cudaMemcpy(stats, g_ws.d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
        tot_err += stats[0];
        tot_sig += stats[1];
    }
    *h_err_sum = tot_err;
    *h_sig_sum = tot_sig;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // extern "C"
