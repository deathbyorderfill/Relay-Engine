// GPU-accelerated H16-LM3-Dual-G32 (3.25 bpw) GPTQ solver with:
//   - GPU H = (1/T) * Xh^T @ Xh accumulation from streamed BF16 H16 activations
//   - GPU FP64 cuSOLVER Cholesky + inverse U = chol(H_inv)^T with group-32 Hessian ordering
//   - Exact intra-group 32-col GPTQ-aware dual-codebook (A/B) + E4M3 scale search
//   - cuBLAS trailing update + direct bit-sliced 512-chunk LM3 packing + Hessian error verification
// Compile:
//   nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_121a -lcublas -lcusolver gptq_lm3_gpu.cu -o libgptq_lm3_gpu.so
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __constant__ float c_lm3A[4] = {0.2451f, 0.7560f, 1.3440f, 2.1520f};
__device__ __constant__ float c_lm3B[4] = {0.2150f, 0.6900f, 1.3400f, 2.6000f};

__device__ __forceinline__ float b2f(uint16_t u) { return __bfloat162float(__ushort_as_bfloat16(u)); }

__device__ __forceinline__ uint8_t e4m3_code_dev(float x) {
    if (x <= 0.f) return 0u;
    if (x > 448.f) x = 448.f;
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    if (c > 126u) c = 126u;
    return c;
}
__device__ __forceinline__ float e4m3_val_dev(uint8_t c) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ uint8_t q_lm3_dev(float v, float s, int cb, float& dq_out) {
    if (s <= 0.f) { dq_out = 0.f; return (v < 0.f) ? 4u : 0u; }
    const float a = fabsf(v);
    const float* lut = cb ? c_lm3B : c_lm3A;
    const float c0 = lut[0] * s, c1 = lut[1] * s, c2 = lut[2] * s, c3 = lut[3] * s;
    const float m0 = 0.5f * (c0 + c1), m1 = 0.5f * (c1 + c2), m2 = 0.5f * (c2 + c3);
    uint8_t idx;
    float mag;
    if (a < m1) {
        if (a < m0) { idx = 0u; mag = c0; } else { idx = 1u; mag = c1; }
    } else {
        if (a < m2) { idx = 2u; mag = c2; } else { idx = 3u; mag = c3; }
    }
    const bool neg = v < 0.f;
    dq_out = neg ? -mag : mag;
    return (uint8_t)(idx | (neg ? 4u : 0u));
}

// Convert BF16 [rows, K] -> FP32 [rows, K]
__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = b2f(src[i]);
}

// Apply H16 along K to BF16 W [N, K], permute columns by perm[0..K-1], zero dead cols, output W_col [K, N] FP32 + amax
__global__ void k_bf16_h16_amax_row(const uint16_t* __restrict__ W, float* __restrict__ Wr, uint32_t* __restrict__ d_amax, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx < total) ? b2f(W[idx]) : 0.f;
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, mask, 16);
        v = (threadIdx.x & mask) ? (o - v) : (v + o);
    }
    v *= 0.25f;
    if (idx < total) Wr[idx] = v;
    float av = (idx < total) ? fabsf(v) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = av;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.f;
        for (int i = 0; i < 8; i++) bm = fmaxf(bm, sm[i]);
        if (bm > 0.f) atomicMax(d_amax, __float_as_uint(bm));
    }
}

// Permute + transpose Wr [N, K] -> W_col [K, N] (zeroing dead columns)
__global__ void k_perm_transpose(const float* __restrict__ Wr, const int* __restrict__ perm, const uint8_t* __restrict__ dead,
                                 float* __restrict__ W_col, int N, int K) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (r < N && c < K) {
        int orig_c = perm[c];
        W_col[(size_t)c * N + r] = dead[orig_c] ? 0.f : Wr[(size_t)r * K + orig_c];
    }
}

// Permute symmetric H [K, K] f32 -> Hp [K, K] f64 with dead fix & damping
__global__ void k_perm_H_f64(const float* __restrict__ H, const int* __restrict__ perm, const uint8_t* __restrict__ dead,
                             double* __restrict__ Hp, int K, double damp_add) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (r < K && c < K) {
        int pr = perm[r], pc = perm[c];
        double v = (double)H[(size_t)pr * K + pc];
        if (r == c) {
            if (dead[pr]) v = 1.0;
            v += damp_add;
        } else if (dead[pr] || dead[pc]) {
            v = 0.0;
        }
        Hp[(size_t)r * K + c] = v;
    }
}

__global__ void k_set_eye_f64(double* __restrict__ A, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (r < K && c < K) A[(size_t)r * K + c] = (r == c) ? 1.0 : 0.0;
}

// Extract upper triangular U (row-major [K, K] f32) from col-major lower R stored in Hinv!
// Note: col-major lower R(i, j) at i + j*K == row-major upper U(j, i) at j*K + i!
__global__ void k_extract_upper_f32(const double* __restrict__ R_col, float* __restrict__ U_row, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (r < K && c < K) {
        U_row[(size_t)r * K + c] = (c >= r) ? (float)R_col[(size_t)r * K + c] : 0.f;
    }
}

// GPTQ block kernel for H16-LM3-Dual-G32: processes 128-col block [b0, b1) (4 groups of 32 cols)
// W_col: [K, N], U: [K, K] row-major upper, Eb: [128, N], codes: [K, N] u8 (sign<<2 | idx), sc: [K/32, N] u8 (cb<<7 | e4m3)
__global__ void k_gptq_lm3_block(
    float* __restrict__ W_col, const float* __restrict__ U,
    int n, int k, int b0, int b1, float g,
    float* __restrict__ Eb, uint8_t* __restrict__ codes, uint8_t* __restrict__ sc
) {
    extern __shared__ float sU[]; // [128][128] = 65536 bytes
    const int bs = b1 - b0;
    for (int idx = threadIdx.x; idx < bs * bs; idx += blockDim.x) {
        const int i = idx / bs, j = idx % bs;
        sU[i * 128 + j] = (j >= i) ? U[(size_t)(b0 + i) * k + (b0 + j)] : 0.f;
    }
    __syncthreads();

    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;

    // 4 groups of 32 columns inside [b0, b1)
    for (int g0 = 0; g0 < bs; g0 += 32) {
        float wg[32];
        float a32 = 0.f;
#pragma unroll
        for (int t = 0; t < 32; t++) {
            const float v = W_col[(size_t)(b0 + g0 + t) * n + r];
            wg[t] = v;
            a32 = fmaxf(a32, fabsf(v));
        }
        uint8_t best_sc = 0;
        int best_cb = 0;

        if (a32 > 0.f) {
            float best_loss = 1e38f;
            for (int cb = 0; cb < 2; cb++) {
                const float max_c = cb ? 2.6000f : 2.1520f;
                const int base = (int)e4m3_code_dev(a32 / (max_c * g));
                const int c_lo = max(1, base - 14);
                const int c_hi = min(126, base + 4);
                for (int cand = c_lo; cand <= c_hi; cand++) {
                    const float step = e4m3_val_dev((uint8_t)cand) * g;
                    float tmp[32];
#pragma unroll
                    for (int t = 0; t < 32; t++) tmp[t] = wg[t];
                    float loss = 0.f;
                    for (int t = 0; t < 32; t++) {
                        float dq;
                        q_lm3_dev(tmp[t], step, cb, dq);
                        const float e = (tmp[t] - dq) / sU[(g0 + t) * 128 + (g0 + t)];
                        loss = fmaf(e, e, loss);
                        if (loss >= best_loss) break;
                        for (int t2 = t + 1; t2 < 32; t2++) {
                            tmp[t2] = fmaf(-e, sU[(g0 + t) * 128 + (g0 + t2)], tmp[t2]);
                        }
                    }
                    if (loss < best_loss) {
                        best_loss = loss;
                        best_sc = (uint8_t)cand;
                        best_cb = cb;
                    }
                }
            }
        }

        sc[(size_t)((b0 + g0) >> 5) * n + r] = best_sc ? (uint8_t)((best_cb << 7) | best_sc) : 0u;
        const float step = best_sc ? (e4m3_val_dev(best_sc) * g) : 0.f;

        float eg[32];
        for (int t = 0; t < 32; t++) {
            float dq;
            const uint8_t qc = q_lm3_dev(wg[t], step, best_cb, dq);
            codes[(size_t)(b0 + g0 + t) * n + r] = qc;
            const float e = (wg[t] - dq) / sU[(g0 + t) * 128 + (g0 + t)];
            eg[t] = e;
            Eb[(size_t)(g0 + t) * n + r] = e;
            for (int t2 = t + 1; t2 < 32; t2++) {
                wg[t2] = fmaf(-e, sU[(g0 + t) * 128 + (g0 + t2)], wg[t2]);
            }
        }
        // Propagate into remaining columns [g0+32 .. bs) of this 128-col block
        for (int j2 = g0 + 32; j2 < bs; j2++) {
            float acc = 0.f;
#pragma unroll 8
            for (int t = 0; t < 32; t++) acc = fmaf(eg[t], sU[(g0 + t) * 128 + j2], acc);
            W_col[(size_t)(b0 + j2) * n + r] -= acc;
        }
    }
}

// Unpermute codes_col [K, N] & sc_col [K/32, N] -> bit-sliced H16-LM3-Dual-G32 out_c [N, (K/512)*192] & out_s [N, K/32]
// Also writes dequantized diff D = Q - Wr into Wr_diff [N, K] if non-null!
// 1 warp per (row, block32): grid (ceil(N*(K/32)/4)), block 128
__global__ void k_unperm_pack_lm3(
    const uint8_t* __restrict__ codes_col, const uint8_t* __restrict__ sc_col,
    const int* __restrict__ inv_perm, const int* __restrict__ inv_gperm,
    const float* __restrict__ Wr, float* __restrict__ D_out,
    uint8_t* __restrict__ out_c, uint8_t* __restrict__ out_s,
    float g, int N, int K
) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = K >> 5;
    const int64_t nblk = (int64_t)N * ng;
    const int64_t blk = (int64_t)blockIdx.x * 4 + wid;
    if (blk >= nblk) return;

    const int row = (int)(blk / ng);
    const int b_in_row = (int)(blk % ng); // original block-32 index 0..K/32-1
    const int ch = b_in_row >> 4;
    const int b_in_ch = b_in_row & 15;

    const int perm_g = inv_gperm[b_in_row];
    const uint8_t sb = sc_col[(size_t)perm_g * N + row];
    const int orig_col = b_in_row * 32 + lane;
    const int perm_col = inv_perm[orig_col];
    const uint8_t qc = codes_col[(size_t)perm_col * N + row];

    const uint32_t m_b0 = __ballot_sync(0xffffffffu, (qc & 1u) != 0);
    const uint32_t m_b1 = __ballot_sync(0xffffffffu, (qc & 2u) != 0);
    const uint32_t m_sg = __ballot_sync(0xffffffffu, (qc & 4u) != 0);

    if (lane == 0) {
        uint8_t* ch_base = out_c + (size_t)row * ((K >> 9) * 192) + ch * 192;
        uint16_t* p0 = reinterpret_cast<uint16_t*>(ch_base);
        uint16_t* p1 = reinterpret_cast<uint16_t*>(ch_base + 64);
        uint16_t* p2 = reinterpret_cast<uint16_t*>(ch_base + 128);
        p0[b_in_ch * 2 + 0] = (uint16_t)(m_b0 & 0xFFFFu);
        p0[b_in_ch * 2 + 1] = (uint16_t)(m_b0 >> 16);
        p1[b_in_ch * 2 + 0] = (uint16_t)(m_b1 & 0xFFFFu);
        p1[b_in_ch * 2 + 1] = (uint16_t)(m_b1 >> 16);
        p2[b_in_ch * 2 + 0] = (uint16_t)(m_sg & 0xFFFFu);
        p2[b_in_ch * 2 + 1] = (uint16_t)(m_sg >> 16);
        out_s[blk] = sb;
    }

    if (D_out) {
        float dq = 0.f;
        if (sb != 0) {
            const float sc = e4m3_val_dev(sb & 0x7Fu) * g;
            const float* lut = (sb & 0x80u) ? c_lm3B : c_lm3A;
            const float mag = lut[qc & 3u] * sc;
            dq = (qc & 4u) ? -mag : mag;
        }
        D_out[(size_t)row * K + orig_col] = dq - Wr[(size_t)row * K + orig_col];
    }
}

// Compute sum_ij (D[i,j] * DH[i,j])
__global__ void k_inner_sum(const float* __restrict__ A, const float* __restrict__ B, size_t n, double* __restrict__ out) {
    double s = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        s += (double)A[i] * (double)B[i];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ double sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; i++) tot += sm[i];
        atomicAdd(out, tot);
    }
}

static cublasHandle_t g_cublas = nullptr;
static cusolverDnHandle_t g_cusolver = nullptr;

static void ensure_handles() {
    if (!g_cublas) {
        cublasCreate(&g_cublas);
        cusolverDnCreate(&g_cusolver);
        cudaFuncSetAttribute(k_gptq_lm3_block, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    }
}

// Persistent Hessian state for one hook (reused across multiple matrices sharing the same input!)
struct HessCtx {
    int K = 0;
    float* d_H = nullptr;    // [K, K] f32
    float* d_U = nullptr;    // [K, K] f32 upper tri (permuted)
    int*   d_perm = nullptr; // [K]
    int*   d_inv_perm = nullptr;
    int*   d_inv_gperm = nullptr;
    uint8_t* d_dead = nullptr;
    void free_all() {
        cudaFree(d_H); cudaFree(d_U); cudaFree(d_perm); cudaFree(d_inv_perm); cudaFree(d_inv_gperm); cudaFree(d_dead);
        d_H = d_U = nullptr; d_perm = d_inv_perm = d_inv_gperm = nullptr; d_dead = nullptr; K = 0;
    }
};
static HessCtx g_h;

extern "C" {

// Build Hessian H = (1/T) X^T X from BF16 activation file on host, compute group-32 ordering & GPU FP64 Cholesky U!
int lm3_prep_hessian_from_bf16(const uint16_t* h_act, int64_t T, int K, double damp, int grp_order,
                               float* h_diag_out) {
    ensure_handles();
    g_h.free_all();
    g_h.K = K;

    const size_t kk = (size_t)K * K;
    if (cudaMalloc(&g_h.d_H, kk * sizeof(float))) return -1;
    cudaMemset(g_h.d_H, 0, kk * sizeof(float));

    // Stream BF16 [T, K] in chunks of 4096 rows -> FP32 -> cublasSgemm H += (1/T) X^T X
    const int64_t chunk = 4096;
    uint16_t* d_bf = nullptr;
    float* d_x = nullptr;
    if (cudaMalloc(&d_bf, (size_t)chunk * K * 2) || cudaMalloc(&d_x, (size_t)chunk * K * 4)) {
        cudaFree(d_bf); cudaFree(d_x); return -2;
    }
    const float alpha = 1.0f / (float)T, beta = 1.0f;
    for (int64_t r0 = 0; r0 < T; r0 += chunk) {
        int rn = (int)((r0 + chunk <= T) ? chunk : (T - r0));
        size_t ne = (size_t)rn * K;
        cudaMemcpy(d_bf, h_act + r0 * K, ne * 2, cudaMemcpyHostToDevice);
        k_bf16_to_f32<<<(unsigned int)((ne + 255) / 256), 256>>>(d_bf, d_x, ne);
        // Row-major X [rn, K] == col-major X^T [K, rn]. We want H [K, K] = X^T @ X (symmetric):
        // col-major: C = A * B^T where A = X^T [K, rn], B = X^T [K, rn] -> C [K, K] = X^T X!
        cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, K, rn, &alpha, d_x, K, d_x, K, &beta, g_h.d_H, K);
    }
    cudaDeviceSynchronize();
    cudaFree(d_bf); cudaFree(d_x);

    // Download diagonal to compute dead mask + group-32 Hessian permutation on host
    float* h_diag = (float*)malloc(K * sizeof(float));
    for (int i = 0; i < K; i++) {
        // fast stride-copy or copy diag via cudaMemcpy2D
    }
    cudaMemcpy2D(h_diag, sizeof(float), g_h.d_H, (size_t)(K + 1) * sizeof(float), sizeof(float), K, cudaMemcpyDeviceToHost);
    if (h_diag_out) memcpy(h_diag_out, h_diag, K * sizeof(float));

    uint8_t* h_dead = (uint8_t*)calloc(K, 1);
    double sum_diag = 0.0;
    for (int i = 0; i < K; i++) {
        if (h_diag[i] <= 0.f) { h_dead[i] = 1; sum_diag += 1.0; }
        else sum_diag += (double)h_diag[i];
    }
    double damp_add = damp * (sum_diag / (double)K);

    int ng = K / 32;
    int* h_gperm = (int*)malloc(ng * sizeof(int));
    int* h_inv_gperm = (int*)malloc(ng * sizeof(int));
    int* h_perm = (int*)malloc(K * sizeof(int));
    int* h_inv_perm = (int*)malloc(K * sizeof(int));

    if (grp_order) {
        double* gs = (double*)malloc(ng * sizeof(double));
        for (int g = 0; g < ng; g++) {
            double s = 0.0;
            for (int j = 0; j < 32; j++) s += h_dead[g * 32 + j] ? 1.0 : (double)h_diag[g * 32 + j];
            gs[g] = s;
            h_gperm[g] = g;
        }
        // Simple insertion/selection sort (ng <= 704, instant!)
        for (int i = 0; i < ng; i++) {
            int best = i;
            for (int j = i + 1; j < ng; j++) if (gs[h_gperm[j]] > gs[h_gperm[best]]) best = j;
            int tmp = h_gperm[i]; h_gperm[i] = h_gperm[best]; h_gperm[best] = tmp;
        }
        free(gs);
    } else {
        for (int g = 0; g < ng; g++) h_gperm[g] = g;
    }
    for (int g = 0; g < ng; g++) {
        h_inv_gperm[h_gperm[g]] = g;
        for (int j = 0; j < 32; j++) {
            h_perm[g * 32 + j] = h_gperm[g] * 32 + j;
            h_inv_perm[h_gperm[g] * 32 + j] = g * 32 + j;
        }
    }

    cudaMalloc(&g_h.d_perm, K * sizeof(int));
    cudaMalloc(&g_h.d_inv_perm, K * sizeof(int));
    cudaMalloc(&g_h.d_inv_gperm, ng * sizeof(int));
    cudaMalloc(&g_h.d_dead, K);
    cudaMemcpy(g_h.d_perm, h_perm, K * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_h.d_inv_perm, h_inv_perm, K * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_h.d_inv_gperm, h_inv_gperm, ng * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_h.d_dead, h_dead, K, cudaMemcpyHostToDevice);
    free(h_diag); free(h_dead); free(h_gperm); free(h_inv_gperm); free(h_perm); free(h_inv_perm);

    // FP64 Cholesky inverse on GPU: Hp = L L^T -> Linv = L^{-1} -> Hinv = Linv^T Linv -> R R^T = Hinv -> U = R^T!
    double *d_Hp = nullptr, *d_Linv = nullptr, *d_Hinv = nullptr, *d_work = nullptr;
    int* d_info = nullptr;
    if (cudaMalloc(&d_Hp, kk * sizeof(double)) || cudaMalloc(&d_Linv, kk * sizeof(double)) ||
        cudaMalloc(&d_Hinv, kk * sizeof(double)) || cudaMalloc(&d_info, sizeof(int))) {
        cudaFree(d_Hp); cudaFree(d_Linv); cudaFree(d_Hinv); cudaFree(d_info); return -3;
    }
    dim3 blk2(256, 1), grd2((K + 255) / 256, K);
    k_perm_H_f64<<<grd2, blk2>>>(g_h.d_H, g_h.d_perm, g_h.d_dead, d_Hp, K, damp_add);

    int lwork = 0;
    cusolverDnDpotrf_bufferSize(g_cusolver, CUBLAS_FILL_MODE_LOWER, K, d_Hp, K, &lwork);
    cudaMalloc(&d_work, (size_t)lwork * sizeof(double));
    cusolverDnDpotrf(g_cusolver, CUBLAS_FILL_MODE_LOWER, K, d_Hp, K, d_work, lwork, d_info);
    int info = 0; cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    if (info != 0) {
        fprintf(stderr, "cusolverDnDpotrf(1) failed info=%d (K=%d)\n", info, K);
        cudaFree(d_Hp); cudaFree(d_Linv); cudaFree(d_Hinv); cudaFree(d_work); cudaFree(d_info);
        return -4;
    }

    k_set_eye_f64<<<grd2, blk2>>>(d_Linv, K);
    const double one64 = 1.0, zero64 = 0.0;
    cublasDtrsm(g_cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                K, K, &one64, d_Hp, K, d_Linv, K);
    // Hinv = Linv^T * Linv (lower triangle filled)
    cublasDsyrk(g_cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, K, K, &one64, d_Linv, K, &zero64, d_Hinv, K);
    cusolverDnDpotrf(g_cusolver, CUBLAS_FILL_MODE_LOWER, K, d_Hinv, K, d_work, lwork, d_info);
    cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    if (info != 0) {
        fprintf(stderr, "cusolverDnDpotrf(2) failed info=%d (K=%d)\n", info, K);
        cudaFree(d_Hp); cudaFree(d_Linv); cudaFree(d_Hinv); cudaFree(d_work); cudaFree(d_info);
        return -5;
    }

    cudaMalloc(&g_h.d_U, kk * sizeof(float));
    k_extract_upper_f32<<<grd2, blk2>>>(d_Hinv, g_h.d_U, K);
    cudaDeviceSynchronize();

    cudaFree(d_Hp); cudaFree(d_Linv); cudaFree(d_Hinv); cudaFree(d_work); cudaFree(d_info);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -6;
}

// Debug helper: download U [K, K] f32 and perm [K] for unit testing against numpy
int lm3_get_U_perm(float* h_U, int* h_perm) {
    if (!g_h.d_U) return -1;
    cudaMemcpy(h_U, g_h.d_U, (size_t)g_h.K * g_h.K * sizeof(float), cudaMemcpyDeviceToHost);
    if (h_perm) cudaMemcpy(h_perm, g_h.d_perm, g_h.K * sizeof(int), cudaMemcpyDeviceToHost);
    return 0;
}

// Run GPTQ H16-LM3-Dual-G32 on raw BF16 W [N, K] using the currently prepared Hessian g_h!
// Outputs bit-sliced out_c [N, (K/512)*192], out_s [N, K/32], scalar *h_g, and optional Hessian error *h_err_gptq!
int lm3_gptq_quant_bf16(
    const uint16_t* h_w, int N, int K,
    uint8_t* h_out_c, uint8_t* h_out_s, float* h_g,
    double* h_err_gptq
) {
    ensure_handles();
    if (K != g_h.K || (K & 511) != 0) return -1;
    const size_t tot = (size_t)N * K;
    const size_t sz_oc = (size_t)N * (K / 512) * 192;
    const size_t sz_os = (size_t)N * (K / 32);

    uint16_t* d_wbf = nullptr;
    float *d_Wr = nullptr, *d_Wcol = nullptr, *d_Eb = nullptr;
    uint8_t *d_codes = nullptr, *d_sc = nullptr, *d_oc = nullptr, *d_os = nullptr;
    uint32_t* d_amax = nullptr;

    if (cudaMalloc(&d_wbf, tot * 2) || cudaMalloc(&d_Wr, tot * 4) || cudaMalloc(&d_Wcol, tot * 4) ||
        cudaMalloc(&d_Eb, (size_t)128 * N * 4) || cudaMalloc(&d_codes, tot) ||
        cudaMalloc(&d_sc, sz_os) || cudaMalloc(&d_oc, sz_oc) || cudaMalloc(&d_os, sz_os) ||
        cudaMalloc(&d_amax, 4)) {
        return -2;
    }

    cudaMemcpy(d_wbf, h_w, tot * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_amax, 0, 4);
    k_bf16_h16_amax_row<<<(unsigned int)((tot + 255) / 256), 256>>>(d_wbf, d_Wr, d_amax, tot);
    cudaFree(d_wbf); d_wbf = nullptr;

    uint32_t amu = 0; cudaMemcpy(&amu, d_amax, 4, cudaMemcpyDeviceToHost);
    float am; memcpy(&am, &amu, 4);
    // 1.15x headroom over initial amax so GPTQ trailing updates never clip E4M3 scale!
    float g = (am > 0.f) ? (am * 1.15f / (448.0f * 2.6000f)) : 1.0f;
    *h_g = g;

    dim3 grd_pt((N + 255) / 256, K);
    k_perm_transpose<<<grd_pt, 256>>>(d_Wr, g_h.d_perm, g_h.d_dead, d_Wcol, N, K);

    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    const float neg_one = -1.0f, one = 1.0f;

    for (int b0 = 0; b0 < K; b0 += 128) {
        const int b1 = (b0 + 128 < K) ? (b0 + 128) : K;
        const int bs = b1 - b0;
        k_gptq_lm3_block<<<blocks, threads, 65536>>>(d_Wcol, g_h.d_U, N, K, b0, b1, g, d_Eb, d_codes, d_sc);
        if (b1 < K) {
            cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        N, K - b1, bs,
                        &neg_one, d_Eb, N,
                        g_h.d_U + (size_t)b0 * K + b1, K,
                        &one, d_Wcol + (size_t)b1 * N, N);
        }
    }

    float* d_D = h_err_gptq ? d_Wcol : nullptr; // reuse d_Wcol as D [N, K]
    int64_t nblk = (int64_t)N * (K / 32);
    k_unperm_pack_lm3<<<(unsigned int)((nblk + 3) / 4), 128>>>(
        d_codes, d_sc, g_h.d_inv_perm, g_h.d_inv_gperm,
        d_Wr, d_D, d_oc, d_os, g, N, K
    );

    if (h_err_gptq) {
        // Compute trace(D * H * D^T) = sum(D .* (D @ H)) using d_Wr as temp DH [N, K]
        // Row-major DH [N, K] = D [N, K] @ H [K, K] -> col-major (DH)^T [K, N] = H^T [K, K] @ D^T [K, N]
        const float zero = 0.0f;
        cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, N, K, &one, g_h.d_H, K, d_D, K, &zero, d_Wr, K);
        double* d_sum = nullptr; cudaMalloc(&d_sum, 8); cudaMemset(d_sum, 0, 8);
        k_inner_sum<<<256, 256>>>(d_D, d_Wr, tot, d_sum);
        cudaMemcpy(h_err_gptq, d_sum, 8, cudaMemcpyDeviceToHost);
        cudaFree(d_sum);
    }

    cudaDeviceSynchronize();
    cudaMemcpy(h_out_c, d_oc, sz_oc, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_s, d_os, sz_os, cudaMemcpyDeviceToHost);

    cudaFree(d_Wr); cudaFree(d_Wcol); cudaFree(d_Eb);
    cudaFree(d_codes); cudaFree(d_sc); cudaFree(d_oc); cudaFree(d_os); cudaFree(d_amax);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

// Compute Hessian error of an existing LM3-packed matrix against raw BF16 W using g_h.d_H (for exact GPTQ vs RTN comparison!)
__global__ void k_lm3_diff(
    const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Ws, float g,
    const float* __restrict__ Wr, float* __restrict__ D, int N, int K
) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = K >> 5;
    const int64_t blk = (int64_t)blockIdx.x * 4 + wid;
    if (blk >= (int64_t)N * ng) return;
    const int row = (int)(blk / ng);
    const int b_in_row = (int)(blk % ng);
    const int ch = b_in_row >> 4;
    const int b_in_ch = b_in_row & 15;
    const uint8_t sb = Ws[blk];
    float dq = 0.f;
    if (sb != 0) {
        const uint8_t* ch_base = Wc + (size_t)row * ((K >> 9) * 192) + ch * 192;
        const int half = lane >> 4;
        const int bit = lane & 15;
        const uint32_t p0 = reinterpret_cast<const uint16_t*>(ch_base)[b_in_ch * 2 + half];
        const uint32_t p1 = reinterpret_cast<const uint16_t*>(ch_base + 64)[b_in_ch * 2 + half];
        const uint32_t p2 = reinterpret_cast<const uint16_t*>(ch_base + 128)[b_in_ch * 2 + half];
        const uint32_t idx = ((p0 >> bit) & 1u) | (((p1 >> bit) & 1u) << 1);
        const float sc = e4m3_val_dev(sb & 0x7Fu) * g;
        const float* lut = (sb & 0x80u) ? c_lm3B : c_lm3A;
        const float mag = lut[idx] * sc;
        dq = ((p2 >> bit) & 1u) ? -mag : mag;
    }
    const int orig_col = b_in_row * 32 + lane;
    D[(size_t)row * K + orig_col] = dq - Wr[(size_t)row * K + orig_col];
}

int lm3_eval_hess_err(const uint16_t* h_w, const uint8_t* h_c, const uint8_t* h_s, float g, int N, int K, double* h_err) {
    ensure_handles();
    if (K != g_h.K) return -1;
    const size_t tot = (size_t)N * K;
    const size_t sz_oc = (size_t)N * (K / 512) * 192;
    const size_t sz_os = (size_t)N * (K / 32);
    uint16_t* d_wbf = nullptr; float *d_Wr = nullptr, *d_D = nullptr; uint8_t *d_c = nullptr, *d_s = nullptr;
    uint32_t* d_am = nullptr; double* d_sum = nullptr;
    cudaMalloc(&d_wbf, tot * 2); cudaMalloc(&d_Wr, tot * 4); cudaMalloc(&d_D, tot * 4);
    cudaMalloc(&d_c, sz_oc); cudaMalloc(&d_s, sz_os); cudaMalloc(&d_am, 4); cudaMalloc(&d_sum, 8);
    cudaMemcpy(d_wbf, h_w, tot * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, sz_oc, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s, sz_os, cudaMemcpyHostToDevice);
    cudaMemset(d_am, 0, 4); cudaMemset(d_sum, 0, 8);
    k_bf16_h16_amax_row<<<(unsigned int)((tot + 255) / 256), 256>>>(d_wbf, d_Wr, d_am, tot);
    int64_t nblk = (int64_t)N * (K / 32);
    k_lm3_diff<<<(unsigned int)((nblk + 3) / 4), 128>>>(d_c, d_s, g, d_Wr, d_D, N, K);
    const float one = 1.0f, zero = 0.0f;
    cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, N, K, &one, g_h.d_H, K, d_D, K, &zero, d_Wr, K);
    k_inner_sum<<<256, 256>>>(d_D, d_Wr, tot, d_sum);
    cudaMemcpy(h_err, d_sum, 8, cudaMemcpyDeviceToHost);
    cudaFree(d_wbf); cudaFree(d_Wr); cudaFree(d_D); cudaFree(d_c); cudaFree(d_s); cudaFree(d_am); cudaFree(d_sum);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

void lm3_free_hessian() { g_h.free_all(); }

} // extern "C"
