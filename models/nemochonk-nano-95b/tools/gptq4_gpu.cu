// Fast GPU NVFP4 GPTQ with exact intra-group GPTQ-aware E4M3 scale search + cuBLAS trailing update.
// Compile: nvcc -shared -Xcompiler -fPIC -O3 -arch=sm_121a -lcublas work/calib/gptq4_gpu.cu -o work/calib/libgptq4_gpu.so
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

__device__ __constant__ float c_mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

__device__ __forceinline__ uint8_t e4m3_code_dev(float x) {
    if (x <= 0.f) return 0u;
    if (x > 448.f) x = 448.f;
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_val_dev(uint8_t c) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
__device__ __forceinline__ uint8_t q4_dev(float v, float step, float& dq_out) {
    if (step <= 0.f) { dq_out = 0.f; return (v < 0.f) ? 8u : 0u; }
    const float a = fabsf(v) / step;
    int idx;
    // exact nearest E2M1 magnitude (ties: lower index, matching gptq4.py / GPU)
    if (a <= 0.25f) idx = 0;
    else if (a <= 0.75f) idx = 1;
    else if (a <= 1.25f) idx = 2;
    else if (a <= 1.75f) idx = 3;
    else if (a <= 2.5f)  idx = 4;
    else if (a <= 3.5f)  idx = 5;
    else if (a <= 5.0f)  idx = 6;
    else idx = 7;
    const float mag = c_mags[idx] * step;
    dq_out = (v < 0.f) ? -mag : mag;
    return (uint8_t)(idx | ((v < 0.f) ? 8 : 0));
}

// Processes one 128-column block [b0, b1) for all n rows in parallel (1 thread per row).
// W_col: [k, n] float32, U: [k, k] float32 (upper tri), Eb: [128, n] float32, codes: [k, n] u8, sc: [k/16, n] u8
// mode: 0 = naive amax/6, 1 = diag-weighted MSE scale search, 2 = exact intra-group GPTQ-aware scale search
__global__ void gptq4_block_dyn(float* __restrict__ W_col, const float* __restrict__ U, const float* __restrict__ diagH,
                                int n, int k, int b0, int b1, float g, int mode,
                                float* __restrict__ Eb, uint8_t* __restrict__ codes, uint8_t* __restrict__ sc) {
    extern __shared__ float sU[]; // [128][128] = 65536 bytes
    const int bs = b1 - b0;
    for (int idx = threadIdx.x; idx < bs * bs; idx += blockDim.x) {
        const int i = idx / bs, j = idx % bs;
        sU[i * 128 + j] = (j >= i) ? U[(size_t)(b0 + i) * k + (b0 + j)] : 0.f;
    }
    __syncthreads();

    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;

    // Process 8 groups of 16 columns inside [b0, b1)
    for (int g0 = 0; g0 < bs; g0 += 16) {
        float wg[16];
        float a16 = 0.f;
#pragma unroll
        for (int t = 0; t < 16; t++) {
            const float v = W_col[(size_t)(b0 + g0 + t) * n + r];
            wg[t] = v;
            a16 = fmaxf(a16, fabsf(v));
        }
        const uint8_t base_code = e4m3_code_dev(a16 / 6.0f / g);
        uint8_t best_code = base_code;

        if (mode > 0 && base_code > 0) {
            float best_loss = 1e38f;
            const int c_lo = max(1, (int)base_code - 16);
            const int c_hi = min(126, (int)base_code + 2);
            for (int cand = c_lo; cand <= c_hi; cand++) {
                const float step = e4m3_val_dev((uint8_t)cand) * g;
                float loss = 0.f;
                if (mode == 1) {
#pragma unroll
                    for (int t = 0; t < 16; t++) {
                        float dq;
                        q4_dev(wg[t], step, dq);
                        const float diff = wg[t] - dq;
                        loss += diff * diff * diagH[b0 + g0 + t];
                    }
                } else {
                    // Exact intra-group 16-column GPTQ error: sum_t ((w_t - dq_t) / U_tt)^2
                    float tmp[16];
#pragma unroll
                    for (int t = 0; t < 16; t++) tmp[t] = wg[t];
                    for (int t = 0; t < 16; t++) {
                        float dq;
                        q4_dev(tmp[t], step, dq);
                        const float e = (tmp[t] - dq) / sU[(g0 + t) * 128 + (g0 + t)];
                        loss += e * e;
                        if (loss >= best_loss) break;
                        for (int t2 = t + 1; t2 < 16; t2++) {
                            tmp[t2] -= e * sU[(g0 + t) * 128 + (g0 + t2)];
                        }
                    }
                }
                if (loss < best_loss) {
                    best_loss = loss;
                    best_code = (uint8_t)cand;
                }
            }
        }

        sc[(size_t)((b0 + g0) >> 4) * n + r] = best_code;
        const float step = e4m3_val_dev(best_code) * g;

        // Quantize the 16 columns with exact error propagation into the rest of this group AND rest of block
        float eg[16];
        for (int t = 0; t < 16; t++) {
            float dq;
            const uint8_t qc = q4_dev(wg[t], step, dq);
            codes[(size_t)(b0 + g0 + t) * n + r] = qc;
            const float e = (wg[t] - dq) / sU[(g0 + t) * 128 + (g0 + t)];
            eg[t] = e;
            Eb[(size_t)(g0 + t) * n + r] = e;
            for (int t2 = t + 1; t2 < 16; t2++) {
                wg[t2] -= e * sU[(g0 + t) * 128 + (g0 + t2)];
            }
        }
        // Propagate the 16-column errors to remaining columns in this 128-col block [g0+16 .. bs)
        for (int j2 = g0 + 16; j2 < bs; j2++) {
            float acc = 0.f;
#pragma unroll
            for (int t = 0; t < 16; t++) acc = fmaf(eg[t], sU[(g0 + t) * 128 + j2], acc);
            W_col[(size_t)(b0 + j2) * n + r] -= acc;
        }
    }
}

extern "C" int gptq4_gpu_run(const float* W_col_host, const float* U_host, const float* diagH_host,
                             int n, int k, float g, int mode,
                             uint8_t* codes_col_out, uint8_t* sc_col_out) {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return -1;
        cudaFuncSetAttribute(gptq4_block_dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    }
    float *d_W = nullptr, *d_U = nullptr, *d_H = nullptr, *d_Eb = nullptr;
    uint8_t *d_codes = nullptr, *d_sc = nullptr;
    const size_t szW = (size_t)k * n * sizeof(float);
    const size_t szU = (size_t)k * k * sizeof(float);
    const size_t szH = (size_t)k * sizeof(float);
    const size_t szEb = (size_t)128 * n * sizeof(float);
    const size_t szC = (size_t)k * n;
    const size_t szS = (size_t)(k / 16) * n;

    if (cudaMalloc(&d_W, szW) || cudaMalloc(&d_U, szU) || cudaMalloc(&d_H, szH) ||
        cudaMalloc(&d_Eb, szEb) || cudaMalloc(&d_codes, szC) || cudaMalloc(&d_sc, szS)) {
        return -2;
    }
    cudaMemcpy(d_W, W_col_host, szW, cudaMemcpyHostToDevice);
    cudaMemcpy(d_U, U_host, szU, cudaMemcpyHostToDevice);
    cudaMemcpy(d_H, diagH_host, szH, cudaMemcpyHostToDevice);

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    const float neg_one = -1.0f, one = 1.0f;

    for (int b0 = 0; b0 < k; b0 += 128) {
        const int b1 = (b0 + 128 < k) ? (b0 + 128) : k;
        const int bs = b1 - b0;
        gptq4_block_dyn<<<blocks, threads, 65536>>>(d_W, d_U, d_H, n, k, b0, b1, g, mode, d_Eb, d_codes, d_sc);
        if (b1 < k) {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        n, k - b1, bs,
                        &neg_one, d_Eb, n,
                        d_U + (size_t)b0 * k + b1, k,
                        &one, d_W + (size_t)b1 * n, n);
        }
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "gptq4_gpu error: %s\n", cudaGetErrorString(err));
        return -3;
    }
    cudaMemcpy(codes_col_out, d_codes, szC, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc_col_out, d_sc, szS, cudaMemcpyDeviceToHost);

    cudaFree(d_W); cudaFree(d_U); cudaFree(d_H); cudaFree(d_Eb); cudaFree(d_codes); cudaFree(d_sc);
    return 0;
}
