// NemoChonk Nano (Mistral 5 Nano preview) forward kernels, v1: plain, exact-to-spec kernels written for clarity.
// Maths follows ferrite-work/nemochonk/spec/*.md and is checked against the numpy reference (ref_np/nemo_ref.py).
// Every float op order here is fixed (no atomics on floats), so a row's result does not depend on batch shape.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
#define B2F(x) __bfloat162float(x)
#define F2B(x) __float2bfloat16_rn(x)

// ---------------------------------------------------------------- small helpers
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
// round-to-nearest-even onto the FP8 E4M3 grid, saturating at +-448 (hardware Blackwell conversion)
__device__ __forceinline__ float e4m3_snap(float v) {
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    const __half_raw h = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
// smallest power of two >= z (z >= 0), 0 -> 0
__device__ __forceinline__ float pow2_ceil(float z) {
    uint32_t b = __float_as_uint(z);
    b = (b + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(b);
}
// deterministic sum of n (<= 1024) per-thread partials sitting in shared memory, done by thread 0
__device__ __forceinline__ float serial_sum(const float* p, int n) { float s = 0.f; for (int i = 0; i < n; i++) s += p[i]; return s; }

// ---------------------------------------------------------------- embedding -> 3 streams
// grid m, block 256.  R [m][3][3072] bf16
extern "C" __global__ void nm_embed(const bf16* __restrict__ emb, const int* __restrict__ tok, bf16* __restrict__ R) { PDL_ENTRY
    const bf16* e = emb + (size_t)tok[blockIdx.x] * 3072;
    bf16* r = R + (size_t)blockIdx.x * 9216;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x) { const bf16 v = e[i]; r[i] = v; r[3072 + i] = v; r[6144 + i] = v; }
}
// vision embedding override: overwrites R[dst_rows[k]] (all 3 wide streams) from img_embs[src_idx[k]].
// grid n_ovr, block 256. Only launched on prefill chunks that contain [IMG] tokens (0 overhead on text!).
extern "C" __global__ void nm_embed_override(const bf16* __restrict__ img_embs, const int* __restrict__ src_idx,
                                             const int* __restrict__ dst_rows, bf16* __restrict__ R) { PDL_ENTRY
    const bf16* e = img_embs + (size_t)src_idx[blockIdx.x] * 3072;
    bf16* r = R + (size_t)dst_rows[blockIdx.x] * 9216;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x) { const bf16 v = e[i]; r[i] = v; r[3072 + i] = v; r[6144 + i] = v; }
}

// ---------------------------------------------------------------- RMSNorm (generic) and wide-residual read
// out = bf16( x * rsqrt(mean(x^2) + eps) * w ), x already bf16.  grid m, block 256.  n <= 16384
// deterministic block sum (any blockDim that is a multiple of 32, <= 1024): warp shuffles, then warp 0 adds the partials in order
__device__ __forceinline__ float block_sum_det(float v, float* wpart) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) wpart[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int q = 0; q < (int)(blockDim.x >> 5); q++) t += wpart[q];
    __syncthreads();
    return t;
}
extern "C" __global__ void nm_norm(const bf16* __restrict__ X, int ldx, int n, const bf16* __restrict__ W, bf16* __restrict__ Y, int ldy, float eps) { PDL_ENTRY
    __shared__ float part[32];
    const bf16* x = X + (size_t)blockIdx.x * ldx;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = B2F(x[i]); s += v * v; }
    const float rs = 1.0f / sqrtf(block_sum_det(s, part) / (float)n + eps);
    bf16* y = Y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = F2B(B2F(x[i]) * rs * B2F(W[i]));
}
// read: mix = a0*R0 + a1*R1 + a2*R2 (fp32) -> bf16 -> RMSNorm(eps 1e-5) with gain W.  grid m, block 256.
extern "C" __global__ void nm_read(const bf16* __restrict__ R, float a0, float a1, float a2, const bf16* __restrict__ W, bf16* __restrict__ Y, int ldy) { PDL_ENTRY
    __shared__ float part[256]; __shared__ float rs;
    const bf16* r = R + (size_t)blockIdx.x * 9216;
    float mx[12]; float s = 0.f; int c = 0;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x, c++) {
        float v = a0 * B2F(r[i]); v += a1 * B2F(r[3072 + i]); v += a2 * B2F(r[6144 + i]);
        v = B2F(F2B(v)); mx[c] = v; s += v * v;
    }
    part[threadIdx.x] = s; __syncthreads();
    if (threadIdx.x == 0) rs = 1.0f / sqrtf(serial_sum(part, blockDim.x) / 3072.0f + 1e-5f);
    __syncthreads();
    bf16* y = Y + (size_t)blockIdx.x * ldy; c = 0;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x, c++) y[i] = F2B(mx[c] * rs * B2F(W[i]));
}
// write: R[s] = bf16( u*wr[s] + R[s]*ret[s] ), u = U (+ U2 if given, added in fp32).  grid m, block 256.
extern "C" __global__ void nm_write(bf16* __restrict__ R, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ U2, int ldu2,
                                    float w0, float w1, float w2, float r0, float r1, float r2) { PDL_ENTRY
    bf16* r = R + (size_t)blockIdx.x * 9216;
    const bf16* u = U + (size_t)blockIdx.x * ldu;
    const bf16* u2 = U2 ? U2 + (size_t)blockIdx.x * ldu2 : nullptr;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x) {
        float v = B2F(u[i]); if (u2) v += B2F(u2[i]);
        r[i] = F2B(v * w0 + B2F(r[i]) * r0);
        r[3072 + i] = F2B(v * w1 + B2F(r[3072 + i]) * r1);
        r[6144 + i] = F2B(v * w2 + B2F(r[6144 + i]) * r2);
    }
}
// plain residual: Y = bf16(A + B) (fp32 add).  grid m, block 256
extern "C" __global__ void nm_add(const bf16* __restrict__ A, int lda, const bf16* __restrict__ Bm, int ldb, bf16* __restrict__ Y, int ldy, int n) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) Y[r * ldy + i] = F2B(B2F(A[r * lda + i]) + B2F(Bm[r * ldb + i]));
}

// ---------------------------------------------------------------- FP8 snapping (values stay bf16: e4m3 * 2^k is exact in bf16)
// rows: per group of `grp` features, scale = pow2_ceil(amax * (1/448)) (rule 0) or pow2_ceil(amax / 448) (rule 1). in place (nm_q8), or from X to Y (nm_q8o).
// grid m, block 256
__device__ __forceinline__ void q8_row(const bf16* x, bf16* y, int k, int grp, int rule) {
    // Vectorized uint2 (4-bf16) coalesced fast paths for grp == 32 (8 lanes/group) and grp == 128 (32 lanes/group), bit-exact.
    if (grp == 32) {
        const int tid = threadIdx.x, l8 = tid & 7, ng = blockDim.x >> 3;
        const unsigned mask8 = 0xFFu << (tid & 24);
        for (int g = tid >> 3; g < (k >> 5); g += ng) {
            const uint2 u = reinterpret_cast<const uint2*>(x + (g << 5))[l8];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(mask8, am, o));
            const float s = pow2_ceil(rule ? am / 448.0f : am * (1.0f / 448.0f));
            const float inv = s == 0.f ? 0.f : 1.0f / s;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(e4m3_snap(f0.x * inv) * s, e4m3_snap(f0.y * inv) * s);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(e4m3_snap(f1.x * inv) * s, e4m3_snap(f1.y * inv) * s);
            reinterpret_cast<uint2*>(y + (g << 5))[l8] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
        return;
    }
    if (grp == 128) {
        const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
        for (int g = threadIdx.x >> 5; g < (k >> 7); g += nw) {
            const uint2 u = reinterpret_cast<const uint2*>(x + (g << 7))[lane];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float s = pow2_ceil(rule ? am / 448.0f : am * (1.0f / 448.0f));
            const float inv = s == 0.f ? 0.f : 1.0f / s;
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(e4m3_snap(f0.x * inv) * s, e4m3_snap(f0.y * inv) * s);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(e4m3_snap(f1.x * inv) * s, e4m3_snap(f1.y * inv) * s);
            reinterpret_cast<uint2*>(y + (g << 7))[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
        return;
    }
    // fallback for any other grp
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5, per = grp >> 5;
    for (int g = threadIdx.x >> 5; g < k / grp; g += nw) {
        const bf16* p = x + g * grp; bf16* o_ = y + g * grp; float v[4]; float am = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) if (j < per) { v[j] = B2F(p[lane + 32 * j]); am = fmaxf(am, fabsf(v[j])); }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float s = pow2_ceil(rule ? am / 448.0f : am * (1.0f / 448.0f));
        const float inv = s == 0.f ? 0.f : 1.0f / s;
#pragma unroll
        for (int j = 0; j < 4; j++) if (j < per) o_[lane + 32 * j] = F2B(e4m3_snap(v[j] * inv) * s);
    }
}
extern "C" __global__ void nm_q8(bf16* __restrict__ X, int ldx, int k, int grp, int rule) { PDL_ENTRY bf16* x = X + (size_t)blockIdx.x * ldx; q8_row(x, x, k, grp, rule); }
extern "C" __global__ void nm_q8o(const bf16* __restrict__ X, bf16* __restrict__ Y, int ldx, int k, int grp, int rule) { PDL_ENTRY q8_row(X + (size_t)blockIdx.x * ldx, Y + (size_t)blockIdx.x * ldx, k, grp, rule); }
// weights: W[r][c] = e4m3(W / qs[r][c/32]) * qs.  grid n, block 256. in place.
extern "C" __global__ void nm_q8w(bf16* __restrict__ W, const float* __restrict__ QS, int k) { PDL_ENTRY
    bf16* w = W + (size_t)blockIdx.x * k; const float* qs = QS + (size_t)blockIdx.x * (k / 32);
    for (int g = threadIdx.x; g < k / 32; g += blockDim.x) {
        const float s = qs[g]; const float inv = s == 0.f ? 0.f : 1.0f / s;
        for (int i = 0; i < 32; i++) w[g * 32 + i] = F2B(e4m3_snap(B2F(w[g * 32 + i]) * inv) * s);
    }
}

// ---------------------------------------------------------------- generic bf16 GEMM  Y[m][n] = X[m][k] . W[n][k]
// grid (ceil(N/8), ceil(M/8)), block 256: one warp per output row, 8 token rows per block.
// ldy > 0: fp32 output, ldy < 0: bf16 output with leading dim -ldy.
extern "C" __global__ void nm_gemm(const bf16* __restrict__ W, const bf16* __restrict__ X, int ldx, void* __restrict__ Y, int ldy, int N, int K, int M) { PDL_ENTRY
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (n >= N) return;
    const int m0 = blockIdx.y * 8, mc = min(8, M - m0);
    const bf16* w = W + (size_t)n * K;
    const bf16* x = X + (size_t)m0 * ldx;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = lane; j < K; j += 32) {
        const float wv = B2F(w[j]);
#pragma unroll
        for (int r = 0; r < 8; r++) if (r < mc) acc[r] += wv * B2F(x[(size_t)r * ldx + j]);
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && r < mc) {
            if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)(m0 + r) * (-ldy) + n] = F2B(v);
            else reinterpret_cast<float*>(Y)[(size_t)(m0 + r) * ldy + n] = v;
        }
    }
}

// ---------------------------------------------------------------- clamped squared ReLU: bf16( max(0, 16 tanh(x/16))^2 ), in place
// grid m, block 256
extern "C" __global__ void nm_act(bf16* __restrict__ X, int ldx, int n) { PDL_ENTRY
    bf16* x = X + (size_t)blockIdx.x * ldx;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float c = fmaxf(0.f, 16.0f * tanhf(B2F(x[i]) * 0.0625f)); x[i] = F2B(c * c); }
}

// ---------------------------------------------------------------- router: top-10 of sigmoid(logit)+bias, weights from sigmoid only
// grid m, block 512.  logits fp32 [m][512]; ids int [m][10]; wts float [m][10]
extern "C" __global__ void nm_route(const float* __restrict__ L, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts) { PDL_ENTRY
    __shared__ float key[512]; __shared__ float sc[512];
    const float s = sigmoidf(L[(size_t)blockIdx.x * 512 + threadIdx.x]);
    sc[threadIdx.x] = s; key[threadIdx.x] = s + bias[threadIdx.x];
    __syncthreads();
    if (threadIdx.x != 0) return;
    int id[10]; float sv[10]; float tot = 0.f;
    for (int k = 0; k < 10; k++) {
        int best = 0; float bk = -INFINITY;
        for (int e = 0; e < 512; e++) if (key[e] > bk) { bk = key[e]; best = e; }      // strict > : ties keep the lower index
        id[k] = best; sv[k] = sc[best]; key[best] = -INFINITY; tot += sv[k];
    }
    for (int k = 0; k < 10; k++) { ids[(size_t)blockIdx.x * 10 + k] = id[k]; wts[(size_t)blockIdx.x * 10 + k] = sv[k] / tot * 3.16f; }
}

// ---------------------------------------------------------------- routed experts, packed MXFP4 weights
// E2M1 magnitude by code & 7: 0, .5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ float e2m1(uint32_t n) {
    const uint32_t m = n & 7u;
    const float mag = (m < 2u) ? 0.5f * (float)m : (1.0f + 0.5f * (float)(m & 1u)) * (float)(1u << ((m >> 1) - 1u));
    return (n & 8u) ? -mag : mag;
}
struct ExpTab { const uint8_t* w1; const uint8_t* s1; const uint8_t* w2; const uint8_t* s2; };
// stage 1: A[p][4096] = act( W1_e[4096][768] . z[row] ), p = row*10 + k.  grid (512, P), block 256 (8 output rows / block)
extern "C" __global__ void nm_exp1(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const bf16* __restrict__ Z, int ldz, bf16* __restrict__ A) { PDL_ENTRY
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, p = blockIdx.y;
    const ExpTab t = tab[ids[p]];
    const uint8_t* w = t.w1 + (size_t)n * 384; const uint8_t* s = t.s1 + (size_t)n * 24;
    const bf16* z = Z + (size_t)(p / 10) * ldz;
    float acc = 0.f;
    for (int c = lane; c < 384; c += 32) {
        const uint32_t b = w[c];
        const float sc = __uint_as_float((uint32_t)s[c >> 4] << 23);        // 2^(e-127); byte 0 -> 0
        acc += e2m1(b & 15u) * sc * B2F(z[2 * c]);
        acc += e2m1(b >> 4) * sc * B2F(z[2 * c + 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) { const float cl = fmaxf(0.f, 16.0f * tanhf(acc * 0.0625f)); A[(size_t)p * 4096 + n] = F2B(cl * cl); }
}
// stage 2: O[p][768] = W2_e[768][4096] . A[p]   (fp32 out).  grid (96, P), block 256
extern "C" __global__ void nm_exp2(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, p = blockIdx.y;
    const ExpTab t = tab[ids[p]];
    const uint8_t* w = t.w2 + (size_t)n * 2048; const uint8_t* s = t.s2 + (size_t)n * 128;
    const bf16* a = A + (size_t)p * 4096;
    float acc = 0.f;
    for (int c = lane; c < 2048; c += 32) {
        const uint32_t b = w[c];
        const float sc = __uint_as_float((uint32_t)s[c >> 4] << 23);
        acc += e2m1(b & 15u) * sc * B2F(a[2 * c]);
        acc += e2m1(b >> 4) * sc * B2F(a[2 * c + 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) O[(size_t)p * 768 + n] = acc;
}
// combine: Y[row][768] = bf16( sum_k w[row][k] * O[row*10+k] ) in k order.  grid m, block 256
extern "C" __global__ void nm_combine(const float* __restrict__ O, const float* __restrict__ wts, bf16* __restrict__ Y) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < 768; i += blockDim.x) {
        float v = 0.f;
        for (int k = 0; k < 10; k++) v += wts[r * 10 + k] * O[(r * 10 + k) * 768 + i];
        Y[r * 768 + i] = F2B(v);
    }
}

// ---------------------------------------------------------------- GDP mixer
// Rows of one pass are grouped: consecutive rows of the same sequence form a group and are processed in order.
// rpos[row] = number of rows of the same group before it.
// conv + SiLU: Yc[m][16896] from raw U[m][ld] (first 16896 columns), tail state per row group, filter Wc[16896][4] (tap 3 = current).
// tails[row] = device pointer to that sequence's [3][16896] bf16 tail (index 2 newest).  grid (66, m), block 256
extern "C" __global__ void nm_gdp_conv(const bf16* __restrict__ U, int ldu, const int* __restrict__ rpos, const uint64_t* __restrict__ tails,
                                       const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv, bf16* __restrict__ Yc) { PDL_ENTRY
    const int row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 16896) return;
    const bf16* wf = c < 3072 ? Wq + (size_t)c * 4 : c < 12288 ? Wk + (size_t)(c - 3072) * 4 : Wv + (size_t)(c - 12288) * 4;
    const int rp = rpos[row];
    const bf16* tail = reinterpret_cast<const bf16*>(tails[row]);
    float acc = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; tap++) {
        const int back = 3 - tap;                                     // how many tokens before the current one
        const float xv = back <= rp ? B2F(U[(size_t)(row - back) * ldu + c]) : B2F(tail[(size_t)(3 - (back - rp)) * 16896 + c]);
        acc += xv * B2F(wf[tap]);
    }
    Yc[(size_t)row * 16896 + c] = F2B(siluf(acc));
}
// tail update for the LAST row of each group (glast[g] = row index, count = rpos+1).  grid (66, G), block 256
extern "C" __global__ void nm_gdp_tail(const bf16* __restrict__ U, int ldu, const int* __restrict__ rpos, const uint64_t* __restrict__ tails, const int* __restrict__ glast) { PDL_ENTRY
    const int row = glast[blockIdx.y], c8 = blockIdx.x * 256 + threadIdx.x;
    if (c8 >= 2112) return;
    uint4* t = reinterpret_cast<uint4*>(tails[row]);
    const int cnt = rpos[row] + 1, ld8 = ldu >> 3;
    const uint4* u = reinterpret_cast<const uint4*>(U);
    const uint4 n0 = u[(size_t)row * ld8 + c8];
    if (cnt >= 3) { t[c8] = u[(size_t)(row - 2) * ld8 + c8]; t[2112 + c8] = u[(size_t)(row - 1) * ld8 + c8]; }
    else if (cnt == 2) { t[c8] = t[2 * 2112 + c8]; t[2112 + c8] = u[(size_t)(row - 1) * ld8 + c8]; }
    else { t[c8] = t[2112 + c8]; t[2112 + c8] = t[2 * 2112 + c8]; }
    t[2 * 2112 + c8] = n0;
}
// Fused conv + SiLU + optional per-row tail snapshot + final tail update, looping over each group's rows in order.
// Reads tails and conv weights once per group and U once per row. grid (66, G), block 256. Bit-identical to conv+snap+tail.
extern "C" __global__ void nm_gdp_conv_fused(const bf16* __restrict__ U, int ldu, const int* __restrict__ gfirst, const int* __restrict__ gcnt,
                                             const uint64_t* __restrict__ tails, const uint64_t* __restrict__ snapt,
                                             const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv, bf16* __restrict__ Yc) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y;
    if (c >= 16896) return;
    const bf16* wf = c < 3072 ? Wq + (size_t)c * 4 : c < 12288 ? Wk + (size_t)(c - 3072) * 4 : Wv + (size_t)(c - 12288) * 4;
    const float w0 = B2F(wf[0]), w1 = B2F(wf[1]), w2 = B2F(wf[2]), w3 = B2F(wf[3]);
    const int r0 = gfirst[g], cnt = gcnt[g];
    bf16* tail = reinterpret_cast<bf16*>(tails[r0]);
    bf16 b0 = tail[c], b1 = tail[16896 + c], b2 = tail[2 * 16896 + c];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t;
        const bf16 b3 = U[(size_t)row * ldu + c];
        const float acc = B2F(b0) * w0 + B2F(b1) * w1 + B2F(b2) * w2 + B2F(b3) * w3;
        Yc[(size_t)row * 16896 + c] = F2B(siluf(acc));
        b0 = b1; b1 = b2; b2 = b3;
        if (snapt && snapt[row]) {
            bf16* d = reinterpret_cast<bf16*>(snapt[row]);
            d[c] = b0; d[16896 + c] = b1; d[2 * 16896 + c] = b2;
        }
    }
    tail[c] = b0; tail[16896 + c] = b1; tail[2 * 16896 + c] = b2;
}
// gates + L2 norm + delta-product recurrence + read + mamba2 gate + per-head RMS norm.
// One block per (head, group): grid (24, G), block 256. Thread (v = tid/4, cg = tid%4) keeps columns cg*32..+31 of state
// row v in registers; the 4 lanes of a row reduce their partial dot products with shuffles (fixed order), so the only
// block-wide step per token is the 64-value RMS statistic.  State S[24][64][128] fp32 per sequence.
// Yc [m][16896] conv outputs, U [m][ldu] (gate logits at column 16896 + h*64 + v), AB [m][96] bf16 (decay 24 | beta 72),
// out Nn [m][1536] bf16 (normed, gated; input of wo).  If snap != 0, the state after row r is also stored to snap[row]
// (device pointer per row, 0 = skip) for speculative verification.
__device__ __forceinline__ float red4(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); return x; }
extern "C" __global__ void __launch_bounds__(256) nm_gdp_rec(const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate,
                                      const uint64_t* __restrict__ snap, bf16* __restrict__ Nn) { PDL_ENTRY
    __shared__ float part[64]; __shared__ float red;
    const int h = blockIdx.x, g = blockIdx.y, v = threadIdx.x >> 2, cg = threadIdx.x & 3;
    float* Sg = reinterpret_cast<float*>(gstate[g]) + (size_t)h * 8192 + v * 128 + cg * 32;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = Sg[i];
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t;
        const bf16* y = Yc + (size_t)row * 16896;
        const bf16* kp = y + 3072 + h * 384 + cg * 32; const bf16* vp = y + 12288 + h * 192;
        const bf16* ab = AB + (size_t)row * 96;
        const float z = B2F(ab[h]) + db;
        const float alpha = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float k[32]; float nk = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) { k[i] = B2F(kp[j * 128 + i]); nk += k[i] * k[i]; }
            const float rk = 1.0f / sqrtf(red4(nk) + 1e-6f);
            float p = 0.f;
#pragma unroll
            for (int i = 0; i < 32; i++) { k[i] *= rk; if (j == 0) s[i] *= alpha; p += s[i] * k[i]; }
            const float cf = sigmoidf(B2F(ab[24 + h * 3 + j])) * (B2F(vp[j * 64 + v]) - red4(p));
#pragma unroll
            for (int i = 0; i < 32; i++) s[i] += cf * k[i];
        }
        const bf16* qp = y + h * 128 + cg * 32;
        float q[32]; float nq = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) { q[i] = B2F(qp[i]); nq += q[i] * q[i]; }
        const float rq = 1.0f / sqrtf(red4(nq) + 1e-6f);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) o += s[i] * (q[i] * rq);
        o = B2F(F2B(red4(o) * 0.08838834764831845f));
        const float yy = o * siluf(B2F(U[(size_t)row * ldu + 16896 + h * 64 + v]));
        if (cg == 0) part[v] = yy * yy;
        if (snap && snap[row]) {
            float* d = reinterpret_cast<float*>(snap[row]) + (size_t)h * 8192 + v * 128 + cg * 32;
#pragma unroll
            for (int i = 0; i < 32; i++) d[i] = s[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) red = 1.0f / sqrtf(serial_sum(part, 64) / 64.0f + 1e-5f);
        __syncthreads();
        if (cg == 0) Nn[(size_t)row * 1536 + h * 64 + v] = F2B(yy * red * B2F(onw[h * 64 + v]));
    }
#pragma unroll
    for (int i = 0; i < 32; i++) Sg[i] = s[i];
}

__device__ __forceinline__ float red8(float x) { x += __shfl_xor_sync(0xffffffffu, x, 1); x += __shfl_xor_sync(0xffffffffu, x, 2); x += __shfl_xor_sync(0xffffffffu, x, 4); return x; }
extern "C" __global__ void __launch_bounds__(512) nm_gdp_rec8(const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate,
                                      const uint64_t* __restrict__ snap, bf16* __restrict__ Nn) { PDL_ENTRY
    __shared__ float part[64]; __shared__ float red;
    const int h = blockIdx.x, g = blockIdx.y, v = threadIdx.x >> 3, cg = threadIdx.x & 7;
    float* Sg = reinterpret_cast<float*>(gstate[g]) + (size_t)h * 8192 + v * 128 + cg * 16;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = Sg[i];
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t;
        const bf16* y = Yc + (size_t)row * 16896;
        const bf16* kp = y + 3072 + h * 384 + cg * 16; const bf16* vp = y + 12288 + h * 192;
        const bf16* ab = AB + (size_t)row * 96;
        const float z = B2F(ab[h]) + db;
        const float alpha = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float k[16]; float nk = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { k[i] = B2F(kp[j * 128 + i]); nk += k[i] * k[i]; }
            const float rk = 1.0f / sqrtf(red8(nk) + 1e-6f);
            float p = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { k[i] *= rk; if (j == 0) s[i] *= alpha; p += s[i] * k[i]; }
            const float cf = sigmoidf(B2F(ab[24 + h * 3 + j])) * (B2F(vp[j * 64 + v]) - red8(p));
#pragma unroll
            for (int i = 0; i < 16; i++) s[i] += cf * k[i];
        }
        const bf16* qp = y + h * 128 + cg * 16;
        float q[16]; float nq = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) { q[i] = B2F(qp[i]); nq += q[i] * q[i]; }
        const float rq = 1.0f / sqrtf(red8(nq) + 1e-6f);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o += s[i] * (q[i] * rq);
        o = B2F(F2B(red8(o) * 0.08838834764831845f));
        const float yy = o * siluf(B2F(U[(size_t)row * ldu + 16896 + h * 64 + v]));
        if (cg == 0) part[v] = yy * yy;
        if (snap && snap[row]) {
            float* d = reinterpret_cast<float*>(snap[row]) + (size_t)h * 8192 + v * 128 + cg * 16;
#pragma unroll
            for (int i = 0; i < 16; i++) d[i] = s[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) red = 1.0f / sqrtf(serial_sum(part, 64) / 64.0f + 1e-5f);
        __syncthreads();
        if (cg == 0) Nn[(size_t)row * 1536 + h * 64 + v] = F2B(yy * red * B2F(onw[h * 64 + v]));
    }
#pragma unroll
    for (int i = 0; i < 16; i++) Sg[i] = s[i];
}

// nm_gdp_rec8 with the per-head RMS norm of each token deferred to the end of its 64-token chunk: the serial loop over
// tokens has no block-wide barrier; each token's statistic is still the serial sum over v of yy^2, so results are
// bit-identical to nm_gdp_rec8. The next token's inputs are loaded before the current token's update.
__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}
__device__ __forceinline__ void ld_bf16_16(const bf16* p, float* dst) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
        dst[2 * i] = f.x; dst[2 * i + 1] = f.y;
    }
}
extern "C" __global__ void __launch_bounds__(512) nm_gdp_rec9(const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const uint64_t* __restrict__ gstate,
                                      const uint64_t* __restrict__ snap, bf16* __restrict__ Nn) { PDL_ENTRY
    __shared__ float yb[64][64]; __shared__ float rs[64];
    const int h = blockIdx.x, g = blockIdx.y, v = threadIdx.x >> 3, cg = threadIdx.x & 7;
    float* Sg = reinterpret_cast<float*>(gstate[g]) + (size_t)h * 8192 + v * 128 + cg * 16;
    float4* S4 = reinterpret_cast<float4*>(Sg);
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 f = S4[i];
        s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w;
    }
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    // inputs of one token
    float kx[3][16], qx[16], vx[3], bx[3], ax, gx;
    auto load = [&](int row) {
        const bf16* y = Yc + (size_t)row * 16896;
        const bf16* kp = y + 3072 + h * 384 + cg * 16; const bf16* vp = y + 12288 + h * 192; const bf16* qp = y + h * 128 + cg * 16;
        const bf16* ab = AB + (size_t)row * 96;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            ld_bf16_16(kp + j * 128, kx[j]);
            vx[j] = B2F(vp[j * 64 + v]); bx[j] = B2F(ab[24 + h * 3 + j]);
        }
        ld_bf16_16(qp, qx);
        ax = B2F(ab[h]); gx = B2F(U[(size_t)row * ldu + 16896 + h * 64 + v]);
    };
#ifdef NEMO_REC9_PREFETCH
    if (cnt > 0) load(r0);
#endif
    for (int c0 = 0; c0 < cnt; c0 += 64) {
        const int cn = min(64, cnt - c0);
        for (int tt = 0; tt < cn; tt++) {
            const int t = c0 + tt, row = r0 + t;
#ifndef NEMO_REC9_PREFETCH
            load(row);
#endif
            float k[3][16], q[16], vv[3], bb[3];
#pragma unroll
            for (int j = 0; j < 3; j++) {
#pragma unroll
                for (int i = 0; i < 16; i++) k[j][i] = kx[j][i];
                vv[j] = vx[j]; bb[j] = bx[j];
            }
#pragma unroll
            for (int i = 0; i < 16; i++) q[i] = qx[i];
            const float a_ = ax, g_ = gx;
#ifdef NEMO_REC9_PREFETCH
            if (t + 1 < cnt) load(row + 1);
#endif
            const float z = a_ + db;
            const float alpha = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
            for (int j = 0; j < 3; j++) {
                float nk = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) nk += k[j][i] * k[j][i];
                const float rk = 1.0f / sqrtf(red8(nk) + 1e-6f);
                float p = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) { k[j][i] *= rk; if (j == 0) s[i] *= alpha; p += s[i] * k[j][i]; }
                const float cf = sigmoidf(bb[j]) * (vv[j] - red8(p));
#pragma unroll
                for (int i = 0; i < 16; i++) s[i] += cf * k[j][i];
            }
            float nq = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) nq += q[i] * q[i];
            const float rq = 1.0f / sqrtf(red8(nq) + 1e-6f);
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) o += s[i] * (q[i] * rq);
            o = B2F(F2B(red8(o) * 0.08838834764831845f));
            const float yy = o * siluf(g_);
            if (cg == 0) yb[tt][v] = yy;
            if (snap && snap[row]) {
                float4* d4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(snap[row]) + (size_t)h * 8192 + v * 128 + cg * 16);
#pragma unroll
                for (int i = 0; i < 4; i++) st_cs_f4(d4 + i, make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]));
            }
        }
        __syncthreads();
        if (threadIdx.x < cn) {             // per token: serial sum over v, as in nm_gdp_rec8
            float sq = 0.f;
            for (int q = 0; q < 64; q++) sq += __fmul_rn(yb[threadIdx.x][q], yb[threadIdx.x][q]);      // no fma: same products as rec8's part[]
            rs[threadIdx.x] = 1.0f / sqrtf(sq / 64.0f + 1e-5f);
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < cn * 64; idx += blockDim.x) {
            const int tt = idx >> 6, vq = idx & 63;
            Nn[(size_t)(r0 + c0 + tt) * 1536 + h * 64 + vq] = F2B(yb[tt][vq] * rs[tt] * B2F(onw[h * 64 + vq]));
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
}

// ---------------------------------------------------------------- LayerNorm with bias (indexer), eps 1e-6.  grid m, block 256, n <= 4096
extern "C" __global__ void nm_layernorm(const bf16* __restrict__ X, int ldx, int n, const bf16* __restrict__ W, const bf16* __restrict__ Bv, bf16* __restrict__ Y, int ldy) { PDL_ENTRY
    __shared__ float part[256]; __shared__ float mu, rs;
    const bf16* x = X + (size_t)blockIdx.x * ldx;
    bf16* y = Y + (size_t)blockIdx.x * ldy;
    if (n <= 12 * (int)blockDim.x) {
        float xv[12];
        float s = 0.f;
        int cnt = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = B2F(x[i]); xv[cnt++] = v; s += v; }
        part[threadIdx.x] = s; __syncthreads();
        if (threadIdx.x == 0) mu = serial_sum(part, blockDim.x) / (float)n;
        __syncthreads();
        const float m = mu;
        s = 0.f;
        for (int k = 0; k < cnt; k++) { const float d = xv[k] - m; s += d * d; }
        part[threadIdx.x] = s; __syncthreads();
        if (threadIdx.x == 0) rs = 1.0f / sqrtf(serial_sum(part, blockDim.x) / (float)n + 1e-6f);
        __syncthreads();
        const float r = rs;
        for (int k = 0, i = threadIdx.x; k < cnt; k++, i += blockDim.x) y[i] = F2B((xv[k] - m) * r * B2F(W[i]) + B2F(Bv[i]));
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += B2F(x[i]);
    part[threadIdx.x] = s; __syncthreads();
    if (threadIdx.x == 0) mu = serial_sum(part, blockDim.x) / (float)n;
    __syncthreads();
    s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = B2F(x[i]) - mu; s += d * d; }
    part[threadIdx.x] = s; __syncthreads();
    if (threadIdx.x == 0) rs = 1.0f / sqrtf(serial_sum(part, blockDim.x) / (float)n + 1e-6f);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = F2B((B2F(x[i]) - mu) * rs * B2F(W[i]) + B2F(Bv[i]));
}

// ---------------------------------------------------------------- attention caches
// copy w bf16 values of row r from SRC[r][ld] (+off) to dst[r] (device pointer per row).  grid m, block 128
extern "C" __global__ void nm_put(const bf16* __restrict__ SRC, int ld, int off, int w, const uint64_t* __restrict__ dst) { PDL_ENTRY
    const bf16* s = SRC + (size_t)blockIdx.x * ld + off; bf16* d = reinterpret_cast<bf16*>(dst[blockIdx.x]);
    for (int i = threadIdx.x; i < w; i += blockDim.x) d[i] = s[i];
}
// An indexer key in the cache: 128 E4M3 codes, then their power-of-two scale (float) and 12 spare bytes: IKB = 144 bytes. The snapped bf16 key
// (nm_q8 with grp 128, rule 1) is code * scale exactly, so scores are the same bits as with bf16 keys.
constexpr int IKB = 144;
__device__ __forceinline__ float2 e4m3x2(uint32_t u) { return __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(u & 0xFFFFu), __NV_E4M3)); }
// snap row r of X[r][128] bf16 and store it at dst[r].  grid m, block 32
extern "C" __global__ void nm_ikput(const bf16* __restrict__ X, const uint64_t* __restrict__ dst) { PDL_ENTRY
    const int lane = threadIdx.x; const uint2 u = reinterpret_cast<const uint2*>(X + (size_t)blockIdx.x * 128)[lane]; uint32_t* d = reinterpret_cast<uint32_t*>(dst[blockIdx.x]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = pow2_ceil(am / 448.0f), inv = s == 0.f ? 0.f : 1.0f / s;
    auto c = [&](float v) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3); };
    d[lane] = c(f0.x) | c(f0.y) << 8 | c(f1.x) << 16 | c(f1.y) << 24;
    if (lane == 0) *reinterpret_cast<float4*>(d + 32) = make_float4(s, 0.f, 0.f, 0.f);
}
// A key or a value in the cache: 256 E4M3 codes, the power-of-two scales of its two halves (float) and 8 spare bytes: KVB = 272 bytes.
constexpr int KVB = 272;
// 8 codes times their scale -> 8 bf16 (exact: 4 significant bits, so the low half of the float is zero)
__device__ __forceinline__ uint4 kv_widen(const uint2 v, const float s) {
    const uint32_t u[4] = {v.x & 0xFFFFu, v.x >> 16, v.y & 0xFFFFu, v.y >> 16}; uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) { const float2 f = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u[j], __NV_E4M3)); o[j] = __byte_perm(__float_as_uint(f.x * s), __float_as_uint(f.y * s), 0x7632); }
    return make_uint4(o[0], o[1], o[2], o[3]);
}
// snap the key and the value of row r (columns 4096.. of U, 128 at a time as nm_q8 rule 1) and store them.  grid m, block 128
extern "C" __global__ void nm_kvput(const bf16* __restrict__ U, int ldu, const uint64_t* __restrict__ kd, const uint64_t* __restrict__ vd) { PDL_ENTRY
    const int row = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5; const uint2 u = reinterpret_cast<const uint2*>(U + (size_t)row * ldu + 4096 + w * 128)[lane];
    uint32_t* d = reinterpret_cast<uint32_t*>(w < 2 ? kd[row] : vd[row]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float s = pow2_ceil(am / 448.0f), inv = s == 0.f ? 0.f : 1.0f / s;
    auto c = [&](float v) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3); };
    d[(w & 1) * 32 + lane] = c(f0.x) | c(f0.y) << 8 | c(f1.x) << 16 | c(f1.y) << 24;
    if (lane == 0) reinterpret_cast<float*>(d)[64 + (w & 1)] = s;
}
// multi-query attention over cached keys (coalesced: 1 warp per key, 8 bf16/lane = 256 head dim in 1 uint4 load).
// grid (16, m), block 256. Q [m][ldq] (head h at column h*256), kc/vc = cache base pointers ([pos][KVB] bytes).
// Attention of 4 heads of one row per block: the heads share one read of the row's keys and values (same K and V for all 16 heads).
// Sums are taken in fixed orders: each logit a tree over 32 lanes of 8 products, the softmax total 256 partial sums (every 256th key),
// a tree per warp and the 8 warps in order, each output value one fma per key in key order. grid (4, m), block 1024.
// tbase/tmask (trees, else null): keys at places >= tbase count only if their bit in tmask is set.
__device__ __forceinline__ void attn4(const bf16* Q, int ldq, const uint64_t* kc, const uint64_t* vc, const int* nk, const int* sel, const int* tbase, const uint32_t* tmask, bf16* O) {
    __shared__ __align__(16) float qs[4][256]; __shared__ float lg[4][2048]; __shared__ float wp[4][32]; __shared__ float red[4]; __shared__ int at[32];
    __shared__ __align__(16) uint16_t vs[2][32][256];
    const int h0 = blockIdx.x * 4, row = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hh = tid >> 8, dim = tid & 255;
    const int n_all = nk[row], tb = tbase ? tbase[row] : n_all, own = n_all - tb;       // own: cache places after the text that this row may look at
    const uint32_t tm = own <= 0 ? 0u : own >= 32 ? tmask[row] : tmask[row] & ((1u << own) - 1u);
    const int n_log = own <= 0 ? n_all : tb + __popc(tm);
    const bool use_sel = sel && n_log > 2048;
    const int n = use_sel ? 2048 : n_log;
    if (tid < 32 && ((tm >> tid) & 1u)) at[__popc(tm & ((1u << tid) - 1u))] = tb + tid;
    const int* sl = sel + (size_t)row * 2048;
    const uint8_t* K = reinterpret_cast<const uint8_t*>(kc[row]); const uint8_t* V = reinterpret_cast<const uint8_t*>(vc[row]);
    qs[hh][dim] = B2F(Q[(size_t)row * ldq + (h0 + hh) * 256 + dim]);
    __syncthreads();
    auto place = [&](const uint8_t* B, int s) { return B + (size_t)(use_sel ? sl[s] : s < tb ? s : at[s - tb]) * KVB; };
    auto get = [&](const uint8_t* B, int s) { const uint8_t* p = place(B, s); return kv_widen(reinterpret_cast<const uint2*>(p)[lane], reinterpret_cast<const float*>(p + 256)[lane >> 4]); };
    // 4 keys x 4 heads per warp and step: the 16 trees over the lanes run together, halving the values held at each level; lane 2 v (and
    // 2 v + 1) ends with value v = head * 4 + key. The additions are those of one tree per value.
    auto fold = [&](float x, float y, int o) { const bool up = lane & o; return (up ? y : x) + __shfl_xor_sync(0xffffffffu, up ? x : y, o); };
    float mx = -INFINITY;
    for (int s1 = warp; s1 < n; s1 += 128) {
        uint2 kv[4]; float ks[4], kf[4][8];           // a lane's 8 dims share one scale, a power of two: it goes on the sum of their products
#pragma unroll
        for (int c = 0; c < 4; c++) { const uint8_t* p = place(K, min(s1 + c * 32, n - 1)); kv[c] = reinterpret_cast<const uint2*>(p)[lane]; ks[c] = reinterpret_cast<const float*>(p + 256)[lane >> 4]; }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float2 f[4] = {e4m3x2(kv[c].x), e4m3x2(kv[c].x >> 16), e4m3x2(kv[c].y), e4m3x2(kv[c].y >> 16)};
#pragma unroll
            for (int j = 0; j < 4; j++) { kf[c][2 * j] = f[j].x; kf[c][2 * j + 1] = f[j].y; }
        }
        float d[16];
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const float4 a = *reinterpret_cast<const float4*>(qs[h] + lane * 8), b = *reinterpret_cast<const float4*>(qs[h] + lane * 8 + 4);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float* k = kf[c];
                float t = fmaf(a.x, k[0], 0.f); t = fmaf(a.y, k[1], t); t = fmaf(a.z, k[2], t); t = fmaf(a.w, k[3], t);
                t = fmaf(b.x, k[4], t); t = fmaf(b.y, k[5], t); t = fmaf(b.z, k[6], t); d[h * 4 + c] = fmaf(b.w, k[7], t) * ks[c];
            }
        }
#pragma unroll
        for (int v = 0; v < 8; v++) d[v] = fold(d[v], d[v + 8], 16);
#pragma unroll
        for (int v = 0; v < 4; v++) d[v] = fold(d[v], d[v + 4], 8);
#pragma unroll
        for (int v = 0; v < 2; v++) d[v] = fold(d[v], d[v + 2], 4);
        d[0] = fold(d[0], d[1], 2);
        const float ds = (d[0] + __shfl_xor_sync(0xffffffffu, d[0], 1)) * 0.0625f;
        const int s = s1 + ((lane >> 1) & 3) * 32;
        if (s < n) { mx = fmaxf(mx, ds); if (!(lane & 1)) lg[lane >> 3][s] = ds; }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (!(lane & 7)) wp[lane >> 3][warp] = mx;
    __syncthreads();
    if (warp < 4) {
        float m2 = wp[warp][lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
        if (lane == 0) red[warp] = m2;
    }
    __syncthreads();
    float* l = lg[hh];
    {
        const float mval = red[hh];
        float su = 0.f;
        for (int s = dim; s < n; s += 256) { const float p = expf(l[s] - mval); l[s] = p; su += p; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) su += __shfl_xor_sync(0xffffffffu, su, o);
        __syncthreads();
        if (lane == 0) wp[hh][dim >> 5] = su;
    }
    // values: every warp copies whole rows (one key each) into one half of vs while all threads sum the other half
    auto stage = [&](int s1, int b) { *(reinterpret_cast<uint4*>(vs[b][warp]) + lane) = get(V, min(s1 + warp, n - 1)); };
    stage(0, 0);
    // the first 256 threads do the sums, 4 output values each: thread t has head t / 64, values 4 (t mod 64) ..
    const int vh = tid >> 6, vq = tid & 63;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s1 = 0, b = 0; s1 < n; s1 += 32, b ^= 1) {
        __syncthreads();
        uint4 nx = {0u, 0u, 0u, 0u};
        if (s1 + 32 < n) nx = get(V, min(s1 + 32 + warp, n - 1));         // on its way while this half is summed
        if (tid < 256) {
            const int e = min(32, n - s1);
#pragma unroll 8
            for (int c = 0; c < e; c++) {
                const float p = lg[vh][s1 + c]; const uint2 u = *reinterpret_cast<const uint2*>(vs[b][c] + vq * 4);
                acc[0] = fmaf(p, __uint_as_float(u.x << 16), acc[0]); acc[1] = fmaf(p, __uint_as_float(u.x & 0xFFFF0000u), acc[1]);
                acc[2] = fmaf(p, __uint_as_float(u.y << 16), acc[2]); acc[3] = fmaf(p, __uint_as_float(u.y & 0xFFFF0000u), acc[3]);
            }
        }
        if (s1 + 32 < n) *(reinterpret_cast<uint4*>(vs[b ^ 1][warp]) + lane) = nx;
    }
    if (tid >= 256) return;
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < 8; q++) tot += wp[vh][q];
    const float inv = 1.0f / tot;
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0] * inv, acc[1] * inv), o1 = __floats2bfloat162_rn(acc[2] * inv, acc[3] * inv);
    reinterpret_cast<uint2*>(O + (size_t)row * 4096 + (h0 + vh) * 256)[vq] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}
extern "C" __global__ void __launch_bounds__(1024) nm_attn(const bf16* __restrict__ Q, int ldq, const uint64_t* __restrict__ kc, const uint64_t* __restrict__ vc,
                                   const int* __restrict__ nk, const int* __restrict__ sel, bf16* __restrict__ O) { PDL_ENTRY attn4(Q, ldq, kc, vc, nk, sel, nullptr, nullptr, O); }
// index scores S[row][s] = c * sum_h iw[h] * relu(iq[h] . ik[s]) for s < nk[row].  grid (ceil(cap/1024), m), block 256
// IQ [m][512] bf16 (fp8-snapped), KW [m][132] bf16 (weights at columns 128..131), ikc[row] = key cache base ([pos][IKB] bytes)
// Keys are staged 256 at a time in shared memory with coalesced copies, then each thread scores one key against the 4 heads of up to
// 4 rows; rows of one sequence share the staged keys. Sum order per head: element 0 .. 127, one fma each.
// grid (ceil(m/4), ceil(cap/1024)), block 256. tb/tm (trees, else null): keys at places >= tb count only if their bit in tm is set.
__device__ __forceinline__ void idx_score(const bf16* IQ, const bf16* KW, const uint64_t* ikc, const int* nk, float* S, int cap, int m, const int* tb_, const uint32_t* tm_) {
    constexpr int RS = IKB / 4;                      // words per staged key: 32 + 4, so a warp reading 4 words per lane hits every bank evenly
    __shared__ __align__(16) uint32_t ks[256 * RS]; __shared__ __align__(16) float qa[4][512]; __shared__ float wa[4][4];
    const int r0 = blockIdx.x * 4, nr = min(4, m - r0), tid = threadIdx.x, c0 = blockIdx.y * 1024;
    int nn[4]; uint64_t kp[4]; int nmax = 0;
#pragma unroll
    for (int r = 0; r < 4; r++) { nn[r] = r < nr ? nk[r0 + r] : 0; kp[r] = r < nr ? ikc[r0 + r] : 0; nmax = max(nmax, nn[r]); }
    if (c0 >= nmax) return;
#pragma unroll
    for (int r = 0; r < 4; r++) if (r < nr) {
        qa[r][tid] = B2F(IQ[(size_t)(r0 + r) * 512 + tid]); qa[r][tid + 256] = B2F(IQ[(size_t)(r0 + r) * 512 + tid + 256]);
        if (tid < 4) wa[r][tid] = B2F(KW[(size_t)(r0 + r) * 132 + 128 + tid]);
    }
    for (int s0 = c0; s0 < min(c0 + 1024, nmax); s0 += 256) {
        const int s = s0 + tid;
        uint64_t have = 0;
        for (int r = 0; r < nr; r++) {
            if (s0 >= nn[r]) continue;
            __syncthreads();
            if (kp[r] != have) {
                have = kp[r];
                int lim = nn[r];                     // the longest of the rows that share these keys
                for (int t = r + 1; t < nr; t++) if (kp[t] == have) lim = max(lim, nn[t]);
                const uint4* IK = reinterpret_cast<const uint4*>(have);
                const int cnt = min(256, lim - s0) * 9;
#pragma unroll
                for (int c = 0; c < 9; c++) {
                    const int i = c * 256 + tid;
                    if (i < cnt) reinterpret_cast<uint4*>(ks)[i] = IK[(size_t)s0 * 9 + i];
                }
                __syncthreads();
            }
            if (s >= nn[r]) continue;
            const float* q = qa[r]; const float* w = wa[r];
            const int tb = tb_ ? tb_[r0 + r] : 0x7fffffff; const uint32_t tm = tm_ ? tm_[r0 + r] : 0u;
            const bool masked = s >= tb && (s - tb >= 32 || !((tm >> (s - tb)) & 1u));
            const float sc = __uint_as_float(ks[tid * RS + 32]);
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
            for (int e = 0; e < 8; e++) {
                const uint4 kv = *reinterpret_cast<const uint4*>(ks + tid * RS + e * 4);
                const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
                float k[16];
#pragma unroll
                for (int j = 0; j < 4; j++) { const float2 x = e4m3x2(ku[j]), y = e4m3x2(ku[j] >> 16); k[4 * j] = x.x; k[4 * j + 1] = x.y; k[4 * j + 2] = y.x; k[4 * j + 3] = y.y; }
#pragma unroll
                for (int g = 0; g < 4; g++)
#pragma unroll
                    for (int h = 0; h < 4; h++) {
                        const float4 a = *reinterpret_cast<const float4*>(q + h * 128 + e * 16 + g * 4);
                        d[h] = fmaf(a.x, k[4 * g], d[h]); d[h] = fmaf(a.y, k[4 * g + 1], d[h]); d[h] = fmaf(a.z, k[4 * g + 2], d[h]); d[h] = fmaf(a.w, k[4 * g + 3], d[h]);
                    }
            }
            float tot = 0.f;
#pragma unroll
            for (int h = 0; h < 4; h++) tot = fmaf(w[h], fmaxf(d[h] * sc, 0.f), tot);
            S[(size_t)(r0 + r) * cap + s] = masked ? -INFINITY : tot * 0.044194173824159216f;
        }
        __syncthreads();
    }
}
extern "C" __global__ void nm_idx_score(const bf16* __restrict__ IQ, const bf16* __restrict__ KW, const uint64_t* __restrict__ ikc, const int* __restrict__ nk,
                                        float* __restrict__ S, int cap, int m) { PDL_ENTRY idx_score(IQ, KW, ikc, nk, S, cap, m, nullptr, nullptr); }
// exact top-2048 of S[row][0..nk) -> sel[row][2048] (any order; ties at the threshold filled in arbitrary order).
// grid m, block 1024.  Rows with nk <= 2048 are skipped (dense).
__device__ __forceinline__ uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
extern "C" __global__ void nm_topk(const float* __restrict__ S, int cap, const int* __restrict__ nk, int* __restrict__ sel) { PDL_ENTRY
    // exact top-2048 by a radix search for the threshold key, then a deterministic pass in index order: every key above the
    // threshold, plus the lowest-index keys equal to it until 2048 are taken. Output is ascending, so the attention sum
    // order (and so the result) never depends on thread timing.
    __shared__ int cnt; __shared__ uint32_t thr; __shared__ int wsum[2][32]; __shared__ int base[2];
    const int row = blockIdx.x, n = nk[row], lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (n <= 2048) return;
    const float* s = S + (size_t)row * cap;
    if (threadIdx.x == 0) thr = 0;
    __syncthreads();
    for (int bit = 31; bit >= 0; bit--) {
        const uint32_t cand = thr | (1u << bit);
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) c += fkey(s[i]) >= cand;
        atomicAdd(&cnt, c);
        __syncthreads();
        if (threadIdx.x == 0 && cnt >= 2048) thr = cand;
        __syncthreads();
    }
    if (threadIdx.x == 0) { cnt = 0; }
    __syncthreads();
    int c = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) c += fkey(s[i]) > thr;
    atomicAdd(&cnt, c);
    __syncthreads();
    const int need_eq = 2048 - cnt;                  // threshold-equal keys to take, lowest index first
    if (threadIdx.x == 0) { base[0] = 0; base[1] = 0; }
    __syncthreads();
    int* o = sel + (size_t)row * 2048;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t k = i < n ? fkey(s[i]) : 0u;
        const int gt = i < n && k > thr, eq = i < n && k == thr;
        // inclusive warp scans of gt and eq, then across warps
        int sg = gt, se = eq;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int a2 = __shfl_up_sync(0xffffffffu, sg, d), b2 = __shfl_up_sync(0xffffffffu, se, d); if (lane >= d) { sg += a2; se += b2; } }
        if (lane == 31) { wsum[0][w] = sg; wsum[1][w] = se; }
        __syncthreads();
        int pg = base[0], pe = base[1];
        for (int q = 0; q < w; q++) { pg += wsum[0][q]; pe += wsum[1][q]; }
        const int eq_rank = pe + se - eq;            // equal keys before this one
        const int taken_eq_before = min(eq_rank, need_eq);
        const int pos = (pg + sg - gt) + taken_eq_before;
        if (gt || (eq && eq_rank < need_eq)) o[pos] = i;
        __syncthreads();
        if (threadIdx.x == 0) { for (int q = 0; q < nw; q++) { base[0] += wsum[0][q]; base[1] += wsum[1][q]; } }
        __syncthreads();
    }
}
// The same selection as nm_topk with few shared-memory atomics. Every thread looks at every 1024th group of 4 keys and keeps its two best;
// the smallest of these second bests has at least 2048 keys at or above it, so only keys >= that bound can matter. The threshold is
// then found 11 bits at a time inside [bound, best]. grid m, block 1024.
__device__ __forceinline__ void topk2_body(const float* __restrict__ S, int cap, const int* __restrict__ nk, int* __restrict__ sel) {
    __shared__ int hist[2048]; __shared__ int ws[32]; __shared__ uint32_t lo_, hi_; __shared__ int above_; __shared__ uint32_t wlo[32], whi[32];
    const int row = blockIdx.x, n = nk[row], tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (n <= 2048) return;
    const float4* s4 = reinterpret_cast<const float4*>(S + (size_t)row * cap);
    uint32_t b1 = 0u, b2 = 0u;                       // best, second best
    for (int i = tid; i * 4 < n; i += 1024) {
        const float4 v = s4[i]; const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int q = 0; q < 4; q++) if (i * 4 + q < n) { const uint32_t k = fkey(f[q]); if (k > b1) { b2 = b1; b1 = k; } else if (k > b2) b2 = k; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { b1 = max(b1, __shfl_xor_sync(0xffffffffu, b1, o)); b2 = min(b2, __shfl_xor_sync(0xffffffffu, b2, o)); }
    if (lane == 0) { wlo[w] = b2; whi[w] = b1; }
    __syncthreads();
    if (w == 0) {
        uint32_t l = wlo[lane], h = whi[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { l = min(l, __shfl_xor_sync(0xffffffffu, l, o)); h = max(h, __shfl_xor_sync(0xffffffffu, h, o)); }
        if (lane == 0) { lo_ = l; hi_ = h; above_ = 0; }
    }
    __syncthreads();
    // invariant: count(key > hi) = above < 2048 <= count(key >= lo); the threshold lies in [lo, hi]
    uint32_t lo = lo_, hi = hi_; int above = 0;
    while (lo < hi) {
        const int len = 32 - __clz(hi - lo), sh = len > 11 ? len - 11 : 0;
        hist[tid] = 0; hist[tid + 1024] = 0;
        __syncthreads();
        for (int i = tid; i * 4 < n; i += 1024) {
            const float4 v = s4[i]; const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; q++) if (i * 4 + q < n) { const uint32_t k = fkey(f[q]); if (k >= lo && k <= hi) atomicAdd(&hist[(k - lo) >> sh], 1); }
        }
        __syncthreads();
        // bins from the top: warp w has bins 2047 - 64 w - lane and 32 below
        const int h0 = 2047 - (w * 64 + lane), h1 = h0 - 32;
        int p0 = hist[h0], p1 = hist[h1];
        const int c0 = p0, c1 = p1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int x0 = __shfl_up_sync(0xffffffffu, p0, d), x1 = __shfl_up_sync(0xffffffffu, p1, d); if (lane >= d) { p0 += x0; p1 += x1; } }
        p1 += __shfl_sync(0xffffffffu, p0, 31);
        if (lane == 31) ws[w] = p1;
        __syncthreads();
        int b = above;
        for (int q = 0; q < w; q++) b += ws[q];
        p0 += b; p1 += b;
        __syncthreads();
        const bool in0 = p0 >= 2048 && p0 - c0 < 2048, in1 = p1 >= 2048 && p1 - c1 < 2048;
        if (in0 || in1) {
            const uint32_t l = lo + ((uint32_t)(in0 ? h0 : h1) << sh);
            lo_ = l; hi_ = l + min(hi - l, (1u << sh) - 1u); above_ = in0 ? p0 - c0 : p1 - c1;
        }
        __syncthreads();
        lo = lo_; hi = hi_; above = above_;
        __syncthreads();
    }
    const uint32_t th = lo;
    const int need_eq = 2048 - above;                // threshold-equal keys to take, lowest index first
    int bg = 0, be = 0;
    int* o = sel + (size_t)row * 2048;
    for (int i0 = 0; i0 * 4 < n; i0 += 1024) {       // 4 keys per thread, output in index order
        const int i = (i0 + tid) * 4;
        uint32_t g4 = 0u, e4 = 0u;
        if (i < n) {
            const float4 v = s4[i0 + tid]; const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; q++) if (i + q < n) { const uint32_t k = fkey(f[q]); g4 |= (uint32_t)(k > th) << q; e4 |= (uint32_t)(k == th) << q; }
        }
        int sg = __popc(g4), se = __popc(e4);
        const int ng = sg, ne = se;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int x0 = __shfl_up_sync(0xffffffffu, sg, d), x1 = __shfl_up_sync(0xffffffffu, se, d); if (lane >= d) { sg += x0; se += x1; } }
        if (lane == 31) ws[w] = sg | (se << 16);
        __syncthreads();
        int pg = bg, pe = be, ag = 0, ae = 0;
#pragma unroll
        for (int q = 0; q < 32; q++) { const int c = ws[q], cg = c & 0xFFFF, ce = c >> 16; if (q < w) { pg += cg; pe += ce; } ag += cg; ae += ce; }
        pg += sg - ng; pe += se - ne;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const bool g = (g4 >> q) & 1u, e = (e4 >> q) & 1u;
            if (g || (e && pe < need_eq)) o[pg + min(pe, need_eq)] = i + q;
            pg += g; pe += e;
        }
        bg += ag; be += ae;
        __syncthreads();
    }
}
extern "C" __global__ void nm_topk2(const float* __restrict__ S, int cap, const int* __restrict__ nk, int* __restrict__ sel) { PDL_ENTRY topk2_body(S, cap, nk, sel); }
extern "C" __global__ void nm_topk2_if(const float* __restrict__ S, int cap, const int* __restrict__ nk, int* __restrict__ sel, const int* __restrict__ bad) { PDL_ENTRY if (*bad == 0) return; topk2_body(S, cap, nk, sel); }
// ---------------------------------------------------------------- misc
// concat two bf16 row blocks: Y[m][na+nb] = [A[m][na] | B[m][nb]].  grid m, block 256
extern "C" __global__ void nm_cat(const bf16* __restrict__ A, int lda, int na, const bf16* __restrict__ Bm, int ldb, int nb, bf16* __restrict__ Y) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < na + nb; i += blockDim.x) Y[r * (na + nb) + i] = i < na ? A[r * lda + i] : Bm[r * ldb + (i - na)];
}
// argmax of fp32 logits rows.  grid m, block 1024.  out int [m]
extern "C" __global__ void nm_argmax(const float* __restrict__ L, int n, int* __restrict__ out) { PDL_ENTRY
    __shared__ float bv[1024]; __shared__ int bi[1024];
    const float* l = L + (size_t)blockIdx.x * n;
    float b = -INFINITY; int ix = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (l[i] > b) { b = l[i]; ix = i; }
    bv[threadIdx.x] = b; bi[threadIdx.x] = ix; __syncthreads();
    if (threadIdx.x == 0) { for (int i = 1; i < blockDim.x; i++) if (bv[i] > b || (bv[i] == b && bi[i] < ix)) { b = bv[i]; ix = bi[i]; } out[blockIdx.x] = ix; }
}
// per-row tail snapshot for speculative verification: dst[row] (0 = skip) receives the conv tail as it is after `row`.
// grid (66, m), block 256
extern "C" __global__ void nm_gdp_tail_snap(const bf16* __restrict__ U, int ldu, const int* __restrict__ rpos, const uint64_t* __restrict__ tails, const uint64_t* __restrict__ dst) { PDL_ENTRY
    const int row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 16896 || !dst[row]) return;
    const bf16* tail = reinterpret_cast<const bf16*>(tails[row]); bf16* d = reinterpret_cast<bf16*>(dst[row]);
    const int rp = rpos[row];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const int back = 2 - j;
        d[(size_t)j * 16896 + c] = back <= rp ? U[(size_t)(row - back) * ldu + c] : tail[(size_t)(3 - (back - rp)) * 16896 + c];
    }
}
// argmax and its softmax probability over the first n logits of each row.  grid m, block 1024.  out int [m], prob float [m]
extern "C" __global__ void nm_argmax_p(const float* __restrict__ L, int ld, int n, int* __restrict__ out, float* __restrict__ prob) { PDL_ENTRY
    // argmax (first index among equal maxima) and 1 / sum exp(l - max); warp-shuffle reductions, blockDim 1024
    __shared__ float wv[32]; __shared__ int wi[32]; __shared__ float mx;
    const float* l = L + (size_t)blockIdx.x * ld;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float b = -INFINITY; int ix = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = l[i]; if (v > b) { b = v; ix = i; } }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, b, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
    }
    if (lane == 0) { wv[w] = b; wi[w] = ix; }
    __syncthreads();
    if (w == 0) {
        b = lane < (int)(blockDim.x >> 5) ? wv[lane] : -INFINITY; ix = lane < (int)(blockDim.x >> 5) ? wi[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, b, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
            if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
        }
        if (lane == 0) { out[blockIdx.x] = ix; mx = b; }
    }
    __syncthreads();
    const float m = mx;
    float sm = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sm += expf(l[i] - m);
    __shared__ float part[32];
    const float t = block_sum_det(sm, part);
    if (threadIdx.x == 0) prob[blockIdx.x] = 1.0f / t;
}

// ---------------------------------------------------------------- grouped routed experts on tensor cores (prefill)
// Entry = (expert, start, cnt): the pairs prs[start .. start+cnt) (pair = row*10 + k) all use this expert, so its weights
// are read once for all of them. Weights are decoded from packed MXFP4 to bf16 fragments on the fly (exact), activations
// are the bf16 (FP8-snapped) rows, products accumulate in fp32 on the bf16 m16n8k16 MMA.
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E2M1 code -> bf16 bits
__device__ __forceinline__ uint32_t e2m1_bf(uint32_t q) {
    const uint32_t m = q & 7u;
    const uint32_t mag = m < 2u ? (m ? 0x3F00u : 0u) : ((((m >> 1) + 126u) << 7) | ((m & 1u) << 6));
    return mag | ((q & 8u) << 12);
}
// one packed byte (two codes) with block exponent byte e -> two bf16 (low half = even column), value * 2^(e-127)
__device__ __forceinline__ uint32_t mx4x2(uint32_t byte, int e) {
    if (e == 0) return 0u;
    const int d = (e - 127) << 7;
    uint32_t lo = e2m1_bf(byte & 15u), hi = e2m1_bf(byte >> 4);
    if (lo & 0x7FFFu) lo = (lo + d) & 0xFFFFu;
    if (hi & 0x7FFFu) hi = (hi + d) & 0xFFFFu;
    return lo | (hi << 16);
}
template <int ST>
__device__ __forceinline__ void nm_xexp_impl(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                             const bf16* __restrict__ X, void* __restrict__ Y) {
    // RG row groups of 128 output rows per block share one copy of the activations (stage 2: all 768 rows in one block)
    constexpr int N = ST == 1 ? 4096 : 768, K = ST == 1 ? 768 : 4096, KI = ST == 1 ? 128 : 512, TOK = 32, WRB = K / 2, SRB = K / 32, RG = 1;
    __shared__ __align__(16) bf16 xs[TOK][KI];
    __shared__ int sp[TOK];
    // byte -> two bf16 with exponent fields rebased to 0..3 (value = e2m1 * 2^-126), and the per-half "nonzero" unit of the
    // exponent field; a block exponent byte e >= 1 is then applied as lut + (e - 1) * unit (no carry between the halves)
    __shared__ uint32_t lut[256], unit[256];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    {
        const uint32_t lo = e2m1_bf(tid & 15u), hi = e2m1_bf(tid >> 4);
        const uint32_t lz = lo & 0x7FFFu, hz = hi & 0x7FFFu;
        lut[tid] = (lz ? lo - (126u << 7) : lo) | ((hz ? hi - (126u << 7) : hi) << 16);
        unit[tid] = (lz ? 0x80u : 0u) | (hz ? 0x800000u : 0u);
    }
    const int e = ent[3 * blockIdx.y], start = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const ExpTab tb = tab[e];
    const uint8_t* W = ST == 1 ? tb.w1 : tb.w2; const uint8_t* S = ST == 1 ? tb.s1 : tb.s2;
    const int nb = (blockIdx.x * RG * 8 + warp) * 16;      // first output row of this warp in row group 0
    for (int c0 = 0; c0 < cnt; c0 += TOK) {
        __syncthreads();
        if (tid < TOK) sp[tid] = c0 + tid < cnt ? prs[start + c0 + tid] : -1;
        __syncthreads();
        float acc[RG][4][4];
#pragma unroll
        for (int r = 0; r < RG; r++)
#pragma unroll
            for (int c = 0; c < 4; c++) { acc[r][c][0] = acc[r][c][1] = acc[r][c][2] = acc[r][c][3] = 0.f; }
        for (int kb = 0; kb < K; kb += KI) {
            for (int i = tid; i < TOK * (KI / 8); i += 256) {
                const int tok = i / (KI / 8), ch = i % (KI / 8), p = sp[tok];
                uint4 v = make_uint4(0, 0, 0, 0);
                if (p >= 0) v = *reinterpret_cast<const uint4*>(X + (ST == 1 ? (size_t)(p / 10) * 768 : (size_t)p * 4096) + kb + ch * 8);
                *reinterpret_cast<uint4*>(&xs[tok][ch * 8]) = v;
            }
            __syncthreads();
#pragma unroll
            for (int rg = 0; rg < RG; rg++) {
            const int rA = nb + rg * 128 + g, rB = rA + 8;
#pragma unroll
            for (int kk = 0; kk < KI / 32; kk++) {
                const uint4 wa = *reinterpret_cast<const uint4*>(W + (size_t)rA * WRB + (kb + kk * 32) / 2);
                const uint4 wb = *reinterpret_cast<const uint4*>(W + (size_t)rB * WRB + (kb + kk * 32) / 2);
                const int ea = S[(size_t)rA * SRB + kb / 32 + kk], eb = S[(size_t)rB * SRB + kb / 32 + kk];
                const uint32_t wwa[4] = {wa.x, wa.y, wa.z, wa.w}, wwb[4] = {wb.x, wb.y, wb.z, wb.w};
                const uint32_t ma = ea ? 0xFFFFFFFFu : 0u, mb = eb ? 0xFFFFFFFFu : 0u, da = ea - 1, db = eb - 1;
#pragma unroll
                for (int s = 0; s < 2; s++) {
                    const uint32_t ba0 = (wwa[2 * s] >> (8 * t)) & 0xFFu, ba2 = (wwa[2 * s + 1] >> (8 * t)) & 0xFFu;
                    const uint32_t bb1 = (wwb[2 * s] >> (8 * t)) & 0xFFu, bb3 = (wwb[2 * s + 1] >> (8 * t)) & 0xFFu;
                    const uint32_t a0 = (lut[ba0] + da * unit[ba0]) & ma, a2 = (lut[ba2] + da * unit[ba2]) & ma;
                    const uint32_t a1 = (lut[bb1] + db * unit[bb1]) & mb, a3 = (lut[bb3] + db * unit[bb3]) & mb;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (c0 + c * 8 >= cnt) break;
                        const bf16* xr = &xs[c * 8 + g][kk * 32 + s * 16];
                        mma_bf16(acc[rg][c], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(xr + 2 * t), *reinterpret_cast<const uint32_t*>(xr + 8 + 2 * t));
                    }
                }
            }
            }
            __syncthreads();
        }
#pragma unroll
        for (int rg = 0; rg < RG; rg++) {
        const int n0 = nb + rg * 128;
#pragma unroll
        for (int c = 0; c < 4; c++) {
#pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                const int j = c0 + c * 8 + 2 * t + j2;
                if (j >= cnt) continue;
                const size_t p = prs[start + j];
                if (ST == 1) {
                    bf16* a = reinterpret_cast<bf16*>(Y) + p * 4096 + n0 + g;
                    float cl = fmaxf(0.f, 16.0f * tanhf(acc[rg][c][j2] * 0.0625f)); a[0] = F2B(cl * cl);
                    cl = fmaxf(0.f, 16.0f * tanhf(acc[rg][c][2 + j2] * 0.0625f)); a[8] = F2B(cl * cl);
                } else {
                    float* o = reinterpret_cast<float*>(Y) + p * 768 + n0 + g;
                    o[0] = acc[rg][c][j2]; o[8] = acc[rg][c][2 + j2];
                }
            }
        }
        }
    }
}
// grid (32, entries), block 256
extern "C" __global__ void __launch_bounds__(256) nm_xexp1(const ExpTab* tab, const int* ent, const int* prs, const bf16* Z, bf16* A) { PDL_ENTRY nm_xexp_impl<1>(tab, ent, prs, Z, A); }
// grid (1, entries), block 256
extern "C" __global__ void __launch_bounds__(256) nm_xexp2(const ExpTab* tab, const int* ent, const int* prs, const bf16* A, float* O) { PDL_ENTRY nm_xexp_impl<2>(tab, ent, prs, A, O); }

// ---------------------------------------------------------------- FP8 byte copies of the snapped MXFP8 weights (decode path)
// W [n][k] bf16 (rounded here onto the FP8 grid of scales QS [n][k/32], powers of two) -> e4m3 codes [n][k], e8m0 scale bytes [n][k/32].
// grid n, block 256
extern "C" __global__ void nm_enc8(const bf16* __restrict__ W, const float* __restrict__ QS, int k, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int g = threadIdx.x; g < k / 32; g += blockDim.x) {
        const float s = QS[r * (k / 32) + g]; const float inv = s == 0.f ? 0.f : 1.0f / s;
        scales[r * (k / 32) + g] = (uint8_t)((__float_as_uint(s) >> 23) & 0xFFu);
        for (int i = 0; i < 32; i++) {
            const float v = e4m3_snap(B2F(W[r * k + g * 32 + i]) * inv), a = fabsf(v);
            uint32_t c = 0;
            if (a > 0.f) {
                int e; const float mnt = frexpf(a, &e);                      // a = mnt * 2^e, mnt in [0.5, 1)
                if (e - 1 < -6) c = (uint32_t)(a * 512.0f);                    // subnormal: m * 2^-9
                else c = ((uint32_t)(e - 1 + 7) << 3) | (uint32_t)((mnt * 2.0f - 1.0f) * 8.0f);
            }
            codes[r * k + g * 32 + i] = (uint8_t)(c | (v < 0.f ? 0x80u : 0u));
        }
    }
}

// block scales for FP8 weights: QS[r][g] = smallest power of two >= amax(block of 32) / 448.  grid n, block 256
extern "C" __global__ void nm_wscale(const bf16* __restrict__ W, int k, float* __restrict__ QS) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int g = threadIdx.x; g < k / 32; g += blockDim.x) {
        float am = 0.f;
        for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(B2F(W[r * k + g * 32 + i])));
        QS[r * (k / 32) + g] = pow2_ceil(am / 448.0f);
    }
}

// ---------------------------------------------------------------- screened output head
// From approximate logits A [m][n] pick, per row, every token within cut[row] of the row maximum (at most cap; cnt[row] is
// the true count, > cap means overflow) -> ids [m][cap].  grid m, block 1024
extern "C" __global__ void nm_screen(const float* __restrict__ A, int n, const float* __restrict__ cut, int cap, int* __restrict__ ids, int* __restrict__ cnt) { PDL_ENTRY
    __shared__ float wv[32]; __shared__ float mx; __shared__ int nout;
    const float* a = A + (size_t)blockIdx.x * n;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float b = -INFINITY;
    const int n4 = n >> 2;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = a4[i];
        b = fmaxf(b, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) b = fmaxf(b, a[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, o));
    if (lane == 0) wv[w] = b;
    __syncthreads();
    if (w == 0) {
        b = lane < (int)(blockDim.x >> 5) ? wv[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor_sync(0xffffffffu, b, o));
        if (lane == 0) { mx = b - cut[blockIdx.x]; nout = 0; }
    }
    __syncthreads();
    const float thr = mx;
    int* o = ids + (size_t)blockIdx.x * cap;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = a4[i];
        const int base = i << 2;
        if (v.x >= thr) { const int p = atomicAdd(&nout, 1); if (p < cap) o[p] = base; }
        if (v.y >= thr) { const int p = atomicAdd(&nout, 1); if (p < cap) o[p] = base + 1; }
        if (v.z >= thr) { const int p = atomicAdd(&nout, 1); if (p < cap) o[p] = base + 2; }
        if (v.w >= thr) { const int p = atomicAdd(&nout, 1); if (p < cap) o[p] = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < n; i += blockDim.x) if (a[i] >= thr) { const int p = atomicAdd(&nout, 1); if (p < cap) o[p] = i; }
    __syncthreads();
    if (tid == 0) cnt[blockIdx.x] = nout;
}
// exact logits of the screened tokens: L[row][j] = H[row] . W[ids[row][j]] for j < min(cnt[row], cap).
// Grid-stride over j so callers can launch with a fixed grid right after nm_screen with no host sync in between.
extern "C" __global__ void nm_rescore(const bf16* __restrict__ W, const bf16* __restrict__ H, const int* __restrict__ ids, const int* __restrict__ cnt, int cap, float* __restrict__ L) { PDL_ENTRY
    const int row = blockIdx.y, lane = threadIdx.x & 31, lim = min(cnt[row], cap);
    const uint4* h = reinterpret_cast<const uint4*>(H + (size_t)row * 3072);
    for (int j = blockIdx.x * 8 + (threadIdx.x >> 5); j < lim; j += gridDim.x * 8) {
        const uint4* w = reinterpret_cast<const uint4*>(W + (size_t)ids[(size_t)row * cap + j] * 3072);
        float acc = 0.f;
        for (int i = lane; i < 384; i += 32) {
            const uint4 wv = w[i], hv = h[i];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t hh[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                acc = fmaf(__uint_as_float(ww[q] << 16), __uint_as_float(hh[q] << 16), acc);
                acc = fmaf(__uint_as_float(ww[q] & 0xFFFF0000u), __uint_as_float(hh[q] & 0xFFFF0000u), acc);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) L[(size_t)row * cap + j] = acc;
    }
}

// ---------------------------------------------------------------- dense (GEMM) attention for prefill chunks of one sequence
// copy w bf16 values per row from SRC[r][ld] (+off) into the compact DST[r][w].  grid m, block 256
extern "C" __global__ void nm_compact(const bf16* __restrict__ SRC, int ld, int off, int w, bf16* __restrict__ DST) { PDL_ENTRY
    const size_t r = blockIdx.x;
    for (int i = threadIdx.x; i < w; i += blockDim.x) DST[r * w + i] = SRC[r * ld + off + i];
}
// Vt[d][s] = V[s][d] for s < n, 0 for n <= s < npad.  grid npad/64, block 256 (thread = d)
extern "C" __global__ void nm_transpose(const bf16* __restrict__ V, int n, int npad, bf16* __restrict__ Vt) { PDL_ENTRY
    const int d = threadIdx.x;
    for (int j = 0; j < 64; j++) {
        const int s = blockIdx.x * 64 + j;
        Vt[(size_t)d * npad + s] = s < n ? V[(size_t)s * 256 + d] : F2B(0.f);
    }
}
// index scores from the per-head dot products Y [4R][ldy] (row 4r+h): S[r][s] = c * sum_h w[r][h] * relu(Y[4r+h][s]), s < nk[r].
// KW [R][132] bf16 (weights at columns 128..131).  grid (ceil(n/1024), R), block 256
extern "C" __global__ void nm_idx_combine(const float* __restrict__ Y, int ldy, const bf16* __restrict__ KW, const int* __restrict__ nk, float* __restrict__ S, int lds) { PDL_ENTRY
    const int row = blockIdx.y, n = nk[row];
    float w[4];
#pragma unroll
    for (int h = 0; h < 4; h++) w[h] = B2F(KW[(size_t)row * 132 + 128 + h]);
    for (int s = blockIdx.x * 1024 + threadIdx.x; s < min((int)(blockIdx.x + 1) * 1024, n); s += 256) {
        float tot = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) tot += w[h] * fmaxf(Y[(size_t)(4 * row + h) * ldy + s], 0.f);
        S[(size_t)row * lds + s] = tot * 0.044194173824159216f;
    }
}
// selection mask bytes for rows with more than 2048 keys: mask[r][s] = 1 for the selected keys.  grid R, block 1024
extern "C" __global__ void nm_selmask(const int* __restrict__ sel, const int* __restrict__ nk, uint8_t* __restrict__ mask, int npad) { PDL_ENTRY
    const int row = blockIdx.x;
    if (nk[row] <= 2048) return;
    uint8_t* mk = mask + (size_t)row * npad;
    for (int s = threadIdx.x; s < npad; s += blockDim.x) mk[s] = 0;
    __syncthreads();
    for (int j = threadIdx.x; j < 2048; j += blockDim.x) mk[sel[(size_t)row * 2048 + j]] = 1;
}
// masked softmax of attention logits L [16R][npad] (row 16r+h, unscaled q.k): keys s < nk[r] (and selected, when nk > 2048)
// -> probabilities rounded to bf16 in P [16R][npad] (0 elsewhere).  grid 16R, block 1024
extern "C" __global__ void nm_softmax_mask(float* __restrict__ L, const uint8_t* __restrict__ mask, const int* __restrict__ nk, bf16* __restrict__ P, int npad) { PDL_ENTRY
    __shared__ float part[1024]; __shared__ float red[2];
    const int row = blockIdx.x >> 4, n = nk[row];
    const bool sp = n > 2048;
    const uint8_t* mk = mask + (size_t)row * npad;
    float* l = L + (size_t)blockIdx.x * npad; bf16* p = P + (size_t)blockIdx.x * npad;
    float mx = -INFINITY;
    for (int s = threadIdx.x; s < n; s += blockDim.x) if (!sp || mk[s]) mx = fmaxf(mx, l[s] * 0.0625f);
    part[threadIdx.x] = mx; __syncthreads();
    if (threadIdx.x == 0) { float m2 = -INFINITY; for (int i = 0; i < blockDim.x; i++) m2 = fmaxf(m2, part[i]); red[0] = m2; }
    __syncthreads();
    float su = 0.f;
    for (int s = threadIdx.x; s < n; s += blockDim.x) { const float e = (!sp || mk[s]) ? expf(l[s] * 0.0625f - red[0]) : 0.f; l[s] = e; su += e; }
    part[threadIdx.x] = su; __syncthreads();
    if (threadIdx.x == 0) red[1] = serial_sum(part, blockDim.x);
    __syncthreads();
    for (int s = threadIdx.x; s < npad; s += blockDim.x) p[s] = s < n ? F2B(l[s] / red[1]) : F2B(0.f);
}

// ---------------------------------------------------------------- grouped routed experts for decode-sized passes
// Group the P = 10 m (row, k) pairs by expert on the device (graph-friendly): ent[3 j] = (expert, start, cnt), prs = pair ids
// ordered by expert then pair; nexp[0] = number of entries.  grid 1, block 512
extern "C" __global__ void nm_group(const int* __restrict__ ids, int P, int* __restrict__ ent, int* __restrict__ prs, int* __restrict__ nexp) { PDL_ENTRY
    __shared__ int cnt[512], off[512];
    cnt[threadIdx.x] = 0; __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, ne = 0;
        for (int e = 0; e < 512; e++) { off[e] = o; if (cnt[e]) { ent[3 * ne] = e; ent[3 * ne + 1] = o; ent[3 * ne + 2] = cnt[e]; ne++; } o += cnt[e]; }
        for (int p = 0; p < P; p++) prs[off[ids[p]]++] = p;                     // pair order within an expert: ascending
        *nexp = ne;
    }
}
__device__ __forceinline__ void mx4_dec8(uint32_t w, float sc, float* o) {
#pragma unroll
    for (int j = 0; j < 4; j++) { const uint32_t b = (w >> (8 * j)) & 0xFFu; o[2 * j] = e2m1(b & 15u) * sc; o[2 * j + 1] = e2m1(b >> 4) * sc; }
}
// stage 1: A[p][4096] = act(W1_e . z[row p/10]) for the pairs of entry blockIdx.y. 8 lanes per output row (3 x 16 B each),
// 32 rows per block.  grid (128, P), block 256; blocks past nexp exit.
extern "C" __global__ void __launch_bounds__(256) nm_dexp1(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                                            const int* __restrict__ nexp, const bf16* __restrict__ Z, bf16* __restrict__ A) { PDL_ENTRY
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int sub = threadIdx.x & 7, n = blockIdx.x * 32 + (threadIdx.x >> 3);
    const ExpTab t = tab[e];
    const uint4* w = reinterpret_cast<const uint4*>(t.w1 + (size_t)n * 384) + sub * 3;
    const uint8_t* s = t.s1 + (size_t)n * 24 + sub * 3;
    uint4 wq[3]; float sc[3];
#pragma unroll
    for (int i = 0; i < 3; i++) { wq[i] = w[i]; sc[i] = __uint_as_float((uint32_t)s[i] << 23); }
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int cc = min(8, cnt - c0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 3; i++) {
            const uint32_t ww[4] = {wq[i].x, wq[i].y, wq[i].z, wq[i].w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float wf[8]; mx4_dec8(ww[q], sc[i], wf);
                const int col = sub * 96 + i * 32 + q * 8;
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    if (c >= cc) break;
                    const uint4 xv = *reinterpret_cast<const uint4*>(Z + (size_t)(prs[st + c0 + c] / 10) * 768 + col);
                    const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[c] += wf[2 * j] * __uint_as_float(xx[j] << 16);
                        acc[c] += wf[2 * j + 1] * __uint_as_float(xx[j] & 0xFFFF0000u);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c >= cc) break;
            float v = acc[c];
            v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 4);
            if (sub == 0) { const float cl = fmaxf(0.f, 16.0f * tanhf(v * 0.0625f)); A[(size_t)prs[st + c0 + c] * 4096 + n] = F2B(cl * cl); }
        }
    }
}
// stage 2: O[p][768] = W2_e . A[p] for the pairs of entry blockIdx.y. One warp per output row (4 x 16 B per lane),
// 8 rows per block.  grid (96, P), block 256; blocks past nexp exit.
extern "C" __global__ void __launch_bounds__(256) nm_dexp2(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                                            const int* __restrict__ nexp, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
    const ExpTab t = tab[e];
    const uint4* w = reinterpret_cast<const uint4*>(t.w2 + (size_t)n * 2048);
    const uint8_t* s = t.s2 + (size_t)n * 128;
    uint4 wq[4]; float sc[4];
#pragma unroll
    for (int i = 0; i < 4; i++) { wq[i] = w[lane + 32 * i]; sc[i] = __uint_as_float((uint32_t)s[lane + 32 * i] << 23); }      // 16 B = 32 columns = 1 scale group
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int cc = min(8, cnt - c0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const uint32_t ww[4] = {wq[i].x, wq[i].y, wq[i].z, wq[i].w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float wf[8]; mx4_dec8(ww[q], sc[i], wf);
                const int col = (lane + 32 * i) * 32 + q * 8;
#pragma unroll
                for (int c = 0; c < 8; c++) {
                    if (c >= cc) break;
                    const uint4 xv = *reinterpret_cast<const uint4*>(A + (size_t)prs[st + c0 + c] * 4096 + col);
                    const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[c] += wf[2 * j] * __uint_as_float(xx[j] << 16);
                        acc[c] += wf[2 * j + 1] * __uint_as_float(xx[j] & 0xFFFF0000u);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c >= cc) break;
            float v = acc[c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) O[(size_t)prs[st + c0 + c] * 768 + n] = v;
        }
    }
}

// ---------------------------------------------------------------- decode experts v2: more bytes in flight per thread
// One packed MXFP4 byte (low nibble = even column) -> two floats, with the hardware E2M1 conversion.
// FP8-snap 32 bf16 values (4 x uint4) as one block-32 group (scale rule of nm_q8 rule 0), in place
__device__ __forceinline__ void snap32(uint4* xv) {
    uint32_t* u = reinterpret_cast<uint32_t*>(xv);
    float am = 0.f;
#pragma unroll
    for (int q = 0; q < 16; q++) am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[q] << 16)), fabsf(__uint_as_float(u[q] & 0xFFFF0000u))));
    const float s2 = pow2_ceil(am * (1.0f / 448.0f)), inv = s2 == 0.f ? 0.f : 1.0f / s2;
#pragma unroll
    for (int q = 0; q < 16; q++) {
        const float lo = e4m3_snap(__uint_as_float(u[q] << 16) * inv) * s2, hi = e4m3_snap(__uint_as_float(u[q] & 0xFFFF0000u) * inv) * s2;
        u[q] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);      // exact: snapped values fit bf16
    }
}
__device__ __forceinline__ float2 fp4x2f(uint32_t byte) {
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
// 16 packed bytes (32 weights) . 32 bf16 activations (4 x uint4), weights scaled by sc.
// NEMO_DOT_PRESCALE (compile-time, default on): the block scale is a power of two, so it is applied once to the sum
// (bit-identical to scaling each weight, barring under/overflow) instead of once per weight.
__device__ __forceinline__ float dot32(const uint4 w, float sc, const uint4* x) {
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint4 xv = x[q];
        const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const float2 f = fp4x2f((ww[q] >> (8 * b)) & 0xFFu);
#ifdef NEMO_NO_PRESCALE
            acc += f.x * sc * __uint_as_float(xx[b] << 16);
            acc += f.y * sc * __uint_as_float(xx[b] & 0xFFFF0000u);
#else
            acc += f.x * __uint_as_float(xx[b] << 16);
            acc += f.y * __uint_as_float(xx[b] & 0xFFFF0000u);
#endif
        }
    }
#ifdef NEMO_NO_PRESCALE
    return acc;
#else
    return acc * sc;
#endif
}
// weight load that bypasses L1 (weights are read once; keep L1 for the activations)
__device__ __forceinline__ uint4 ldw(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
// stage 1 (768 -> 4096) for the pairs of entry blockIdx.y; block = 128 output rows: thread (sub = tid & 7, rg = tid >> 3)
// owns 3 x 16 B of rows rg + 32 j, j < 4 (12 loads in flight). Output act() rounded to bf16 and, if snap, FP8-snapped per
// group of 32 outputs (each group lies in one block).  grid (32, P), block 256; blocks past nexp exit.
template <int RW>
__device__ __forceinline__ void nm_dx1_impl(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                                          const int* __restrict__ nexp, const bf16* __restrict__ Z, bf16* __restrict__ A, int snap, int snapz) {
    __shared__ float val[RW][4][32];
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int sub = threadIdx.x & 7, rg = threadIdx.x >> 3, n0 = blockIdx.x * 32 * RW;
    const ExpTab t = tab[e];
    uint4 wq[RW][3]; float sc[RW][3];
#pragma unroll
    for (int j = 0; j < RW; j++) {
        const int n = n0 + 32 * j + rg;
        const uint4* w = reinterpret_cast<const uint4*>(t.w1 + (size_t)n * 384) + sub * 3;
#pragma unroll
        for (int i = 0; i < 3; i++) wq[j][i] = ldw(w + i);
    }
#pragma unroll
    for (int j = 0; j < RW; j++) {
        const uint8_t* s_ = t.s1 + (size_t)(n0 + 32 * j + rg) * 24 + sub * 3;
#pragma unroll
        for (int i = 0; i < 3; i++) sc[j][i] = __uint_as_float((uint32_t)s_[i] << 23);
    }
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int cc = min(4, cnt - c0);
        float acc[RW][4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
#pragma unroll
            for (int j = 0; j < RW; j++) acc[j][c] = 0.f;
            if (c >= cc) continue;
            const uint4* x = reinterpret_cast<const uint4*>(Z + (size_t)(prs[st + c0 + c] / 10) * 768 + sub * 96);
#pragma unroll
            for (int i = 0; i < 3; i++) {
                uint4 xv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) xv[q] = x[4 * i + q];
                if (snapz) snap32(xv);
#pragma unroll
                for (int j = 0; j < RW; j++) acc[j][c] += dot32(wq[j][i], sc[j][i], xv);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c >= cc) break;
#pragma unroll
            for (int j = 0; j < RW; j++) {
                float v = acc[j][c];
                v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 4);
                const float cl = fmaxf(0.f, 16.0f * tanhf(v * 0.0625f));
                if (sub == 0) val[j][c][rg] = B2F(F2B(cl * cl));
            }
        }
        __syncthreads();
        // finalize: thread -> (j, c, rg); optional FP8 snap over the 32 outputs of group (j, c)
        for (int idx = threadIdx.x; idx < RW * 4 * 32; idx += blockDim.x) {
            const int j = idx >> 7, c = (idx >> 5) & 3, r = idx & 31;
            if (c >= cc) continue;
            float v = val[j][c][r];
            if (snap) {
                float am = 0.f;
                for (int q = 0; q < 32; q++) am = fmaxf(am, fabsf(val[j][c][q]));
                const float s2 = pow2_ceil(am * (1.0f / 448.0f));
                v = s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2;
            }
            A[(size_t)prs[st + c0 + c] * 4096 + n0 + 32 * j + r] = F2B(v);
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256) nm_dx1(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap, int snapz) { PDL_ENTRY nm_dx1_impl<4>(tab, ent, prs, nexp, Z, A, snap, snapz); }
extern "C" __global__ void __launch_bounds__(256) nm_dx1_r2(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap, int snapz) { PDL_ENTRY nm_dx1_impl<2>(tab, ent, prs, nexp, Z, A, snap, snapz); }
extern "C" __global__ void __launch_bounds__(256) nm_dx1_r1(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap, int snapz) { PDL_ENTRY nm_dx1_impl<1>(tab, ent, prs, nexp, Z, A, snap, snapz); }
// stage 2 (4096 -> 768): warp per 2 output rows, lane owns 16 B at u = lane + 32 i (i < 4) of each (8 loads in flight).
// grid (48, P), block 256; blocks past nexp exit.  O fp32 [pair][768]
extern "C" __global__ void __launch_bounds__(256) nm_dx2(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                                          const int* __restrict__ nexp, const bf16* __restrict__ A, float* __restrict__ O) { PDL_ENTRY
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int lane = threadIdx.x & 31, n0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 2;
    const ExpTab t = tab[e];
    uint4 wq[2][4]; float sc[2][4];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const uint4* w = reinterpret_cast<const uint4*>(t.w2 + (size_t)(n0 + j) * 2048);
#pragma unroll
        for (int i = 0; i < 4; i++) wq[j][i] = ldw(w + lane + 32 * i);
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) sc[j][i] = __uint_as_float((uint32_t)t.s2[(size_t)(n0 + j) * 128 + lane + 32 * i] << 23);
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int cc = min(4, cnt - c0);
        float acc[2][4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[0][c] = acc[1][c] = 0.f;
            if (c >= cc) continue;
            const uint4* x = reinterpret_cast<const uint4*>(A + (size_t)prs[st + c0 + c] * 4096);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint4 xv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) xv[q] = x[(lane + 32 * i) * 4 + q];
                acc[0][c] += dot32(wq[0][i], sc[0][i], xv);
                acc[1][c] += dot32(wq[1][i], sc[1][i], xv);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c >= cc) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float v = acc[j][c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && c < cc) O[(size_t)prs[st + c0 + c] * 768 + n0 + j] = v;
            }
        }
    }
}

// ---------------------------------------------------------------- decode-pass fusions
// Router: one block per row, thread = expert; 10 rounds of block argmax of key = sigmoid(logit) + bias (ties: lower index).
// Weights = sigmoid / sum(sigmoid of the 10, in pick order) * 3.16.  With group != 0 (a one-row pass) it also writes the
// expert grouping that nm_group would (entries by ascending expert, one pair each).  grid m, block 512
__device__ __forceinline__ void route2_body(const float* __restrict__ L, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
                                            int group, int* __restrict__ ent, int* __restrict__ prs, int* __restrict__ nexp,
                                            bf16* __restrict__ Z, int snapz, int8_t* __restrict__ Xq, float* __restrict__ Xs) {
    __shared__ float wk[160], ws[160], su[6]; __shared__ int wi[160]; __shared__ float sv[10]; __shared__ int si[10];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5, m = blockIdx.x;
    if (Xq && e < 192) {
        const uint2 v = reinterpret_cast<const uint2*>(Z + (size_t)m * 768)[e]; const uint32_t u[2] = {v.x, v.y};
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
        reinterpret_cast<uint32_t*>(Xq + (size_t)m * 768)[e] = p;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(~0u, t, o);
        if (lane == 0) { Xs[(size_t)m * 8 + w] = s; su[w] = (float)t * s; }
    } else if (snapz) {          // FP8-snap this row's latent z (768 = 24 groups of 32; warp per group)
        for (int g = w; g < 24; g += 16) {
            bf16* zp = Z + (size_t)m * 768 + g * 32 + lane;
            float v = B2F(*zp), am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float s2 = pow2_ceil(am * (1.0f / 448.0f));
            *zp = F2B(s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2);
        }
    }
    const float sc = sigmoidf(L[(size_t)m * 512 + e]);
    float key = sc + bias[e];
#pragma unroll
    for (int k = 0; k < 10; k++) {
        float v = key; int i = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
        }
        const float win_sc = __shfl_sync(0xffffffffu, sc, i & 31);
        if (lane == 0) { wk[w * 10 + k] = v; wi[w * 10 + k] = i; ws[w * 10 + k] = win_sc; }
        if (e == i) key = -INFINITY;
    }
    __syncthreads();
    if (Xq && e == 0) Xs[(size_t)m * 8 + 6] = ((((su[0] + su[1]) + su[2]) + su[3]) + su[4]) + su[5];
    if (w == 0) {
        float kv[5], sv_l[5]; int iv[5];
#pragma unroll
        for (int q = 0; q < 5; q++) { const int idx = lane * 5 + q; kv[q] = wk[idx]; sv_l[q] = ws[idx]; iv[q] = wi[idx]; }
#pragma unroll
        for (int k = 0; k < 10; k++) {
            float v = kv[0], s0 = sv_l[0]; int i = iv[0], bq = 0;
#pragma unroll
            for (int q = 1; q < 5; q++) if (kv[q] > v || (kv[q] == v && iv[q] < i)) { v = kv[q]; s0 = sv_l[q]; i = iv[q]; bq = q; }
            float gv = v; int gi = i;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, gv, o); const int i2 = __shfl_xor_sync(0xffffffffu, gi, o);
                if (v2 > gv || (v2 == gv && i2 < gi)) { gv = v2; gi = i2; }
            }
            if (i == gi) { kv[bq] = -INFINITY; sv[k] = s0; si[k] = gi; }
        }
        __syncwarp();
        if (lane == 0) {
            float tot = 0.f;
            for (int k = 0; k < 10; k++) tot += sv[k];
            for (int k = 0; k < 10; k++) { ids[(size_t)m * 10 + k] = si[k]; wts[(size_t)m * 10 + k] = sv[k] / tot * 3.16f; }
            if (group) {
                int ord[10];
                for (int k = 0; k < 10; k++) ord[k] = k;
                for (int a = 1; a < 10; a++) { const int x = ord[a]; int b = a - 1; while (b >= 0 && si[ord[b]] > si[x]) { ord[b + 1] = ord[b]; b--; } ord[b + 1] = x; }
                for (int k = 0; k < 10; k++) { ent[3 * k] = si[ord[k]]; ent[3 * k + 1] = k; ent[3 * k + 2] = 1; prs[k] = ord[k]; }
                *nexp = 10;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(512) nm_route2(const float* __restrict__ L, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
                                                             int group, int* __restrict__ ent, int* __restrict__ prs, int* __restrict__ nexp,
                                                             bf16* __restrict__ Z, int snapz) { PDL_ENTRY
    route2_body(L, bias, ids, wts, group, ent, prs, nexp, Z, snapz, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(512) nm_route2_nq(const float* __restrict__ L, const float* __restrict__ bias, int* __restrict__ ids, float* __restrict__ wts,
                                                                int group, int* __restrict__ ent, int* __restrict__ prs, int* __restrict__ nexp,
                                                                bf16* __restrict__ Z, int8_t* __restrict__ Xq, float* __restrict__ Xs) { PDL_ENTRY
    route2_body(L, bias, ids, wts, group, ent, prs, nexp, Z, 0, Xq, Xs);
}
// wide-residual read (as nm_read) that can also FP8-snap its output per 32 features (snap != 0).  grid m, block 256
extern "C" __global__ void nm_read2(const bf16* __restrict__ R, float a0, float a1, float a2, const bf16* __restrict__ W, bf16* __restrict__ Y, int ldy, int snap) { PDL_ENTRY
    __shared__ float part[256]; __shared__ float rs;
    const bf16* r = R + (size_t)blockIdx.x * 9216;
    float mx[12]; float s = 0.f; int c = 0;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x, c++) {
        float v = a0 * B2F(r[i]); v += a1 * B2F(r[3072 + i]); v += a2 * B2F(r[6144 + i]);
        v = B2F(F2B(v)); mx[c] = v; s += v * v;
    }
    part[threadIdx.x] = s; __syncthreads();
    if (threadIdx.x == 0) rs = 1.0f / sqrtf(serial_sum(part, blockDim.x) / 3072.0f + 1e-5f);
    __syncthreads();
    bf16* y = Y + (size_t)blockIdx.x * ldy; c = 0;
    for (int i = threadIdx.x; i < 3072; i += blockDim.x, c++) {
        float v = B2F(F2B(mx[c] * rs * B2F(W[i])));
        if (snap) {           // the 32 lanes of a warp hold 32 consecutive features = one group
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float s2 = pow2_ceil(am * (1.0f / 448.0f));
            v = s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2;
        }
        y[i] = F2B(v);
    }
}
// act (clamped squared ReLU, rounded to bf16) then FP8 snap per 32, in place.  grid m, block 256; n % 256 == 0
extern "C" __global__ void nm_act_q8(bf16* __restrict__ X, int ldx, int n) { PDL_ENTRY
    bf16* x = X + (size_t)blockIdx.x * ldx;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float cl = fmaxf(0.f, 16.0f * tanhf(B2F(x[i]) * 0.0625f));
        float v = B2F(F2B(cl * cl));
        float am = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float s2 = pow2_ceil(am * (1.0f / 448.0f));
        x[i] = F2B(s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2);
    }
}
// expert combine + routed_expert_norm: Y[r] = RMSNorm( bf16( sum_k w[r][k] O[r*10+k] ), W ).  grid m, block 256
extern "C" __global__ void nm_combine_norm(const float* __restrict__ O, const float* __restrict__ wts, const bf16* __restrict__ W, bf16* __restrict__ Y) { PDL_ENTRY
    __shared__ float wpart[32];
    const size_t r = blockIdx.x;
    float v3[3]; float s = 0.f;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const int i = threadIdx.x + 256 * c;
        float v = 0.f;
        for (int k = 0; k < 10; k++) v += wts[r * 10 + k] * O[(r * 10 + k) * 768 + i];
        v = B2F(F2B(v)); v3[c] = v; s += v * v;
    }
    const float rs = 1.0f / sqrtf(block_sum_det(s, wpart) / 768.0f + 1e-5f);
#pragma unroll
    for (int c = 0; c < 3; c++) { const int i = threadIdx.x + 256 * c; Y[r * 768 + i] = F2B(v3[c] * rs * B2F(W[i])); }
}
// FP8 GEMV for K = 768 (latent up projection): warp per 2 contiguous output rows (96 x 16 B = 3 coalesced uint4 loads/lane).
// W u8 [N][768] E4M3 codes, Ws u8 [N][24] E8M0 block-32 scales, X bf16 [M][ldx], Y bf16 [M][ldy]. grid N/16, block 256
__device__ __forceinline__ float dot16_fp8_bf16(uint4 w, uint4 x0, uint4 x1) {
    const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
    const uint32_t xu[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float d = 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wu[q] & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wu[q] >> 16), __NV_E4M3);
        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[2 * q]));
        const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu[2 * q + 1]));
        d = fmaf(wf0.x, xf0.x, d); d = fmaf(wf0.y, xf0.y, d);
        d = fmaf(wf1.x, xf1.x, d); d = fmaf(wf1.y, xf1.y, d);
    }
    return d;
}
extern "C" __global__ void __launch_bounds__(256) nm_gemv768_fp8(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
                                                                 const bf16* __restrict__ X, int ldx, bf16* __restrict__ Y, int ldy, int M) { PDL_ENTRY
    __shared__ __align__(16) uint4 sX[4][96];
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 2;
    const uint4* wb = reinterpret_cast<const uint4*>(W + (size_t)r0 * 768);
    const uint8_t* sb = Ws + (size_t)r0 * 24;
    uint4 wq[3]; float sc[3]; int rl[3], c16[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int u = lane + 32 * i;
        wq[i] = ldw(wb + u);
        rl[i] = u >= 48 ? 1 : 0;
        c16[i] = u >= 48 ? u - 48 : u;
        sc[i] = __uint_as_float((uint32_t)sb[rl[i] * 24 + (c16[i] >> 1)] << 23);
    }
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int cc = min(4, M - m0);
        for (int idx = threadIdx.x; idx < cc * 96; idx += 256) {
            const int c = idx / 96, u = idx % 96;
            sX[c][u] = reinterpret_cast<const uint4*>(X + (size_t)(m0 + c) * ldx)[u];
        }
        __syncthreads();
        float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c >= cc) break;
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const float d = dot16_fp8_bf16(wq[i], sX[c][c16[i] * 2], sX[c][c16[i] * 2 + 1]) * sc[i];
                if (rl[i] == 0) acc[0][c] += d; else acc[1][c] += d;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c >= cc) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float v = acc[j][c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) Y[(size_t)(m0 + c) * ldy + r0 + j] = F2B(v);
            }
        }
        __syncthreads();
    }
}
// bf16 GEMV for K = 768 (latent up projection): warp per 2 output rows, lane owns 3 x 16 B of each row.
// Y bf16 [m][ldy].  grid N/16, block 256; m <= 31
extern "C" __global__ void __launch_bounds__(256) nm_gemv768(const bf16* __restrict__ W, const bf16* __restrict__ X, int ldx, bf16* __restrict__ Y, int ldy, int M) { PDL_ENTRY
    const int lane = threadIdx.x & 31, n0 = blockIdx.x * 16 + (threadIdx.x >> 5) * 2;
    uint4 wq[2][3];
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int i = 0; i < 3; i++) wq[j][i] = reinterpret_cast<const uint4*>(W + (size_t)(n0 + j) * 768)[lane + 32 * i];
    for (int m0 = 0; m0 < M; m0 += 4) {
        float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (m0 + c >= M) break;
            const uint4* x = reinterpret_cast<const uint4*>(X + (size_t)(m0 + c) * ldx);
#pragma unroll
            for (int i = 0; i < 3; i++) {
                const uint4 xv = x[lane + 32 * i];
                const uint32_t xx[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const uint32_t ww[4] = {wq[j][i].x, wq[j][i].y, wq[j][i].z, wq[j][i].w};
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        acc[j][c] += __uint_as_float(ww[q] << 16) * __uint_as_float(xx[q] << 16);
                        acc[j][c] += __uint_as_float(ww[q] & 0xFFFF0000u) * __uint_as_float(xx[q] & 0xFFFF0000u);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (m0 + c >= M) break;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                float v = acc[j][c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && m0 + c < M) Y[(size_t)(m0 + c) * ldy + n0 + j] = F2B(v);
            }
        }
    }
}

// residual write (as nm_write) fused with up to two following stream reads (as nm_read / nm_read2) of the new state.
struct RdDesc { const bf16* W; bf16* Y; float a0, a1, a2; int snap; };
extern "C" __global__ void __launch_bounds__(1024) nm_write_read(bf16* __restrict__ R, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ U2, int ldu2,
                                         float w0, float w1, float w2, float r0, float r1, float r2, int nrd, RdDesc d0, RdDesc d1) { PDL_ENTRY
    // block of 1024 threads per row: thread owns elements tid + 1024 c (c < 3)
    __shared__ float wpart[32];
    bf16* r = R + (size_t)blockIdx.x * 9216;
    const bf16* u = U + (size_t)blockIdx.x * ldu;
    const bf16* u2 = U2 ? U2 + (size_t)blockIdx.x * ldu2 : nullptr;
    float n0[3], n1[3], n2[3];
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const int i = threadIdx.x + 1024 * c;
        float v = B2F(u[i]); if (u2) v += B2F(u2[i]);
        const bf16 x0 = F2B(v * w0 + B2F(r[i]) * r0), x1 = F2B(v * w1 + B2F(r[3072 + i]) * r1), x2 = F2B(v * w2 + B2F(r[6144 + i]) * r2);
        r[i] = x0; r[3072 + i] = x1; r[6144 + i] = x2;
        n0[c] = B2F(x0); n1[c] = B2F(x1); n2[c] = B2F(x2);
    }
    for (int k = 0; k < nrd; k++) {
        const RdDesc d = k ? d1 : d0;
        float mx[3]; float sq = 0.f;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            float v = d.a0 * n0[c]; v += d.a1 * n1[c]; v += d.a2 * n2[c];
            v = B2F(F2B(v)); mx[c] = v; sq += v * v;
        }
        const float rs = 1.0f / sqrtf(block_sum_det(sq, wpart) / 3072.0f + 1e-5f);
        bf16* y = d.Y + (size_t)blockIdx.x * 3072;
#pragma unroll
        for (int c = 0; c < 3; c++) {
            const int i = threadIdx.x + 1024 * c;
            float v = B2F(F2B(mx[c] * rs * B2F(d.W[i])));
            if (d.snap) {
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float s2 = pow2_ceil(am * (1.0f / 448.0f));
                v = s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2;
            }
            y[i] = F2B(v);
        }
    }
}
// stage 1 variant: L lanes per output row, each owning 24/L x 16 B (more bytes in flight per thread), 256/L rows per block.
// Same math and rounding as nm_dx1.  grid (4096 * L / 256, P), block 256
template <int L>
__device__ __forceinline__ void nm_dx1b_impl(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                             const int* __restrict__ nexp, const bf16* __restrict__ Z, bf16* __restrict__ A, int snap) {
    constexpr int U = 24 / L, NR = 256 / L;
    __shared__ float val[4][NR];
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int sub = threadIdx.x % L, rg = threadIdx.x / L, n = blockIdx.x * NR + rg;
    const ExpTab t = tab[e];
    uint4 wq[U]; float sc[U];
    const uint4* w = reinterpret_cast<const uint4*>(t.w1 + (size_t)n * 384) + sub * U;
#pragma unroll
    for (int i = 0; i < U; i++) wq[i] = w[i];
#pragma unroll
    for (int i = 0; i < U; i++) sc[i] = __uint_as_float((uint32_t)t.s1[(size_t)n * 24 + sub * U + i] << 23);
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int cc = min(4, cnt - c0);
        float acc[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[c] = 0.f;
            if (c >= cc) continue;
            const uint4* x = reinterpret_cast<const uint4*>(Z + (size_t)(prs[st + c0 + c] / 10) * 768 + sub * U * 32);
#pragma unroll
            for (int i = 0; i < U; i++) {
                uint4 xv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) xv[q] = x[4 * i + q];
                acc[c] += dot32(wq[i], sc[i], xv);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float v = acc[c];
#pragma unroll
            for (int o = 1; o < L; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            const float cl = fmaxf(0.f, 16.0f * tanhf(v * 0.0625f));
            if (sub == 0) val[c][rg] = B2F(F2B(cl * cl));
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < 4 * NR; idx += blockDim.x) {
            const int c = idx / NR, r = idx % NR;
            if (c >= cc) continue;
            float v = val[c][r];
            if (snap) {
                const int g0 = r & ~31;
                float am = 0.f;
                for (int q = 0; q < 32; q++) am = fmaxf(am, fabsf(val[c][g0 + q]));
                const float s2 = pow2_ceil(am * (1.0f / 448.0f));
                v = s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2;
            }
            A[(size_t)prs[st + c0 + c] * 4096 + blockIdx.x * NR + r] = F2B(v);
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256) nm_dx1_l4(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap) { PDL_ENTRY nm_dx1b_impl<4>(tab, ent, prs, nexp, Z, A, snap); }
extern "C" __global__ void __launch_bounds__(256) nm_dx1_l2(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap) { PDL_ENTRY nm_dx1b_impl<2>(tab, ent, prs, nexp, Z, A, snap); }
// stage 1, coalesced: warp w of the block owns 4 consecutive output rows (4 x 384 B = 96 x 16 B, contiguous); lane l loads
// pieces u = l + 32 i (i < 3), i.e. one contiguous 512 B run per load instruction. A block = 32 rows = one FP8 snap group.
// grid (128, P), block 256; blocks past nexp exit.
template <int RPW>
__device__ __forceinline__ void nm_dx1c_impl(const ExpTab* __restrict__ tab, const int* __restrict__ ent, const int* __restrict__ prs,
                                                           const int* __restrict__ nexp, const bf16* __restrict__ Z, bf16* __restrict__ A, int snap) {
    constexpr int NL = 3 * RPW / 4, NR = 8 * RPW;      // loads per lane, rows per block
    __shared__ float val[4][NR];
    __shared__ uint4 sZ[4][96];                         // cached Z rows for up to 4 pairs (6 KB)
    if ((int)blockIdx.y >= *nexp) return;
    const int e = ent[3 * blockIdx.y], st = ent[3 * blockIdx.y + 1], cnt = ent[3 * blockIdx.y + 2];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, n0 = blockIdx.x * NR, r0 = n0 + RPW * w;
    const ExpTab t = tab[e];
    const uint4* wb = reinterpret_cast<const uint4*>(t.w1 + (size_t)r0 * 384);
    const uint8_t* sb = t.s1 + (size_t)r0 * 24;
    uint4 wq[NL]; float sc[NL]; int rr[NL], cc_[NL];
#pragma unroll
    for (int i = 0; i < NL; i++) { const int u = lane + 32 * i; wq[i] = ldw(wb + u); rr[i] = u / 24; cc_[i] = u % 24; }
#pragma unroll
    for (int i = 0; i < NL; i++) sc[i] = __uint_as_float((uint32_t)sb[lane + 32 * i] << 23);
    for (int c0 = 0; c0 < cnt; c0 += 4) {
        const int cc = min(4, cnt - c0);
        // Load Z rows cooperatively into shared memory (coalesced 16B loads)
        for (int idx = threadIdx.x; idx < cc * 96; idx += blockDim.x) {
            const int c = idx / 96, u = idx % 96;
            sZ[c][u] = reinterpret_cast<const uint4*>(Z + (size_t)(prs[st + c0 + c] / 10) * 768)[u];
        }
        __syncthreads();
        float acc[4][RPW];
#pragma unroll
        for (int c = 0; c < 4; c++) {
#pragma unroll
            for (int r = 0; r < RPW; r++) acc[c][r] = 0.f;
            if (c >= cc) continue;
            const uint4* x = sZ[c];
#pragma unroll
            for (int i = 0; i < NL; i++) {
                uint4 xv[4];
#pragma unroll
                for (int q = 0; q < 4; q++) xv[q] = x[cc_[i] * 4 + q];
                const float d = dot32(wq[i], sc[i], xv);
#pragma unroll
                for (int r = 0; r < RPW; r++) if (rr[i] == r) acc[c][r] += d;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c >= cc) break;
#pragma unroll
            for (int r = 0; r < RPW; r++) {
                float v = acc[c][r];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0) {
                    const float cl = fmaxf(0.f, 16.0f * tanhf(v * 0.0625f));
                    val[c][RPW * w + r] = B2F(F2B(cl * cl));
                }
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < 4 * NR; idx += blockDim.x) {
            const int c = idx / NR, r = idx % NR;
            if (c < cc) {
                float v = val[c][r];
                if (snap) {
                    float am = fabsf(v);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float s2 = pow2_ceil(am * (1.0f / 448.0f));
                    v = s2 == 0.f ? 0.f : e4m3_snap(v * (1.0f / s2)) * s2;
                }
                A[(size_t)prs[st + c0 + c] * 4096 + n0 + r] = F2B(v);
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(256) nm_dx1c(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap) { PDL_ENTRY nm_dx1c_impl<4>(tab, ent, prs, nexp, Z, A, snap); }
extern "C" __global__ void __launch_bounds__(256) nm_dx1c8(const ExpTab* tab, const int* ent, const int* prs, const int* nexp, const bf16* Z, bf16* A, int snap) { PDL_ENTRY nm_dx1c_impl<8>(tab, ent, prs, nexp, Z, A, snap); }
// parallel nm_group: same output (entries by ascending expert, pairs ascending within an expert).  grid 1, block 512, P <= 2048
extern "C" __global__ void __launch_bounds__(512) nm_group2(const int* __restrict__ ids, int P, int* __restrict__ ent, int* __restrict__ prs, int* __restrict__ nexp) { PDL_ENTRY
    __shared__ int cnt[512], off[512], eidx[512], sid[2048]; __shared__ int wsum[2][16];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    cnt[e] = 0;
    for (int p = e; p < P; p += 512) sid[p] = ids[p];
    __syncthreads();
    for (int p = e; p < P; p += 512) atomicAdd(&cnt[sid[p]], 1);
    __syncthreads();
    // exclusive scans over experts: pair offsets and entry index
    int c = cnt[e], f = c > 0, sc = c, sf = f;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, sf, d); if (lane >= d) { sc += a; sf += b; } }
    if (lane == 31) { wsum[0][w] = sc; wsum[1][w] = sf; }
    __syncthreads();
    int pc = 0, pf = 0;
    for (int q = 0; q < w; q++) { pc += wsum[0][q]; pf += wsum[1][q]; }
    off[e] = pc + sc - c; eidx[e] = pf + sf - f;
    if (f) { ent[3 * eidx[e]] = e; ent[3 * eidx[e] + 1] = off[e]; ent[3 * eidx[e] + 2] = c; }
    if (e == 511) *nexp = pf + sf;
    __syncthreads();
    for (int p = e; p < P; p += 512) {
        const int x = sid[p]; int rank = 0;
        for (int q = 0; q < p; q++) rank += sid[q] == x;
        prs[off[x] + rank] = p;
    }
}
// NVFP4 -> bf16 in place (the 4-bit trunk's BF16 copy, for large passes): codes [rows][K/2] (low nibble first), E4M3 scales
// [rows][K/16], power-of-two global g, so every value is exact in bf16 and equals what the FP4 GEMV computes. grid rows, block 256
__device__ __forceinline__ float e4m3_to_f(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float v = e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8u + m), (int)e - 10);
    return (b & 0x80u) ? -v : v;
}
extern "C" __global__ void nm_deq4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, float g, bf16* __restrict__ W, int K) {
    const float mags[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const int r = blockIdx.x;
    for (int grp = threadIdx.x; grp < K / 16; grp += blockDim.x) {
        const uint2 c = reinterpret_cast<const uint2*>(codes + (size_t)r * (K / 2) + grp * 8)[0];
        const float step = e4m3_to_f(scales[(size_t)r * (K / 16) + grp]) * g;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const uint32_t nb = ((i < 8 ? c.x >> (4 * i) : c.y >> (4 * (i - 8)))) & 15u;
            const float v = mags[nb & 7u] * step;
            W[(size_t)r * K + grp * 16 + i] = F2B((nb & 8u) ? -v : v);
        }
    }
}
// GPTQ calibration: H[k][k] += X^T X over m rows of bf16 X (leading dim ldx); upper 64x64 tiles only. grid (k/64, k/64), block 256
extern "C" __global__ void __launch_bounds__(256) nm_syrk(const bf16* __restrict__ X, int ldx, int k, int m, float* __restrict__ H) {
    const int bi = blockIdx.y, bj = blockIdx.x;
    if (bj < bi) return;
    __shared__ float xa[16][64], xb[16][64];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    float acc[4][4] = {};
    for (int r0 = 0; r0 < m; r0 += 16) {
        for (int idx = threadIdx.x; idx < 16 * 64; idx += 256) {
            const int rr = idx >> 6, cc = idx & 63, r = r0 + rr;
            xa[rr][cc] = r < m ? B2F(X[(size_t)r * ldx + bi * 64 + cc]) : 0.f;
            xb[rr][cc] = r < m ? B2F(X[(size_t)r * ldx + bj * 64 + cc]) : 0.f;
        }
        __syncthreads();
#pragma unroll 4
        for (int rr = 0; rr < 16; rr++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { a[i] = xa[rr][ty * 4 + i]; b[i] = xb[rr][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) H[(size_t)(bi * 64 + ty * 4 + i) * k + bj * 64 + tx * 4 + j] += acc[i][j];
}

// ---------------------------------------------------------------- activation-sparse column-major routed expert stage 2
// In-place load-time transpose of expert w2 [768][2048] -> w2_T [4096][384] and s2 [768][128] -> s2_T [128][768].
// Exact same MXFP4 nibbles and E8M0 scales (zero re-quantization, zero extra persistent RAM).
// w2_T[k][c]: low nibble = (row 2c, col k), high nibble = (row 2c+1, col k).
// grid (128, ne), block 256
extern "C" __global__ void nm_tr_w2_to_tmp(const ExpTab* __restrict__ tab, int e0, uint8_t* __restrict__ tmp_w, uint8_t* __restrict__ tmp_s) {
    const int b = blockIdx.x, ei = blockIdx.y;
    const ExpTab t = tab[e0 + ei];
    uint8_t* dw = tmp_w + (size_t)ei * 1572864;
    uint8_t* ds = tmp_s + (size_t)ei * 98304;
    for (int c = threadIdx.x; c < 384; c += blockDim.x) {
        const uint4 r0 = reinterpret_cast<const uint4*>(t.w2 + (size_t)(2 * c) * 2048 + b * 16)[0];
        const uint4 r1 = reinterpret_cast<const uint4*>(t.w2 + (size_t)(2 * c + 1) * 2048 + b * 16)[0];
        const uint32_t u0[4] = {r0.x, r0.y, r0.z, r0.w};
        const uint32_t u1[4] = {r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int w = 0; w < 4; w++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint32_t b0 = (u0[w] >> (8 * j)) & 0xFFu;
                const uint32_t b1 = (u1[w] >> (8 * j)) & 0xFFu;
                const int k0 = b * 32 + (w * 4 + j) * 2;
                dw[(size_t)k0 * 384 + c] = (uint8_t)((b0 & 0xFu) | ((b1 & 0xFu) << 4));
                dw[(size_t)(k0 + 1) * 384 + c] = (uint8_t)((b0 >> 4) | ((b1 >> 4) << 4));
            }
        }
        ds[(size_t)b * 768 + 2 * c] = t.s2[(size_t)(2 * c) * 128 + b];
        ds[(size_t)b * 768 + 2 * c + 1] = t.s2[(size_t)(2 * c + 1) * 128 + b];
    }
}
// Copy transposed tmp_w/tmp_s back into tab[e0+ei].w2/s2 in place. grid (128, ne), block 256
extern "C" __global__ void nm_tr_w2_copyback(const ExpTab* __restrict__ tab, int e0, const uint8_t* __restrict__ tmp_w, const uint8_t* __restrict__ tmp_s) {
    const int b = blockIdx.x, ei = blockIdx.y;
    const ExpTab t = tab[e0 + ei];
    const uint4* sw = reinterpret_cast<const uint4*>(tmp_w + (size_t)ei * 1572864 + (size_t)b * 32 * 384);
    uint4* dw = reinterpret_cast<uint4*>(const_cast<uint8_t*>(t.w2) + (size_t)b * 32 * 384);
    for (int i = threadIdx.x; i < 32 * 24; i += blockDim.x) dw[i] = sw[i];
    const uint4* ss = reinterpret_cast<const uint4*>(tmp_s + (size_t)ei * 98304 + (size_t)b * 768);
    uint4* ds = reinterpret_cast<uint4*>(const_cast<uint8_t*>(t.s2) + (size_t)b * 768);
    for (int i = threadIdx.x; i < 48; i += blockDim.x) ds[i] = ss[i];
}
__device__ __forceinline__ uint2 ldw_u2(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}
// Activation-sparse stage 2 (4096 -> 768) over column-major w2_T [4096][384] and s2_T [128][768].
// Exploits ~88-95% exact ReLU^2 zero sparsity in A[pid][0..4095]: skips zero columns completely (100% exact & deterministic).
// Per-pair grid (GX, P) with pid = prs[blockIdx.y] (sorted by expert for L2 locality) eliminates cnt>1 straggler imbalance.
// GX=2: grid (2, P), block 192 (8 groups x 24 threads, 384 rows/CTA, 192B coalesced column loads) for m >= 2.
// GX=4: grid (4, P), block 96  (8 groups x 12 threads, 192 rows/CTA, 96B coalesced column loads, 40 CTAs) for m == 1.
// Both use NG=8 with identical b = grp, grp+8, ... assignment and g = 0..7 reduction order -> bit-identical across all m.
template<int GX>
__device__ __forceinline__ void nm_dx2_sp_impl(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs,
                                               const bf16* __restrict__ A, float* __restrict__ O) {
    constexpr int NR = 768 / GX;                  // 384 (GX=2) or 192 (GX=4)
    constexpr int NC = 48 / GX;                   // 24 (GX=2) or 12 (GX=4)
    constexpr int NG = 8;
    constexpr int NTHR = NG * NC;                 // 192 (GX=2) or 96 (GX=4)
    constexpr int NW = NTHR / 32;                 // 6 (GX=2) or 3 (GX=4)
    __shared__ uint32_t bmask[128];
    __shared__ float s_red[NG][NR];
    const int pid = prs[blockIdx.y];
    const int e = ids[pid];
    const int tid = threadIdx.x, grp = tid / NC, col = tid % NC;
    const int warp = tid >> 5, lane = tid & 31;
    const int n0 = blockIdx.x * NR;
    const int col_g = blockIdx.x * NC + col;      // 0..47 (each = 16 output rows = 8B w, 16B s)
    const ExpTab t = tab[e];
    const uint2* w_e = reinterpret_cast<const uint2*>(t.w2);
    const uint4* s_e = reinterpret_cast<const uint4*>(t.s2);
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A) + (size_t)pid * 4096;

    // Cooperative scan of A[pid][0..4095] across NW warps
    for (int b = warp; b < 128; b += NW) {
        const bool nz = (ap[b * 32 + lane] & 0x7FFFu) != 0;
        const uint32_t m = __ballot_sync(0xffffffffu, nz);
        if (lane == 0) bmask[b] = m;
    }
    __syncthreads();
    float acc[16] = {};
    // Fixed deterministic block assignment: group grp owns blocks grp, grp+8, ..., grp+120
    for (int b = grp; b < 128; b += NG) {
        uint32_t mask = bmask[b];
        if (!mask) continue;
        const uint4 sv = ldw(s_e + (size_t)b * 48 + col_g);
        float blk[16] = {};
        while (mask) {
            const int t0 = __ffs(mask) - 1; mask &= mask - 1;
            const int k0 = b * 32 + t0;
            const float av0 = __uint_as_float((uint32_t)ap[k0] << 16);
            const uint2 wv0 = ldw_u2(w_e + (size_t)k0 * 48 + col_g);
            if (mask) {
                const int t1 = __ffs(mask) - 1; mask &= mask - 1;
                const int k1 = b * 32 + t1;
                const float av1 = __uint_as_float((uint32_t)ap[k1] << 16);
                const uint2 wv1 = ldw_u2(w_e + (size_t)k1 * 48 + col_g);
                const uint32_t u0[2] = {wv0.x, wv0.y}, u1[2] = {wv1.x, wv1.y};
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const uint32_t ww0 = u0[q], ww1 = u1[q];
                    const float2 f0 = fp4x2f(ww0 & 0xFFu), f1 = fp4x2f((ww0 >> 8) & 0xFFu);
                    const float2 f2 = fp4x2f((ww0 >> 16) & 0xFFu), f3 = fp4x2f(ww0 >> 24);
                    blk[q*8+0] = fmaf(f0.x, av0, blk[q*8+0]); blk[q*8+1] = fmaf(f0.y, av0, blk[q*8+1]);
                    blk[q*8+2] = fmaf(f1.x, av0, blk[q*8+2]); blk[q*8+3] = fmaf(f1.y, av0, blk[q*8+3]);
                    blk[q*8+4] = fmaf(f2.x, av0, blk[q*8+4]); blk[q*8+5] = fmaf(f2.y, av0, blk[q*8+5]);
                    blk[q*8+6] = fmaf(f3.x, av0, blk[q*8+6]); blk[q*8+7] = fmaf(f3.y, av0, blk[q*8+7]);
                    const float2 g0 = fp4x2f(ww1 & 0xFFu), g1 = fp4x2f((ww1 >> 8) & 0xFFu);
                    const float2 g2 = fp4x2f((ww1 >> 16) & 0xFFu), g3 = fp4x2f(ww1 >> 24);
                    blk[q*8+0] = fmaf(g0.x, av1, blk[q*8+0]); blk[q*8+1] = fmaf(g0.y, av1, blk[q*8+1]);
                    blk[q*8+2] = fmaf(g1.x, av1, blk[q*8+2]); blk[q*8+3] = fmaf(g1.y, av1, blk[q*8+3]);
                    blk[q*8+4] = fmaf(g2.x, av1, blk[q*8+4]); blk[q*8+5] = fmaf(g2.y, av1, blk[q*8+5]);
                    blk[q*8+6] = fmaf(g3.x, av1, blk[q*8+6]); blk[q*8+7] = fmaf(g3.y, av1, blk[q*8+7]);
                }
            } else {
                const uint32_t u0[2] = {wv0.x, wv0.y};
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const uint32_t ww0 = u0[q];
                    const float2 f0 = fp4x2f(ww0 & 0xFFu), f1 = fp4x2f((ww0 >> 8) & 0xFFu);
                    const float2 f2 = fp4x2f((ww0 >> 16) & 0xFFu), f3 = fp4x2f(ww0 >> 24);
                    blk[q*8+0] = fmaf(f0.x, av0, blk[q*8+0]); blk[q*8+1] = fmaf(f0.y, av0, blk[q*8+1]);
                    blk[q*8+2] = fmaf(f1.x, av0, blk[q*8+2]); blk[q*8+3] = fmaf(f1.y, av0, blk[q*8+3]);
                    blk[q*8+4] = fmaf(f2.x, av0, blk[q*8+4]); blk[q*8+5] = fmaf(f2.y, av0, blk[q*8+5]);
                    blk[q*8+6] = fmaf(f3.x, av0, blk[q*8+6]); blk[q*8+7] = fmaf(f3.y, av0, blk[q*8+7]);
                }
            }
        }
        const uint32_t su[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const uint32_t s_lo = su[2 * q], s_hi = su[2 * q + 1];
            acc[q*8+0] = fmaf(blk[q*8+0], __uint_as_float((s_lo & 0xFFu) << 23), acc[q*8+0]);
            acc[q*8+1] = fmaf(blk[q*8+1], __uint_as_float(((s_lo >> 8) & 0xFFu) << 23), acc[q*8+1]);
            acc[q*8+2] = fmaf(blk[q*8+2], __uint_as_float(((s_lo >> 16) & 0xFFu) << 23), acc[q*8+2]);
            acc[q*8+3] = fmaf(blk[q*8+3], __uint_as_float((s_lo >> 24) << 23), acc[q*8+3]);
            acc[q*8+4] = fmaf(blk[q*8+4], __uint_as_float((s_hi & 0xFFu) << 23), acc[q*8+4]);
            acc[q*8+5] = fmaf(blk[q*8+5], __uint_as_float(((s_hi >> 8) & 0xFFu) << 23), acc[q*8+5]);
            acc[q*8+6] = fmaf(blk[q*8+6], __uint_as_float(((s_hi >> 16) & 0xFFu) << 23), acc[q*8+6]);
            acc[q*8+7] = fmaf(blk[q*8+7], __uint_as_float((s_hi >> 24) << 23), acc[q*8+7]);
        }
    }
#pragma unroll
    for (int i = 0; i < 16; i++) s_red[grp][col * 16 + i] = acc[i];
    __syncthreads();
    for (int n = tid; n < NR; n += NTHR) {
        float sum = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) sum += s_red[g][n];
        O[(size_t)pid * 768 + n0 + n] = sum;
    }
}
extern "C" __global__ void __launch_bounds__(192) nm_dx2_sp(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs,
                                                            const bf16* __restrict__ A, float* __restrict__ O) {
    PDL_ENTRY
    nm_dx2_sp_impl<2>(tab, ids, prs, A, O);
}
extern "C" __global__ void __launch_bounds__(96) nm_dx2_sp4(const ExpTab* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ prs,
                                                            const bf16* __restrict__ A, float* __restrict__ O) {
    PDL_ENTRY
    nm_dx2_sp_impl<4>(tab, ids, prs, A, O);
}

// ---------------------------------------------------------------- Lossless branching tree verification kernels
// Tree conv4 + SiLU + per-node tail snapshot. tpar[row] = local parent index (-1 = slot tail, 0..t-1 = parent node).
// Leaves live slot tail untouched; commit_tree copies the accepted node's snapshot into slot.tails.
// grid (66, G), block 256. Bit-identical to nm_gdp_conv_fused on every path.
extern "C" __global__ void nm_gdp_conv_tree(const bf16* __restrict__ U, int ldu, const int* __restrict__ gfirst, const int* __restrict__ gcnt,
                                            const int* __restrict__ tpar, const uint64_t* __restrict__ tails, const uint64_t* __restrict__ snapt,
                                            const bf16* __restrict__ Wq, const bf16* __restrict__ Wk, const bf16* __restrict__ Wv, bf16* __restrict__ Yc) { PDL_ENTRY
    const int c = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y;
    if (c >= 16896) return;
    const bf16* wf = c < 3072 ? Wq + (size_t)c * 4 : c < 12288 ? Wk + (size_t)(c - 3072) * 4 : Wv + (size_t)(c - 12288) * 4;
    const float w0 = B2F(wf[0]), w1 = B2F(wf[1]), w2 = B2F(wf[2]), w3 = B2F(wf[3]);
    const int r0 = gfirst[g], cnt = gcnt[g];
    const bf16* root_tail = reinterpret_cast<const bf16*>(tails[r0]);
    bf16 b0 = root_tail[c], b1 = root_tail[16896 + c], b2 = root_tail[2 * 16896 + c];
    int cur = -1;
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t, p = tpar[row];
        if (p != cur) {
            const bf16* src = p < 0 ? root_tail : reinterpret_cast<const bf16*>(snapt[r0 + p]);
            b0 = src[c]; b1 = src[16896 + c]; b2 = src[2 * 16896 + c];
        }
        const bf16 b3 = U[(size_t)row * ldu + c];
        const float acc = B2F(b0) * w0 + B2F(b1) * w1 + B2F(b2) * w2 + B2F(b3) * w3;
        Yc[(size_t)row * 16896 + c] = F2B(siluf(acc));
        b0 = b1; b1 = b2; b2 = b3;
        bf16* d = reinterpret_cast<bf16*>(snapt[row]);
        d[c] = b0; d[16896 + c] = b1; d[2 * 16896 + c] = b2;
        cur = t;
    }
}

// Tree GDP delta-product recurrence (cnt <= 16). Reloads state S only at branch points (p != cur); leaves live gstate untouched.
// grid (24, G), block 512. Bit-identical to nm_gdp_rec9 on every root-to-node path.
extern "C" __global__ void __launch_bounds__(512) nm_gdp_rec_tree(const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const int* __restrict__ tpar,
                                      const uint64_t* __restrict__ gstate, const uint64_t* __restrict__ snap, bf16* __restrict__ Nn) { PDL_ENTRY
    __shared__ float yb[16][64]; __shared__ float rs[16];
    const int h = blockIdx.x, g = blockIdx.y, v = threadIdx.x >> 3, cg = threadIdx.x & 7;
    const size_t soff = (size_t)h * 8192 + v * 128 + cg * 16;
    const float4* Sroot = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gstate[g]) + soff);
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 f = Sroot[i];
        s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w;
    }
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    int cur = -1;
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t, p = tpar[row];
        if (p != cur) {
            const float4* src = p < 0 ? Sroot : reinterpret_cast<const float4*>(reinterpret_cast<const float*>(snap[r0 + p]) + soff);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 f = src[i];
                s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w;
            }
        }
        const bf16* y = Yc + (size_t)row * 16896;
        const bf16* kp = y + 3072 + h * 384 + cg * 16; const bf16* vp = y + 12288 + h * 192; const bf16* qp = y + h * 128 + cg * 16;
        const bf16* ab = AB + (size_t)row * 96;
        float k[3][16], q[16], vv[3], bb[3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            ld_bf16_16(kp + j * 128, k[j]);
            vv[j] = B2F(vp[j * 64 + v]); bb[j] = B2F(ab[24 + h * 3 + j]);
        }
        ld_bf16_16(qp, q);
        const float a_ = B2F(ab[h]), g_ = B2F(U[(size_t)row * ldu + 16896 + h * 64 + v]);
        const float z = a_ + db;
        const float alpha = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float nk = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) nk += k[j][i] * k[j][i];
            const float rk = 1.0f / sqrtf(red8(nk) + 1e-6f);
            float pr = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { k[j][i] *= rk; if (j == 0) s[i] *= alpha; pr += s[i] * k[j][i]; }
            const float cf = sigmoidf(bb[j]) * (vv[j] - red8(pr));
#pragma unroll
            for (int i = 0; i < 16; i++) s[i] += cf * k[j][i];
        }
        float nq = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) nq += q[i] * q[i];
        const float rq = 1.0f / sqrtf(red8(nq) + 1e-6f);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o += s[i] * (q[i] * rq);
        o = B2F(F2B(red8(o) * 0.08838834764831845f));
        const float yy = o * siluf(g_);
        if (cg == 0) yb[t][v] = yy;
        float4* d4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(snap[row]) + soff);
#pragma unroll
        for (int i = 0; i < 4; i++) d4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
        cur = t;
    }
    __syncthreads();
    if (threadIdx.x < cnt) {
        float sq = 0.f;
        for (int q = 0; q < 64; q++) sq += __fmul_rn(yb[threadIdx.x][q], yb[threadIdx.x][q]);
        rs[threadIdx.x] = 1.0f / sqrtf(sq / 64.0f + 1e-5f);
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < cnt * 64; idx += blockDim.x) {
        const int tt = idx >> 6, vq = idx & 63;
        Nn[(size_t)(r0 + tt) * 1536 + h * 64 + vq] = F2B(yb[tt][vq] * rs[tt] * B2F(onw[h * 64 + vq]));
    }
}

// Tree-masked multi-query attention: identical to nm_attn except keys kpos >= tbase[row] are masked unless (tmask[row] >> (kpos - tbase[row])) & 1.
// The keys of the row's own branch are numbered without gaps (s: place in the text, at[]: place in the cache), so every sum is grouped exactly as in nm_attn
// and the result has the same bits as a pass over plain text.
// grid (16, m), block 256.
extern "C" __global__ void __launch_bounds__(1024) nm_attn_tree(const bf16* __restrict__ Q, int ldq, const uint64_t* __restrict__ kc, const uint64_t* __restrict__ vc,
                                        const int* __restrict__ nk, const int* __restrict__ sel, const int* __restrict__ tbase,
                                        const uint32_t* __restrict__ tmask, bf16* __restrict__ O) { PDL_ENTRY attn4(Q, ldq, kc, vc, nk, sel, tbase, tmask, O); }

// Tree-masked sparse indexer score: identical to nm_idx_score, setting masked tree positions >= tbase[row] to -INFINITY.
// grid (ceil(cap/1024), m), block 256
extern "C" __global__ void nm_idx_score_tree(const bf16* __restrict__ IQ, const bf16* __restrict__ KW, const uint64_t* __restrict__ ikc,
                                             const int* __restrict__ nk, const int* __restrict__ tbase, const uint32_t* __restrict__ tmask,
                                             float* __restrict__ S, int cap, int m) { PDL_ENTRY idx_score(IQ, KW, ikc, nk, S, cap, m, tbase, tmask); }

// Compact accepted tree path KV/IK entries into contiguous positions [base + dst[k]] from [base + src[k]] in order k = 0..n-1.
// Passed by value (132 B) so consecutive commits across multiple slots are completely race-free with zero HtoD staging.
// grid (natt_bb, 1), block 128.
struct KvMoves { int src[16]; int dst[16]; int n; };
extern "C" __global__ void nm_kv_compact(bf16* __restrict__ kbase, bf16* __restrict__ vbase, bf16* __restrict__ ikbase,
                                         size_t cpos, int base, KvMoves mv) { PDL_ENTRY
    const int ai = blockIdx.x, tid = threadIdx.x;
    constexpr int H = KVB / 2;
    uint16_t* K = reinterpret_cast<uint16_t*>(kbase) + (size_t)ai * cpos * H;
    uint16_t* V = reinterpret_cast<uint16_t*>(vbase) + (size_t)ai * cpos * H;
    uint16_t* IK = reinterpret_cast<uint16_t*>(ikbase) + (size_t)ai * cpos * (IKB / 2);
    for (int j = 0; j < mv.n; j++) {
        const size_t s = (size_t)(base + mv.src[j]), d = (size_t)(base + mv.dst[j]);
        if (s == d) continue;
        for (int i = tid; i < H; i += 128) { K[d * H + i] = K[s * H + i]; V[d * H + i] = V[s * H + i]; }
        if (tid < IKB / 2) IK[d * (IKB / 2) + tid] = IK[s * (IKB / 2) + tid];
    }
}

// Exact top-4 (token id, softmax probability) over the first n logits of each row in a single pass.
// grid m, block 1024. out_id int [m][4], out_p float [m][4]
extern "C" __global__ void nm_top4_p(const float* __restrict__ L, int ld, int n, int* __restrict__ out_id, float* __restrict__ out_p) { PDL_ENTRY
    __shared__ float wv[32][4]; __shared__ int wi[32][4]; __shared__ float topv[4]; __shared__ int topi[4]; __shared__ float part[32];
    const float* l = L + (size_t)blockIdx.x * ld;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int ti[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = l[i];
        if (v > tv[3] || (v == tv[3] && i < ti[3])) {
            int pos = 3;
            while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && i < ti[pos - 1]))) {
                tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; pos--;
            }
            tv[pos] = v; ti[pos] = i;
        }
    }
    int ptr = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        float b = ptr < 4 ? tv[ptr] : -INFINITY;
        int ix = ptr < 4 ? ti[ptr] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, b, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
            if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
        }
        if (ptr < 4 && ti[ptr] == ix) ptr++;
        if (lane == 0) { wv[w][k] = b; wi[w][k] = ix; }
    }
    __syncthreads();
    if (w == 0) {
        const int nw = blockDim.x >> 5;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            tv[k] = lane < nw ? wv[lane][k] : -INFINITY;
            ti[k] = lane < nw ? wi[lane][k] : 0x7fffffff;
        }
        ptr = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float b = ptr < 4 ? tv[ptr] : -INFINITY;
            int ix = ptr < 4 ? ti[ptr] : 0x7fffffff;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, b, o); const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
                if (ob > b || (ob == b && oi < ix)) { b = ob; ix = oi; }
            }
            if (ptr < 4 && ti[ptr] == ix) ptr++;
            if (lane == 0) { topv[k] = b; topi[k] = ix; }
        }
    }
    __syncthreads();
    const float m = topv[0];
    float sm = 0.f;
    for (int i = tid; i < n; i += blockDim.x) sm += expf(l[i] - m);
    const float tot = block_sum_det(sm, part);
    if (tid < 4) {
        out_id[(size_t)blockIdx.x * 4 + tid] = topi[tid];
        out_p[(size_t)blockIdx.x * 4 + tid] = topi[tid] < n ? expf(topv[tid] - m) / tot : 0.f;
    }
}

// ---------------------------------------------------------------- verify passes with a log instead of a state copy per row
// A row changes a head's state S [64][128] by S = alpha S, then S += cf_j k_j^T for three pairs j. The log keeps alpha, k_j (as read, with its factor) and cf_j: 1.6 KB
// instead of 32 KB per head and row. The next pass first replays the rows that were accepted (same operations in the same order, so the same bits), stores that state, and
// goes on from there. Record of (row, layer, head): bf16 k [3][128], float cf [3][64], float {rk 0 1 2, alpha}.
constexpr int LG_REC = 1600, LG_LAYERS = 32;
__device__ __forceinline__ uint8_t* lg_at(uint64_t base, int row, int gi, int h) { return reinterpret_cast<uint8_t*>(base) + ((size_t)(row * LG_LAYERS + gi) * 24 + h) * LG_REC; }
__device__ __forceinline__ void lg_replay(float (&s)[16], const bf16* k0, const float cf0, const float cf1, const float cf2, const float4 f, int cg) {
    const float cf[3] = {cf0, cf1, cf2}, rk[3] = {f.x, f.y, f.z};
    float k[3][16];
#pragma unroll
    for (int j = 0; j < 3; j++) ld_bf16_16(k0 + j * 128 + cg * 16, k[j]);
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = __fmul_rn(s[i], f.w);
#pragma unroll
    for (int j = 0; j < 3; j++)
#pragma unroll
        for (int i = 0; i < 16; i++) s[i] = fmaf(cf[j], __fmul_rn(k[j][i], rk[j]), s[i]);
}
__device__ __forceinline__ void lg_apply(float (&s)[16], uint64_t base, const int* pnd, int gi, int h, int v, int cg) {
    const int n = pnd[0];
    for (int q = 0; q < n; q++) {
        const uint8_t* r = lg_at(base, pnd[1 + q], gi, h); const float* cf = reinterpret_cast<const float*>(r + 768) + v;
        lg_replay(s, reinterpret_cast<const bf16*>(r), cf[0], cf[64], cf[128], *reinterpret_cast<const float4*>(r + 1536), cg);
    }
}
struct Pend { int n[17]; };
// the pending rows of one sequence onto its state, all layers.  grid (24, layers), block 512
extern "C" __global__ void __launch_bounds__(512) nm_gdp_settle(uint64_t S, uint64_t base, const Pend pd) { PDL_ENTRY
    const int h = blockIdx.x, gi = blockIdx.y, v = threadIdx.x >> 3, cg = threadIdx.x & 7;
    float4* S4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(S) + ((size_t)gi * 24 + h) * 8192 + v * 128 + cg * 16);
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; i++) { const float4 f = S4[i]; s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w; }
    lg_apply(s, base, pd.n, gi, h, v, cg);
#pragma unroll
    for (int i = 0; i < 4; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
}
// tpar = 0: every row follows the one before.  lgs [G][2]: log to read, log to write.  pnd [G][17]: count, then rows of the log to read.  grid (24, G), block 512
extern "C" __global__ void __launch_bounds__(512) nm_gdp_rec_log(const bf16* __restrict__ Yc, const bf16* __restrict__ U, int ldu, const bf16* __restrict__ AB,
                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const bf16* __restrict__ onw,
                                      const int* __restrict__ gfirst, const int* __restrict__ gcnt, const int* __restrict__ tpar,
                                      const uint64_t* __restrict__ gstate, const uint64_t* __restrict__ lgs, const int* __restrict__ pnd, int gi, bf16* __restrict__ Nn) { PDL_ENTRY
    __shared__ float yb[16][64]; __shared__ float rs[16]; __shared__ float scf[16][3][64]; __shared__ float4 sfa[16][16];
    const int h = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, v = tid >> 3, cg = tid & 7, wp = tid >> 5;
    float4* S4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(gstate[g]) + (size_t)h * 8192 + v * 128 + cg * 16);
    const uint64_t rd = lgs[2 * g], wr = lgs[2 * g + 1]; const int* pd = pnd + 17 * g;
    float s[16];
    auto root = [&]() {
#pragma unroll
        for (int i = 0; i < 4; i++) { const float4 f = S4[i]; s[4 * i] = f.x; s[4 * i + 1] = f.y; s[4 * i + 2] = f.z; s[4 * i + 3] = f.w; }
    };
    root();
    if (pd[0]) {
        lg_apply(s, rd, pd, gi, h, v, cg);
#pragma unroll
        for (int i = 0; i < 4; i++) S4[i] = make_float4(s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]);
    }
    const int r0 = gfirst[g], cnt = gcnt[g];
    const float ea = expf(A_log[h]), db = dt_bias[h];
    for (int t = 0; t < cnt; t++) {
        const int row = r0 + t, p = tpar ? tpar[row] : t - 1;
        if (p != t - 1) {                            // another branch: from the root down to the parent again
            root();
            uint32_t up = 0u;
            for (int q = p; q >= 0; q = tpar[r0 + q]) up |= 1u << q;
            while (up) {
                const int q = __ffs(up) - 1; up &= up - 1u;
                __syncwarp();
                lg_replay(s, Yc + (size_t)(r0 + q) * 16896 + 3072 + h * 384, scf[q][0][v], scf[q][1][v], scf[q][2][v], sfa[wp][q], cg);
            }
        }
        const bf16* y = Yc + (size_t)row * 16896;
        const bf16* kp = y + 3072 + h * 384 + cg * 16; const bf16* vp = y + 12288 + h * 192; const bf16* qp = y + h * 128 + cg * 16;
        const bf16* ab = AB + (size_t)row * 96;
        uint8_t* lr = lg_at(wr, t, gi, h);
        float k[3][16], q[16], vv[3], bb[3], fk[3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const uint4 a = reinterpret_cast<const uint4*>(kp + j * 128)[0], b = reinterpret_cast<const uint4*>(kp + j * 128)[1];
            if (v == 0) { uint4* d = reinterpret_cast<uint4*>(lr + j * 256 + cg * 32); d[0] = a; d[1] = b; }
            const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; i++) { const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i])); k[j][2 * i] = f.x; k[j][2 * i + 1] = f.y; }
            vv[j] = B2F(vp[j * 64 + v]); bb[j] = B2F(ab[24 + h * 3 + j]);
        }
        ld_bf16_16(qp, q);
        const float a_ = B2F(ab[h]), g_ = B2F(U[(size_t)row * ldu + 16896 + h * 64 + v]);
        const float z = a_ + db;
        const float alpha = expf(-ea * (z > 20.0f ? z : logf(1.0f + expf(z))));
#pragma unroll
        for (int i = 0; i < 16; i++) s[i] = __fmul_rn(s[i], alpha);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float nk = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) nk += k[j][i] * k[j][i];
            const float rk = 1.0f / sqrtf(red8(nk) + 1e-6f); fk[j] = rk;
            float pr = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) { k[j][i] = __fmul_rn(k[j][i], rk); pr = fmaf(s[i], k[j][i], pr); }
            const float cf = sigmoidf(bb[j]) * (vv[j] - red8(pr));
#pragma unroll
            for (int i = 0; i < 16; i++) s[i] = fmaf(cf, k[j][i], s[i]);
            if (cg == 0) { reinterpret_cast<float*>(lr + 768)[j * 64 + v] = cf; scf[t][j][v] = cf; }
        }
        if ((tid & 31) == 0) { const float4 f = make_float4(fk[0], fk[1], fk[2], alpha); sfa[wp][t] = f; if (wp == 0) *reinterpret_cast<float4*>(lr + 1536) = f; }
        float nq = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) nq += q[i] * q[i];
        const float rq = 1.0f / sqrtf(red8(nq) + 1e-6f);
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) o += s[i] * (q[i] * rq);
        o = B2F(F2B(red8(o) * 0.08838834764831845f));
        if (cg == 0) yb[t][v] = o * siluf(g_);
    }
    __syncthreads();
    if (tid < cnt) {
        float sq = 0.f;
        for (int q = 0; q < 64; q++) sq += __fmul_rn(yb[tid][q], yb[tid][q]);
        rs[tid] = 1.0f / sqrtf(sq / 64.0f + 1e-5f);
    }
    __syncthreads();
    for (int idx = tid; idx < cnt * 64; idx += blockDim.x) {
        const int tt = idx >> 6, vq = idx & 63;
        Nn[(size_t)(r0 + tt) * 1536 + h * 64 + vq] = F2B(yb[tt][vq] * rs[tt] * B2F(onw[h * 64 + vq]));
    }
}
