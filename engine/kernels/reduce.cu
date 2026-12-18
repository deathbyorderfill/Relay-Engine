// Split-K partial-sum reduce for the tensor-core GEMM library (engine/src/tc.rs).
#include <cuda_bf16.h>
#include "pdl.h"
typedef __nv_bfloat16 bf16;
// Y[m][n] = scale * sum_z P[z][m][n]; ldy < 0: bf16 output with leading dim -ldy, else fp32
extern "C" __global__ void splitk_reduce(const float* __restrict__ P, int ks, int M, int N, float* __restrict__ Y, int ldy, float scale) { PDL_ENTRY
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * N) return;
    float a = P[i];
    for (int z = 1; z < ks; z++) a += P[(size_t)z * M * N + i];
    if (ldy < 0) reinterpret_cast<bf16*>(Y)[(size_t)(i / N) * (-ldy) + i % N] = __float2bfloat16_rn(a * scale);
    else Y[(size_t)(i / N) * ldy + i % N] = a * scale;
}
