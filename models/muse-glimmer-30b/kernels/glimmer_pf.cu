// Muse Glimmer prompt-reading (prefill) kernels: passes of more than 128 rows.
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.h"
#include "fp4_tile.h"
// y = bf16(g * W x).  grid (ceil(M/128), ceil(N/128)), block 256, shared memory FP_T4_SM
extern "C" __global__ void __launch_bounds__(256) glp_gemm(const uint8_t* W, const uint8_t* S, float gs, const bf16* X, int ldx, bf16* Y, int ldy, int N, int K, int M) { PDL_ENTRY
    extern __shared__ __align__(16) uint8_t sm[]; fp4_tile_gemm(sm, W, S, gs, X, ldx, Y, ldy, N, K, M); }
