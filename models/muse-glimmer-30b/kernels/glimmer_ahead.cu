// Muse Glimmer: streaming ahead. Brings the weights and the stored keys and values of a pass into L2 in the order in which its kernels read them, at most `dist`
// lines (128 B) ahead of what they have consumed (they count it in `used`). One warp per block; it only reads, and nothing waits for it.
// One word per 32-byte sector is enough to fetch it. Normal L2 priority on purpose: a line that comes in with a plain no_allocate load is evicted first,
// after some 6 MB of other traffic; with normal priority it stays for 16 MB and more.
#include <stdint.h>
__device__ __forceinline__ void touch(uint32_t& v, const uint8_t* p) { uint64_t c; asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(c)); asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(c)); }
// a step of the pass. kind 0, a matrix launch: n groups of `bytes` from p on, cut into `runs` runs (gemme). kind 1, attention: keys at p, values at q, of all
// positions (window 0) or of the last `window`, in tiles of 32 positions (gl_att); a unit is the keys or the values of one tile
struct Strm { const uint8_t *p, *q; int n, runs, bytes, kind, window, pad; };
struct Slots { int n, cap; int2 s[16]; };                     // slots of the pass: (slot, position of its pending token)
extern "C" __global__ void __maxnreg__(56) gl_ahead(const Strm* ops, int nops, const Slots sl, const uint32_t* used, uint32_t at, uint32_t dist, uint32_t lead) {
    const int H = gridDim.x, h = blockIdx.x, l = threadIdx.x; uint32_t a[2][18], sum = 0, seen; int turn = 0, n0 = 0;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 18; j++) a[i][j] = 0;
    for (int o = 0; o < nops; o++) { const Strm s = ops[o];
        for (int k = 0; k < (s.kind ? sl.n : 1); k++) {
            const int P = sl.s[k].y, t0 = s.window ? max(0, P + 1 - s.window) / 32 : 0, n = s.kind ? 2 * (P / 32 - t0 + 1) : s.n, bytes = s.kind ? 16384 : s.bytes, ln = bytes / 128;
            for (int u = (h - n0 + H) % H; u < n; u += H) {
                const uint32_t line = at + (uint32_t)u * ln;
                seen = *(const volatile uint32_t*)used; if ((int)(seen - at) > 0 && (int)(line - seen - (s.kind ? 512 : lead)) < 0) continue;      // its kernel already asks for it
                if ((int)(line - seen - dist) > 0) { const long long c0 = clock64(); do { seen = *(const volatile uint32_t*)used; } while ((int)(line - seen - dist) > 0 && clock64() - c0 < 300000000ll); if ((int)(line - seen - dist) > 0) return; }
                const uint8_t* p;
                if (s.kind) p = (u & 1 ? s.q : s.p) + ((size_t)sl.s[k].x * sl.cap + (t0 + (u >> 1)) * 32) * 512;
                else { const int L = s.n / s.runs, R = s.n % s.runs, j = u % s.runs; p = s.p + (size_t)(j * L + min(j, R) + u / s.runs) * bytes; }      // the runs side by side
                p += l * 32;
                if (turn == 0) {
#pragma unroll
                    for (int j = 0; j < 18; j++) sum ^= a[0][j];
#pragma unroll
                    for (int j = 0; j < 18; j++) if (j * 1024 + l * 32 < bytes) touch(a[0][j], p + j * 1024);
                } else {
#pragma unroll
                    for (int j = 0; j < 18; j++) sum ^= a[1][j];
#pragma unroll
                    for (int j = 0; j < 18; j++) if (j * 1024 + l * 32 < bytes) touch(a[1][j], p + j * 1024);
                }
                turn ^= 1;
            }
            at += (uint32_t)n * ln; n0 = (n0 + n) % H;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 18; j++) sum ^= a[i][j];
    if (sum == 0x9e3779b9u && dist == 0xffffffffu) *(volatile uint32_t*)used = sum;       // never: keeps the loads
}
