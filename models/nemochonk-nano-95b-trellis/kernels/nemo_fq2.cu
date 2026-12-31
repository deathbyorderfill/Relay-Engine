// NemoChonk Nano, main body: products in the other codes
#include "nemo_fq.h"
#define G(C, CT) FQ(nb_##C##_c##CT, C, CT, false, C)
#define GS(C) G(C, 1) G(C, 2) G(C, 4) G(C, 6) G(C, 8) FB(nb_b##C, C, false, C) FB2(nb_w##C, C) FU(nb_u##C, C)
GS(5) GS(6) GS(7) GS(8) GS(10)
