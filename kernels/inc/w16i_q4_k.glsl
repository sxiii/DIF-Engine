// Q4_K in parts for the two-product expert GEMM (inc/gemm_expi.glsl): weight = d · (sc · q) − dmin · m.
// w16i gives group g of a row as the integers sc · q (≤ 63 · 15 = 945, exact in f16), the super-block's
// (d, dmin) in wdm and the sub-block's m in wmin. Groups as in w16_q5_k.glsl: sub-block = (g & 15) / 2.
#include "kquant.glsl"
void w16i(uint64_t ra, uint g) {
    uint sb = g >> 4, sg = g & 15u, P = sg >> 2, hi = (sg >> 1) & 1u, lh = sg & 1u;
    W128 w = W128(ra + uint64_t(144u * sb));
    uvec4 h = w.v[0], qs = w.v[1u + 2u * P + lh];
    wdm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec2 sm = scale_min_k4(2u * P + hi, sc);
    wmin = sm.y;
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint by = (qs[i >> 2] >> (8u * (i & 3u))) & 255u;
        uint q = hi == 0u ? (by & 15u) : (by >> 4);
        wq[i] = float(sm.x * q);
    }
}
