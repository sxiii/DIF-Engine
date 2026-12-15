// IQ4_XS in parts for the two-product expert GEMM (inc/gemm_exps.glsl): weight = (d · (ls − 32)) · kvalue.
// w16s gives group g of a row as the table values (|kvalue| ≤ 127, exact in f16) and the sub-block's scale
// d · (ls − 32) in wsc. Layout as in w16_iq4_xs.glsl: sub-block = (g & 15) / 2.
const float KV[16] = float[16](-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.);
void w16s(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hi = gg & 1u;
    W32 w = W32(ra + uint64_t(136u * sb));
    uint h = w.v[0], sl = w.v[1];
    uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((h >> (16u + 2u * ib)) & 3u) << 4);
    precise float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
    wsc = dl;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint q = w.v[2u + 4u * ib + i];
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            uint by = (q >> (8u * e)) & 255u;
            wq[4u * i + e] = KV[hi == 0u ? (by & 15u) : (by >> 4)];
        }
    }
}
