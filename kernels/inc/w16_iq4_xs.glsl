// IQ4_XS {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} = 136 B per 256. Group gg of a super-block:
// sub-block ib = gg / 2, low nibbles of qs[16 ib ..] for even gg, high nibbles for odd gg.
const float KV[16] = float[16](-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.);
#ifdef W16_RAW
// The same in two steps (TODO F25): the words that the groups g0 .. g0 + 3 of one thread need (g0 a
// multiple of 4: one super-block header and two sub-blocks), and a group's values from them.
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, ib0 = (g0 & 15u) >> 1;
    W32 w = W32(ra + uint64_t(136u * sb));
    r[0] = w.v[0];
    r[1] = w.v[1];
    [[unroll]] for (uint i = 0u; i < 8u; i++) r[2u + i] = w.v[2u + 4u * ib0 + i];
}
void w16_from(uint r[W16_RAW], uint g) {
    uint gg = g & 15u, ib = gg >> 1, hi = gg & 1u;
    uint h = r[0], sl = r[1];
    uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((h >> (16u + 2u * ib)) & 3u) << 4);
    precise float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint q = r[2u + 4u * (ib & 1u) + i];
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            uint by = (q >> (8u * e)) & 255u;
            precise float y = dl * KV[hi == 0u ? (by & 15u) : (by >> 4)];
            wq[4u * i + e] = y;
        }
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, ib = gg >> 1, hi = gg & 1u;
    W32 w = W32(ra + uint64_t(136u * sb));
    uint h = w.v[0], sl = w.v[1];
    uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((h >> (16u + 2u * ib)) & 3u) << 4);
    precise float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        uint q = w.v[2u + 4u * ib + i];
        [[unroll]] for (uint e = 0u; e < 4u; e++) {
            uint by = (q >> (8u * e)) & 255u;
            precise float y = dl * KV[hi == 0u ? (by & 15u) : (by >> 4)];
            wq[4u * i + e] = y;
        }
    }
}
