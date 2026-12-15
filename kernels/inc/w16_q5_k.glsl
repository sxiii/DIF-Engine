// Q5_K {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} = 176 B per 256. Group sg of a super-block:
// pair P = sg / 4, nibble half hi = (sg / 2) & 1 (sub-block 2P + hi), bytes l0 = 16 (sg & 1) .. + 15.
#include "kquant.glsl"
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, sg = g & 15u, P = sg >> 2, hi = (sg >> 1) & 1u, lh = sg & 1u;
    W128 w = W128(ra + uint64_t(176u * sb));
    uvec4 h = w.v[0], qh = w.v[1u + lh], qs = w.v[3u + 2u * P + lh];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec2 sm = scale_min_k4(2u * P + hi, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint by = (qs[i >> 2] >> (8u * (i & 3u))) & 255u;
        uint hb = (qh[i >> 2] >> (8u * (i & 3u) + 2u * P + hi)) & 1u;
        uint q = (hi == 0u ? (by & 15u) : (by >> 4)) | (hb << 4);
        precise float y = d1 * float(q) - m1;
        wq[i] = y;
    }
}
