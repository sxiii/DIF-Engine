// Q4_K {f16 d, dmin; u8 scales[12]; u8 qs[128]} = 144 B per 256; groups as in w16_q5_k.glsl.
#include "kquant.glsl"
#ifdef W16_RAW
// The same in two steps (TODO F25): the words that the groups g0 .. g0 + 3 of one thread need (g0 a
// multiple of 4: the header and the two quant vectors of one quarter), and a group's values from them.
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]) {
    uint sb = g0 >> 4, P = (g0 & 15u) >> 2;
    W128 w = W128(ra + uint64_t(144u * sb));
    uvec4 h = w.v[0], q0 = w.v[1u + 2u * P], q1 = w.v[2u + 2u * P];
    r = uint[W16_RAW](h.x, h.y, h.z, h.w, q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
}
void w16_from(uint r[W16_RAW], uint g) {
    uint sg = g & 15u, P = sg >> 2, hi = (sg >> 1) & 1u, lh = sg & 1u;
    vec2 dm = unpackHalf2x16(r[0]);
    uint sc[3] = uint[3](r[1], r[2], r[3]);
    uvec2 sm = scale_min_k4(2u * P + hi, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint by = (r[4u + 4u * lh + (i >> 2)] >> (8u * (i & 3u))) & 255u;
        uint q = hi == 0u ? (by & 15u) : (by >> 4);
        precise float y = d1 * float(q) - m1;
        wq[i] = y;
    }
}
#endif
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, sg = g & 15u, P = sg >> 2, hi = (sg >> 1) & 1u, lh = sg & 1u;
    W128 w = W128(ra + uint64_t(144u * sb));
    uvec4 h = w.v[0], qs = w.v[1u + 2u * P + lh];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec2 sm = scale_min_k4(2u * P + hi, sc);
    precise float d1 = dm.x * float(sm.x);
    precise float m1 = dm.y * float(sm.y);
    [[unroll]] for (uint i = 0u; i < 16u; i++) {
        uint by = (qs[i >> 2] >> (8u * (i & 3u))) & 255u;
        uint q = hi == 0u ? (by & 15u) : (by >> 4);
        precise float y = d1 * float(q) - m1;
        wq[i] = y;
    }
}
