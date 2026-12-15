// Q5_K {f16 d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} = 176 B per 256 (16-byte aligned parts).
// Unit = 64 weights = pair P of super-block sb (u = 4 sb + P): sub-blocks 2P (low nibbles of qs[32P + l],
// fifth bit = bit 2P of qh[l]) and 2P + 1 (high nibbles, bit 2P + 1), l < 32. Five 16-byte loads per unit.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
#include "kquant.glsl"
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 2, P = u & 3u;
    W128 w = W128(ra + uint64_t(176u * sb));
    uvec4 h = w.v[0];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uvec4 qh0 = w.v[1], qh1 = w.v[2], q0 = w.v[3u + 2u * P], q1 = w.v[4u + 2u * P];
    uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
    uint hd[8] = uint[8](qh0.x, qh0.y, qh0.z, qh0.w, qh1.x, qh1.y, qh1.z, qh1.w);
    uvec2 sm1 = scale_min_k4(2u * P, sc), sm2 = scale_min_k4(2u * P + 1u, sc);
    uint e0 = (256u * sb + 64u * P) >> 2;
    uint bl = 2u * P, bh = 2u * P + 1u;
    float s1 = 0.0, s2 = 0.0, x1 = 0.0, x2 = 0.0;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec4 xl = x4(e0 + i), xh = x4(e0 + 8u + i);
        vec4 lo, hi;
        [[unroll]] for (uint b = 0u; b < 4u; b++) {
            lo[b] = float(((qd[i] >> (8u * b)) & 15u) | (((hd[i] >> (8u * b + bl)) & 1u) << 4));
            hi[b] = float(((qd[i] >> (8u * b + 4u)) & 15u) | (((hd[i] >> (8u * b + bh)) & 1u) << 4));
        }
        s1 += dot(lo, xl);
        s2 += dot(hi, xh);
        x1 += dot(vec4(1.0), xl);
        x2 += dot(vec4(1.0), xh);
    }
    return dm.x * (float(sm1.x) * s1 + float(sm2.x) * s2) - dm.y * (float(sm1.y) * x1 + float(sm2.y) * x2);
}
#include "unit_percol.glsl"
