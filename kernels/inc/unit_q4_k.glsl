// Q4_K {f16 d, dmin; u8 scales[12]; u8 qs[128]} = 144 B per 256 (16-byte aligned parts).
// Unit = 64 weights = pair P of super-block sb (u = 4 sb + P): low nibbles of qs[32P + l] -> element
// 64P + l (sub-block 2P), high nibbles -> 64P + 32 + l (sub-block 2P + 1), l < 32. Three 16-byte loads.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
#include "kquant.glsl"
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 2, P = u & 3u;
    W128 w = W128(ra + uint64_t(144u * sb));
    uvec4 h = w.v[0], q0 = w.v[1u + 2u * P], q1 = w.v[2u + 2u * P];
    vec2 dm = unpackHalf2x16(h.x);
    uint sc[3] = uint[3](h.y, h.z, h.w);
    uint qd[8] = uint[8](q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w);
    uvec2 sm1 = scale_min_k4(2u * P, sc), sm2 = scale_min_k4(2u * P + 1u, sc);
    uint e0 = (256u * sb + 64u * P) >> 2;
    float s1 = 0.0, s2 = 0.0, x1 = 0.0, x2 = 0.0;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec4 xl = x4(e0 + i), xh = x4(e0 + 8u + i);
        uint q = qd[i];
        vec4 lo = vec4(q & 15u, (q >> 8) & 15u, (q >> 16) & 15u, (q >> 24) & 15u);
        vec4 hi = vec4((q >> 4) & 15u, (q >> 12) & 15u, (q >> 20) & 15u, (q >> 28) & 15u);
        s1 += dot(lo, xl);
        s2 += dot(hi, xh);
        x1 += dot(vec4(1.0), xl);
        x2 += dot(vec4(1.0), xh);
    }
    return dm.x * (float(sm1.x) * s1 + float(sm2.x) * s2) - dm.y * (float(sm1.y) * x1 + float(sm2.y) * x2);
}
#include "unit_percol.glsl"
