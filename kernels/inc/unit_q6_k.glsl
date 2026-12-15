// Q6_K {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d} = 210 B per 256 (only 2-byte aligned: u16 loads).
// Unit = 16 weights: t = u % 16, half n = t / 8, l0 = 4 (t % 8); elements 128n + {0,32,64,96} + l0 + i
// from ql[64n + l0 + i], ql[64n + 32 + l0 + i], qh[32n + l0 + i], scales[8n + l0/16 + {0,2,4,6}].
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
uint ld4(W16 w, uint byte) { return uint(w.v[byte >> 1]) | (uint(w.v[(byte >> 1) + 1u]) << 16); }
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 4, t = u & 15u, n = t >> 3, l0 = (t & 7u) * 4u;
    W16 w = W16(ra + uint64_t(210u * sb));
    uint qa = ld4(w, 64u * n + l0), qb = ld4(w, 64u * n + 32u + l0), qh = ld4(w, 128u + 32u * n + l0);
    uint is = l0 >> 4;
    uint s01 = ld4(w, 192u + 8u * n), s23 = ld4(w, 196u + 8u * n);   // 8 scale bytes of this half
    uint scw[2] = uint[2](s01, s23);
    float d = unpackHalf2x16(uint(w.v[104])).x;
    uint e0 = (256u * sb + 128u * n + l0) >> 2;
    float r = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {         // k selects the 32-element quarter
        uint sidx = is + 2u * k;
        float s = float(bitfieldExtract(int(scw[sidx >> 2]), int(8u * (sidx & 3u)), 8));
        uint ql = (k & 1u) == 0u ? qa : qb;
        uint sh = (k >> 1) * 4u;                         // low nibble for k = 0,1; high for k = 2,3
        vec4 q;
        [[unroll]] for (uint i = 0u; i < 4u; i++)
            q[i] = float(int(((ql >> (8u * i + sh)) & 15u) | (((qh >> (8u * i + 2u * k)) & 3u) << 4)) - 32);
        r += s * dot(q, x4(e0 + 8u * k));
    }
    return d * r;
}
#include "unit_percol.glsl"
