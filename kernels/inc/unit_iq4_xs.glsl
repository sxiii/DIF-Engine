// IQ4_XS {f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]} = 136 B per 256. Unit = 8 qs bytes =
// 16 weights: t = u % 16, sub-block ib = t / 2, j0 = 8 (t % 2); low nibbles -> 32ib + j0 + i,
// high nibbles -> 32ib + 16 + j0 + i; dl = d * (ls - 32).
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
const float KV[16] = float[16](-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.);
float unit_dot(uint64_t ra, uint u) {
    uint sb = u >> 4, t = u & 15u, ib = t >> 1, j0 = (t & 1u) * 8u;
    W32 w = W32(ra + uint64_t(136u * sb));
    uint h = w.v[0], sl = w.v[1];
    uint qi = (8u + 16u * ib + j0) >> 2;
    uint qa = w.v[qi], qb = w.v[qi + 1u];
    uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((h >> (16u + 2u * ib)) & 3u) << 4);
    float dl = unpackHalf2x16(h).x * float(int(ls) - 32);
    uint e0 = (256u * sb + 32u * ib + j0) >> 2;
    vec4 lo0, lo1, hi0, hi1;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        lo0[i] = KV[(qa >> (8u * i)) & 15u];
        lo1[i] = KV[(qb >> (8u * i)) & 15u];
        hi0[i] = KV[(qa >> (8u * i + 4u)) & 15u];
        hi1[i] = KV[(qb >> (8u * i + 4u)) & 15u];
    }
    return dl * (dot(lo0, x4(e0)) + dot(lo1, x4(e0 + 1u)) + dot(hi0, x4(e0 + 4u)) + dot(hi1, x4(e0 + 5u)));
}
#include "unit_percol.glsl"
