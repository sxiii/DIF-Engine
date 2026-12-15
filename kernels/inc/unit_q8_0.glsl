// Q8_0 {f16 d; i8 qs[32]} = 34 B. Unit = 2 blocks = 64 weights = 68 B = 17 aligned u32
// (rows of K ≥ 64 are a multiple of 68 B, so every unit is 4-byte aligned).
// Unit decoder: weights are decoded once, then dotted with every column (`x4c(c, i)`, results in `ud[c]`).
#include "wbuf.glsl"
void unit_dots(uint64_t ra, uint u) {
    W32 w = W32(ra + uint64_t(68u * u));
    uint q[17];
    [[unroll]] for (uint i = 0u; i < 17u; i++) q[i] = w.v[i];
    float r[NCOL];
    [[unroll]] for (uint c = 0u; c < NCOL; c++) r[c] = 0.0;
    [[unroll]] for (uint b = 0u; b < 2u; b++) {
        uint base = 34u * b;                       // byte offset of the block
        float d = unpackHalf2x16(base == 0u ? q[0] : (q[8] >> 16)).x;
        float s[NCOL];
        [[unroll]] for (uint c = 0u; c < NCOL; c++) s[c] = 0.0;
        [[unroll]] for (uint g = 0u; g < 8u; g++) {
            vec4 wv;
            [[unroll]] for (uint e = 0u; e < 4u; e++) {
                uint byte = base + 2u + 4u * g + e;
                wv[e] = float(bitfieldExtract(int(q[byte >> 2]), int(8u * (byte & 3u)), 8));
            }
            [[unroll]] for (uint c = 0u; c < NCOL; c++) s[c] += dot(wv, x4c(c, 16u * u + 8u * b + g));
        }
        [[unroll]] for (uint c = 0u; c < NCOL; c++) r[c] += d * s[c];
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++) ud[c] = r[c];
}
