// Q8_0 {f16 d; i8 qs[32]} = 34 B: 16 weights = half a block (2-byte aligned: u16 loads).
void w16(uint64_t ra, uint g) {
    W16 q = W16(ra + uint64_t(34u * (g >> 1)));
    float d = unpackHalf2x16(uint(q.v[0])).x;
    uint o = 1u + 8u * (g & 1u);
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        int h = int(uint(q.v[o + i]));
        wq[2u * i] = float(bitfieldExtract(h, 0, 8)) * d;
        wq[2u * i + 1u] = float(bitfieldExtract(h, 8, 8)) * d;
    }
}
