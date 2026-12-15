// BF16 weights.
void w16(uint64_t ra, uint g) {
    W128 w = W128(ra);
    uvec4 a = w.v[2u * g], b = w.v[2u * g + 1u];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        wq[2u * i] = uintBitsToFloat(a[i] << 16);
        wq[2u * i + 1u] = uintBitsToFloat(a[i] & 0xFFFF0000u);
        wq[8u + 2u * i] = uintBitsToFloat(b[i] << 16);
        wq[8u + 2u * i + 1u] = uintBitsToFloat(b[i] & 0xFFFF0000u);
    }
}
