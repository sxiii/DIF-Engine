// get_scale_min_k4 of ggml (Q4_K / Q5_K): 6-bit scale and min of sub-block j from the 12 scale bytes
// given as three little-endian u32.
uint kq_byte(uint i, uint sc[3]) { return (sc[i >> 2] >> (8u * (i & 3u))) & 0xFFu; }
uvec2 scale_min_k4(uint j, uint sc[3]) {
    if (j < 4u) return uvec2(kq_byte(j, sc) & 63u, kq_byte(j + 4u, sc) & 63u);
    return uvec2((kq_byte(j + 4u, sc) & 0xFu) | ((kq_byte(j - 4u, sc) >> 6) << 4),
                 (kq_byte(j + 4u, sc) >> 4) | ((kq_byte(j, sc) >> 6) << 4));
}
