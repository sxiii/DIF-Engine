// Q6_K {u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d} = 210 B per 256 (2-byte aligned: u16 loads).
// Group gg of a super-block: half n = gg / 8, quarter kq = (gg & 7) / 2, bytes l0 = 16 (gg & 1) .. + 15:
// ql[64n + 32 (kq & 1) + l] (low nibble for kq < 2, else high), qh[32n + l] >> 2kq, scale[8n + (gg & 1) + 2kq].
void w16(uint64_t ra, uint g) {
    uint sb = g >> 4, gg = g & 15u, n = gg >> 3, kq = (gg & 7u) >> 1, is = gg & 1u, l0 = 16u * is;
    W16 w = W16(ra + uint64_t(210u * sb));
    float d = unpackHalf2x16(uint(w.v[104])).x;
    uint sbyte = 192u + 8u * n + is + 2u * kq;
    int s = bitfieldExtract(int(uint(w.v[sbyte >> 1])), int(8u * (sbyte & 1u)), 8);
    precise float ds = d * float(s);
    uint qlo = (64u * n + 32u * (kq & 1u) + l0) >> 1, qho = (128u + 32u * n + l0) >> 1;
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        uint a = uint(w.v[qlo + i]), hh = uint(w.v[qho + i]);
        [[unroll]] for (uint e = 0u; e < 2u; e++) {
            uint by = (a >> (8u * e)) & 255u, hb = (hh >> (8u * e + 2u * kq)) & 3u;
            int q = int(((kq >> 1) == 0u ? (by & 15u) : (by >> 4)) | (hb << 4)) - 32;
            precise float y = ds * float(q);
            wq[2u * i + e] = y;
        }
    }
}
