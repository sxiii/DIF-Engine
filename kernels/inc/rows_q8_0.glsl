// Row walk of the rows-walking kernel for Q8_0 weights with K = 4096 (mvd_q8_0.comp; TODO K2 (b),
// 2026-12-07). Include after the push-constant block `p` (it needs p.w, p.row_bytes, p.rows, p.y,
// p.y_col) and the constants NCOL (columns) and WG (threads per workgroup, 128 or 256); the kernel fills
// `xr` (the lane's 32 activations of every column) and calls rows_walk(). An include because a second
// kernel sat on it: the GDN output with the gated norm as the prologue (one dispatch for `gdn_gnorm` +
// `ssm_out`), built and dropped — every workgroup computes the norm again, which costs more than the
// dispatch it saves from the second column on (source in bench/results/K2b-20261207/tree.patch).
//   Q8_0 block {f16 d; i8 qs[32]} = 34 B per 32 weights, 128 blocks = 4352 B per row; weight = d · q.
//   workgroup g: rows [g · RPG, (g + 1) · RPG), RPG ≤ 64; lane t: block t % 128 of the row (128 lanes =
//   4 waves per row), row stream t / 128 (WG / 128 streams: rows g · RPG + stream + streams · i).
// A block starts 2 bytes off the 4-byte grid when its index is odd, and loads must be aligned: a lane
// loads the 9 aligned words that cover its block (36 B; an even block's last 2 bytes belong to the next
// block of the same row) and shifts by 16 bits where its block is even:
//   odd  block: d = word 0 bits 16..31, quants 4 g .. 4 g + 3 = word g + 1
//   even block: d = word 0 bits 0..15,  quants 4 g .. 4 g + 3 = word g bits 16..31 | word g + 1 bits 0..15
// A wave reduces its 32 block dots per row with xor shuffles into shared memory; at the end one lane per
// row adds the four wave sums. Each block is loaded and decoded once and dotted with every column.
// `precise` on the sums: every column must run the arithmetic of the 1-column kernel whatever NCOL is
// (the window is bit-identical to plain steps; see mvr_q4_k.comp for what contraction did there).
#define RPG_MAX 64u
shared float pw[NCOL * RPG_MAX * 4];
vec4 xr[NCOL][8];
void rows_walk() {
    uint t = gl_LocalInvocationIndex, bk = t & 127u, stream = t >> 7, streams = WG / 128u;
    uint rpg = (p.rows + gl_NumWorkGroups.x - 1u) / gl_NumWorkGroups.x;
    uint r0 = gl_WorkGroupID.x * rpg, rend = min(p.rows, r0 + rpg);
    uint iters = (rpg + streams - 1u) / streams;      // uniform
#ifdef Q8_RP
    // Experiment (TODO K7): the repacked row, quants and scales apart. p.w = i8[rows][4096] (p.row_bytes
    // = 4096, 16-byte aligned), p.ws = f16[rows][128]. A lane's block is 8 aligned words, no shift.
    uint64_t wa = p.w + uint64_t(32u * bk), sa = p.ws + uint64_t(2u * bk);
#else
    bool odd = (bk & 1u) != 0u;
    uint64_t wa = p.w + uint64_t((34u * bk) & ~3u);
#endif
    for (uint i = 0u; i < iters; i++) {
        uint slot = stream + streams * i, row = r0 + slot;
        precise float a[NCOL];
        [[unroll]] for (uint c = 0u; c < NCOL; c++) a[c] = 0.0;
        if (row < rend) {                             // uniform per wave
            uint64_t ra = wa + uint64_t(row) * uint64_t(p.row_bytes);
            uvec4 u0 = W32V4(ra).v[0], u1 = W32V4(ra).v[1];
#ifdef Q8_RP
            uint u[8] = uint[8](u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w);
            float d = unpackHalf2x16(uint(W16(sa + uint64_t(row) * 256ul).v[0])).x;
#else
            uint u[9] = uint[9](u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w, W32(ra).v[8]);
            float d = unpackHalf2x16(odd ? u[0] >> 16 : u[0]).x;
#endif
            precise float s[NCOL];
            [[unroll]] for (uint c = 0u; c < NCOL; c++) s[c] = 0.0;
            [[unroll]] for (uint g = 0u; g < 8u; g++) {
                // four signed quants, one per byte
#ifdef Q8_RP
                int q = int(u[g]);
#else
                int q = int(odd ? u[g + 1u] : (u[g] >> 16) | (u[g + 1u] << 16));
#endif
                vec4 wv = vec4(bitfieldExtract(q, 0, 8), bitfieldExtract(q, 8, 8),
                               bitfieldExtract(q, 16, 8), bitfieldExtract(q, 24, 8));
                [[unroll]] for (uint c = 0u; c < NCOL; c++) s[c] += dot(wv, xr[c][g]);
            }
            [[unroll]] for (uint c = 0u; c < NCOL; c++) a[c] = d * s[c];
        }
        [[unroll]] for (uint c = 0u; c < NCOL; c++) {
            float v = a[c];
            for (uint o = 16u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
            if ((t & 31u) == 0u && row < rend) pw[(c * RPG_MAX + slot) * 4u + ((t >> 5) & 3u)] = v;
        }
    }
    barrier();
    // One lane per row joins its four wave sums.
    uint row = r0 + t;
    if (t < rpg && row < rend) {
        [[unroll]] for (uint c = 0u; c < NCOL; c++) {
            uint o = (c * RPG_MAX + t) * 4u;
            precise float y = (pw[o] + pw[o + 1u]) + (pw[o + 2u] + pw[o + 3u]);
            F32Buf(p.y).v[c * p.y_col + row] = y;
        }
    }
}
