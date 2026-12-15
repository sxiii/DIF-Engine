// Shared pieces of the sampler kernels (TODO 4.10).
// A candidate is a u64 key: order-preserving f32 bits of the logit in the high word, ~token in the low word,
// so a larger key = a larger logit, and the lower token id on ties. Key 0 = empty slot (below -inf).
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define SAMPLE_SLICE 4096u  // logits per stage-1 workgroup, and candidates sorted by stage 2
#define SAMPLE_KEEP 64u     // candidates kept per workgroup (= the largest supported top_k)

uint64_t sample_key(float l, uint tok) {
    if (isnan(l)) return 0ul;
    uint b = floatBitsToUint(l);
    uint o = (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
    return (uint64_t(o) << 32) | uint64_t(~tok);
}
float sample_logit(uint64_t k) {
    uint o = uint(k >> 32);
    uint b = (o & 0x80000000u) != 0u ? (o & 0x7fffffffu) : ~o;
    return uintBitsToFloat(b);
}
uint sample_tok(uint64_t k) { return ~uint(k); }

#ifdef SAMPLE_SELECT
// The exact 64 largest of the workgroup's 4096 keys without sorting them (TODO H3, 2026-12-08). A
// thread holds four keys in registers.
//   1. Bucket b < 256 = the 16 keys of threads b, b + 256, b + 512, b + 768. The 64th largest bucket
//      maximum, `sth`, has 64 keys at or above it (the maxima themselves), so no key below it is among
//      the 64 largest; and only the 64 buckets whose maximum reaches it hold keys that do: at most
//      1024 candidates. Fewer than 64 non-empty buckets: `sth` stays 0, every non-empty key (≤ 1008)
//      is a candidate.
//   2. The candidates append themselves to `scand` (atomic counter) and each counts the candidates
//      above it: that is its rank, and a rank below 64 is its place in `stop`. Keys are unique (the
//      token id is in the low word), so every place is written once; places without a key stay 0.
// Same result as sample_sort's first 64 keys, in 5 barriers instead of 78. Ends with a barrier.
shared uint64_t stmax[1024];
shared uint64_t sbmax[256];
shared uint64_t sth;
shared uint scount;
shared uint64_t scand[1024];
shared uint64_t stop[SAMPLE_KEEP];
uint64_t sample_max(uint64_t a, uint64_t b) { return a > b ? a : b; }
void sample_top64(uint lid, uint64_t k[4]) {
    stmax[lid] = sample_max(sample_max(k[0], k[1]), sample_max(k[2], k[3]));
    if (lid < SAMPLE_KEEP) stop[lid] = 0ul;
    if (lid == 0u) { sth = 0ul; scount = 0u; }
    barrier();
    if (lid < 256u)
        sbmax[lid] = sample_max(sample_max(stmax[lid], stmax[lid + 256u]),
                                sample_max(stmax[lid + 512u], stmax[lid + 768u]));
    barrier();
    if (lid < 256u) {
        uint64_t b = sbmax[lid];
        uint above = 0u;
        for (uint j = 0u; j < 256u; j++) above += uint(sbmax[j] > b);
        if (above == SAMPLE_KEEP - 1u) sth = b;
    }
    barrier();
    uint64_t th = sth;
    for (uint i = 0u; i < 4u; i++)
        if (k[i] != 0ul && k[i] >= th) scand[atomicAdd(scount, 1u)] = k[i];
    barrier();
    uint n = scount;
    if (lid < n) {
        uint64_t c = scand[lid];
        uint above = 0u;
        for (uint j = 0u; j < n; j++) above += uint(scand[j] > c);
        if (above < SAMPLE_KEEP) stop[above] = c;
    }
    barrier();
}
#else
shared uint64_t skeys[SAMPLE_SLICE];

// Bitonic sort of skeys, descending, by a 1024-thread workgroup. Ends with a barrier.
void sample_sort(uint lid) {
    for (uint k = 2u; k <= SAMPLE_SLICE; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint t = lid; t < SAMPLE_SLICE / 2u; t += 1024u) {
                uint i = 2u * j * (t / j) + (t % j);
                uint l = i + j;
                uint64_t a = skeys[i], b = skeys[l];
                bool desc = (i & k) == 0u;
                if ((a < b) == desc) { skeys[i] = b; skeys[l] = a; }
            }
            barrier();
        }
    }
}
#endif
