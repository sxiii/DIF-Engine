// Sampler stage 1: workgroup g sorts logits [g * 4096, (g + 1) * 4096) and writes its 64 best keys to
// cand[g * 64 ..]. 1024 threads, 4 keys each.
#include "common.glsl"
#include "sample.glsl"
layout(local_size_x = 1024) in;
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64Buf { uint64_t v[]; };
layout(push_constant, scalar) uniform P {
    F32Buf logits;
    U64Buf cand;
    uint n_vocab;
    uint pad;
} p;
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint base = gl_WorkGroupID.x * SAMPLE_SLICE;
#ifdef SAMPLE_SELECT
    uint64_t k[4];
    for (uint i = 0u; i < 4u; i++) {
        uint tok = base + lid + 1024u * i;
        k[i] = tok < p.n_vocab ? sample_key(p.logits.v[tok], tok) : 0ul;
    }
    sample_top64(lid, k);
    if (lid < SAMPLE_KEEP) p.cand.v[gl_WorkGroupID.x * SAMPLE_KEEP + lid] = stop[lid];
#else
    for (uint t = lid; t < SAMPLE_SLICE; t += 1024u) {
        uint tok = base + t;
        skeys[t] = tok < p.n_vocab ? sample_key(p.logits.v[tok], tok) : 0ul;
    }
    barrier();
    sample_sort(lid);
    if (lid < SAMPLE_KEEP) p.cand.v[gl_WorkGroupID.x * SAMPLE_KEEP + lid] = skeys[lid];
#endif
}
