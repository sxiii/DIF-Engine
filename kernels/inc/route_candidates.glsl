// Wave32, 8 waves. A winner is the largest logit, then the lowest expert id.
// Preserve the original softmax and weight sums exactly.
layout(constant_id = 0) const uint MODE = 1u;
shared float values[64];
shared uint experts[64];
shared float probs[64];
const float ROUTE_MIN = -1.0 / 0.0;
const uint NO_EXPERT = 0xffffffffu;
void choose(uint i, uint c, float l, float pr) {
    // Keep every selected id in range even if an upstream logit is NaN.
    l = isnan(l) ? ROUTE_MIN : l;
    bool taken = false;
    [[unroll]] for (uint n = 0u; n < 8u; n++) {
        float m = subgroupMax(taken ? ROUTE_MIN : l);
        uint who = subgroupMin(!taken && l == m ? i : NO_EXPERT);
        // Each round has its own slots, so no barrier is needed before writing.
        uint slot = 8u * n + gl_SubgroupID;
        if (who == i) {
            values[slot] = m;
            experts[slot] = i;
            if (MODE == 2u) probs[slot] = pr;
        }
        if (MODE == 1u) {
            // Combine eight wave winners, then remove only the global winner.
            barrier();
            float best = ROUTE_MIN;
            uint id = NO_EXPERT;
            [[unroll]] for (uint j = 0u; j < 8u; j++) {
                uint at = n * 8u + j;
                float v = values[at];
                if (v > best || (v == best && experts[at] < id)) {
                    best = v;
                    id = experts[at];
                }
            }
            if (i == id) {
                taken = true;
                p.ids.v[8u * c + n] = i;
                psel[n] = pr;
            }
        } else {
            taken = taken || i == who;
        }
    }
    if (MODE == 2u) {
        // A global top-eight expert must be in the first eight of its wave.
        // Merge those 64 distinct candidates in one wave, two per lane.
        barrier();
        if (gl_SubgroupID == 0u) {
            uint a = gl_SubgroupInvocationID, b = a + 32u;
            float va = values[a], vb = values[b];
            uint ia = experts[a], ib = experts[b];
            [[unroll]] for (uint n = 0u; n < 8u; n++) {
                float best = subgroupMax(max(va, vb));
                uint id = subgroupMin(min(va == best ? ia : NO_EXPERT,
                                         vb == best ? ib : NO_EXPERT));
                if (id == ia || id == ib) {
                    p.ids.v[8u * c + n] = id;
                    psel[n] = probs[id == ia ? a : b];
                }
                if (id == ia) { va = ROUTE_MIN; ia = NO_EXPERT; }
                if (id == ib) { vb = ROUTE_MIN; ib = NO_EXPERT; }
            }
        }
    }
}
