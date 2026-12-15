// Indexer block scores for one token: for every complete block b < nv = (pos + 1) / 4,
//   score[b] = scale · Σ_hh max(iq[hh] · pooled[b], 0)      (4 heads × 128, f16 pooled keys)
// Grid: ceil(max blocks / 64) workgroups × 256 threads; wave w of workgroup g scores blocks 64g + 8w .. +7.
// Workgroups past nv exit at once, so the grid is fixed and the commands replay for every position.
#include "common.glsl"
#ifdef TUNE_SCORE
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint BLOCKS = 8u;
#define TILE ((gl_WorkGroupSize.x / 32u) * BLOCKS)
#else
layout(local_size_x = 256) in;
#define BLOCKS 8u
#define TILE 64u
#endif
layout(push_constant, scalar) uniform P {
    U32Buf step;    // u32[0] = position
    F32Buf iq;      // f32[512]
    F16Buf pooled;  // f16 [block][128]
    F32Buf score;   // out f32[block]
    float scale;
    uint stride;    // blocks between the columns' score arrays
} p;
shared float qs[512];
#include "ordered_sum.glsl"
void main() {
    uint col = gl_WorkGroupID.y;   // verify window: column col at position pos + col, iq [col][512]
    uint pos = p.step.v[0] + col;
    uint nv = (pos + 1u) / 4u;
    uint base = gl_WorkGroupID.x * TILE;
    if (base >= nv) return;
    uint i = gl_LocalInvocationIndex;
#ifdef TUNE_SCORE
    for (uint t = i; t < 512u; t += gl_WorkGroupSize.x) qs[t] = p.iq.v[512u * col + t];
#else
    qs[i] = p.iq.v[512u * col + i];
    qs[i + 256u] = p.iq.v[512u * col + i + 256u];
#endif
    barrier();
    uint l = gl_SubgroupInvocationID;
    for (uint k = 0u; k < BLOCKS; k++) {
        uint b = base + gl_SubgroupID * BLOCKS + k;
        if (b >= nv) break;
        uint o = b * 128u + 4u * l;
        vec4 kv = vec4(float(p.pooled.v[o]), float(p.pooled.v[o + 1u]), float(p.pooled.v[o + 2u]),
                       float(p.pooled.v[o + 3u]));
        float s = 0.0;
        [[unroll]] for (uint hh = 0u; hh < 4u; hh++) {
            uint qo = hh * 128u + 4u * l;
            float d = subgroupAdd(dot(kv, vec4(qs[qo], qs[qo + 1u], qs[qo + 2u], qs[qo + 3u])));
            s = ordered_sum(s, max(d, 0.0));
        }
        s *= p.scale;
        if (l == 0u) p.score.v[col * p.stride + b] = s > 0.0 ? s : 0.0;
    }
}
