// Prefill GDN delta rule (TODO 7.4): the tokens of a chunk in sequence on the state in registers, same
// formula as gdn_delta.comp. Grid (4, 32): y = value head j, x = block of 32 rows; 4 waves × 8 rows, a row =
// 32 lanes × vec4. Each row of the state is read once, updated n times and written once.
//   beta = sigmoid(ba[j]);  decay = exp(softplus(ba[32 + j] + dt_bias[j]) · a[j])
//   s = decay · S_r;  d = (v_r − s·k) · beta;  S_r = s + k d;  o_r = (S_r · q) / sqrt(128)
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifdef TUNE_WG
layout(local_size_x_id = 0) in;
#else
layout(local_size_x = 128) in;
#endif
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4Buf { vec4 v[]; };
layout(push_constant, scalar) uniform P {
    V4Buf s;        // f32[32 × 128 × 128]
    V4Buf qkv;      // f32[T][8192] conv output: q | k | v
    F32Buf ba;      // f32[T][ba_stride]
    F32Buf dt_bias; // f32[32]
    F32Buf a;       // f32[32]
    F32Buf o;       // out f32[T][4096], 16-byte aligned
    uint n;         // tokens that advance the state
    uint ba_stride;
    uint n_all;     // tokens of the chunk: o of the padding n .. n_all is zeroed
    uint pad;
} p;
void main() {
    uint j = gl_WorkGroupID.y, h = j % 16u, lane = gl_SubgroupInvocationID;
#ifdef TUNE_WG
    uint r0 = (gl_WorkGroupID.x * (gl_WorkGroupSize.x / 32u) + gl_SubgroupID) * 8u;
#else
    uint r0 = gl_WorkGroupID.x * 32u + gl_SubgroupID * 8u;
#endif
    uint idx0 = (j * 128u + r0) * 32u + lane;
    vec4 s[8];
    [[unroll]] for (uint rr = 0u; rr < 8u; rr++) s[rr] = p.s.v[idx0 + 32u * rr];
    // The inputs of token t + 1 are loaded while token t is computed (a wave waits for a load only when it
    // uses the value; loading at the point of use made every token wait for its own q, k, v and gates).
    // v of the wave's 8 rows = two 16-byte loads; o leaves as two 16-byte stores from lane 0.
    V4Buf vv = V4Buf(uint64_t(p.qkv) + 4096u * 4u);
    V4Buf ov = V4Buf(uint64_t(p.o));
    uint vo = (j * 128u + r0) / 4u;
    #define LOAD(t) \
        nb = p.ba.v[p.ba_stride * (t) + j]; \
        na = p.ba.v[p.ba_stride * (t) + 32u + j]; \
        nq = p.qkv.v[2048u * (t) + h * 32u + lane]; \
        nk = p.qkv.v[2048u * (t) + 512u + h * 32u + lane]; \
        nv0 = vv.v[2048u * (t) + vo]; \
        nv1 = vv.v[2048u * (t) + vo + 1u];
    float nb, na, dtb = p.dt_bias.v[j], aj = p.a.v[j];
    vec4 nq, nk, nv0, nv1;
    LOAD(0u)
    for (uint t = 0u; t < p.n; t++) {
        float cb = nb, ca = na;
        vec4 q = nq, k = nk;
        float v[8] = float[8](nv0.x, nv0.y, nv0.z, nv0.w, nv1.x, nv1.y, nv1.z, nv1.w);
        uint tn = min(t + 1u, p.n - 1u);
        LOAD(tn)
        float beta = 1.0 / (1.0 + exp(-cb));
        float sx = ca + dtb;
        float sp = sx > 20.0 ? sx : log(1.0 + exp(sx));
        float decay = exp(sp * aj);
        float ov8[8];
        [[unroll]] for (uint rr = 0u; rr < 8u; rr++) {
            vec4 x = s[rr] * decay;
            float kv = subgroupAdd(dot(x, k));
            float d = (v[rr] - kv) * beta;
            x += k * d;
            s[rr] = x;
            ov8[rr] = subgroupAdd(dot(x, q)) * (1.0 / sqrt(128.0));
        }
        if (lane == 0u) {
            ov.v[1024u * t + vo] = vec4(ov8[0], ov8[1], ov8[2], ov8[3]);
            ov.v[1024u * t + vo + 1u] = vec4(ov8[4], ov8[5], ov8[6], ov8[7]);
        }
    }
    [[unroll]] for (uint rr = 0u; rr < 8u; rr++) p.s.v[idx0 + 32u * rr] = s[rr];
    if (lane == 0u) {
        for (uint t = p.n; t < p.n_all; t++) {
            ov.v[1024u * t + vo] = vec4(0.0);
            ov.v[1024u * t + vo + 1u] = vec4(0.0);
        }
    }
}
