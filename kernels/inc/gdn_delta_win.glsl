// GDN gated delta rule for a verify window of `cols` columns (TODO 6.3 / 6.4), same arithmetic per column as
// gdn_delta.comp. Grid (4, 32): y = value head j, x = block of 32 rows; 128 threads = 4 waves × 8 rows.
// The state is NOT advanced by this window's columns. Each row is read once; the accepted prefix of the
// previous window (n = step word 2 columns, inputs in st_qkv / st_ba) is applied and written back (the lazy
// commit, only if n > 0), then this window's columns run on the row in registers and only write o.
//   beta = sigmoid(ba[j]);  decay = exp(softplus(ba[32 + j] + dt_bias[j]) · a[j])
//   s = decay · S_r;  d = (v_r − s·k) · beta;  S_r = s + k d;  o_r = (S_r · q) / sqrt(128)
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifdef TUNE_DELTA
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint ROWS = 8u;
#else
layout(local_size_x = 128) in;
#endif
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer V4Buf { vec4 v[]; };
layout(push_constant, scalar) uniform P {
    V4Buf s;        // f32[32 × 128 × 128]
    U32Buf step;    // u32[2] = columns of the previous window to commit (0..4)
    V4Buf qkv;      // f32[cols][8192] conv output of this window: q | k | v
    F32Buf ba;      // f32[cols][64]
    V4Buf st_qkv;   // f32[4][8192] conv output of the previous window
    F32Buf st_ba;   // f32[4][64]
    F32Buf dt_bias; // f32[32]
    F32Buf a;       // f32[32]
    F32Buf o;       // out f32[cols][4096]
    uint cols;
    uint pad;
} p;
void gate(F32Buf ba, uint col, uint j, out float beta, out float decay) {
    beta = 1.0 / (1.0 + exp(-ba.v[64u * col + j]));
    precise float sx = ba.v[64u * col + 32u + j] + p.dt_bias.v[j];
    precise float sp = sx > 20.0 ? sx : log(1.0 + exp(sx));
    decay = exp(sp * p.a.v[j]);
}
void main() {
    uint j = gl_WorkGroupID.y, h = j % 16u, lane = gl_SubgroupInvocationID;
    uint n = min(p.step.v[2], 4u);
    float beta_c[4], decay_c[4], beta_n[4], decay_n[4];
    vec4 k_c[4], k_n[4], q_n[4];
    for (uint i = 0u; i < n; i++) {
        gate(p.st_ba, i, j, beta_c[i], decay_c[i]);
        k_c[i] = p.st_qkv.v[2048u * i + 512u + h * 32u + lane];
    }
    for (uint i = 0u; i < p.cols; i++) {
        gate(p.ba, i, j, beta_n[i], decay_n[i]);
        q_n[i] = p.qkv.v[2048u * i + h * 32u + lane];
        k_n[i] = p.qkv.v[2048u * i + 512u + h * 32u + lane];
    }
    F32Buf vc = F32Buf(uint64_t(p.st_qkv) + 4096u * 4u);
    F32Buf vn = F32Buf(uint64_t(p.qkv) + 4096u * 4u);
#ifdef TUNE_DELTA
    // Wave32 owns each reduction. Only the number of rows per wave and waves per group vary.
    uint r0 = (gl_WorkGroupID.x * (gl_WorkGroupSize.x / 32u) + gl_SubgroupID) * ROWS;
    [[unroll]] for (uint rr = 0u; rr < ROWS; rr++) {
#else
    uint r0 = gl_WorkGroupID.x * 32u + gl_SubgroupID * 8u;
    [[unroll]] for (uint rr = 0u; rr < 8u; rr++) {
#endif
        uint r = r0 + rr;
        uint idx = (j * 128u + r) * 32u + lane;
        vec4 s = p.s.v[idx];
        for (uint i = 0u; i < n; i++) {
            s = s * decay_c[i];
            float kv = subgroupAdd(dot(s, k_c[i]));
            float d = (vc.v[8192u * i + j * 128u + r] - kv) * beta_c[i];
            s += k_c[i] * d;
        }
        if (n > 0u) p.s.v[idx] = s;
        for (uint i = 0u; i < p.cols; i++) {
            s = s * decay_n[i];
            float kv = subgroupAdd(dot(s, k_n[i]));
            float d = (vn.v[8192u * i + j * 128u + r] - kv) * beta_n[i];
            s += k_n[i] * d;
            float o = subgroupAdd(dot(s, q_n[i]));
            if (lane == 0u) p.o.v[4096u * i + j * 128u + r] = o * (1.0 / sqrt(128.0));
        }
    }
}
