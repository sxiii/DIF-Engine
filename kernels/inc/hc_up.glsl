// Fused HC mixer, part B (TODO 5.2): lo, inj and the stream scales come from part A's `fin`;
// g = W_up · lo for the rows of this workgroup's positions in all 4 streams; then per position i
//   r_s = res_in[s][i] + (combine ? outv[i] · 2 sigmoid(inj_prev[s]) : 0)   (same r as part A)
//   res_out[s][i] = r_s;  mixed[i] = (1/4) Σ_s r_s · scale[s] · gamma[s][i] · sigmoid(g_s[i])
// Workgroup x handles positions [POS x, POS x + POS); workgroup 0 copies inj to inj_out. res_out and
// inj_out must not alias res_in / inj_prev.
// Columns (TODO 6.3, spec constant NCOL): fin [264], res / res_out [8192], outv / mixed [2048] and
// inj / inj_out [4] hold NCOL copies back to back; each weight unit is fetched once for all columns and
// every column runs the arithmetic of the single-column kernel in the same order.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#include "wbuf.glsl"
#define POS 4u
layout(constant_id = 0) const uint LPR = 16;
layout(constant_id = 1) const uint NCOL = 1;
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    F32Buf fin;      // f32[264] from part A: lo[256] | inj[4] | scale[4]
    uint64_t w;      // up rows (8192), K = 256
    F32Buf res;      // f32[8192] residual in
    F32Buf outv;     // f32[2048] or 0
    F32Buf inj;      // f32[4] inject logits of outv
    F32Buf gamma;    // f32[8192]
    uint64_t pad0;
    F32Buf res_out;  // out f32[8192]
    F32Buf mixed;    // out f32[2048]
    F32Buf inj_out;  // out f32[4], or 0 (final mixer)
    uint row_bytes;
    uint units;      // units per row (K = 256)
    uint rows_down;  // 256 + n_inj
    uint pad;
} p;
shared vec4 lo[NCOL * 64];   // vec4 elements: one 16-byte LDS read per x4c
shared float gs[NCOL * 4 * POS];
vec4 x4c(uint c, uint i) { return lo[c * 64u + i]; }
float ud[NCOL];
void unit_dots(uint64_t ra, uint u);
void main() {
    uint t = gl_LocalInvocationIndex, i0 = gl_WorkGroupID.x * POS;
    uint R = p.rows_down;
    [[unroll]] for (uint col = 0u; col < NCOL; col++) {
        lo[col * 64u + (t >> 2)][t & 3u] = p.fin.v[col * 264u + t];
        if (gl_WorkGroupID.x == 0u && t < R - 256u && uint64_t(p.inj_out) != 0ul)
            p.inj_out.v[4u * col + t] = p.fin.v[col * 264u + 256u + t];
    }
    barrier();
    uint lane = t % LPR, rpp = 256u / LPR;
    for (uint q0 = 0u; q0 < 4u * POS; q0 += rpp) {
        uint q = q0 + t / LPR;           // local row: stream q / POS, position i0 + q % POS
        if (q >= 4u * POS) break;
        uint row = (q / POS) * 2048u + i0 + q % POS;
        uint64_t ra = p.w + uint64_t(row) * uint64_t(p.row_bytes);
        float acc[NCOL];
        [[unroll]] for (uint col = 0u; col < NCOL; col++) acc[col] = 0.0;
        for (uint u = lane; u < p.units; u += LPR) {
            unit_dots(ra, u);
            [[unroll]] for (uint col = 0u; col < NCOL; col++) acc[col] += ud[col];
        }
        [[unroll]] for (uint col = 0u; col < NCOL; col++) {
            float a = acc[col];
            for (uint o = LPR / 2u; o > 0u; o >>= 1u) a += subgroupShuffleXor(a, o);
            if (lane == 0u) gs[col * 4u * POS + q] = a;
        }
    }
    barrier();
    // epilogue: one lane per (column, position, stream): t = 16 col + 4 pos + s. The four streams of a
    // position sit in one quad; lane s = 0 adds them in stream order. (Serial over the streams on 4 lanes
    // this cost 2 µs per extra column.)
    if (t < 4u * POS * NCOL) {
        uint col = t / (4u * POS), pos = (t / 4u) % POS, s = t & 3u, i = i0 + pos;
        uint fb = col * 264u, k = 2048u * s + i;
        float r = p.res.v[8192u * col + k];
        if (uint64_t(p.outv) != 0ul) r += p.outv.v[2048u * col + i] * (2.0 * (1.0 / (1.0 + exp(-p.inj.v[4u * col + s]))));
        p.res_out.v[8192u * col + k] = r;
        float xn = r * p.fin.v[fb + 260u + s] * p.gamma.v[k];
        float a = xn * (1.0 / (1.0 + exp(-gs[col * 4u * POS + s * POS + pos])));
        float a1 = subgroupShuffleXor(a, 1u), a2 = subgroupShuffleXor(a, 2u), a3 = subgroupShuffleXor(a, 3u);
        if (s == 0u) p.mixed.v[2048u * col + i] = (((a + a1) + a2) + a3) / 4.0;
    }
}
