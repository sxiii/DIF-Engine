// Fused HC mixer, part A (TODO 5.2): [combine] + stream RMS norm + down(+inject) mat-vec, split over K.
// Workgroup (g, c) takes K slice c (512 floats; stream s = c / 4) and rows [g · 256/LPR, ...):
//   r = res_in + (combine ? outv · 2 sigmoid(inj_prev[s]) : 0);  x = r · gamma   (slice in LDS)
//   part[c][row] = W[row, slice c] · x;   ssp[c] = Σ r² over the slice (written by g = 0)
// The RMS scale is a scalar per stream, so it moves out of the dot: W (r · scale · gamma) = scale · W (r · gamma).
// The last workgroup to finish (atomic counter, then reset to 0) reduces in a fixed order:
//   scale[s] = 1 / sqrt(Σ_{c of s} ssp[c] / 2048 + eps);  li[j] = Σ_c scale[c / 4] · part[c][j]
//   lo[j] = silu(li[j] / 4) (j < 256);  inj_out[j] = li[256 + j] / 4
// and writes lo | inj_out | scale to `fin` (f32[256 + 4 + 4]). Part B (inc/hc_up.glsl) reads `fin`.
// Columns (TODO 6.3, spec constant NCOL): every per-token buffer holds NCOL copies back to back (res [8192],
// outv [2048], inj [4], part [16 · (rows + 1)], fin [264]); each weight unit is fetched once and used for all
// columns, and every column runs the arithmetic of the single-column kernel in the same order.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#include "wbuf.glsl"
#define SLICE 512u
#define NSLICE 16u
layout(constant_id = 0) const uint LPR = 32;
layout(constant_id = 1) const uint NCOL = 1;
layout(local_size_x = 256) in;
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) coherent buffer CU32 { uint v[]; };
layout(push_constant, scalar) uniform P {
    F32Buf res;      // f32[8192] residual in
    F32Buf outv;     // f32[2048] sublayer output to combine, or 0
    F32Buf inj;      // f32[4] its inject logits
    F32Buf gamma;    // f32[8192]
    uint64_t w;      // down(+inject) rows, K = 8192
    CF32 part;       // f32[16][rows] partial dots, then f32[16] ssp
    CU32 counter;    // u32, 0 between dispatches
    F32Buf fin;      // out f32[264]: lo[256] | inj_out[4] | scale[4]
    uint row_bytes;
    uint units;      // units per full row
    uint rows;
    float eps;
} p;
shared vec4 xsf[NCOL * SLICE / 4u];   // vec4 elements: one 16-byte LDS read per x4c
shared float red[NCOL * 8];
shared bool is_last;
uint xbase4;
vec4 x4c(uint c, uint i) { return xsf[c * (SLICE / 4u) + (i - xbase4)]; }
float ud[NCOL];
void unit_dots(uint64_t ra, uint u);
void main() {
    uint t = gl_LocalInvocationIndex, c = gl_WorkGroupID.y, s = c / 4u, k0 = c * SLICE;
    bool comb = uint64_t(p.outv) != 0ul;
    uint ssp = NSLICE * p.rows, pc = NSLICE * (p.rows + 1u);   // pc = floats of `part` per column
    [[unroll]] for (uint col = 0u; col < NCOL; col++) {
        float g = comb ? 2.0 * (1.0 / (1.0 + exp(-p.inj.v[4u * col + s]))) : 0.0;
        float ss = 0.0;
        [[unroll]] for (uint j = 0u; j < SLICE / 256u; j++) {
            uint i = t + 256u * j, k = k0 + i;
            float r = p.res.v[8192u * col + k];
            if (comb) r += p.outv.v[2048u * col + (k & 2047u)] * g;
            ss += r * r;
            xsf[(col * SLICE + i) >> 2][i & 3u] = r * p.gamma.v[k];
        }
        if (gl_WorkGroupID.x == 0u) {        // uniform per workgroup
            ss = subgroupAdd(ss);
            if (subgroupElect()) red[col * 8u + gl_SubgroupID] = ss;
        }
    }
    barrier();
    if (gl_WorkGroupID.x == 0u && t == 0u) {
        [[unroll]] for (uint col = 0u; col < NCOL; col++) {
            float tot = 0.0;
            for (uint i = 0u; i < gl_NumSubgroups; i++) tot += red[col * 8u + i];
            p.part.v[col * pc + ssp + c] = tot;
        }
    }
    xbase4 = k0 / 4u;
    uint lane = t % LPR;
    uint row = gl_WorkGroupID.x * (256u / LPR) + t / LPR;
    uint su = p.units / NSLICE;          // units per slice
    float acc[NCOL];
    [[unroll]] for (uint col = 0u; col < NCOL; col++) acc[col] = 0.0;
    if (row < p.rows) {
        uint64_t ra = p.w + uint64_t(row) * uint64_t(p.row_bytes);
        for (uint u = c * su + lane; u < (c + 1u) * su; u += LPR) {
            unit_dots(ra, u);
            [[unroll]] for (uint col = 0u; col < NCOL; col++) acc[col] += ud[col];
        }
    }
    [[unroll]] for (uint col = 0u; col < NCOL; col++) {
        float a = acc[col];
        for (uint o = LPR / 2u; o > 0u; o >>= 1u) a += subgroupShuffleXor(a, o);
        if (lane == 0u && row < p.rows) p.part.v[col * pc + c * p.rows + row] = a;
    }
    // last workgroup: fixed-order reduction
    memoryBarrierBuffer();
    barrier();
    if (t == 0u) {
        uint n = gl_NumWorkGroups.x * gl_NumWorkGroups.y;
        is_last = atomicAdd(p.counter.v[0], 1u) == n - 1u;
    }
    barrier();
    if (!is_last) return;
    memoryBarrierBuffer();
    [[unroll]] for (uint col = 0u; col < NCOL; col++) {
        uint pb = col * pc, fb = col * 264u;
        vec4 sc;
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            float tot = p.part.v[pb + ssp + 4u * q] + p.part.v[pb + ssp + 4u * q + 1u] + p.part.v[pb + ssp + 4u * q + 2u] + p.part.v[pb + ssp + 4u * q + 3u];
            sc[q] = 1.0 / sqrt(tot / 2048.0 + p.eps);
        }
        for (uint j = t; j < p.rows; j += 256u) {
            float li = 0.0;
            for (uint q = 0u; q < NSLICE; q++) li += sc[q / 4u] * p.part.v[pb + q * p.rows + j];
            float v = li * 0.25;
            p.fin.v[fb + j] = j < 256u ? v / (1.0 + exp(-v)) : v;
        }
        if (t < 4u) p.fin.v[fb + 260u + t] = sc[t];
    }
    if (t == 0u) p.counter.v[0] = 0u;
}
