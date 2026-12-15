// Mat-vec skeleton: y[r] = dot(W[r, :], x) for r < rows, f32 activations, f32 accumulation.
// The weight type comes from an `inc/unit_*.glsl` included after this file: it defines
// `void unit_dots(uint64_t row_addr, uint u)`: the partial dot of "unit" u of one row with every column,
// written to `ud[c]`; it reads activations through `x4c(c, i)` (floats 4i .. 4i+3 of column c), which each
// skeleton defines. (Q8_0 decodes once for all columns in the source; the other decoders go through
// inc/unit_percol.glsl and leave that to the compiler, which measured the same.)
// LPR lanes cooperate on one row (LPR = 4, 8, 16 or 32 ≤ units per row); WG / LPR rows per
// workgroup (WG = 256, or 64 for matrices with few rows so the grid still fills the GPU); wave32. Reduction by xor-shuffles inside each LPR-lane cluster.
// Batched/indexed mode: grid y = slot b; slot b reads matrix e = (ids != 0 ? ids[b] : b) at
// w + e * w_stride, input x + b * x_stride floats, output y + b * y_stride floats. Plain calls: grid y = 1.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_shuffle : require
#include "wbuf.glsl"

layout(constant_id = 0) const uint LPR = 32;
layout(local_size_x_id = 1) in;
layout(constant_id = 1) const uint WG = 256;
// 1: four units per loop iteration (only pays when a lane has many simple units, e.g. the F32 router;
// for heavy decoders the extra registers cost more than the overlap gains).
// UNROLL requires NCOL = 1. Grid Z selects the column using the same pipeline as a single step.
layout(constant_id = 2) const uint UNROLL = 0;

// Columns (TODO 6.3): NCOL input vectors at x + c · x_col floats give NCOL outputs at y + c · y_col; each
// weight unit is fetched once from memory and reused from cache for every column. Every column runs the
// exact arithmetic of the single-column kernel, so its result is bit-identical.
layout(constant_id = 3) const uint NCOL = 1;

// Virtual lanes (TODO K5): VLPR > LPR makes each lane stand in for the VLPR / LPR lanes l + LPR j of the
// VLPR-lane form. It keeps one partial sum per stood-in lane (units l + LPR j, l + LPR j + VLPR, … in that
// lane's order) and joins them as that form's xor shuffles with offsets VLPR / 2 … LPR would (value of
// lane v < o after the step o = its own + lane v + o's), then shuffles over its LPR lanes. The result
// is the VLPR-lane form's bit for bit, so the lanes per row may follow the column count while a column
// keeps the bits of the single-column call (`--test matvec mv_virtual_lanes`). 0 = off. No UNROLL with it.
layout(constant_id = 4) const uint VLPR = 0;
const uint VL = VLPR > LPR ? VLPR : LPR;
const uint NV = VL / LPR;

// Argument struct (engine::matvec::MvArgs): 72 bytes.
layout(push_constant, scalar) uniform P {
    uint64_t w;        // address of row 0
    uint64_t x;        // f32[K], 16-byte aligned
    uint64_t y;        // f32[rows]
    uint row_bytes;
    uint units;        // units per row
    uint rows;
    uint x_div;        // slots per input step: slot b reads x + (b / x_div) · x_stride (0 means 1)
    uint64_t ids;      // u32[slots] expert ids, or 0
    uint64_t w_stride; // bytes between matrices
    uint x_stride;     // floats between slot inputs (0 = shared input)
    uint y_stride;     // floats between slot outputs
    uint x_col;        // floats between column inputs
    uint y_col;        // floats between column outputs
} p;

layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer XV4 { vec4 v[]; };

uint64_t x0;
vec4 x4c(uint c, uint i) { return XV4(x0 + uint64_t(4u * c * p.x_col)).v[i]; }   // floats 4i .. 4i+3 of column c
float ud[NCOL];

void unit_dots(uint64_t ra, uint u);

#include "ordered_sum.glsl"

void main() {
    uint lane = gl_LocalInvocationIndex % LPR;
    uint row = gl_WorkGroupID.x * (WG / LPR) + gl_LocalInvocationIndex / LPR;
    uint b = gl_WorkGroupID.y;
    uint e = p.ids != 0ul ? U32Buf(p.ids).v[b] : b;
    uint col0 = UNROLL != 0u ? gl_WorkGroupID.z : 0u;
    x0 = p.x + uint64_t(4u * (b / max(p.x_div, 1u)) * p.x_stride) + uint64_t(4u * col0 * p.x_col);
    float acc[NCOL];
    [[unroll]] for (uint c = 0u; c < NCOL; c++) acc[c] = 0.0;
    if (row < p.rows && NV > 1u) {
        uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(row) * uint64_t(p.row_bytes);
        float av[NV][NCOL];
        [[unroll]] for (uint j = 0u; j < NV; j++) {
            [[unroll]] for (uint c = 0u; c < NCOL; c++) av[j][c] = 0.0;
            for (uint u = lane + LPR * j; u < p.units; u += VL) {
                unit_dots(ra, u);
                [[unroll]] for (uint c = 0u; c < NCOL; c++) av[j][c] += ud[c];
            }
        }
        [[unroll]] for (uint h = NV / 2u; h > 0u; h >>= 1u)
            [[unroll]] for (uint j = 0u; j < h; j++)
                [[unroll]] for (uint c = 0u; c < NCOL; c++) av[j][c] = ordered_sum(av[j][c], av[j + h][c]);
        [[unroll]] for (uint c = 0u; c < NCOL; c++) acc[c] = av[0][c];
    } else if (row < p.rows) {
        uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(row) * uint64_t(p.row_bytes);
        // 4 units per iteration: independent loads in flight together (the trip count is a runtime value,
        // so the compiler does not unroll on its own)
        uint u = lane;
        if (UNROLL != 0u)
            for (; u + 3u * LPR < p.units; u += 4u * LPR) {
                unit_dots(ra, u);
                float a0 = ud[0];
                unit_dots(ra, u + LPR);
                float a1 = ud[0];
                unit_dots(ra, u + 2u * LPR);
                float a2 = ud[0];
                unit_dots(ra, u + 3u * LPR);
                acc[0] += (a0 + a1) + (a2 + ud[0]);
            }
        for (; u < p.units; u += LPR) {
            unit_dots(ra, u);
            [[unroll]] for (uint c = 0u; c < NCOL; c++) acc[c] += ud[c];
        }
    }
    [[unroll]] for (uint c = 0u; c < NCOL; c++) {
        float a = acc[c];
        for (uint o = LPR / 2u; o > 0u; o >>= 1u) a = ordered_sum(a, subgroupShuffleXor(a, o));
        if (lane == 0u && row < p.rows) F32Buf(p.y).v[(col0 + c) * p.y_col + b * p.y_stride + row] = a;
    }
}
