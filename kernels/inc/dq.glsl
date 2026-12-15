// Weight decode for the prefill GEMM (TODO 7.2): rows of a quantised matrix -> f16 in tile order.
// A tile is R = 16·TM rows; for row r and column group g (16 columns):
//   dst[((r / R) · kg + g) · R + r % R] = 16 × f16   (kg = K / 16)
// so the GEMM wave that owns a row tile reads one sequential stream. Rows in [rows, rows_pad) are zero.
// The type comes from an `inc/w16_*.glsl` included after this file: `void w16(uint64_t ra, uint g)` decodes
// columns 16g .. 16g + 15 of the row at `ra` into `wq[16]` with ggml's arithmetic order (bit-identical to
// the CPU dequantisers before the f16 rounding).
// Thread = one (row, g); grid x covers rows_pad · kg threads.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
layout(local_size_x = 256) in;
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer D128 { uvec4 v[]; };
layout(push_constant, scalar) uniform P {
    uint64_t w;      // row 0 of the matrix
    D128 dst;        // f16 tiles
    uint row_bytes;
    uint rows;
    uint rows_pad;   // multiple of R
    uint kg;         // K / 16
    uint R;          // rows per tile
    uint split;      // 1: also write the lo tiles (inc/f16split.glsl) behind the hi tiles
} p;
float wq[16];
void w16(uint64_t ra, uint g);
#include "f16split.glsl"
void main() {
    uint idx = gl_GlobalInvocationID.x;
    uint row = idx / p.kg, g = idx % p.kg;
    if (row >= p.rows_pad) return;
    [[unroll]] for (uint i = 0u; i < 16u; i++) wq[i] = 0.0;
    if (row < p.rows) w16(p.w + uint64_t(row) * uint64_t(p.row_bytes), g);
    uint e = ((row / p.R) * p.kg + g) * p.R + row % p.R;
    uint hb[8], lb[8];
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        vec2 v = vec2(wq[2u * i], wq[2u * i + 1u]);
        vec2 hs = p.split != 0u ? split_hi(v) : v;
        hb[i] = h2(hs);
        lb[i] = lo2(v, hs);
    }
    p.dst.v[2u * e] = uvec4(hb[0], hb[1], hb[2], hb[3]);
    p.dst.v[2u * e + 1u] = uvec4(hb[4], hb[5], hb[6], hb[7]);
    if (p.split != 0u) {
        // lo tiles follow the hi tiles
        uint el = e + p.rows_pad * p.kg;
        p.dst.v[2u * el] = uvec4(lb[0], lb[1], lb[2], lb[3]);
        p.dst.v[2u * el + 1u] = uvec4(lb[4], lb[5], lb[6], lb[7]);
    }
}
