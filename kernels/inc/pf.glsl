// Prefill chunk kernels (TODO 7.1): shared helpers. Per-token buffers are token-major f32 ("columns back to
// back", as in the verify window); GEMM inputs are additionally written as f16 tiles (pack16 layout):
//   tile16(t, k, kg) = index of activation k of token t in a buffer with K = 16 kg
uint tile16(uint t, uint k, uint kg) { return (((t >> 6) * kg + (k >> 4)) * 64u + (t & 63u)) * 16u + (k & 15u); }
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "f16split.glsl"
layout(buffer_reference, scalar, buffer_reference_align = 2) writeonly buffer H16 { uint16_t v[]; };
// stores v as f16 at index i of `hi` and, if `lo` is not 0, its lo part at the same index of `lo`
void put16(uint64_t hi, uint64_t lo, uint i, float v) {
    vec2 hs = lo != 0ul ? split_hi(vec2(v, 0.0)) : vec2(v, 0.0);
    H16(hi).v[i] = uint16_t(h2(hs) & 0xFFFFu);
    if (lo != 0ul) H16(lo).v[i] = uint16_t(lo2(vec2(v, 0.0), hs) & 0xFFFFu);
}
