// f16 operands for the prefill GEMM (TODO 7.2), optionally in two parts.
//   h2(v)        f32 -> f16, round to nearest even (packHalf2x16 truncates on this driver: measured)
//   split_hi(v)  hi part of v as f32: v rounded to 11 significant bits, or to the subnormal grid of an f16
//                (exact in f16 either way)
//   lo2(v, hi)   f16((v - hi) · 4096): hi + lo / 4096 carries about 22 bits of v. The GEMM keeps the lo
//                products in their own accumulators and scales them by 1 / 4096 at the end.
#ifndef F16SPLIT_GLSL
#define F16SPLIT_GLSL
#define LO_SCALE 4096.0
uint h2(vec2 v) { return packFloat2x16(f16vec2(v)); }
// Veltkamp's split in f32 (c = 8193 v, hi = c - (c - v)): 3 operations instead of rebuilding the value of
// the rounded f16 from its bits (the compiler folds a conversion pair f32 -> f16 -> f32 into a no-op, TODO
// 4.9; the bit version cost 16 of the 111 ms of the expert GEMMs per chunk). On a tie hi may be the other
// neighbour than round-to-even picks: the writer must store f16(split_hi(v)), not f16(v). Below 2^-14 an
// f16 is subnormal (a multiple of 2^-24, and the conversion truncates): there hi = v rounded to that grid
// ((v + 0.75) - 0.75), which converts exactly. A tensor of small weights (ssm_beta_alpha) lives there.
vec2 split_hi(vec2 v) {
    precise vec2 c = v * 8193.0;
    precise vec2 d = c - v;
    precise vec2 h = c - d;
    precise vec2 t = v + 0.75;
    precise vec2 s = t - 0.75;
    return mix(h, s, lessThan(abs(v), vec2(6.103515625e-05)));
}
uint lo2(vec2 v, vec2 hi) {
    precise vec2 r = v - hi;
    return h2(r * LO_SCALE);
}
#endif
