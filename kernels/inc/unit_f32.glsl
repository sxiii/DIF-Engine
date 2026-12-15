// F32 weights. Unit = 4 weights.
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer WF4 { vec4 v[]; };
float unit_dot(uint64_t ra, uint u) { return dot(WF4(ra).v[u], x4(u)); }
#include "unit_percol.glsl"
