// BF16 weights. Unit = 8 weights (one 16-byte load).
// Unit decoder: needs x4(i) from the including skeleton.
#include "wbuf.glsl"
uint xsel;
vec4 x4(uint i) { return x4c(xsel, i); }
float unit_dot(uint64_t ra, uint u) {
    uvec4 q = W128(ra).v[u];
    vec4 a = vec4(uintBitsToFloat(q.x << 16), uintBitsToFloat(q.x & 0xFFFF0000u),
                  uintBitsToFloat(q.y << 16), uintBitsToFloat(q.y & 0xFFFF0000u));
    vec4 b = vec4(uintBitsToFloat(q.z << 16), uintBitsToFloat(q.z & 0xFFFF0000u),
                  uintBitsToFloat(q.w << 16), uintBitsToFloat(q.w & 0xFFFF0000u));
    return dot(a, x4(2u * u)) + dot(b, x4(2u * u + 1u));
}
#include "unit_percol.glsl"
