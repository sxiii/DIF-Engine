// F32 weights.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer WF4 { vec4 v[]; };
void w16(uint64_t ra, uint g) {
    WF4 w = WF4(ra);
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        vec4 a = w.v[4u * g + i];
        wq[4u * i] = a.x; wq[4u * i + 1u] = a.y; wq[4u * i + 2u] = a.z; wq[4u * i + 3u] = a.w;
    }
}
