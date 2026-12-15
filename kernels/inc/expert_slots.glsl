// Each verification column routes eight distinct experts. The first slot for
// each expert owns all its products. Wave32 ballots give every lane the same
// ordered list of output slots, even when the expert has a different rank in
// each column. Ordinary row matvecs specialize to a single slot.
// The hit count is the same in every wave of the workgroup: the kernels branch on it once, outside their
// row loop (TODO K3; a per-column test inside the loop is turned into selects by the compiler, and then
// every workgroup computes NCOL columns whatever it serves).
uint collect_slots(uint b, uint expert, out uint slots[4]) {
    slots = uint[4](b, b, b, b);
    if (NCOL == 1u) return 1u;
    uint lane = gl_SubgroupInvocationID;
    uint id = lane < gl_NumWorkGroups.y ? U32Buf(p.ids).v[lane] : ~0u;
    uint matches = subgroupBallot(id == expert).x;
    if (uint(findLSB(matches)) != b) return 0u;
    uint n = 0u;
    while (matches != 0u && n < 4u) {
        slots[n++] = uint(findLSB(matches));
        matches &= matches - 1u;
    }
    return n;
}
