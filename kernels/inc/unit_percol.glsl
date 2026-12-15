// Fallback for unit decoders that still define `float unit_dot(ra, u)` over `x4(i)`: one full decode per column.
void unit_dots(uint64_t ra, uint u) {
    [[unroll]] for (uint c = 0u; c < NCOL; c++) {
        xsel = c;
        ud[c] = unit_dot(ra, u);
    }
}
