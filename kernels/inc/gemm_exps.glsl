// Expert GEMM of the prefill with exact weights in two products (TODO X1), for quants whose weight is a
// scale per 32-column sub-block times a value an f16 holds exactly (IQ4_XS: d · (ls − 32) times a table
// value; the product of the two integers can need 12 bits, so inc/gemm_expi.glsl's form does not fit):
//   C[pair][r] = Σ_sub-blocks s[r][j] · Σ_k v[r][k] · B[pair][k]
// Only the activation is split (inc/f16split.glsl). Per sub-block (two k-steps) the hi and the lo products
// are summed apart from zero, scaled by the rows' s and added to running sums; the lo sum is scaled by
// 1 / 4096 at the end. Against inc/gemm_exp.glsl with split operands: 2 products instead of 3 per k-step,
// no weight rounding, and 4 component-wise scalings per accumulator and super-block half.
// Work items, waves and jobs as there. Weight type from an `inc/w16s_*.glsl` included after this file.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
layout(local_size_x = 256) in;
layout(push_constant, scalar) uniform P {
    uint64_t w;        // expert 0, row 0
    uint64_t w_stride; // bytes per expert
    U32Buf items;      // u32[items][4] from pf_moe_sort
    uint64_t b;        // f16 pair tiles, hi parts
    uint64_t c;        // f32[pair][c_stride]
    uint row_bytes;
    uint K;            // multiple of 256
    uint c_stride;
    uint pad;
    uint64_t b_lo;     // lo pair tiles
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// Shared memory under 32 KB (two workgroups per compute unit): half a super-block at a time.
shared float16_t lds[8 * 64 * 16];    // [k-step][row][16] values of half a super-block
shared float lds_s[4 * 64];           // [sub-block][row] scales
float wq[16];   // w16s: the group's values
float wsc;      // and the scale of its sub-block
void w16s(uint64_t ra, uint g);
void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u], cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;                      // uniform per workgroup
    uint L = gl_LocalInvocationIndex, wave = L / 32u, row = L / 4u, c4 = L % 4u;
    uint it = wave & 3u, pb = wave >> 2, npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;   // uniform per wave
    bool live = nacc != 0u;
    ACC zero = ACC(0.0), th[4], tl[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        th[i] = zero;
        tl[i] = zero;
    }
    uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(mt * 64u + row) * uint64_t(p.row_bytes);
    A16 B = A16(p.b), BL = A16(p.b_lo);
    uint kg = p.K / 16u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    for (uint kh = 0u; kh < kg / 8u; kh++) {
        // thread = one row × 32 columns = sub-block c4 of this half
        [[unroll]] for (uint j = 0u; j < 2u; j++) {
            uint ks = c4 * 2u + j;
            w16s(ra, kh * 8u + ks);
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                f16vec2 h = f16vec2(vec2(wq[2u * i], wq[2u * i + 1u]));
                uint o = (ks * 64u + row) * 16u + 2u * i;
                lds[o] = h.x;
                lds[o + 1u] = h.y;
            }
        }
        lds_s[c4 * 64u + row] = wsc;
        barrier();
        if (live) {
            for (uint sj = 0u; sj < 4u; sj++) {
                MA a0, a1;
                coopMatLoad(a0, lds, (2u * sj * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(a1, lds, ((2u * sj + 1u) * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                // every column (pair) gets the 16 rows' scales: stride 0
                ACC s;
                coopMatLoad(s, lds_s, sj * 64u + 16u * it, 0u, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    if (i < nacc) {
                        MB b0, b1, n0, n1;
                        uint o = bo[i] + (kh * 8u + 2u * sj) * 1024u;
                        coopMatLoad(b0, B.v, o, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        coopMatLoad(n0, BL.v, o, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        coopMatLoad(b1, B.v, o + 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        coopMatLoad(n1, BL.v, o + 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        ACC h = coopMatMulAdd(a0, b0, zero), l = coopMatMulAdd(a0, n0, zero);
                        h = coopMatMulAdd(a1, b1, h);
                        l = coopMatMulAdd(a1, n1, l);
                        th[i] = th[i] + h * s;
                        tl[i] = tl[i] + l * s;
                    }
                }
            }
        }
        barrier();
    }
    if (live) {
        F32Buf C = F32Buf(p.c);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            if (i < nacc) {
                th[i] = th[i] + tl[i] * (1.0 / 4096.0);
                coopMatStore(th[i], C.v, pq[i] * p.c_stride + mt * 64u + 16u * it, p.c_stride, gl_CooperativeMatrixLayoutColumnMajor);
            }
        }
    }
}
