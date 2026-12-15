// Expert GEMM of the prefill with exact weights in two products (TODO X1), for K-quants whose weight is
// d · (sc · q) − dmin · m with integers that an f16 holds exactly (Q4_K: sc · q ≤ 945):
//   C[pair][r] = Σ_blocks d[r][b] · Σ_k (sc · q)[r][k] · B[pair][k]  −  dmin[r][b] · Σ_j m[r][b][j] · S[pair][b][j]
// The weight operand is exact, so only the activation is split (inc/f16split.glsl): hi and lo products go
// into their own accumulators per 256-column super-block, which are then scaled by the rows' d. S = sum
// of the activations of a 32-column sub-block,
// passed as mean (S / 32) in hi | lo parts by pf_subsum.comp; the m operand carries 32 · m | m / 128.
// Against inc/gemm_exp.glsl with split operands: 2 products instead of 3 per k-step, no weight rounding.
// Work items, waves and jobs as there. Weight type from an `inc/w16i_*.glsl` included after this file.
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
    uint64_t s;        // f16[pair][K / 256][16]: sub-block means, hi in 0 .. 7, lo in 8 .. 15
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
// Shared memory stays under 32 KB (two workgroups per compute unit; 35.8 KB cost 27 ms per chunk): the
// integers are decoded half a super-block (8 k-steps) at a time.
shared float16_t lds[8 * 64 * 16];    // [k-step][row][16] integers of half a super-block
shared float16_t lds_m[64 * 16];      // [row][16]: 32 · m of the 8 sub-blocks, then m / 128
shared float lds_d[64], lds_dm[64];   // d and dmin of the super-block per row
float wq[16];   // w16i: the group's integers,
vec2 wdm;       // (d, dmin) of its super-block
uint wmin;      // and m of its sub-block
void w16i(uint64_t ra, uint g);
void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u], cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;                      // uniform per workgroup
    uint L = gl_LocalInvocationIndex, wave = L / 32u, row = L / 4u, c4 = L % 4u;
    uint it = wave & 3u, pb = wave >> 2, npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;   // uniform per wave
    bool live = nacc != 0u;
    ACC acc[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) acc[i] = ACC(0.0);
    uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(mt * 64u + row) * uint64_t(p.row_bytes);
    A16 B = A16(p.b), BL = A16(p.b_lo), S = A16(p.s);
    uint kg = p.K / 16u, nb = p.K / 256u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    ACC ba[4], bl[4];
    for (uint kh = 0u; kh < 2u * nb; kh++) {
        uint kb = kh >> 1, hf = kh & 1u;
        // thread = one row × 32 columns = sub-block 4 hf + c4 of the super-block
        [[unroll]] for (uint j = 0u; j < 2u; j++) {
            uint ks = c4 * 2u + j;
            w16i(ra, kh * 8u + ks);
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                f16vec2 h = f16vec2(vec2(wq[2u * i], wq[2u * i + 1u]));
                uint o = (ks * 64u + row) * 16u + 2u * i;
                lds[o] = h.x;
                lds[o + 1u] = h.y;
            }
        }
        uint sj = 4u * hf + c4;
        lds_m[row * 16u + sj] = float16_t(float(32u * wmin));
        lds_m[row * 16u + 8u + sj] = float16_t(float(wmin) * (1.0 / 128.0));
        if (kh % 2u == 0u && c4 == 0u) {
            lds_d[row] = wdm.x;
            lds_dm[row] = wdm.y;
        }
        barrier();
        if (live) {
            if (hf == 0u) {
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    ba[i] = ACC(0.0);
                    bl[i] = ba[i];
                }
            }
            for (uint ks = 0u; ks < 8u; ks++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am;
                coopMatLoad(am, lds, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    if (i < nacc) {
                        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm, bn;
                        uint o = bo[i] + (kh * 8u + ks) * 1024u;
                        coopMatLoad(bm, B.v, o, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        coopMatLoad(bn, BL.v, o, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        ba[i] = coopMatMulAdd(am, bm, ba[i]);
                        bl[i] = coopMatMulAdd(am, bn, bl[i]);
                    }
                }
            }
            if (hf == 1u) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> mm;
                coopMatLoad(mm, lds_m, 16u * it * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                // every column (pair) gets the 16 rows' scales: stride 0
                ACC d, dm;
                coopMatLoad(d, lds_d, 16u * it, 0u, gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(dm, lds_dm, 16u * it, 0u, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    if (i < nacc) {
                        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> sm;
                        coopMatLoad(sm, S.v, (pq[i] * nb + kb) * 16u, nb * 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        ACC ma = coopMatMulAdd(mm, sm, ACC(0.0));
                        acc[i] = acc[i] + (ba[i] + bl[i] * (1.0 / 4096.0)) * d - ma * dm;
                    }
                }
            }
        }
        barrier();
    }
    if (live) {
        F32Buf C = F32Buf(p.c);
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            if (i < nacc)
                coopMatStore(acc[i], C.v, pq[i] * p.c_stride + mt * 64u + 16u * it, p.c_stride, gl_CooperativeMatrixLayoutColumnMajor);
        }
    }
}
