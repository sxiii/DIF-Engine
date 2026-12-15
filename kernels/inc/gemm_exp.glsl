// Expert GEMM for the prefill (TODO 7.3): C[pair][m] = Σ_k W_e[m][k] · B[pair][k] for the pairs of one
// work item (one expert, ≤ 128 pairs in runs of 16), f16 operands on the WMMA path, f32 accumulation.
// Workgroup (item, row tile of 64 rows) = 8 waves; wave w owns 16 rows and up to 4 pair tiles (see main).
// The expert's weights are decoded once per workgroup, 256 columns at a time, into shared memory
// ([k-step][row][16] f16 = 32 KB; thread = one row × 64 columns), and every wave multiplies from there:
// nothing decoded goes through DRAM, and an expert is decoded once for all of its tokens.
// Weight type from an `inc/w16_*.glsl` included after this file. B = pair tiles from pf_moe_gather / pack16.
// SPLIT (spec constant 0): operands in two f16 parts (inc/f16split.glsl), 3 products, lo products in their
// own accumulators; the shared tile then holds 128 columns of hi and of lo parts.
// AHEAD (spec constant 1, TODO F25; SPLIT 0 only; the prefill passes 1): 0 = a pair tile is loaded when its product needs it —
// F24's captures show a wave waiting 240-470 ns for every one of them, 61 % of its time at runs of 64.
// 1, 2 or 4 = the pair tiles of that many k-steps are in flight: a step's tiles were loaded AHEAD steps
// earlier (the first ones before the first decode), and its slots are refilled at once with the tiles of
// step + AHEAD. The k loop is unrolled by AHEAD so that every slot is a fixed register group. The
// accumulators take the same products in the same order: bit-identical to AHEAD 0.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
layout(local_size_x = 256) in;
layout(constant_id = 0) const uint SPLIT = 0;
layout(constant_id = 1) const uint AHEAD = 0;
// WAHEAD (spec constant 2, with AHEAD and where the includer defines W16_RAW): 1 = a thread loads the
// words of its next weight block before the products of the present one and decodes them from registers
// after the barrier — F28: the wait for those loads at the start of a block is 9-16 % of a wave slot.
// After the last block the last one is loaded again (read, not used). The same values: the same bits.
layout(constant_id = 2) const uint WAHEAD = 0;
const bool WEIGHT_LO = SPLIT == 1u || SPLIT == 2u;
const bool ACTIVATION_LO = SPLIT == 1u || SPLIT == 3u;
// k-steps (16 columns each) per decoded block, and groups of 16 columns a thread decodes per block
const uint KS = WEIGHT_LO ? 8u : 16u;
const uint GPT = KS / 4u;
layout(push_constant, scalar) uniform P {
    uint64_t w;        // expert 0, row 0
    uint64_t w_stride; // bytes per expert
    U32Buf items;      // u32[items][4] from pf_moe_sort
    uint64_t b;        // f16 pair tiles
    uint64_t c;        // f32[pair][c_stride]
    uint row_bytes;
    uint K;            // multiple of 256
    uint c_stride;
    uint pad;
    uint64_t b_lo;     // lo pair tiles (SPLIT)
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
shared float16_t lds[KS * 64 * 16];
shared float16_t lds_lo[WEIGHT_LO ? KS * 64u * 16u : 1u];
#include "f16split.glsl"
float wq[16];
void w16(uint64_t ra, uint g);
#ifdef W16_RAW
void w16_fetch(uint64_t ra, uint g0, out uint r[W16_RAW]);
void w16_from(uint r[W16_RAW], uint g);
#else
#define W16_RAW 1
void w16_fetch(uint64_t ra, uint g0, out uint r[1]) { r[0] = 0u; }
void w16_from(uint r[1], uint g) {}
#define WA false
#endif
#ifndef WA
#define WA (WAHEAD != 0u)
#endif
#define DECODE_BLOCK(kb) \
        [[unroll]] for (uint j = 0u; j < GPT; j++) { \
            uint ks = (L % 4u) * GPT + j; \
            w16(ra, kb * KS + ks); \
            [[unroll]] for (uint i = 0u; i < 8u; i++) { \
                vec2 v = vec2(wq[2u * i], wq[2u * i + 1u]); \
                vec2 hs = SPLIT != 0u ? split_hi(v) : v; \
                precise vec2 r = v - hs; \
                f16vec2 h = f16vec2(hs), l = f16vec2(r * LO_SCALE); \
                uint o = (ks * 64u + L / 4u) * 16u + 2u * i; \
                lds[o] = h.x; \
                lds[o + 1u] = h.y; \
                if (WEIGHT_LO) { \
                    lds_lo[o] = l.x; \
                    lds_lo[o + 1u] = l.y; \
                } \
            } \
        }
#define DECODE_RAW(kb, raw) \
        [[unroll]] for (uint j = 0u; j < GPT; j++) { \
            uint ks = (L % 4u) * GPT + j; \
            w16_from(raw, kb * KS + ks); \
            [[unroll]] for (uint i = 0u; i < 8u; i++) { \
                vec2 v = vec2(wq[2u * i], wq[2u * i + 1u]); \
                vec2 hs = SPLIT != 0u ? split_hi(v) : v; \
                precise vec2 r = v - hs; \
                f16vec2 h = f16vec2(hs), l = f16vec2(r * LO_SCALE); \
                uint o = (ks * 64u + L / 4u) * 16u + 2u * i; \
                lds[o] = h.x; \
                lds[o + 1u] = h.y; \
                if (WEIGHT_LO) { \
                    lds_lo[o] = l.x; \
                    lds_lo[o + 1u] = l.y; \
                } \
            } \
        }
// AHEAD: the whole k loop for a wave with N pair tiles, without a branch around a load (a load under
// `if (i < nacc)` is waited for at once: its registers are copied at the join). q[j][i] = pair tile i of
// the next k-step with step % AHEAD == j.
#define RUN_AHEAD(N) { \
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> q[4][N]; \
    [[unroll]] for (uint j = 0u; j < 4u; j++) { \
        if (j < AHEAD) { \
            [[unroll]] for (uint i = 0u; i < N; i++) \
                coopMatLoad(q[j][i], B.v, bo[i] + j * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
        } \
    } \
    uint raw[W16_RAW]; \
    if (WA) w16_fetch(ra, (L % 4u) * GPT, raw); \
    for (uint kb = 0u; kb < kg / KS; kb++) { \
        if (WA) { DECODE_RAW(kb, raw) } else { DECODE_BLOCK(kb) } \
        barrier(); \
        if (WA) w16_fetch(ra, min(kb + 1u, kg / KS - 1u) * KS + (L % 4u) * GPT, raw); \
        for (uint k0 = 0u; k0 < KS; k0 += AHEAD) { \
            [[unroll]] for (uint j = 0u; j < 4u; j++) { \
                if (j < AHEAD) { \
                    uint ks = k0 + j; \
                    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am; \
                    coopMatLoad(am, lds, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor); \
                    uint nx = min(kb * KS + ks + AHEAD, kg - 1u); \
                    [[unroll]] for (uint i = 0u; i < N; i++) { \
                        acc[i] = coopMatMulAdd(am, q[j][i], acc[i]); \
                        coopMatLoad(q[j][i], B.v, bo[i] + nx * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
                    } \
                } \
            } \
        } \
        barrier(); \
    } \
    [[unroll]] for (uint i = 0u; i < N; i++) \
        coopMatStore(acc[i], F32Buf(p.c).v, pq[i] * p.c_stride + mt * 64u + 16u * it, p.c_stride, gl_CooperativeMatrixLayoutColumnMajor); \
    return; \
}
void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u], cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;                      // uniform per workgroup
    uint L = gl_LocalInvocationIndex, wave = L / 32u;
    // Jobs = (pair tile of 16, row tile of 16); wave w takes row tile w % 4 and the pair tiles w / 4,
    // w / 4 + 2, .. of the item, so an item of 16 pairs keeps 4 waves busy and one of 32 all 8 (one wave
    // per pair tile left 6 or 7 of the 8 idle through the products). Every accumulator still sums its
    // k-steps in order: results are bit-identical to that layout.
    uint it = wave & 3u, pb = wave >> 2, npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;   // uniform per wave
    bool live = nacc != 0u;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[4], acl[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        acc[i] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        acl[i] = acc[i];
    }
    uint64_t ra = p.w + uint64_t(e) * p.w_stride + uint64_t(mt * 64u + L / 4u) * uint64_t(p.row_bytes);
    A16 B = A16(p.b), BL = A16(p.b_lo);
    uint kg = p.K / 16u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    if (AHEAD != 0u && SPLIT == 0u) {
        // the last AHEAD steps refill their slots with the item's last step again (read, not used)
        if (nacc == 1u) RUN_AHEAD(1u)
        if (nacc == 2u) RUN_AHEAD(2u)
        if (nacc == 3u) RUN_AHEAD(3u)
        if (nacc == 4u) RUN_AHEAD(4u)
    }
    for (uint kb = 0u; kb < kg / KS; kb++) {
        DECODE_BLOCK(kb)
        barrier();
        if (live) {
            for (uint ks = 0u; ks < KS; ks++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am, al;
                coopMatLoad(am, lds, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                if (WEIGHT_LO)
                    coopMatLoad(al, lds_lo, (ks * 64u + 16u * it) * 16u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0u; i < 4u; i++) {
                    if (i < nacc) {
                        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm, bl;
                        coopMatLoad(bm, B.v, bo[i] + (kb * KS + ks) * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                        acc[i] = coopMatMulAdd(am, bm, acc[i]);
                        if (ACTIVATION_LO) {
                            coopMatLoad(bl, BL.v, bo[i] + (kb * KS + ks) * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor);
                            acl[i] = coopMatMulAdd(am, bl, acl[i]);
                        }
                        if (WEIGHT_LO) acl[i] = coopMatMulAdd(al, bm, acl[i]);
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
                if (SPLIT != 0u) acc[i] = acc[i] + acl[i] * (1.0 / LO_SCALE);
                coopMatStore(acc[i], C.v, pq[i] * p.c_stride + mt * 64u + 16u * it, p.c_stride, gl_CooperativeMatrixLayoutColumnMajor);
            }
        }
    }
}
