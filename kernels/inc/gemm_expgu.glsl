// Routed experts of the prefill, gate + up + SwiGLU in one kernel (todo/2026-12-09-prefill.md F13), single
// f16:  h[pair][m] = silu(Σ_k G_e[m][k] · B[pair][k]) · Σ_k U_e[m][k] · B[pair][k]
// for the pairs of one work item (one expert, ≤ 128 pairs in runs of 16), written as the f16 tiles the
// down product reads. Against two dispatches of inc/gemm_exp.glsl and swiglu_pack16.comp: a pair tile is
// loaded once for both products (a wave holds 2 × 4 accumulators), and the two f32 results (pairs × 512
// floats each) are neither written nor read back.
// Workgroup (item, row tile of 64 rows) = 8 waves; wave w owns 16 rows of gate and of up and up to 4 pair
// tiles, as in gemm_exp.glsl. Shared memory, 32 KB of f16 pairs: [k-step of 8][gate 64 rows | up 64 rows][8]
// — 128 columns per block (two barriers per 128 columns for two products: gemm_exp.glsl's count); thread =
// one row × 64 columns. After the last block the same memory takes the accumulators of one pair tile at a
// time (2 KB per wave) for the SwiGLU. Pair tiles are loaded one k-step ahead (gemm_exp.glsl AHEAD 1).
// The same decode and the same products in the same order: gate and up are the same bits; h is one f16
// step off in 6e-5 of its values (see sw below).
// Weight type from an `inc/w16_*.glsl` included after this file.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#include "wbuf.glsl"
// KT3. Two waves per 16 rows, each owning the same alternating pair
// tiles as before. Scaling the row tile also scales both shared buffers.
#ifdef TUNE_WG
layout(local_size_x_id = 0) in;
#define GU_ROWS (gl_WorkGroupSize.x / 4u)
#define GU_BOTH (gl_WorkGroupSize.x / 2u)
#define GU_TILES (gl_WorkGroupSize.x / 64u)
#define GU_HALF(w) ((w) / GU_TILES)
#else
layout(local_size_x = 256) in;
#define GU_ROWS 64u
#define GU_BOTH 128u
#define GU_TILES 4u
#define GU_HALF(w) ((w) >> 2)
#endif
layout(push_constant, scalar) uniform P {
    uint64_t wg;       // gate: expert 0, row 0
    uint64_t wu;       // up
    uint64_t w_stride; // bytes per expert (both)
    U32Buf items;      // u32[items][4] from pf_moe_sort
    uint64_t b;        // f16 pair tiles, K columns
    uint64_t h;        // out: f16 pair tiles, `rows` columns
    uint row_bytes;
    uint K;            // multiple of 128
    uint rows;         // rows of gate and of up (FF)
    uint pad;
} p;
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer A16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) writeonly buffer D128 { uvec4 v[]; };
const uint KS = 8u;
shared uint lds[KS * GU_BOTH * 8u];
#include "f16split.glsl"
float wq[16];
void w16(uint64_t ra, uint g);
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
// Not swiglu_pack16.comp's bits in every value: here the compiler fuses the last product with the f16
// conversion (v_fma_mixlo_f16: one rounding), there the product is rounded to f32 first — `precise` does
// not change that. 6e-5 of the values of h come out one f16 step away (F13: 245 of 4,194,304 at runs of 32).
vec4 sw(vec4 g, vec4 u) { return g / (1.0 + exp(-g)) * u; }
#define DECODE(kb) \
    [[unroll]] for (uint j = 0u; j < 4u; j++) { \
        uint ks = (L % 2u) * 4u + j; \
        w16(ra, kb * KS + ks); \
        [[unroll]] for (uint i = 0u; i < 8u; i++) \
            lds[(ks * GU_BOTH + R) * 8u + i] = h2(vec2(wq[2u * i], wq[2u * i + 1u])); \
    }
// The whole wave for N pair tiles, without a branch around a load (gemm_exp.glsl RUN_AHEAD).
#define RUN(N) { \
    ACC ag[N], au[N]; \
    MB q[N]; \
    [[unroll]] for (uint i = 0u; i < N; i++) { \
        ag[i] = ACC(0.0); \
        au[i] = ACC(0.0); \
        coopMatLoad(q[i], B.v, bo[i], 16u, gl_CooperativeMatrixLayoutColumnMajor); \
    } \
    for (uint kb = 0u; kb < kg / KS; kb++) { \
        DECODE(kb) \
        barrier(); \
        [[unroll]] for (uint ks = 0u; ks < KS; ks++) { \
            MA mg, mu; \
            coopMatLoad(mg, lds, (ks * GU_BOTH + 16u * it) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor); \
            coopMatLoad(mu, lds, (ks * GU_BOTH + GU_ROWS + 16u * it) * 8u, 8u, gl_CooperativeMatrixLayoutRowMajor); \
            uint nx = min(kb * KS + ks + 1u, kg - 1u); \
            [[unroll]] for (uint i = 0u; i < N; i++) { \
                ag[i] = coopMatMulAdd(mg, q[i], ag[i]); \
                au[i] = coopMatMulAdd(mu, q[i], au[i]); \
                coopMatLoad(q[i], B.v, bo[i] + nx * 1024u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
            } \
        } \
        barrier(); \
    } \
    /* no wave reads weights any more: the wave's 512 words hold one pair tile's sums, [gate | up][pair][row] */ \
    uint base = wave * 512u, c = (L % 32u) / 2u, hf = L % 2u; \
    [[unroll]] for (uint i = 0u; i < N; i++) { \
        coopMatStore(ag[i], lds, base, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
        coopMatStore(au[i], lds, base + 256u, 16u, gl_CooperativeMatrixLayoutColumnMajor); \
        uint o = base + c * 16u + 8u * hf; \
        vec4 g0 = uintBitsToFloat(uvec4(lds[o], lds[o + 1u], lds[o + 2u], lds[o + 3u])); \
        vec4 g1 = uintBitsToFloat(uvec4(lds[o + 4u], lds[o + 5u], lds[o + 6u], lds[o + 7u])); \
        vec4 u0 = uintBitsToFloat(uvec4(lds[o + 256u], lds[o + 257u], lds[o + 258u], lds[o + 259u])); \
        vec4 u1 = uintBitsToFloat(uvec4(lds[o + 260u], lds[o + 261u], lds[o + 262u], lds[o + 263u])); \
        vec4 h0 = sw(g0, u0), h1 = sw(g1, u1); \
        uint qn = pq[i] + c; \
        uint e = ((qn >> 6) * (p.rows / 16u) + mt * GU_TILES + it) * 64u + (qn & 63u); \
        D128(p.h).v[2u * e + hf] = uvec4(h2(h0.xy), h2(h0.zw), h2(h1.xy), h2(h1.zw)); \
    } \
    return; \
}
void main() {
    uint item = gl_WorkGroupID.x, mt = gl_WorkGroupID.y;
    uint e = p.items.v[4u * item], first = p.items.v[4u * item + 1u], cnt = p.items.v[4u * item + 2u];
    if (cnt == 0u) return;                      // uniform per workgroup
    uint L = gl_LocalInvocationIndex, wave = L / 32u, R = L / 2u;
    // Each row tile gets one wave for even pair tiles and another for odd ones.
    uint it = wave & (GU_TILES - 1u), pb = GU_HALF(wave), npt = cnt / 16u;
    uint nacc = npt > pb ? (npt - pb + 1u) / 2u : 0u;   // uniform per wave
    uint64_t ra = (R < GU_ROWS ? p.wg : p.wu) + uint64_t(e) * p.w_stride
        + uint64_t(mt * GU_ROWS + (R & (GU_ROWS - 1u))) * uint64_t(p.row_bytes);
    A16 B = A16(p.b);
    uint kg = p.K / 16u;
    uint pq[4], bo[4];
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        pq[i] = first + 16u * (pb + 2u * i);
        bo[i] = (pq[i] / 64u) * kg * 1024u + ((pq[i] % 64u) / 16u) * 256u;
    }
    if (nacc == 1u) RUN(1u)
    if (nacc == 2u) RUN(2u)
    if (nacc == 3u) RUN(3u)
    if (nacc == 4u) RUN(4u)
    // a wave without pairs still decodes its rows
    for (uint kb = 0u; kb < kg / KS; kb++) {
        DECODE(kb)
        barrier();
        barrier();
    }
}
