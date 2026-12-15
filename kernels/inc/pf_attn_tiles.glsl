#include "common.glsl"
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 256) in;
#ifdef INDEPENDENT
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer Q8W { uvec4 v[]; };
#else
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Q8W { uint v[]; };
#endif
layout(push_constant, scalar) uniform P {
    U32Buf step;   // u32[0] = position of column 0
    U32Buf u;      // union records [pair][USTRIDE], or the per-query top-k selections
    F32Buf q;      // f32[col][16 × 256] roped queries
    uint64_t kc;   // Q8_0 cells [cell][2]{f16 d[8]; i8 q[256]}
    uint64_t vc;
    F32Buf part;   // out f32 [col][16][n_chunks][258]
    float scale;
    uint cols;     // columns of the round; an odd count leaves the last pair with column A only
    uint64_t kh;   // host planes, HOT != 0 only
    uint64_t vh;
    U32Buf smap;   // stage map of `pf_stage` (TODO DC3): block → stage slot (< slots) or not staged; 0 = none
    uint64_t sk;   // stage planes, a block as in the host planes
    uint64_t sv;
    uint slots;
    uint ring_end;
} p;
// Tiered cache (TODO T2), as in attn_sparse.comp: 0 = every cell at kc / vc; otherwise those are rings of
// HOT cells and a cell below ring_end − HOT is read from kh / vh — or from the
// stage, when `pf_stage` gave its block a slot (the same bytes).
layout(constant_id = 1) const uint HOT = 0;
uint64_t cell_at(uint64_t card, uint64_t host, uint64_t stage, uint cell, uint j) {
    if (HOT != 0u) {
        if (cell + HOT < p.ring_end) {
            uint s = p.slots != 0u ? p.smap.v[cell >> 2] : 0xFFFFFFFFu;
            if (s < p.slots) return stage + uint64_t(((s * 4u + (cell & 3u)) * 2u + j) * 272u);
            card = host;
        } else cell = cell % HOT;
    }
    return card + uint64_t(cell * 2u + j) * 272ul;
}
const uint NONE = 0xFFFFFFFFu;
#ifndef CAUSAL_PAIRS
const uint USTRIDE = 1028u;
#endif
const float AS = 1024.0;            // keeps a weight down to 6e-8 a normal f16
const float NEG = -1.0 / 0.0;
shared uint cells[128];             // cell, or NONE
shared uint cmask[128];             // bit 0: column A reads the cell, bit 1: column B
shared uint qb[16 * 128];           // f16 pairs: [k-step][dim][8 heads of A | 8 heads of B]
#ifdef INDEPENDENT
shared uint ab[8 * 256];            // two operand tiles per wave, each lane loads 16 dimensions
#else
shared uint ab[8 * 128];            // one operand tile per wave
#endif
shared float tl[8 * 256];           // per wave: one accumulator
shared uint eb[8 * 128];            // f16 pairs: 1024 e as operand tiles [cell tile][row][16 cells]
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
uint h2(vec2 v) { return packFloat2x16(f16vec2(v)); }
#ifdef INDEPENDENT
// Each cell has 16 bytes of scales and 16 aligned vectors of 16 signed bytes.
// Adjacent lanes decode neighboring vectors into separate 16x16 tiles.
void vals16(uint64_t addr, bool ok, uint g, uint o) {
    uvec4 data = uvec4(0);
    float d = 0.0;
    if (ok) {
        Q8W a = Q8W(addr);
        data = a.v[1u + g];
        d = unpackHalf2x16(a.v[0][g >> 2u])[(g >> 1u) & 1u];
    }
    [[unroll]] for (uint t = 0u; t < 4u; t++) {
        int a = int(data[t]);
        ab[o + 2u * t] = h2(d * vec2(bitfieldExtract(a, 0, 8), bitfieldExtract(a, 8, 8)));
        ab[o + 2u * t + 1u] = h2(d * vec2(bitfieldExtract(a, 16, 8), bitfieldExtract(a, 24, 8)));
    }
}
#else
// 8 values of a cell (dims 8g .. 8g + 7) as f16(d · q) into ab[o ..] (o in f16 units); zeros without a cell
void vals8(uint64_t addr, bool ok, uint g, uint o) {
    uint a = 0u, b = 0u;
    float d = 0.0;
    if (ok) {
        Q8W w = Q8W(addr);
        a = w.v[4u + 2u * g];
        b = w.v[5u + 2u * g];
        uint blk = g >> 2;
        d = unpackHalf2x16(w.v[blk >> 1]).xy[blk & 1u];
    }
    [[unroll]] for (uint t = 0u; t < 4u; t += 2u) {
        ab[(o + t) / 2u] = h2(d * vec2(bitfieldExtract(int(a), int(8u * t), 8), bitfieldExtract(int(a), int(8u * t + 8u), 8)));
        ab[(o + 4u + t) / 2u] = h2(d * vec2(bitfieldExtract(int(b), int(8u * t), 8), bitfieldExtract(int(b), int(8u * t + 8u), 8)));
    }
}
#endif
void main() {
    uint pair = gl_WorkGroupID.y >> 1, j = gl_WorkGroupID.y & 1u, c = gl_WorkGroupID.x;
    uint nch = gl_NumWorkGroups.x;
#ifdef INDEPENDENT
    uint ca = pair, cb = ca;
    const bool has_b = false;
    uint ub = pair * 516u;  // TOP_BLOCKS + 4
    uint pa = p.step.v[0] + ca;
    uint na = p.u.v[ub + 512u];
    uint nu = na + uint((pa & 3u) != 3u);
#else
    uint ca = 2u * pair, cb = ca + 1u;
    bool has_b = cb < p.cols;
#ifdef CAUSAL_PAIRS
    // The last group handles B's boundary partial. Only fully visible
    // tiles are shared. Masking a future V with a zero coefficient in a
    // joint WMMA can still change A's result on Navi31.
    nch -= 1u;
    uint boundary = (p.step.v[0] + ca + 1u) / 128u;
    if (c == nch) {
        if (!has_b) return;
        c = boundary;
        ca = cb;
        has_b = false;
    } else if (c == boundary) {
        has_b = false;
    }
    uint pa = p.step.v[0] + ca;
    uint nu = (pa + 4u) / 4u;
#else
    uint ub = pair * USTRIDE;
    uint nu = p.u.v[ub];
#endif
#endif
    uint L = gl_LocalInvocationIndex, w = gl_SubgroupID, l = gl_SubgroupInvocationID;
    if (c * 32u >= nu) {
        // empty chunk (uniform per workgroup): attn_combine skips m = -inf. Wave = q head.
        if (l == 0u || (l == 1u && has_b)) {
            uint base = (((l == 0u ? ca : cb) * 16u + 8u * j + w) * nch + c) * 258u;
            p.part.v[base] = NEG;
            p.part.v[base + 1u] = 0.0;
        }
        return;
    }
    // ---- phase 0: the chunk's cells and who reads them; the 16 query rows as f16 tiles
    if (L < 128u) {
        uint r = c * 32u + (L >> 2), cell = NONE, mk = 0u;
        if (r < nu) {
#ifdef INDEPENDENT
            uint b = r < na ? p.u.v[ub + r] : pa / 4u;
            cell = b * 4u + (L & 3u);
            if (cell <= pa) mk = 1u;
#elif defined(CAUSAL_PAIRS)
            // Dense prefix, no omitted blocks. B is present here only
            // when the entire partial is visible to both queries.
            cell = c * 128u + L;
            if (cell <= pa) mk = has_b ? 3u : 1u;
#else
            uint rec = p.u.v[ub + 1u + r], b = rec >> 2;
            uint pa = p.step.v[0] + ca, pb = pa + 1u;
            cell = b * 4u + (L & 3u);
            // a selected block is complete at the column; its tail is the block after its last complete one
            if ((rec & 1u) != 0u || (b == (pa + 1u) / 4u && cell <= pa)) mk |= 1u;
            if (has_b && ((rec & 2u) != 0u || (b == (pb + 1u) / 4u && cell <= pb))) mk |= 2u;
#endif
            if (mk == 0u) cell = NONE;
        }
        cells[L] = cell;
        cmask[L] = mk;
    }
    {
        // thread = one dim: its row of the operand = 8 heads of A | 8 heads of B
        [[unroll]] for (uint hh = 0u; hh < 8u; hh += 2u) {
            uint qi = 4096u * ca + 256u * (8u * j + hh) + L;
            qb[(L * 16u + hh) / 2u] = h2(vec2(p.q.v[qi], p.q.v[qi + 256u]));
            vec2 vb = vec2(0.0);
            if (has_b) vb = vec2(p.q.v[qi + 4096u], p.q.v[qi + 4352u]);
            qb[(L * 16u + 8u + hh) / 2u] = h2(vb);
        }
    }
    barrier();
    // ---- phase 1: wave = cell tile; lane = (cell, half of a k-step). One accumulator [cell][row].
    {
        uint cell = cells[w * 16u + (l >> 1)];
        bool ok = cell != NONE;
        uint64_t addr = ok ? cell_at(p.kc, p.kh, p.sk, cell, j) : uint64_t(0);
        ACC acc = ACC(0.0);
#ifdef INDEPENDENT
        for (uint ks = 0u; ks < 16u; ks += 2u) {
            vals16(addr, ok, ks + (l & 1u), w * 256u + (l >> 1) * 8u + (l & 1u) * 128u);
            [[unroll]] for (uint a = 0u; a < 2u; a++) {
                MA am;
                MB bm;
                coopMatLoad(am, ab, w * 256u + a * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(bm, qb, (ks + a) * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
                acc = coopMatMulAdd(am, bm, acc);
            }
        }
#else
        for (uint ks = 0u; ks < 16u; ks++) {
            vals8(addr, ok, 2u * ks + (l & 1u), w * 256u + (l >> 1) * 16u + 8u * (l & 1u));
            MA am;
            MB bm;
            coopMatLoad(am, ab, w * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm, qb, ks * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
            acc = coopMatMulAdd(am, bm, acc);
        }
#endif
        coopMatStore(acc, tl, w * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();
    // ---- phase 2: wave = rows 2w, 2w + 1 (waves 0-3 column A, 4-7 column B); lane = (row, 8 cells)
    {
        bool up = l >= 16u;
        uint row = 2u * w + (l >> 4), s0 = 8u * (l & 15u);
        uint qbit = w < 4u ? 1u : 2u;
        float s[8], mx = NEG;
        [[unroll]] for (uint t = 0u; t < 8u; t++) {
            uint slot = s0 + t;
            s[t] = (cmask[slot] & qbit) != 0u ? tl[slot * 16u + row] * p.scale : NEG;
            mx = max(mx, s[t]);
        }
        float m_lo = subgroupMax(up ? NEG : mx), m_hi = subgroupMax(up ? mx : NEG);
        float m = up ? m_hi : m_lo;
        float e[8], sum = 0.0;
        [[unroll]] for (uint t = 0u; t < 8u; t++) {
            e[t] = s[t] == NEG ? 0.0 : exp(s[t] - m);
            sum += e[t];
        }
        float l_lo = subgroupAdd(up ? 0.0 : sum), l_hi = subgroupAdd(up ? sum : 0.0);
        // operand tile (s0 / 16): [row][16 cells]
        uint eo = (s0 >> 4) * 256u + row * 16u + (s0 & 15u);
        [[unroll]] for (uint t = 0u; t < 8u; t += 2u) eb[(eo + t) / 2u] = h2(vec2(e[t], e[t + 1u]) * AS);
        if ((l & 15u) == 0u && (w < 4u || has_b)) {
            uint base = (((w < 4u ? ca : cb) * 16u + 8u * j + (row & 7u)) * nch + c) * 258u;
            p.part.v[base] = m;
            p.part.v[base + 1u] = up ? l_hi : l_lo;
        }
    }
    barrier();
    // ---- phase 3: wave = dims 32w .. 32w + 31 (two dim tiles); lane = (cell, half of a dim tile)
    {
        ACC acc[2];
        acc[0] = ACC(0.0);
        acc[1] = ACC(0.0);
        for (uint ct = 0u; ct < 8u; ct++) {
            uint cell = cells[ct * 16u + (l >> 1)];
            bool ok = cell != NONE;
            uint64_t addr = ok ? cell_at(p.vc, p.vh, p.sv, cell, j) : uint64_t(0);
            MA am;
            coopMatLoad(am, eb, ct * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#ifdef INDEPENDENT
            vals16(addr, ok, 2u * w + (l & 1u), w * 256u + (l >> 1) * 8u + (l & 1u) * 128u);
#endif
            [[unroll]] for (uint dtl = 0u; dtl < 2u; dtl++) {
#ifdef INDEPENDENT
                MB bm;
                coopMatLoad(bm, ab, w * 256u + dtl * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#else
                vals8(addr, ok, 2u * (2u * w + dtl) + (l & 1u), w * 256u + (l >> 1) * 16u + 8u * (l & 1u));
                MB bm;
                coopMatLoad(bm, ab, w * 128u, 8u, gl_CooperativeMatrixLayoutRowMajor);
#endif
                acc[dtl] = coopMatMulAdd(am, bm, acc[dtl]);
            }
        }
        // lane = (row l / 2, 8 dims of a dim tile)
        uint row = l >> 1, d0 = 8u * (l & 1u);
        bool wr = row < 8u || has_b;
        uint ob = (((row < 8u ? ca : cb) * 16u + 8u * j + (row & 7u)) * nch + c) * 258u + 2u + 32u * w + d0;
        [[unroll]] for (uint dtl = 0u; dtl < 2u; dtl++) {
            coopMatStore(acc[dtl], tl, w * 256u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            if (wr) {
                [[unroll]] for (uint t = 0u; t < 8u; t++)
                    p.part.v[ob + 16u * dtl + t] = tl[w * 256u + row * 16u + d0 + t] * (1.0 / AS);
            }
        }
    }
}
