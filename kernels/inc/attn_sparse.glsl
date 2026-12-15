// Sparse attention, split over cell chunks (flash decoding), for the step, the verify window and the
// prefill chunks. Cells of a column: the selected blocks' 4 cells each (ascending), then the tail
// nv·4 .. pos (the token's incomplete block); n ≤ 512·4 + 3. Workgroup (chunk c of 64 cells, 2 · column +
// kv head j) writes, for each of the 8 q heads of kv head j (GQA 8:1), the partial (m, l, acc[256]) of its
// cells; attn_combine merges the chunks.
//
// Every cell is decoded once per phase for all 8 heads and no reduction runs per cell (TODO 7.7; the
// first version, one wave per q head with a running max, paid a decode, a wave reduction and an exp per
// (cell, head) and was bound by instructions, not by memory):
//   phase 1  lane = cell (2 waves × 32): s[cell][head] = scale · Σ_dim k[cell][dim] · q[head][dim]
//   phase 2  wave = 4 heads, lane = 2 cells: m = max s, e = exp(s − m), l = Σ e
//   phase 3  wave = 4 heads, lane = 8 dims: acc[head][dim] = Σ_cell e[cell][head] · v[cell][dim]
// Step and prefill must use this same kernel: a change of the summation order here (1e-7 after one layer)
// grows to 1e-2 after 40 layers over a 2,560-token history and moves the gate of TODO 7.5.
#include "common.glsl"
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#ifdef TUNE_SPARSE
// One pair of wave32s covers the 64 cells for a disjoint subset of heads.
// Each wave then reduces two adjacent cells per lane for half that subset.
layout(local_size_x_id = 4) in;
#define PER_WAVE (256u / gl_WorkGroupSize.x)
#define PER_PAIR (2u * PER_WAVE)
#define FIRST_HEAD ((w >> 1u) * PER_PAIR)
#else
layout(local_size_x = 64) in;
#define PER_WAVE 4u
#define PER_PAIR 8u
#endif
// 0: K/V cache in F16 [cell][2][256]; 1: Q8_0 cells {f16 d[8]; i8 q[256]} per kv head (TODO A8)
layout(constant_id = 0) const uint KVQ8 = 0;
// Tiered cache (TODO T2): 0 = every cell at kc / vc. Otherwise kc / vc are rings of HOT cells (cell % HOT)
// and kh / vh hold every cell in host memory: a cell below ring_end − HOT is
// read from there (the same bytes; `Decoder::tier_before` keeps both sides valid for this rule).
layout(constant_id = 1) const uint HOT = 0;
// Slot cache (TODO T3, kernels/attn_promote.comp): 0 = none. Otherwise a cold cell whose block has a
// slot (`smap[block]` < SLOTS) is read from the slot planes `sk` / `sv` on the card: the same bytes.
layout(constant_id = 2) const uint SLOTS = 0;
// Phase 3, Q8_0 cells (TODO F29): 0 = a cell's three loads when the cell is accumulated — a capture shows
// a wave waiting ≈ 300 ns for each (F28) —, 2 or 4 = the loads of that many cells are issued together and
// the cells are accumulated then (a cell past the workgroup's last is the last one again: read, not used,
// so that no load stands under a branch). The same sums in the same order.
layout(constant_id = 3) const uint AHEAD = 0;
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer W32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer QV4 { vec4 v[]; };
layout(push_constant, scalar) uniform P {
    U32Buf step;   // u32[0] = position of column 0
    U32Buf sel;    // u32[] selected blocks
    U32Buf nsel;   // u32[0]
    QV4 q;         // f32[col][16 × 256] roped queries
    uint64_t kc;
    uint64_t vc;
    F32Buf part;   // out f32 [col][16][n_chunks][258]
    float scale;
    uint chunk;    // cells per workgroup: 64
    uint sel_stride; // u32 words between the columns' sel / nsel
    uint ring_end;
    uint64_t kh;   // host planes, HOT != 0 only
    uint64_t vh;
    U32Buf smap;   // slot map and slot planes, SLOTS != 0 only
    uint64_t sk;
    uint64_t sv;
} p;
const uint NONE = 0xFFFFFFFFu;
const float NINF = -1.0 / 0.0;
// Address of (cell, kv head j) in a plane of `stride` bytes per kv head: `card` (ring when tiered), the
// block's slot in `slot`, or `host`.
uint64_t cell_at(uint64_t card, uint64_t host, uint64_t slot, uint cell, uint j, uint64_t stride) {
    if (HOT != 0u) {
        if (cell + HOT < (p.ring_end == 0u ? p.step.v[0] + 2048u : p.ring_end)) {
            card = host;
            if (SLOTS != 0u) {
                uint s = p.smap.v[cell >> 2];
                if (s < SLOTS) {
                    card = slot;
                    cell = s * 4u + (cell & 3u);
                }
            }
        } else {
            cell = cell % HOT;
        }
    }
    return card + uint64_t(cell * 2u + j) * stride;
}
shared uint cells[64];
shared float sl[64 * 8];   // s[cell][head]
shared float el[64 * 8];   // e[cell][head]
void main() {
    uint col = gl_WorkGroupID.y >> 1, j = gl_WorkGroupID.y & 1u, c = gl_WorkGroupID.x;
    uint so = col * p.sel_stride;
    uint pos = p.step.v[0] + col;
    uint nv = (pos + 1u) / 4u;
    uint ns4 = p.nsel.v[so] * 4u;
    uint n = ns4 + (pos + 1u - nv * 4u);
    uint w = gl_SubgroupID, l = gl_SubgroupInvocationID;
    uint pb = (col * 16u + 8u * j) * gl_NumWorkGroups.x + c;   // partial of head hh: (pb + hh · nch) · 258
    if (c * 64u >= n) {
        // empty chunk (uniform per workgroup): attn_combine skips m = -inf
        if (w == 0u && l < 8u) {
            uint base = (pb + l * gl_NumWorkGroups.x) * 258u;
            p.part.v[base] = NINF;
            p.part.v[base + 1u] = 0.0;
        }
        return;
    }
    // ---- phase 1: lane = cell slot 32 w + l; scores of the 8 q heads
    {
        #ifdef TUNE_SPARSE
        uint slot = 32u * (w & 1u) + l, i = c * 64u + slot;
#else
        uint slot = 32u * w + l, i = c * 64u + slot;
#endif
        uint cell = i >= n ? NONE : i < ns4 ? p.sel.v[so + (i >> 2)] * 4u + (i & 3u) : nv * 4u + (i - ns4);
#ifdef TUNE_SPARSE
        if (w < 2u) cells[slot] = cell;
#else
        cells[slot] = cell;
#endif
        uint cc = cell == NONE ? 0u : cell;
        uint qo = 1024u * col + 512u * j;   // vec4 index of q[col][8 j][0]
#ifdef TUNE_SPARSE
        qo += 64u * FIRST_HEAD;
        uint score_base = slot * 8u + FIRST_HEAD;
#else
#define score_base (slot * 8u)
#endif
        float s[PER_PAIR];
        [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) s[hh] = 0.0;
        if (KVQ8 != 0u) {
            W32 kw = W32(cell_at(p.kc, p.kh, p.sk, cc, j, 272ul));
            for (uint b = 0u; b < 8u; b++) {
                vec2 dd = unpackHalf2x16(kw.v[b >> 1]);
                float d = (b & 1u) == 0u ? dd.x : dd.y;
                float t[PER_PAIR];
                [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) t[hh] = 0.0;
                [[unroll]] for (uint g = 0u; g < 8u; g++) {
                    int a = int(kw.v[4u + 8u * b + g]);
                    vec4 x = vec4(bitfieldExtract(a, 0, 8), bitfieldExtract(a, 8, 8),
                                  bitfieldExtract(a, 16, 8), bitfieldExtract(a, 24, 8));
                    [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++)
                        t[hh] += dot(x, p.q.v[qo + 64u * hh + 8u * b + g]);
                }
                [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) s[hh] += d * t[hh];
            }
        } else {
            W32 kw = W32(cell_at(p.kc, p.kh, p.sk, cc, j, 512ul));
            // sums in blocks of 32 dims like the Q8_0 path (one running sum over 256 products was 3× less
            // accurate than attn_sparse's sum over lanes against the CPU softmax)
            for (uint b = 0u; b < 8u; b++) {
                float t[PER_PAIR];
                [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) t[hh] = 0.0;
                [[unroll]] for (uint g = 0u; g < 8u; g++) {
                    vec4 x = vec4(unpackHalf2x16(kw.v[16u * b + 2u * g]), unpackHalf2x16(kw.v[16u * b + 2u * g + 1u]));
                    [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++)
                        t[hh] += dot(x, p.q.v[qo + 64u * hh + 8u * b + g]);
                }
                [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) s[hh] += t[hh];
            }
        }
        [[unroll]] for (uint hh = 0u; hh < PER_PAIR; hh++) sl[score_base + hh] = cell == NONE ? NINF : s[hh] * p.scale;
    }
    barrier();
    // ---- phase 2: wave = heads 4 w .. 4 w + 3; lane = cells 2 l, 2 l + 1
    [[unroll]] for (uint k = 0u; k < PER_WAVE; k++) {
        uint hh = PER_WAVE * w + k;
        float a = sl[(2u * l) * 8u + hh], b = sl[(2u * l + 1u) * 8u + hh];
        float m = subgroupMax(max(a, b));
        float ea = exp(a - m), eb = exp(b - m);
        float sum = subgroupAdd(ea + eb);
        el[(2u * l) * 8u + hh] = ea;
        el[(2u * l + 1u) * 8u + hh] = eb;
        if (l == 0u) {
            uint base = (pb + hh * gl_NumWorkGroups.x) * 258u;
            p.part.v[base] = m;
            p.part.v[base + 1u] = sum;
        }
    }
    barrier();
    // ---- phase 3: wave = heads 4 w .. 4 w + 3; lane = dims 8 l .. 8 l + 7
    {
        float acc[PER_WAVE][8];
        [[unroll]] for (uint k = 0u; k < PER_WAVE; k++)
            [[unroll]] for (uint t = 0u; t < 8u; t++) acc[k][t] = 0.0;
        uint n_here = min(64u, n - c * 64u);
        for (uint i0 = 0u; AHEAD != 0u && KVQ8 != 0u && i0 < n_here; i0 += AHEAD) {
            uint dw[4];
            int va[4], vb[4];
            [[unroll]] for (uint u = 0u; u < 4u; u++) {
                if (u < AHEAD) {
                    W32 vw = W32(cell_at(p.vc, p.vh, p.sv, cells[min(i0 + u, n_here - 1u)], j, 272ul));
                    dw[u] = vw.v[l >> 3];
                    va[u] = int(vw.v[4u + 2u * l]);
                    vb[u] = int(vw.v[5u + 2u * l]);
                }
            }
            [[unroll]] for (uint u = 0u; u < 4u; u++) {
                if (u < AHEAD && i0 + u < n_here) {
                    float x[8];
                    vec2 dd = unpackHalf2x16(dw[u]);
                    float d = ((l >> 2) & 1u) == 0u ? dd.x : dd.y;
                    [[unroll]] for (uint t = 0u; t < 4u; t++) {
                        x[t] = float(bitfieldExtract(va[u], int(8u * t), 8));
                        x[4u + t] = float(bitfieldExtract(vb[u], int(8u * t), 8));
                    }
                    [[unroll]] for (uint k = 0u; k < PER_WAVE; k++) {
                        float e = el[(i0 + u) * 8u + PER_WAVE * w + k] * d;
                        [[unroll]] for (uint t = 0u; t < 8u; t++) acc[k][t] += e * x[t];
                    }
                }
            }
        }
        for (uint i = 0u; (AHEAD == 0u || KVQ8 == 0u) && i < n_here; i++) {
            uint cell = cells[i];
            float x[8];
            float d = 1.0;
            if (KVQ8 != 0u) {
                W32 vw = W32(cell_at(p.vc, p.vh, p.sv, cell, j, 272ul));
                vec2 dd = unpackHalf2x16(vw.v[l >> 3]);
                d = ((l >> 2) & 1u) == 0u ? dd.x : dd.y;
                int a = int(vw.v[4u + 2u * l]), b = int(vw.v[5u + 2u * l]);
                [[unroll]] for (uint t = 0u; t < 4u; t++) {
                    x[t] = float(bitfieldExtract(a, int(8u * t), 8));
                    x[4u + t] = float(bitfieldExtract(b, int(8u * t), 8));
                }
            } else {
                W32 vw = W32(cell_at(p.vc, p.vh, p.sv, cell, j, 512ul));
                [[unroll]] for (uint t = 0u; t < 4u; t++) {
                    vec2 v = unpackHalf2x16(vw.v[4u * l + t]);
                    x[2u * t] = v.x;
                    x[2u * t + 1u] = v.y;
                }
            }
            [[unroll]] for (uint k = 0u; k < PER_WAVE; k++) {
                float e = el[i * 8u + PER_WAVE * w + k] * d;
                [[unroll]] for (uint t = 0u; t < 8u; t++) acc[k][t] += e * x[t];
            }
        }
        [[unroll]] for (uint k = 0u; k < PER_WAVE; k++) {
            uint base = (pb + (PER_WAVE * w + k) * gl_NumWorkGroups.x) * 258u + 2u + 8u * l;
            [[unroll]] for (uint t = 0u; t < 8u; t++) p.part.v[base + t] = acc[k][t];
        }
    }
}
