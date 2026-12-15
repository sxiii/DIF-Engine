#extension GL_KHR_shader_subgroup_shuffle : require
// Indexer top-k for one token: the k (= 512) best of nv = (pos + 1) / 4 block scores, larger score first and
// the lower block index on ties (as the reference's sort), written in ascending block order.
// If nv <= k every block is taken. One workgroup of 1024 threads per column.
// TODO K4: the same result as the first form (`xp_attn_topk.comp`, `ATTN_XP=1`) bit for bit, with
//   - each thread's keys (its contiguous range of ≤ 32 blocks; nv ≤ 32768 = context 131072) loaded once
//     into registers instead of re-read by every pass,
//   - a radix select of the k-th largest key in 3 passes of 11 / 11 / 10 bits (was 4 × 8),
//   - the digit holding it found by a workgroup scan over the bins (was a serial loop on thread 0),
//   - the compaction's two scans merged into one (keys equal to and above the threshold, packed).
// Scores are >= 0, so their f32 bits order like u32; every pass works on all 32 bits anyway.
#include "common.glsl"
layout(local_size_x = 1024) in;
layout(push_constant, scalar) uniform P {
    U32Buf step;   // u32[0] = position
    F32Buf score;  // f32[nv]
    U32Buf sel;    // out u32[k] selected blocks, ascending
    U32Buf nsel;   // out u32[0] = number selected (min(nv, k))
    uint k;
    uint stride;   // blocks between the columns' score arrays
} p;
#define MAXPER 32u
#ifdef TUNE_TOPK
layout(constant_id = 0) const uint LOADS = 8u;
#else
#define LOADS 8u
#endif
shared uint hist[2048];
shared uint sh_prefix;
shared uint sh_remain;
shared uint wsum[32];

// Exclusive prefix sum over the workgroup (thread order).
uint scan_excl(uint v) {
    uint inc = subgroupInclusiveAdd(v);
    if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) wsum[gl_SubgroupID] = inc;
    barrier();
    uint w = gl_SubgroupInvocationID < gl_NumSubgroups ? wsum[gl_SubgroupInvocationID] : 0u;
    uint woff = subgroupShuffle(subgroupExclusiveAdd(w), gl_SubgroupID);
    barrier();
    return woff + inc - v;
}

void main() {
    // verify window: workgroup x = column at position pos + col; sel / nsel of column c at + c · (k + 4) words
    uint col = gl_WorkGroupID.x;
    uint so = col * (p.k + 4u), sco = col * p.stride;
    uint pos = p.step.v[0] + col;
    uint nv = (pos + 1u) / 4u;
    uint lid = gl_LocalInvocationIndex;
    if (nv <= p.k) {
        for (uint b = lid; b < nv; b += 1024u) p.sel.v[so + b] = b;
        if (lid == 0u) p.nsel.v[so] = nv;
        return;
    }
    uint per = (nv + 1023u) / 1024u;
    uint b0 = min(lid * per, nv);
    uint n = min(b0 + per, nv) - b0;
    uint key[MAXPER];
    // in groups of 8 under a condition the whole workgroup shares, the index clamped instead of guarded
    // (a guard per load compiles to a branch and a wait each); keys past n are never read
    [[unroll]] for (uint g = 0u; g < MAXPER; g += LOADS) {
        if (g < per) {
            [[unroll]] for (uint j = g; j < g + LOADS; j++)
                key[j] = floatBitsToUint(p.score.v[sco + min(b0 + j, nv - 1u)]);
        } else {
            [[unroll]] for (uint j = g; j < g + LOADS; j++) key[j] = 0u;
        }
    }

    uint prefix = 0u, mask = 0u, remain = p.k;
    [[unroll]] for (uint ps = 0u; ps < 3u; ps++) {
        uint shift = ps == 0u ? 21u : (ps == 1u ? 10u : 0u);
        uint nb = ps == 2u ? 1024u : 2048u;
        hist[lid] = 0u;
        hist[lid + 1024u] = 0u;
        barrier();
        [[unroll]] for (uint j = 0u; j < MAXPER; j++)
            if (j < n && (key[j] & mask) == prefix) atomicAdd(hist[(key[j] >> shift) & (nb - 1u)], 1u);
        barrier();
        // thread t holds bins nb-1-2t and nb-2-2t: the scan in thread order counts the keys above them
        bool own = 2u * lid < nb;
        uint hi = own ? nb - 1u - 2u * lid : 1u;
        uint chi = own ? hist[hi] : 0u, clo = own ? hist[hi - 1u] : 0u;
        uint above = scan_excl(chi + clo);
        if (own && above < remain && remain <= above + chi + clo) {
            bool inhi = above + chi >= remain;
            sh_prefix = prefix | ((inhi ? hi : hi - 1u) << shift);
            sh_remain = remain - above - (inhi ? 0u : chi);
        }
        barrier();
        prefix = sh_prefix;
        remain = sh_remain;
        mask |= (nb - 1u) << shift;
    }
    // prefix = the k-th largest key T; take every key > T and the first `remain` keys == T by index.
    uint ne = 0u, ng = 0u;
    [[unroll]] for (uint j = 0u; j < MAXPER; j++) {
        if (j < n) {
            ne += key[j] == prefix ? 1u : 0u;
            ng += key[j] > prefix ? 1u : 0u;
        }
    }
    // both counts are <= nv <= 32768: one scan of the pair packed in 16-bit halves
    uint pk = scan_excl(ne | (ng << 16u));
    uint er = pk & 0xFFFFu;
    uint off = (pk >> 16u) + min(er, remain);
    uint e = er;
    [[unroll]] for (uint j = 0u; j < MAXPER; j++) {
        if (j < n) {
            bool take = key[j] > prefix;
            if (key[j] == prefix) {
                take = e < remain;
                e++;
            }
            if (take) p.sel.v[so + off++] = b0 + j;
        }
    }
    if (lid == 0u) p.nsel.v[so] = p.k;
}
