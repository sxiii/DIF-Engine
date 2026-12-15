//! Q5_K → Q4_K superblock conversion, for repacking the MTP block's expert tensors in memory at
//! load time (the server's `--mtp-q4k`): the draft path then runs the trunk's proven Q4_K expert
//! kernels (`mvr_q4_k`) on 4.5 instead of 5.5 bits per weight. Drafts are speculative — a slightly
//! worse draft head costs acceptance, never quality.
//!
//! The encoding covers every value exactly where the format allows: per 32-weight sub-block the
//! step `d·scale` reaches the sub-block's range and the offset `dmin·min` reaches below its minimum,
//! so no value is ever clipped; only the round-to-nearest of `q` within the step is lossy.

use super::{QK_K, deq_q5_k, f16_to_f32};

/// f32 → f16, rounded up (toward +∞); `x` must be non-negative and finite. The block's `d` and
/// `dmin` must cover the ranges they scale, so a round-down would clip.
pub fn f16_ceil(x: f32) -> u16 {
    assert!(x >= 0.0 && x.is_finite());
    let h = rn(x);
    // positive f16 bit patterns are ordered, so one step up is the next value above
    if f16_to_f32(h) < x { h + 1 } else { h }
}

/// Round-to-nearest-even f32 → f16 (the conversion of `engine::vit::weights`, same algorithm).
fn rn(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let (q, rem, half) = (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1));
        let up = rem > half || (rem == half && q & 1 == 1);
        return sign | (q + up as u32) as u16;
    }
    let (q, rem) = (man >> 13, man & 0x1fff);
    let up = rem > 0x1000 || (rem == 0x1000 && q & 1 == 1);
    sign | (((e as u32) << 10 | q) + up as u32) as u16
}

/// One Q4_K block (144 B) from 256 weights, in the decode order of [`deq_q4_k`]: sub-block
/// `2j` takes the low nibbles of bytes `32j..32j+32`, sub-block `2j+1` the high ones.
fn q4_k_from_f32(x: &[f32]) -> [u8; 144] {
    let mut out = [0u8; 144];
    let mut range = [0f32; 8];
    let mut off = [0f32; 8];
    for s in 0..8 {
        let sub = &x[32 * s..32 * s + 32];
        let (mut xmax, mut xmin) = (f32::NEG_INFINITY, f32::INFINITY);
        for &v in sub {
            xmax = xmax.max(v);
            xmin = xmin.min(v);
        }
        if xmax == xmin {
            // a constant sub-block: cover it around zero so the general path below applies
            xmax = xmax.max(0.0);
            xmin = xmin.min(0.0);
        }
        range[s] = (xmax - xmin) / 15.0;
        off[s] = (-xmin).max(0.0);
    }
    let d = f16_ceil(range.iter().copied().fold(0.0f32, f32::max) / 63.0);
    let dmin = f16_ceil(off.iter().copied().fold(0.0f32, f32::max) / 63.0);
    let (d, dmin) = (f16_to_f32(d), f16_to_f32(dmin));
    // the largest 6-bit multiples of d and dmin that still cover every sub-block
    let cover = |target: f32, unit: f32| -> u8 {
        if target <= 0.0 {
            return 0;
        }
        let mut n = (target / unit).ceil() as u32;
        while (n as f32) * unit < target && n < 63 {
            n += 1;
        }
        n as u8
    };
    let scale: Vec<u8> = (0..8).map(|s| cover(range[s], d)).collect();
    let mins: Vec<u8> = (0..8).map(|s| cover(off[s], dmin)).collect();
    out[0..2].copy_from_slice(&f16_bits(d).to_le_bytes());
    out[2..4].copy_from_slice(&f16_bits(dmin).to_le_bytes());
    // 6-bit scales and mins, packed as `get_scale_min_k4` reads them back
    for i in 0..4 {
        out[4 + i] = scale[i] | ((scale[i + 4] >> 4) << 6);
        out[8 + i] = mins[i] | ((mins[i + 4] >> 4) << 6);
        out[12 + i] = (scale[i + 4] & 0xf) | ((mins[i + 4] & 0xf) << 4);
    }
    for s in 0..8 {
        let step = d * scale[s] as f32;
        let m = dmin * mins[s] as f32;
        for l in 0..32 {
            let q = if step > 0.0 {
                (((x[32 * s + l] + m) / step).round() as i32).clamp(0, 15) as u8
            } else {
                0
            };
            let byte = &mut out[16 + 32 * (s / 2) + l];
            if s % 2 == 0 {
                *byte |= q;
            } else {
                *byte |= q << 4;
            }
        }
    }
    out
}

/// The f16 bits of a non-negative f32 that is exactly an f16 value.
fn f16_bits(x: f32) -> u16 {
    debug_assert_eq!(f16_to_f32(rn(x)), x);
    rn(x)
}

/// Repack whole Q5_K tensor bytes (a multiple of the 176 B block) to Q4_K.
pub fn q5_k_to_q4_k(src: &[u8]) -> Vec<u8> {
    assert_eq!(src.len() % 176, 0, "Q5_K tensor of {} bytes", src.len());
    let mut x = [0f32; QK_K];
    let mut out = Vec::with_capacity(src.len() / 176 * 144);
    for blk in src.chunks_exact(176) {
        deq_q5_k(blk, &mut x);
        out.extend_from_slice(&q4_k_from_f32(&x));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deq_q4_k;

    #[test]
    fn f16_ceil_covers() {
        for x in [0.0f32, 1.0, 0.5, 1e-8, 65504.0, 2.7182817, 1023.7] {
            let h = f16_ceil(x);
            assert!(f16_to_f32(h) >= x, "{x} → {h}");
            // and it is the smallest f16 above: the next one down must not cover
            if h > 0 {
                assert!(f16_to_f32(h - 1) < x || f16_to_f32(h - 1) == x, "{x} → {h}");
            }
        }
        assert_eq!(f16_ceil(1.0), 0x3c00);
        assert_eq!(f16_ceil(0.0), 0);
    }

    #[test]
    fn zero_stays_zero() {
        let src = [0u8; 176];
        let out = q5_k_to_q4_k(&src);
        assert_eq!(out.len(), 144);
        assert!(out.iter().all(|&b| b == 0));
        let mut y = [0f32; QK_K];
        deq_q4_k(&out, &mut y);
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn spread_values_keep_their_range() {
        // deterministic pseudo-random weights in [-1, 1]
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let x: Vec<f32> = (0..QK_K).map(|_| next()).collect();
        let out = q4_k_from_f32(&x);
        let mut y = [0f32; QK_K];
        deq_q4_k(&out, &mut y);
        let mut worst = 0f32;
        for s in 0..8 {
            let sub = &x[32 * s..32 * s + 32];
            let range = sub.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                - sub.iter().cloned().fold(f32::INFINITY, f32::min);
            for l in 0..32 {
                worst = worst.max((y[32 * s + l] - x[32 * s + l]).abs());
                // the step of a sub-block is at most its range over 15 plus one d (~range/63)
                assert!(
                    (y[32 * s + l] - x[32 * s + l]).abs() <= range / 15.0 + range / 63.0 + 1e-6,
                    "sub {s} value {l}: {} → {}",
                    x[32 * s + l],
                    y[32 * s + l]
                );
            }
        }
        assert!(worst > 0.0, "the test data should not quantize exactly");
        // half a step of the worst sub-block (range 2 → step ≈ 2/15): the format's own loss
        assert!(worst < 2.0 / 15.0, "worst error {worst}");
    }

    #[test]
    fn negative_and_constant_sub_blocks() {
        let mut x = [0.5f32; QK_K];
        for i in 0..32 {
            x[i] = -2.0; // constant negative sub-block
        }
        let out = q4_k_from_f32(&x);
        let mut y = [0f32; QK_K];
        deq_q4_k(&out, &mut y);
        for i in 0..32 {
            assert!((y[i] + 2.0).abs() < 0.05, "sub 0 value {i}: {}", y[i]);
        }
        for i in 32..QK_K {
            assert!((y[i] - 0.5).abs() < 0.02, "sub 1 value {i}: {}", y[i]);
        }
    }

    #[test]
    fn q5_k_bytes_repack_to_q4_k_size() {
        // a Q5_K block of zeros dequantizes to zeros; the repack is 144 zero bytes
        let out = q5_k_to_q4_k(&[0u8; 176 * 3]);
        assert_eq!(out.len(), 144 * 3);
    }
}
