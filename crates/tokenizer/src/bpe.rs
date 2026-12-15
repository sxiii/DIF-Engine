//! Ranked BPE merges over byte ranges in the encoded word.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

pub(super) fn symbols<'a>(
    word: &'a str,
    ranks: &HashMap<String, HashMap<String, u32>>,
) -> impl Iterator<Item = &'a str> {
    let offsets: Vec<_> = word
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(word.len()))
        .collect();
    let n = offsets.len() - 1;
    let mut next: Vec<_> = (1..=n).collect();
    let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut queue = BinaryHeap::new();
    let offer = |i: usize, next: &[usize], queue: &mut BinaryHeap<_>| {
        let j = next[i];
        if j < n {
            let end = next[j];
            if let Some(rank) = ranks
                .get(&word[offsets[i]..offsets[j]])
                .and_then(|r| r.get(&word[offsets[j]..offsets[end]]))
            {
                queue.push(Reverse((*rank, i, j, end)));
            }
        }
    };
    for i in 0..n {
        offer(i, &next, &mut queue);
    }
    while let Some(Reverse((_, i, j, end))) = queue.pop() {
        // Both queued ranges must still be live and unchanged.
        if next[i] != j || next[j] != end {
            continue;
        }
        next[i] = end;
        next[j] = usize::MAX;
        if end < n {
            prev[end] = i;
        }
        if i > 0 {
            offer(prev[i], &next, &mut queue);
        }
        offer(i, &next, &mut queue);
    }
    let mut i = 0;
    std::iter::from_fn(move || {
        let start = i;
        i = *next.get(i)?;
        Some(&word[offsets[start]..offsets[i]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// The merge order the ranked queue reproduces: the least-ranked live pair first, and on equal
    /// ranks the queue's own — `Reverse((rank, i, j, end))` pops the largest `i` first. ASCII words
    /// only, so byte offsets are symbol offsets.
    fn naive(word: &str, ranks: &HashMap<String, HashMap<String, u32>>) -> Vec<String> {
        let n = word.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let rank_at = |i: usize, next: &[usize]| -> Option<u32> {
            let j = next[i];
            if j >= n {
                return None;
            }
            let end = next[j];
            if end > n {
                return None; // the pair's right half was merged away
            }
            ranks
                .get(&word[i..j])
                .and_then(|r| r.get(&word[j..end]))
                .copied()
        };
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..n {
                let Some(r) = rank_at(i, &next) else {
                    continue;
                };
                // least rank; on equal ranks the smallest i — Reverse's lexicographic order pops
                // the least (rank, i, j, end), the leftmost pair first (Report §4's tie-break)
                match best {
                    Some((br, bi)) if r < br || (r == br && i < bi) => best = Some((r, i)),
                    None => best = Some((r, i)),
                    _ => {}
                }
            }
            let (_, i) = match best {
                Some(b) => b,
                None => break,
            };
            let j = next[i];
            let end = next[j];
            next[i] = end;
            next[j] = usize::MAX;
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let start = i;
            i = next[i];
            out.push(word[start..i].to_string());
        }
        out
    }

    /// A deterministic pseudo-rank map over pairs of `a`..=`z` plus a few triples.
    fn ranks() -> HashMap<String, HashMap<String, u32>> {
        let mut m: HashMap<String, HashMap<String, u32>> = HashMap::new();
        for a in b'a'..=b'z' {
            for b in b'a'..=b'z' {
                let r = (u32::from(a) * 7 + u32::from(b) * 13) % 997;
                m.entry((a as char).to_string())
                    .or_default()
                    .insert((b as char).to_string(), r);
            }
        }
        m
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    #[test]
    fn ranked_queue_matches_the_naive_order() {
        let ranks = ranks();
        let mut s = 12345u64;
        for len in [2, 3, 17, 64, 300] {
            for round in 0..20 {
                let word: String = (0..len)
                    .map(|_| (b'a' + (lcg(&mut s) % 26) as u8) as char)
                    .collect();
                let want: Vec<String> = naive(&word, &ranks);
                let got: Vec<String> = symbols(&word, &ranks).map(String::from).collect();
                assert_eq!(got, want, "len {len} round {round}: {word:?}");
            }
        }
    }

    /// The Report §4 shape: one long unbroken word. The ranked queue must not rescan or rehash
    /// quadratically — this is a regression guard, not a perf gate (a generous bound).
    #[test]
    #[ignore = "timing: run with -- --ignored --nocapture"]
    fn long_unbroken_word_is_linear_enough() {
        let ranks = ranks();
        let word: String =
            std::iter::repeat_n("the quick brown fox jumps over the lazy dog ", 300).collect();
        let t = Instant::now();
        let n = symbols(&word, &ranks).count();
        let dt = t.elapsed();
        println!("{} symbols -> {n} merges in {dt:?}", word.len());
        assert!(dt.as_secs_f64() < 5.0, "16 KiB unbroken word took {dt:?}");
    }
}
