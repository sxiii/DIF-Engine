//! Host-only timing of the two ways the loader can read shard 1 (no GPU).
//!
//! `cold_read <model.gguf> <mmap|read|check> [GiB]`: walks the shard-1 tensors in file order in
//! 64 MiB pieces, as the upload does, and copies them into one buffer, up to `GiB` (default: all).
//! - `mmap`: copies from the mapping (the loader before 2026-12-08).
//! - `read`: `Model::read_at` on `READ_LANES` threads (the loader now).
//! - `check`: both, and compares the bytes.
//!
//! For a cold number use a file that is not in the page cache and drop it again afterwards
//! (`dd if=<file> iflag=nocache count=0`).

use gguf::{Model, READ_LANES, TensorInfo};
use std::time::Instant;

const CHUNK: usize = 64 << 20;

fn read(m: &Model, t: &TensorInfo, at: u64, out: &mut [u8]) {
    let part = out.len().div_ceil(READ_LANES).max(1 << 20);
    std::thread::scope(|s| {
        for (k, c) in out.chunks_mut(part).enumerate() {
            s.spawn(move || m.read_at(t, at + (k * part) as u64, c, k).unwrap());
        }
    });
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, mode) = (&a[1], a[2].as_str());
    let limit = a
        .get(3)
        .map_or(u64::MAX, |g| g.parse::<u64>().unwrap() << 30);
    let m = Model::open(path).unwrap();
    let (mut buf, mut cmp) = (vec![0u8; CHUNK], vec![0u8; CHUNK]);
    let (mut done, t0) = (0u64, Instant::now());
    'all: for t in m.tensors().iter().filter(|t| t.shard == 0) {
        let d = m.data(t);
        for at in (0..d.len()).step_by(CHUNK) {
            let n = CHUNK.min(d.len() - at);
            match mode {
                "mmap" => buf[..n].copy_from_slice(&d[at..at + n]),
                "read" => read(&m, t, at as u64, &mut buf[..n]),
                "check" => {
                    read(&m, t, at as u64, &mut buf[..n]);
                    cmp[..n].copy_from_slice(&d[at..at + n]);
                    assert!(buf[..n] == cmp[..n], "{}: bytes differ at {at}", t.name);
                }
                _ => panic!("mode is mmap, read or check"),
            }
            done += n as u64;
            if done >= limit {
                break 'all;
            }
        }
    }
    let s = t0.elapsed().as_secs_f64();
    println!(
        "{mode}: {:.2} GiB in {s:.2} s = {:.2} GB/s",
        done as f64 / (1u64 << 30) as f64,
        done as f64 / 1e9 / s
    );
}
