//! Standalone gemm_f16 benchmark: measures TMAC/s for Dream-Coder shapes across
//! (TM, TN, WM, AHEAD, kseg) configurations. Buffers are tiny (<1.5 GiB), so this can run
//! alongside other GPU clients.
use gpu::{Args, Gpu, Heap, kernels};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct MulArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    a_lo: u64,
    b_lo: u64,
    kseg: u32,
    c_seg: u32,
}
unsafe impl Args for MulArgs {}

const WAVES: u32 = 8;

fn ceil_div(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

#[allow(clippy::too_many_arguments)]
fn bench(
    gpu: &Gpu,
    m: u64,
    k: u64,
    np: u64,
    tm: u32,
    tn: u32,
    wm: u32,
    ahead: u32,
    segs: u32,
) -> Option<(f64, f64)> {
    let kern = gpu
        .kernel(
            "gemm_f16",
            kernels::GEMM_F16,
            32,
            &[32 * WAVES, tm, tn, 0, wm, 0, ahead],
        )
        .ok()?;
    let a_size = m * k * 2;
    let b_size = np * k * 2;
    let c_seg_elems = np * m;
    let a = gpu.buffer(Heap::Device, a_size).ok()?;
    let b = gpu.buffer(Heap::Device, b_size).ok()?;
    let c = gpu.buffer(Heap::Device, c_seg_elems * segs as u64 * 4).ok()?;
    gpu.once(|r| {
        r.fill(&a, 0, a_size, 0x3c003c00); // f16 1.0
        r.fill(&b, 0, b_size, 0x3c003c00);
    })
    .ok()?;
    let kg = k / 16;
    let kseg = if segs > 1 { kg.div_ceil(segs as u64) as u32 } else { 0 };
    let wn = WAVES / wm; // waves along tokens
    let gx = ceil_div(np, 16 * tn as u64 * wn as u64) as u32;
    let gy = ceil_div(m, 16 * tm as u64 * wm as u64) as u32;
    let cmds = {
        let mut r = gpu.record(false).ok()?;
        r.dispatch(
            &kern,
            [gx, gy, segs],
            &MulArgs {
                a: a.addr,
                b: b.addr,
                c: c.addr,
                m: m as u32,
                n: np as u32,
                k: k as u32,
                c_stride: m as u32,
                a_lo: 0,
                b_lo: 0,
                kseg,
                c_seg: c_seg_elems as u32,
            },
        );
        r.finish().ok()?
    };
    for _ in 0..3 {
        gpu.run(&cmds).expect("warmup run");
    }
    let iters = 10;
    let t0 = Instant::now();
    for _ in 0..iters {
        gpu.run(&cmds).expect("run");
    }
    let secs = t0.elapsed().as_secs_f64() / iters as f64;
    let tmac = m as f64 * k as f64 * np as f64 / 1e12 / secs;
    let gbs = a_size as f64 / secs / 1e9;
    Some((tmac, gbs))
}

fn main() {
    let gpu = Gpu::new().expect("gpu");
    // Dream-Coder shapes: (m rows, k cols) and token counts
    let shapes = [
        (512u64, 3584u64),    // k/v proj
        (3584, 3584),         // q/o proj
        (18944, 3584),        // gate/up
        (3584, 18944),        // down
        (152064, 3584),       // logits
    ];
    let nps = [64u64, 512];
    let configs: &[(u32, u32, u32, u32, u32)] = &[
        // (tm, tn, wm, ahead, segs)
        (1, 1, 1, 0, 1), // current engine config
        (1, 1, 8, 0, 1),
        (1, 1, 1, 4, 1),
        (1, 1, 8, 4, 1),
        (1, 1, 1, 0, 4),
        (1, 1, 1, 4, 4),
        (2, 2, 1, 0, 1),
        (2, 2, 1, 4, 1),
        (4, 4, 1, 4, 1),
    ];
    for np in nps {
        println!("\n=== n = {np} tokens ===");
        for &(m, k) in &shapes {
            for &(tm, tn, wm, ahead, segs) in configs {
                match bench(&gpu, m, k, np, tm, tn, wm, ahead, segs) {
                    Some((tmac, gbs)) => println!(
                        "{m:>6}x{k:>5} np={np:<4} | TM={tm} TN={tn} WM={wm} AHEAD={ahead} segs={segs} | {tmac:>7.2} TMAC/s  {gbs:>7.1} GB/s(A)",
                    ),
                    None => println!("{m:>6}x{k:>5} np={np:<4} | TM={tm} TN={tn} WM={wm} AHEAD={ahead} segs={segs} | skipped (alloc/shape)"),
                }
            }
        }
    }
}