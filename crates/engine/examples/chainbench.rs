//! Chain bench: why is the real ~1 s forward (n=64) so much slower than isolated kernels?
//!
//!   A-D (small buffers): dispatch/barrier structure — answered: NOT the cause (A=24 ms).
//!   E (many big buffers): same chain but weights spread over 20/200 device allocations
//!                         totalling ~1.4/13.6 GiB — tests the allocation/size hypothesis.
//!   G (kernel mix):       the engine's exact per-layer dispatch sequence (gemm + pack16 +
//!                         rmsnorm + bias + rope + attn + axpy + swiglu + embed) on small
//!                         buffers — tests the "479 small dispatches" hypothesis.
//!
//!   cargo run --release -p engine --example chainbench
use gpu::{Args, Gpu, Heap, Recorder, kernels};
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

#[repr(C)]
#[derive(Clone, Copy)]
struct PackArgs {
    x: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
    lo: u64,
    idx: u64,
    pad1: u32,
}
unsafe impl Args for PackArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    x: u64,
    w: u64,
    y: u64,
    n: u32,
    h: u32,
    eps: f32,
    pad: u32,
}
unsafe impl Args for RmsArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct BiasArgs {
    c: u64,
    b: u64,
    d16: u64,
    total: u32,
    rows: u32,
    f16out: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for BiasArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxpyArgs {
    c: u64,
    d: u64,
    total: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}
unsafe impl Args for AxpyArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluArgs {
    g: u64,
    u: u64,
    h: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeArgs {
    q: u64,
    k: u64,
    k16: u64,
    cos: u64,
    sin: u64,
    n: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
}
unsafe impl Args for RopeArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    n: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
    scale: f32,
    group: u32,
    nq: u32, // queries = rows [0, nq) of q/o; keys = rows [0, n) of k/v
    pad2: u32,
}
unsafe impl Args for AttnArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedArgs {
    tok: u64,
    emb: u64,
    x: u64,
    n: u32,
    h: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for EmbedArgs {}

const WAVES: u32 = 8;
const H: u64 = 3584;
const KV: u64 = 512;
const FFN: u64 = 18944;
const VOCAB: u64 = 152064;
const NP: u64 = 64;
const NH: u32 = 28;
const NKV: u32 = 4;
const HD: u32 = 128;

fn timed(gpu: &Gpu, cmds: &gpu::Commands<'_>, iters: usize) -> f64 {
    for _ in 0..2 {
        gpu.run(cmds).expect("run");
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        gpu.run(cmds).expect("run");
    }
    t0.elapsed().as_secs_f64() / iters as f64 * 1000.0
}

fn gemm1(r: &mut Recorder<'_>, k: &gpu::Kernel, a: u64, b: u64, c: u64, m: u64, kk: u64, c_stride: u32) {
    let gx = NP.div_ceil(16 * WAVES as u64);
    let gy = m.div_ceil(16);
    r.dispatch(
        k,
        [gx as u32, gy as u32, 1],
        &MulArgs {
            a,
            b,
            c,
            m: m as u32,
            n: NP as u32,
            k: kk as u32,
            c_stride,
            a_lo: 0,
            b_lo: 0,
            kseg: 0,
            c_seg: 0,
        },
    );
}

// -- A-D: small-buffer structure tests ----------------------------------------------------------

struct Small {
    w: gpu::Buffer,
    w_big: gpu::Buffer,
    b: gpu::Buffer,
    c: gpu::Buffer,
    k_a0: gpu::Kernel,
    k_a4: gpu::Kernel,
}

fn small_ctx(gpu: &Gpu) -> Small {
    let w = gpu.buffer(Heap::Device, FFN * H * 2).expect("w");
    let w_big = gpu.buffer(Heap::Device, VOCAB * H * 2).expect("w_big");
    let b = gpu.buffer(Heap::Device, NP * FFN * 2).expect("b");
    let c = gpu.buffer(Heap::Device, NP * VOCAB * 4).expect("c");
    let k_a0 = gpu.kernel("gemm_f16", kernels::GEMM_F16, 32, &[32 * WAVES, 1, 1, 0, 1, 0, 0]).expect("k0");
    let k_a4 = gpu.kernel("gemm_f16", kernels::GEMM_F16, 32, &[32 * WAVES, 1, 1, 0, 1, 0, 4]).expect("k4");
    gpu.once(|r| {
        r.fill(&w, 0, FFN * H * 2, 0x3c003c00);
        r.fill(&w_big, 0, VOCAB * H * 2, 0x3c003c00);
        r.fill(&b, 0, NP * FFN * 2, 0x3c003c00);
    })
    .expect("fill");
    Small { w, w_big, b, c, k_a0, k_a4 }
}

fn abcd(gpu: &Gpu) {
    let cx = small_ctx(gpu);
    let g = |r: &mut Recorder<'_>, a: u64, m: u64, k: u64, ahead4: bool, barrier: bool| {
        gemm1(r, if ahead4 { &cx.k_a4 } else { &cx.k_a0 }, a, cx.b.addr, cx.c.addr, m, k, m as u32);
        if barrier {
            r.barrier();
        }
    };
    let chain = |barrier: bool| {
        let mut r = gpu.record(false).expect("record");
        for _ in 0..28 {
            g(&mut r, cx.w.addr, H, H, false, barrier);
            g(&mut r, cx.w.addr, KV, H, false, barrier);
            g(&mut r, cx.w.addr, KV, H, false, barrier);
            g(&mut r, cx.w.addr, H, H, false, barrier);
            g(&mut r, cx.w.addr, FFN, H, true, barrier);
            g(&mut r, cx.w.addr, FFN, H, true, barrier);
            g(&mut r, cx.w.addr, H, FFN, true, barrier);
        }
        g(&mut r, cx.w_big.addr, VOCAB, H, false, barrier);
        r.finish().expect("finish")
    };
    let cmds_a = chain(true);
    let cmds_b = chain(false);
    let cmds_c = {
        let mut r = gpu.record(false).expect("record");
        for _ in 0..197 {
            g(&mut r, cx.w.addr, FFN, H, true, true);
        }
        r.finish().expect("finish")
    };
    let cmds_d = {
        let mut r = gpu.record(false).expect("record");
        for _ in 0..676 {
            r.barrier();
        }
        r.finish().expect("finish")
    };
    println!("A full chain (197 gemm + 676 barrier), barriers : {:>8.1} ms", timed(gpu, &cmds_a, 5));
    println!("B same chain, no barriers                        : {:>8.1} ms", timed(gpu, &cmds_b, 5));
    println!("C 197x 18944x3584 AHEAD=4 gemm + barriers        : {:>8.1} ms", timed(gpu, &cmds_c, 5));
    println!("D 676 barriers only                              : {:>8.1} ms", timed(gpu, &cmds_d, 20));
}

// -- E: same chain, weights over many big allocations -------------------------------------------

fn e(gpu: &Gpu, n_bufs: u32) {
    let cx = small_ctx(gpu);
    // 136 MiB = the largest per-layer weight (18944x3584 f16); smaller shapes just read a prefix.
    let each = FFN * H * 2;
    let mut ws = Vec::with_capacity(n_bufs as usize);
    for _ in 0..n_bufs {
        let w = gpu.buffer(Heap::Device, each).expect("w");
        gpu.once(|r| r.fill(&w, 0, each, 0x3c003c00)).expect("fill");
        ws.push(w);
    }
    let total_gb = each as f64 * n_bufs as f64 / (1i64 << 30) as f64;
    let mut r = gpu.record(false).expect("record");
    let mut i = 0usize;
    for _ in 0..28 {
        for &(m, k, ahead4) in &[
            (H, H, false),
            (KV, H, false),
            (KV, H, false),
            (H, H, false),
            (FFN, H, true),
            (FFN, H, true),
            (H, FFN, true),
        ] {
            let w = &ws[i % ws.len()];
            gemm1(&mut r, if ahead4 { &cx.k_a4 } else { &cx.k_a0 }, w.addr, cx.b.addr, cx.c.addr, m, k, m as u32);
            r.barrier();
            i += 1;
        }
    }
    gemm1(&mut r, &cx.k_a0, cx.w_big.addr, cx.b.addr, cx.c.addr, VOCAB, H, VOCAB as u32);
    let cmds = r.finish().expect("finish");
    println!("E chain over {n_bufs} x 136 MiB weights ({total_gb:.1} GiB total)          : {:>8.1} ms", timed(gpu, &cmds, 3));
}

// -- G: the engine's exact per-layer kernel mix on small buffers ---------------------------------

struct GBufs {
    x: gpu::Buffer,
    xn: gpu::Buffer,
    q: gpu::Buffer,
    k: gpu::Buffer,
    v: gpu::Buffer,
    k16: gpu::Buffer,
    v16: gpu::Buffer,
    att: gpu::Buffer,
    o_out: gpu::Buffer,
    gate: gpu::Buffer,
    up: gpu::Buffer,
    act: gpu::Buffer,
    d_out: gpu::Buffer,
    b1: gpu::Buffer,
    b2: gpu::Buffer,
    cs: gpu::Buffer,
    small: gpu::Buffer,
    emb: gpu::Buffer,
    w: gpu::Buffer,
    w_big: gpu::Buffer,
    tok: gpu::Buffer,
    logits: gpu::Buffer,
}

fn g(gpu: &Gpu) {
    let dev = |elems: u64| gpu.buffer(Heap::Device, elems * 4).expect("dev");
    let b = GBufs {
        x: dev(NP * H),
        xn: dev(NP * H),
        q: dev(NP * H),
        k: dev(NP * KV),
        v: dev(NP * KV),
        k16: gpu.buffer(Heap::Device, NP * KV * 2).expect("k16"),
        v16: gpu.buffer(Heap::Device, NP * KV * 2).expect("v16"),
        att: dev(NP * H),
        o_out: dev(NP * H),
        gate: dev(NP * FFN),
        up: dev(NP * FFN),
        act: dev(NP * FFN),
        d_out: dev(NP * H),
        b1: dev(NP * H * 2),
        b2: dev(NP * FFN * 2),
        cs: gpu.buffer(Heap::Device, NP * (HD as u64 / 2) * 2 * 4).expect("cs"),
        small: gpu.buffer(Heap::Device, (28 * 11776 + H) * 4).expect("small"),
        emb: gpu.buffer(Heap::Device, NP * H * 2).expect("emb"),
        w: gpu.buffer(Heap::Device, FFN * H * 2).expect("w"),
        w_big: gpu.buffer(Heap::Device, VOCAB * H * 2).expect("w_big"),
        tok: gpu.buffer(Heap::Bar, NP * 4).expect("tok"),
        logits: gpu.buffer(Heap::Bar, NP * VOCAB * 4).expect("logits"),
    };
    let fills: &[(&gpu::Buffer, u64)] = &[
        (&b.x, NP * H * 4),
        (&b.xn, NP * H * 4),
        (&b.q, NP * H * 4),
        (&b.k, NP * KV * 4),
        (&b.v, NP * KV * 4),
        (&b.att, NP * H * 4),
        (&b.o_out, NP * H * 4),
        (&b.gate, NP * FFN * 4),
        (&b.up, NP * FFN * 4),
        (&b.act, NP * FFN * 4),
        (&b.d_out, NP * H * 4),
        (&b.b1, NP * H * 8),
        (&b.b2, NP * FFN * 8),
        (&b.cs, NP * (HD as u64 / 2) * 8),
        (&b.small, (28 * 11776 + H) * 4),
        (&b.emb, NP * H * 2),
        (&b.w, FFN * H * 2),
        (&b.w_big, VOCAB * H * 2),
    ];
    gpu.once(|r| {
        for (buf, size) in fills {
            r.fill(buf, 0, *size, 0x3c003c00);
        }
        // token ids: zero (the 0x3c003c00 pattern would be a billion-token id -> OOB embed read)
        r.fill(&b.tok, 0, NP * 4, 0);
    })
    .expect("fill");

    let k_pack = gpu.kernel("pack16", kernels::PACK16, 32, &[]).expect("pack");
    let k_rms = gpu.kernel("rmsnorm", kernels::RMSNORM, 32, &[]).expect("rms");
    let k_bias = gpu.kernel("bias_add", kernels::BIAS_ADD, 32, &[]).expect("bias");
    let k_rope = gpu.kernel("rope", kernels::ROPE, 32, &[]).expect("rope");
    let k_attn = gpu.kernel("attn_bidir", kernels::ATTN_BIDIR, 32, &[]).expect("attn");
    let k_axpy = gpu.kernel("axpy", kernels::AXPY, 32, &[]).expect("axpy");
    let k_swiglu = gpu.kernel("swiglu", kernels::SWIGLU, 32, &[]).expect("swiglu");
    let k_embed = gpu.kernel("embed_f16", kernels::EMBED_F16, 32, &[]).expect("embed");
    let k_gemm = gpu.kernel("gemm_f16", kernels::GEMM_F16, 32, &[32 * WAVES, 1, 1, 0, 1, 0, 0]).expect("gemm");

    let mut r = gpu.record(false).expect("record");
    let mut n_dispatch = 0usize;
    // embed
    r.dispatch(&k_embed, [(NP * H / 256) as u32, 1, 1], &EmbedArgs {
        tok: b.tok.addr, emb: b.emb.addr, x: b.x.addr, n: NP as u32, h: H as u32, pad1: 0, pad2: 0,
    });
    r.barrier();
    n_dispatch += 1;
    for _li in 0..28 {
        // attn norm + qkv
        r.dispatch(&k_rms, [NP as u32, 1, 1], &RmsArgs { x: b.x.addr, w: b.small.addr, y: b.xn.addr, n: NP as u32, h: H as u32, eps: 1e-6, pad: 0 });
        r.barrier();
        n_dispatch += 1;
        for &(rows, out) in &[(H, b.q.addr), (KV, b.k.addr), (KV, b.v.addr)] {
            r.dispatch(&k_pack, [(NP * (H / 16)).div_ceil(256) as u32, 1, 1], &PackArgs {
                x: b.xn.addr, dst: b.b1.addr, stride: H as u32, n: NP as u32, n_pad: NP as u32, kg: (H / 16) as u32, lo: 0, idx: 0, pad1: 0,
            });
            r.barrier();
            gemm1(&mut r, &k_gemm, b.w.addr, b.b1.addr, out, rows, H, rows as u32);
            r.barrier();
            n_dispatch += 2;
        }
        for &(c, rows, d16) in &[(b.q.addr, H, 0u64), (b.k.addr, KV, 0u64), (b.v.addr, KV, b.v16.addr)] {
            r.dispatch(&k_bias, [(NP * rows / 256) as u32, 1, 1], &BiasArgs { c, b: b.small.addr, d16, total: (NP * rows) as u32, rows: rows as u32, f16out: if d16 != 0 { 1 } else { 0 }, pad1: 0, pad2: 0 });
            r.barrier();
            n_dispatch += 1;
        }
        r.dispatch(&k_rope, [(NP * (NH as u64 + NKV as u64) * (HD as u64 / 2) / 256) as u32, 1, 1], &RopeArgs {
            q: b.q.addr, k: b.k.addr, k16: b.k16.addr, cos: b.cs.addr, sin: b.cs.addr + NP * (HD as u64 / 2) * 4, n: NP as u32, nh: NH, nkv: NKV, hd: HD,
        });
        r.barrier();
        n_dispatch += 1;
        r.dispatch(&k_attn, [((NP + 7) / 8) as u32, NH, 1], &AttnArgs {
            q: b.q.addr, k: b.k16.addr, v: b.v16.addr, o: b.att.addr, n: NP as u32, nh: NH, nkv: NKV, hd: HD,
            scale: 1.0 / (HD as f32).sqrt(), group: NH / NKV, nq: NP as u32, pad2: 0,
        });
        r.barrier();
        n_dispatch += 1;
        // o proj + residual
        r.dispatch(&k_pack, [(NP * (H / 16)).div_ceil(256) as u32, 1, 1], &PackArgs {
            x: b.att.addr, dst: b.b1.addr, stride: H as u32, n: NP as u32, n_pad: NP as u32, kg: (H / 16) as u32, lo: 0, idx: 0, pad1: 0,
        });
        r.barrier();
        gemm1(&mut r, &k_gemm, b.w.addr, b.b1.addr, b.o_out.addr, H, H, H as u32);
        r.barrier();
        r.dispatch(&k_axpy, [(NP * H / 256) as u32, 1, 1], &AxpyArgs { c: b.x.addr, d: b.o_out.addr, total: (NP * H) as u32, pad1: 0, pad2: 0, pad3: 0 });
        r.barrier();
        n_dispatch += 3;
        // ffn
        r.dispatch(&k_rms, [NP as u32, 1, 1], &RmsArgs { x: b.x.addr, w: b.small.addr + 3584 * 4, y: b.xn.addr, n: NP as u32, h: H as u32, eps: 1e-6, pad: 0 });
        r.barrier();
        for out in [b.gate.addr, b.up.addr] {
            r.dispatch(&k_pack, [(NP * (H / 16)).div_ceil(256) as u32, 1, 1], &PackArgs {
                x: b.xn.addr, dst: b.b2.addr, stride: H as u32, n: NP as u32, n_pad: NP as u32, kg: (H / 16) as u32, lo: 0, idx: 0, pad1: 0,
            });
            r.barrier();
            gemm1(&mut r, &k_gemm, b.w.addr, b.b2.addr, out, FFN, H, FFN as u32);
            r.barrier();
            n_dispatch += 2;
        }
        r.dispatch(&k_swiglu, [(NP * FFN / 256) as u32, 1, 1], &SwigluArgs { g: b.gate.addr, u: b.up.addr, h: b.act.addr, n: (NP * FFN) as u32, pad: 0 });
        r.barrier();
        r.dispatch(&k_pack, [(NP * (FFN / 16)).div_ceil(256) as u32, 1, 1], &PackArgs {
            x: b.act.addr, dst: b.b2.addr, stride: FFN as u32, n: NP as u32, n_pad: NP as u32, kg: (FFN / 16) as u32, lo: 0, idx: 0, pad1: 0,
        });
        r.barrier();
        gemm1(&mut r, &k_gemm, b.w.addr, b.b2.addr, b.d_out.addr, H, FFN, H as u32);
        r.barrier();
        r.dispatch(&k_axpy, [(NP * H / 256) as u32, 1, 1], &AxpyArgs { c: b.x.addr, d: b.d_out.addr, total: (NP * H) as u32, pad1: 0, pad2: 0, pad3: 0 });
        r.barrier();
        n_dispatch += 3;
    }
    // final norm + logits
    r.dispatch(&k_rms, [NP as u32, 1, 1], &RmsArgs { x: b.x.addr, w: b.small.addr + (28 * 11776) as u64 * 4, y: b.xn.addr, n: NP as u32, h: H as u32, eps: 1e-6, pad: 0 });
    r.barrier();
    r.dispatch(&k_pack, [(NP * (H / 16)).div_ceil(256) as u32, 1, 1], &PackArgs {
        x: b.xn.addr, dst: b.b1.addr, stride: H as u32, n: NP as u32, n_pad: NP as u32, kg: (H / 16) as u32, lo: 0, idx: 0, pad1: 0,
    });
    r.barrier();
    gemm1(&mut r, &k_gemm, b.w_big.addr, b.b1.addr, b.logits.addr, VOCAB, H, VOCAB as u32);
    r.barrier();
    n_dispatch += 3;
    let cmds = r.finish().expect("finish");
    println!("G engine kernel mix ({n_dispatch} dispatches), small buffers       : {:>8.1} ms", timed(gpu, &cmds, 3));
}

fn main() {
    let gpu = Gpu::new().expect("gpu");
    println!("--- small buffers: structure ---");
    abcd(&gpu);
    println!("\n--- engine kernel mix, small buffers ---");
    g(&gpu);
    println!("\n--- many big allocations ---");
    e(&gpu, 20);
    e(&gpu, 100);
    println!("\nРеальный forward ~1080 ms (n=64). E200 ~1000 ms → виноваты размер/число аллокаций;");
    println!("G ~1000 ms → виноваты малые кернелы; всё быстро → комбинация/другое.");
}