//! GPU engine for Dream-Coder (Qwen2-7B body, bidirectional diffusion) on RDNA3 / RX 7900 XTX.
//!
//! Number format and kernels follow MAD-Engine's prefill path: every linear is a cooperative-matrix
//! GEMM (`gemm_f16`) on f16-tiled weights (decoded once at load on the CPU with the same
//! `quant::dequantize` as the CPU reference, then rounded to f16) and f16-tiled activations
//! (`pack16`). Dream-specific kernels added here: `rmsnorm`, `rope`, `attn_bidir`, `bias_add`,
//! `axpy`, `embed_f16`.
//!
//! The forward for one padded sequence length is recorded once ([`Engine::record`]) and replayed
//! for every denoising step; only the token buffer (BAR, mapped) changes between steps.

use gpu::{Args, Buffer, Commands, Gpu, Heap, Kernel, Recorder, Result, Staging, kernels};
use half::f16;

// -- push-constant arg blocks (must mirror the shaders' scalar blocks) -------------------------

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
struct RopeArgs {
    q: u64,
    k: u64,
    k16: u64, // f16 twin written alongside the in-place f32 rotate (attn reads k16)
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
    nq: u32, // queries = rows [0, nq) of q/o; keys = rows [0, n) of k/v (full fwd: nq == n)
    pad2: u32,
}
unsafe impl Args for AttnArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct BiasArgs {
    c: u64,
    b: u64,
    d16: u64, // f16 twin output (0 = skip); used for v so attention can read V as f16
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
    idx: u64, // gather rows (compact logits); 0 = identity
    pad1: u32,
}
unsafe impl Args for PackArgs {}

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
struct DumpArgs {
    src: u64,
    dst: u64,
    total: u32,
    lo: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for DumpArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RedArgs {
    src: u64,
    dst: u64,
    total: u32,
    nseg: u32,
    stride: u32,
    pad1: u32,
}
unsafe impl Args for RedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q4Args {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    row_bytes: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for Q4Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    k: u32,
    c_stride: u32,
    row_bytes: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for DenseArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxArgs {
    src: u64,
    out: u64,
    n: u32,
    vocab: u32,
    pad1: u32,
    pad2: u32,
}
unsafe impl Args for ArgmaxArgs {}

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

// -- weight tiles -------------------------------------------------------------------------------

/// Rows per weight/activation tile (MAD-Engine `gemm::TILE`).
const TILE: u64 = 64;
/// Waves per GEMM workgroup.
const WAVES: u32 = 8;


/// Split `rows` into chunks of whole 64-row tiles (tile-contiguous byte slices).
fn row_parts<'a>(out: &'a mut [u8], rows: usize, k: usize) -> Vec<(&'a mut [u8], usize, usize)> {
    let chunk = rows
        .div_ceil(rayon::current_num_threads())
        .next_multiple_of(TILE as usize);
    let mut parts = Vec::new();
    let mut rest = out;
    let mut r0 = 0;
    while r0 < rows {
        let r1 = rows.min(r0 + chunk);
        let len = (r1 - r0) * k * 2;
        let (a, b) = rest.split_at_mut(len);
        parts.push((a, r0, r1));
        rest = b;
        r0 = r1;
    }
    parts
}

/// Decode a GGUF matrix to f16 tiles in gemm-A layout: [row tile of 64][k/16][row][16].
pub fn to_tiles(ty: gguf::GgmlType, data: &[u8], rows: usize, k: usize) -> Vec<u8> {
    assert!(k % 256 == 0 && k % 16 == 0);
    let kg = (k / 16) as u64;
    let rows_pad = rows.next_multiple_of(TILE as usize);
    let mut out = vec![0u8; rows_pad * k * 2];
    let rb = ty.row_bytes(k as u64) as usize;
    let parts = row_parts(&mut out, rows, k);
    rayon::scope(|s| {
        for (part, r0, r1) in parts {
            s.spawn(move |_| {
                let mut local = vec![0f32; k];
                // parts are 64-row-tile aligned; within a tile block the layout is
                // [k-group g][row in tile][16], so row r, column g*16+c sits at
                // ((tile * kg + g) * 64 + r % 64) * 16 + c f16 elements
                for (di, r) in (r0..r1).enumerate() {
                    quant::dequantize(ty, &data[r * rb..(r + 1) * rb], &mut local);
                    let tile = di as u64 / TILE;
                    let rt = di as u64 % TILE;
                    for g in 0..kg {
                        let base = ((tile * kg + g) * TILE + rt) * 16;
                        for c in 0..16u64 {
                            let h = f16::from_f32(local[(g * 16 + c) as usize]).to_le_bytes();
                            let off = ((base + c) * 2) as usize;
                            part[off..off + 2].copy_from_slice(&h);
                        }
                    }
                }
            });
        }
    });
    out
}

/// f16 (not tiled) conversion of a whole matrix, row-major [rows][k].
pub fn to_f16_rows(ty: gguf::GgmlType, data: &[u8], rows: usize, k: usize) -> Vec<u8> {

    let rb = ty.row_bytes(k as u64) as usize;
    let mut out = vec![0u8; rows * k * 2];
    let parts = row_parts(&mut out, rows, k);
    rayon::scope(|s| {
        for (part, r0, r1) in parts {
            s.spawn(move |_| {
                let mut local = vec![0f32; k];
                for (di, r) in (r0..r1).enumerate() {
                    quant::dequantize(ty, &data[r * rb..(r + 1) * rb], &mut local);
                    for c in 0..k {
                        let h = f16::from_f32(local[c]).to_le_bytes();
                        let o = di * k * 2 + c * 2;
                        part[o..o + 2].copy_from_slice(&h);
                    }
                }
            });
        }
    });
    out
}

/// Tuned GEMM pipeline plan for one weight shape (gfx1100, from `gemmbench` results).
/// `segs > 1` splits K across grid-z; each segment writes a partial C that `reduce_seg` sums.
#[derive(Clone, Copy)]
struct GemmPlan {
    tm: u32,
    tn: u32,
    wm: u32,
    ahead: u32,
    segs: u32,
}

/// Host-side sanity scan of a converted f16 blob: NaN/Inf here means the dequantize step or the
/// source GGUF data is broken — no amount of GPU work can fix it. Warns with the tensor name.
fn scan_f16(name: &str, data: &[u8]) {
    use rayon::prelude::*;
    let (nan, inf): (u64, u64) = data
        .par_chunks(1 << 20)
        .map(|ch| {
            let mut nan = 0u64;
            let mut inf = 0u64;
            for b in ch.chunks_exact(2) {
                let v = f16::from_le_bytes([b[0], b[1]]);
                if v.is_nan() {
                    nan += 1;
                } else if v.is_infinite() {
                    inf += 1;
                }
            }
            (nan, inf)
        })
        .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d));
    if nan + inf > 0 {
        eprintln!("WARN host: {name}: {nan} NaN / {inf} Inf f16 values in converted weights");
    }
}

// -- debug instrumentation ----------------------------------------------------------------------

/// A captured intermediate: name, byte offset in the debug buffer, f32 element count.
pub struct Dbg {
    buf: Buffer,
    slots: Vec<(&'static str, u64, u64)>,
    used: u64,
}

impl Dbg {
    /// Reserve `elems` f32 slots in the debug buffer, returning the byte offset.
    fn alloc(&mut self, elems: u64) -> u64 {
        let off = self.used;
        self.used += (elems * 4 + 255) & !255;
        off
    }

    fn copy(
        &mut self,
        r: &mut Recorder<'_>,
        src: &Buffer,
        src_off: u64,
        elems: u64,
        name: &'static str,
    ) {
        r.barrier();
        let off = self.alloc(elems);
        self.slots.push((name, off, elems));
        r.copy(src, src_off, &self.buf, off, elems * 4);
    }

    /// Dump `elems` f16 values starting at f16 index `lo` of the VRAM buffer at byte address
    /// `src` into the debug buffer as f32 (checks what actually landed in VRAM).
    fn dump_f16(
        &mut self,
        r: &mut Recorder<'_>,
        kern: &Kernel,
        src: u64,
        lo: u64,
        elems: u64,
        name: &'static str,
    ) {
        r.barrier();
        let off = self.alloc(elems);
        self.slots.push((name, off, elems));
        let total = elems as u32;
        r.dispatch(
            kern,
            [total.div_ceil(256), 1, 1],
            &DumpArgs {
                src: src + lo * 2,
                dst: self.buf.addr + off,
                total,
                lo: 0,
                pad1: 0,
                pad2: 0,
            },
        );
    }
}

// -- engine -------------------------------------------------------------------------------------

struct TensorBuf {
    buf: Buffer,
    addr: u64,
}

/// Block-decode scratch (DIF_BLOCK > 0): block-sized mirrors of the full-path scratch.
/// The residual stream `x` stays full-size — block forwards read/write it at row offset
/// `lo`, so committed prompt/block rows persist across block steps.
struct BlockScratch {
    xn: TensorBuf,
    q: TensorBuf,
    k: TensorBuf,
    v: TensorBuf,
    att: TensorBuf,
    o_out: TensorBuf,
    gate: TensorBuf,
    up: TensorBuf,
    act: TensorBuf,
    d_out: TensorBuf,
    b1: TensorBuf,
    b2: TensorBuf,
    tok: Buffer, // BAR: block tokens in
}

/// A GEMM weight operand: f16 tiles in VRAM, or raw Q4_K GGUF bytes decoded in-kernel
/// (`gemm_q4_k`) — ~4x less bandwidth than f16 tiles. The `TensorBuf` holds whichever
/// buffer was uploaded; for Q4K the addr is the raw base and the u32 is row_bytes.
enum Weight {
    F16(TensorBuf),
    Q4K(TensorBuf, u32),
}

struct LayerBufs {
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
}

pub struct Engine<'g> {
    pub cfg: dream::Config,
    gpu: &'g Gpu,
    k_rms: Kernel,
    k_rope: Kernel,
    k_attn: Kernel,
    k_bias: Kernel,
    k_axpy: Kernel,
    k_embed: Kernel,
    k_pack: Kernel,
    k_swiglu: Kernel,
    k_dump: Kernel,
    k_reduce: Kernel,
    /// gemm_f16 pipelines keyed by (TM, TN, WM, AHEAD).
    gemms: Vec<((u32, u32, u32, u32), Kernel)>,
    /// gemm_q4_k pipelines keyed by TN.
    q4_gemms: Vec<(u32, Kernel)>,
    /// gemm_dense_q4_k (MAD-style: 64-row workgroups, AHEAD B prefetch, WAHEAD) — only
    /// when q4_mode == 2 and n_pad <= 128; spec constants baked in at creation.
    k_q4_dense: Option<Kernel>,
    /// partial-C scratch for segmented K GEMMs (unused while no plan has segs > 1).
    red: TensorBuf,
    layers: Vec<LayerBufs>,
    /// F32 norms + biases for every layer and the final norm, concatenated.
    small: TensorBuf,
    emb: TensorBuf,
    out_w: Weight,
    // scratch (Device)
    x: TensorBuf,
    xn: TensorBuf,
    q: TensorBuf,
    k: TensorBuf,
    v: TensorBuf,
    /// Persistent per-layer K/V cache (f16): `[n_layers][2 (k|v)][n_pad][kv]`.
    /// A full forward writes every row (prefill); block decode rewrites only its
    /// block's rows, so prompt rows stay frozen (approximate prefix cache, M3).
    kvc: TensorBuf,
    /// M3 block-decode block size in tokens (0 = disabled; DIF_BLOCK env).
    pub block_b: usize,
    /// Block-sized scratch (only when block_b > 0).
    blk: Option<BlockScratch>,
    /// Recorded block forwards, one per block start `lo` (multiple of block_b).
    cmds_blocks: Vec<(u32, Commands<'g>)>,
    /// Argmax over the block logits rows [0, block_b).
    argmax_b_cmds: Option<Commands<'g>>,
    att: TensorBuf,
    o_out: TensorBuf,
    gate: TensorBuf,
    up: TensorBuf,
    act: TensorBuf,
    d_out: TensorBuf,
    b1: TensorBuf, // pack scratch for [n][3584]
    b2: TensorBuf, // pack scratch for [n][ffn]
    cos_sin: TensorBuf,
    // BAR
    tok: Buffer,
    logits: Buffer,
    /// kept alive so the recorded argmax commands' pipeline stays valid
    #[allow(dead_code)]
    k_argmax: Kernel,
    /// `[n_pad][2]` f32: per-row (max value, argmax index) from the last `argmax()` run.
    argmax_out: Buffer,
    argmax_cmds: Option<Commands<'g>>,
    /// `[n_pad]` u32 (BAR, mapped): gather list for the compact logits path — compact token
    /// t packs/predicts row `log_idx[t]` of xn. Host writes it before each masked forward.
    log_idx: Buffer,
    /// Pre-recorded forwards whose final logits GEMM covers only `bucket` (multiple of 64)
    /// gathered token rows — greedy sampling only needs logits at masked positions.
    cmds_mask: Vec<(u32, Commands<'g>)>,
    pub n: usize,
    pub n_pad: usize,
    cmds: Option<Commands<'g>>,
    /// DIF_CHUNKED: the same forward split into per-layer command buffers (embed / 28 layers /
    /// final), run back-to-back by `forward` instead of the single big recording. Workaround for
    /// the @4096 big-recording queue hang (run #29: big CB hangs, per-phase CBs do not).
    cmds_chunks: Vec<Commands<'g>>,
    dbg: Option<Dbg>,
    dbg_cmds: Option<Commands<'g>>,
    /// Offsets into `small` (f32 elements).
    small_off: Vec<[u64; 6]>, // per layer: attn_norm, ffn_norm, q_bias, k_bias, v_bias
    out_norm_off: u64,
}

impl<'g> Engine<'g> {
    /// Load `model_path`, convert every weight to f16 tiles, upload, record the forward for
    /// sequences of exactly `n` tokens (padded to a multiple of 64 internally).
    pub fn new(gpu: &'g Gpu, model_path: &str, n: usize) -> Result<Engine<'g>> {
        let m = gguf::Model::open(model_path).map_err(|e| gpu_err(e.to_string()))?;
        let cfg = dream::Config::from_gguf(&m).map_err(|e| gpu_err(e.to_string()))?;
        // attn_bidir is tiled online-softmax now (512-key LDS tiles) — no static
        // sequence cap; the model supports 32768 positions. Keep a sanity bound so a
        // fat --max-len can't allocate an absurd recording.
        assert!(n <= 32768, "attention supports up to 32768 positions (model max)");
        let n_pad = n.next_multiple_of(TILE as usize);
        let h = cfg.hidden as u64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as u64;
        let ffn = cfg.ffn as u64;
        let vocab = cfg.vocab as u64;
        assert!(h % 64 == 0 && kv % 64 == 0 && ffn % 256 == 0 && vocab % 64 == 0);

        // M3 block decode (DIF_BLOCK=B): record block forwards so a long prompt can be
        // prefilled once and denoised in blocks over the cached K/V. Block size rounds
        // down to a multiple of 64; max-len must itself be a multiple of 64.
        let mut block_b: usize = std::env::var("DIF_BLOCK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if block_b > 0 {
            assert!(n % 64 == 0, "block decode requires --max-len to be a multiple of 64");
            block_b /= 64;
            block_b *= 64;
            assert!(block_b >= 64 && block_b <= n, "DIF_BLOCK: need 64..=max-len");
            assert!(n % block_b == 0, "max-len must be a multiple of the block size ({block_b})");
        }

        // VRAM precheck: f16 tiles for every linear + embedding + output, plus scratch (bytes).
        let layer = 4 * h * h + 4 * kv * h + 6 * ffn * h; // q,o + k,v + gate,up,down, f16
        let scratch = (n_pad as u64) * (6 * h + 2 * kv + 3 * ffn + 4 * h) * 4; // f32 scratch + f16 packs
        let kvc_bytes = cfg.n_layers as u64 * 2 * (n_pad as u64) * kv * 2; // per-layer f16 K/V cache
        let blk_bytes = if block_b > 0 {
            (block_b as u64) * (6 * h + 2 * kv + 3 * ffn + 4 * h) * 4 + (block_b as u64) * (h + ffn) * 8
        } else {
            0
        };
        // the full logits buffer [n_pad][vocab] f32 — was missing from `need`, which let
        // --max-len 4096 pass the budget check and then panic on the per-buffer cap
        let logits_bytes = n_pad as u64 * vocab * 4;
        if logits_bytes > gpu::ARENA_MAX {
            return Err(gpu_err(format!(
                "max-len {n}: logits buffer {:.1} GiB exceeds the {:.0} GiB single-allocation cap — \
                 use a smaller --max-len (block mode still caps at the same buffer)",
                logits_bytes as f64 / (1i64 << 30) as f64,
                gpu::ARENA_MAX as f64 / (1i64 << 30) as f64
            )));
        }
        let need = 4 * vocab * h + cfg.n_layers as u64 * layer + scratch + kvc_bytes + blk_bytes + logits_bytes + (16 << 20);
        let budget = gpu.budget(Heap::Device)?;
        if need + (256 << 20) > budget.free() {
            return Err(gpu::Error::OutOfBudget {
                heap: Heap::Device,
                need: need + (256 << 20),
                free: budget.free(),
            });
        }
        // In-kernel Q4_K decode is OPT-IN (default f16 tiles — the verified fast path):
        // the TN=1 Q4 kernel is correct but slower than f16 (30.0 vs 25.5ms @64 — its
        // synchronous B loads lack gemm_f16's AHEAD prefetch). DIF_Q4=1 -> TN=1 kernel,
        // =2 -> gemm_dense_q4_k (MAD gemm_exp style: 64-row workgroups, AHEAD B prefetch,
        // WAHEAD; np <= 128 only — longer sequences are compute-bound and stay f16).
        let q4_mode: u32 = std::env::var("DIF_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        eprintln!(
            "vram: need {:.1} GiB for weights (f16 upper bound), {:.1} GiB free in device budget{}",
            need as f64 / (1i64 << 30) as f64,
            budget.free() as f64 / (1i64 << 30) as f64,
            if q4_mode >= 1 && n_pad <= 128 { ", Q4_K tensors kept raw (~4x smaller)" } else { "" }
        );

        let mut staging = Staging::new(gpu, 256 << 20)?;
        let t = |name: &str| {
            m.tensor(name)
                .cloned()
                .ok_or_else(|| gpu_err(format!("missing tensor {name}")))
        };

        let k_rms = gpu.kernel("rmsnorm", kernels::RMSNORM, 32, &[])?;
        let k_rope = gpu.kernel("rope", kernels::ROPE, 32, &[])?;
        let k_attn = gpu.kernel("attn_bidir", kernels::ATTN_BIDIR, 32, &[])?;
        let k_bias = gpu.kernel("bias_add", kernels::BIAS_ADD, 32, &[])?;
        let k_axpy = gpu.kernel("axpy", kernels::AXPY, 32, &[])?;
        let k_embed = gpu.kernel("embed_f16", kernels::EMBED_F16, 32, &[])?;
        let k_pack = gpu.kernel("pack16", kernels::PACK16, 32, &[])?;
        let k_swiglu = gpu.kernel("swiglu", kernels::SWIGLU, 32, &[])?;
        let k_dump = gpu.kernel("dump_f16", kernels::DUMP_F16, 32, &[])?;
        let k_reduce = gpu.kernel("reduce_seg", kernels::REDUCE_SEG, 32, &[])?;

        // Upload helpers: Q4_K tensors go to VRAM as raw GGUF bytes (decoded in-kernel by
        // gemm_q4_k); everything else (Q6_K and the rest — this GGUF mixes types!) is
        // converted to f16 tiles on the CPU, same as MAD-Engine's prefill path.
        // `use_q4` = whether in-kernel Q4_K decode will ever run (short sequences only):
        // at np > 128 the GEMMs are compute-bound, so f16 tiles win and the raw bytes
        // would just waste VRAM.
        fn up_w(
            gpu: &Gpu,
            st: &mut Staging,
            m: &gguf::Model,
            name: &str,
            rows: usize,
            k: usize,
            use_q4: bool,
        ) -> Result<Weight> {
            let t = m
                .tensor(name)
                .cloned()
                .ok_or_else(|| gpu_err(format!("missing tensor {name}")))?;
            if use_q4 && format!("{:?}", t.ty) == "Q4_K" {
                let data = m.data(&t);
                assert!(k % 256 == 0 && data.len() == k / 256 * 144 * rows, "{name}: unexpected Q4_K size");
                let buf = gpu.buffer(Heap::Device, data.len() as u64)?;
                gpu.upload(st, &buf, 0, data)?;
                return Ok(Weight::Q4K(TensorBuf { addr: buf.addr, buf }, (k / 256 * 144) as u32));
            }
            let data = to_tiles(t.ty, m.data(&t), rows, k);
            scan_f16(name, &data);
            let buf = gpu.buffer(Heap::Device, data.len() as u64)?;
            gpu.upload(st, &buf, 0, &data)?;
            Ok(Weight::F16(TensorBuf { addr: buf.addr, buf }))
        }
        fn f32_bytes(m: &gguf::Model, name: &str) -> Result<Vec<u8>> {
            let t = m
                .tensor(name)
                .cloned()
                .ok_or_else(|| gpu_err(format!("missing tensor {name}")))?;
            let n_elem = t.n_elements() as usize;
            let mut y = vec![0f32; n_elem];
            quant::dequantize(t.ty, m.data(&t), &mut y);
            let mut bytes = Vec::with_capacity(n_elem * 4);
            for v in &y {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }

        // embedding (f16 rows, gathered by embed_f16)
        let emb_t = t("token_embd.weight")?;
        let emb_data = to_f16_rows(emb_t.ty, m.data(&emb_t), vocab as usize, h as usize);
        scan_f16("token_embd.weight", &emb_data);
        let emb = {
            let buf = gpu.buffer(Heap::Device, emb_data.len() as u64)?;
            gpu.upload(&mut staging, &buf, 0, &emb_data)?;
            TensorBuf { addr: buf.addr, buf }
        };
        // output weight (f16 tiles for the logits GEMM)
        let out_t = t("output.weight")?;
        let out_data = to_tiles(out_t.ty, m.data(&out_t), vocab as usize, h as usize);
        scan_f16("output.weight", &out_data);
        let out_w = {
            let buf = gpu.buffer(Heap::Device, out_data.len() as u64)?;
            gpu.upload(&mut staging, &buf, 0, &out_data)?;
            Weight::F16(TensorBuf { addr: buf.addr, buf })
        };

        // per-layer weights + the small f32 vectors in one buffer
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let use_q4 = q4_mode >= 1 && n_pad <= 128 && block_b == 0;
        let mut small_bytes = Vec::new();
        let mut small_off = Vec::with_capacity(cfg.n_layers);
        let out_norm_off;
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}.");
            let q = up_w(gpu, &mut staging, &m, &format!("{p}attn_q.weight"), h as usize, h as usize, use_q4)?;
            let k = up_w(gpu, &mut staging, &m, &format!("{p}attn_k.weight"), kv as usize, h as usize, use_q4)?;
            let v = up_w(gpu, &mut staging, &m, &format!("{p}attn_v.weight"), kv as usize, h as usize, use_q4)?;
            let o = up_w(gpu, &mut staging, &m, &format!("{p}attn_output.weight"), h as usize, h as usize, use_q4)?;
            let gate = up_w(gpu, &mut staging, &m, &format!("{p}ffn_gate.weight"), ffn as usize, h as usize, use_q4)?;
            let up = up_w(gpu, &mut staging, &m, &format!("{p}ffn_up.weight"), ffn as usize, h as usize, use_q4)?;
            let down = up_w(gpu, &mut staging, &m, &format!("{p}ffn_down.weight"), h as usize, ffn as usize, use_q4)?;
            layers.push(LayerBufs { q, k, v, o, gate, up, down });
            let mut off = [0u64; 6];
            let names = [
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
            ];
            for (slot, name) in off.iter_mut().zip(names) {
                let bytes = f32_bytes(&m, &format!("{p}{name}"))?;
                *slot = small_bytes.len() as u64 / 4;
                small_bytes.extend_from_slice(&bytes);
            }
            small_off.push(off);
        }
        {
            let bytes = f32_bytes(&m, "output_norm.weight")?;
            out_norm_off = small_bytes.len() as u64 / 4;
            small_bytes.extend_from_slice(&bytes);
        }
        let small = {
            let buf = gpu.buffer(Heap::Device, small_bytes.len() as u64)?;
            gpu.upload(&mut staging, &buf, 0, &small_bytes)?;
            TensorBuf { addr: buf.addr, buf }
        };
        staging.flush(gpu)?;

        // GEMM pipelines for every weight shape, precreated (record_mul is &self).
        // Block decode (DIF_BLOCK) may tune to a DIFFERENT plan at the block size —
        // its pipelines and the reduce scratch must cover both token counts.
        let mut gemms: Vec<((u32, u32, u32, u32), Kernel)> = Vec::new();
        let npad = n_pad as u64;
        let nps: Vec<u64> = if block_b > 0 { vec![npad, block_b as u64] } else { vec![npad] };
        let mut red_bytes = 0u64;
        for np_v in nps {
            for (rows, _k) in [(h, h), (kv, h), (ffn, h), (h, ffn), (vocab, h)] {
                let p = Engine::gemm_plan(&cfg, rows, _k, np_v);
                let key = (p.tm, p.tn, p.wm, p.ahead);
                if !gemms.iter().any(|e| e.0 == key) {
                    gemms.push((
                        key,
                        gpu.kernel("gemm_f16", kernels::GEMM_F16, 32, &[32 * WAVES, p.tm, p.tn, 0, p.wm, 0, p.ahead])?,
                    ));
                }
                if p.segs > 1 {
                    red_bytes = red_bytes.max(p.segs as u64 * rows.next_multiple_of(TILE) * np_v * 4);
                }
            }
        }
        let red = {
            let buf = gpu.buffer(Heap::Device, red_bytes.max(16))?;
            TensorBuf { addr: buf.addr, buf }
        };
        // Q4_K pipelines: TN=1 for short sequences (more token blocks), TN=2 for long ones
        // (fewer passes over the weight rows).
        let mut q4_gemms: Vec<(u32, Kernel)> = Vec::new();
        for tn in [1u32, 2] {
            q4_gemms.push((tn, gpu.kernel("gemm_q4_k", kernels::GEMM_Q4_K, 32, &[tn])?));
        }
        // gemm_dense_q4_k (MAD gemm_exp style): workgroup = 64 rows, weights decoded once
        // into 32KiB shared, AHEAD B-tile prefetch + WAHEAD. Spec constants: NPT = token
        // tiles (np/16: 4 or 8), AHEAD = 2. Only for np <= 128; longer sequences stay f16.
        let k_q4_dense = if q4_mode == 2 && use_q4 && n_pad <= 128 {
            Some(gpu.kernel(
                "gemm_dense_q4_k",
                kernels::GEMM_DENSE_Q4_K,
                32,
                &[(n_pad / 16) as u32, 2],
            )?)
        } else {
            None
        };

        // scratch buffers
        let dev = |elems: u64| -> Result<TensorBuf> {
            let buf = gpu.buffer(Heap::Device, elems * 4)?;
            Ok(TensorBuf { addr: buf.addr, buf })
        };
        let np = n_pad as u64;
        let x = dev(np * h)?;
        let xn = dev(np * h)?;
        let q = dev(np * h)?;
        let k = dev(np * kv)?;
        let v = dev(np * kv)?;
        // persistent per-layer f16 K/V cache: [n_layers][2 (k|v)][n_pad][kv]
        let kvc = {
            let buf = gpu.buffer(Heap::Device, cfg.n_layers as u64 * 2 * np * kv * 2)?;
            TensorBuf { addr: buf.addr, buf }
        };
        let att = dev(np * h)?;
        let o_out = dev(np * h)?;
        let gate = dev(np * ffn)?;
        let up = dev(np * ffn)?;
        let act = dev(np * ffn)?;
        let d_out = dev(np * h)?;
        let b1 = dev(np * h * 2)?; // f16 tiles of [n][h]
        let b2 = dev(np * ffn * 2)?;
        // cos/sin tables [n_pad][hd/2] each
        let half = (cfg.head_dim / 2) as u64;
        let mut cs = Vec::with_capacity((n_pad * cfg.head_dim / 2) as usize * 4 * 2);
        for pos in 0..n_pad as u32 {
            for i in 0..half {
                let freq = 1.0 / cfg.rope_theta.powf(i as f32 / half as f32);
                let ang = pos as f32 * freq;
                cs.extend_from_slice(&ang.cos().to_le_bytes());
            }
        }
        for pos in 0..n_pad as u32 {
            for i in 0..half {
                let freq = 1.0 / cfg.rope_theta.powf(i as f32 / half as f32);
                let ang = pos as f32 * freq;
                cs.extend_from_slice(&ang.sin().to_le_bytes());
            }
        }
        let cos_sin = {
            let buf = gpu.buffer(Heap::Device, cs.len() as u64)?;
            gpu.upload(&mut staging, &buf, 0, &cs)?;
            TensorBuf { addr: buf.addr, buf }
        };
        // zero the residual stream once (padding rows must stay zero forever)
        gpu.once(|r| r.fill(&x.buf, 0, np * h * 4, 0))?;
        staging.destroy(gpu);

        // tokens in via BAR; logits stay in VRAM — greedy sampling reads only the
        // GPU-side per-row argmax (4 KB), not hundreds of MB
        let tok = gpu.buffer(Heap::Bar, (n_pad as u64) * 4)?;
        // gather list for the compact logits GEMM (host-written per masked forward)
        let log_idx = gpu.buffer(Heap::Bar, (n_pad as u64) * 4)?;
        let logits = gpu.buffer(Heap::Device, np * vocab * 4)?;
        let k_argmax = gpu.kernel("argmax_rows", kernels::ARGMAX_ROWS, 32, &[])?;
        let argmax_out = gpu.buffer(Heap::Bar, (n_pad as u64) * 8)?;
        let argmax_cmds = {
            let mut r = gpu.record(false)?;
            r.dispatch(
                &k_argmax,
                [n_pad as u32, 1, 1],
                &ArgmaxArgs { src: logits.addr, out: argmax_out.addr, n: n_pad as u32, vocab: vocab as u32, pad1: 0, pad2: 0 },
            );
            r.barrier();
            Some(r.finish()?)
        };

        let mut eng = Engine {
            cfg: cfg.clone(),
            gpu,
            k_rms,
            k_rope,
            k_attn,
            k_bias,
            k_axpy,
            k_embed,
            k_pack,
            k_swiglu,
            k_dump,
            k_reduce,
            gemms,
            q4_gemms,
            k_q4_dense,
            red,
            layers,
            small,
            emb,
            out_w,
            x,
            xn,
            q,
            k,
            v,
            kvc,
            block_b,
            blk: None,
            cmds_blocks: Vec::new(),
            argmax_b_cmds: None,
            att,
            o_out,
            gate,
            up,
            act,
            d_out,
            b1,
            b2,
            cos_sin,
            tok,
            logits,
            k_argmax,
            argmax_out,
            argmax_cmds,
            log_idx,
            cmds_mask: Vec::new(),
            n,
            n_pad,
            cmds: None,
            cmds_chunks: Vec::new(),
            dbg: None,
            dbg_cmds: None,
            small_off,
            out_norm_off,
        };
        eng.record()?;
        // bucketed compact-logits recordings: one per 64-token bucket below n_pad
        let mut bk = 64u64;
        while bk < n_pad as u64 {
            let mut r = gpu.record(false)?;
            eng.emit(&mut r, None, Some(bk))?;
            eng.cmds_mask.push((bk as u32, r.finish()?));
            bk += 64;
        }
        // M3 block decode: block-sized scratch + one recorded forward per block start.
        // The caller runs the full forward once (prefill — fills the K/V cache), then
        // denoises each block with forward_block(lo, tokens).
        if block_b > 0 {
            let b = block_b as u64;
            eng.blk = Some(BlockScratch {
                xn: dev(b * h)?,
                q: dev(b * h)?,
                k: dev(b * kv)?,
                v: dev(b * kv)?,
                att: dev(b * h)?,
                o_out: dev(b * h)?,
                gate: dev(b * ffn)?,
                up: dev(b * ffn)?,
                act: dev(b * ffn)?,
                d_out: dev(b * h)?,
                b1: dev(b * h * 2)?,
                b2: dev(b * ffn * 2)?,
                tok: gpu.buffer(Heap::Bar, b * 4)?,
            });
            let mut lo = 0usize;
            while lo < n {
                let mut r = gpu.record(false)?;
                eng.emit_block(&mut r, lo as u64, b)?;
                eng.cmds_blocks.push((lo as u32, r.finish()?));
                lo += block_b;
            }
            let mut r = gpu.record(false)?;
            r.dispatch(
                &eng.k_argmax,
                [block_b as u32, 1, 1],
                &ArgmaxArgs { src: eng.logits.addr, out: eng.argmax_out.addr, n: block_b as u32, vocab: vocab as u32, pad1: 0, pad2: 0 },
            );
            r.barrier();
            eng.argmax_b_cmds = Some(r.finish()?);
        }
        Ok(eng)
    }

    fn gemm_kernel(&self, tm: u32, tn: u32, wm: u32, ahead: u32) -> Result<&Kernel> {
        self.gemms
            .iter()
            .find(|e| e.0 == (tm, tn, wm, ahead))
            .map(|e| &e.1)
            .ok_or_else(|| gpu_err(format!("no gemm pipeline for tile ({tm},{tn}) wm={wm} ahead={ahead}")))
    }

    /// Per-shape pipeline plan, tuned on gfx1100 with `gemmbench` (best TMAC/s per shape).
    /// Benchpoints are np=64 and np=512; other np values pick the nearest tuned regime.
    fn gemm_plan(cfg: &dream::Config, rows: u64, k: u64, np: u64) -> GemmPlan {
        let h = cfg.hidden as u64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as u64;
        let vocab = cfg.vocab as u64;
        let small = np <= 128;
        // np=64: everything (1,1) tiles; np>=512: (2,2) for q/o, gate/up, down.
        let (tm, tn) = if small { (1, 1) } else { (2, 2) };
        if rows == kv && k == h {
            // k/v proj: segmented K pays off at np=64
            GemmPlan { tm: 1, tn: 1, wm: 1, ahead: 4, segs: if small { 4 } else { 1 } }
        } else if rows == vocab && k == h {
            // logits: AHEAD=0 wins (huge row count, (1,1) tiles at every np)
            GemmPlan { tm: 1, tn: 1, wm: 1, ahead: 0, segs: 1 }
        } else if rows == h && k == h {
            // q/o proj: (2,2) tiles at np=512 NEED AHEAD=4 (33.7 vs 19.3 TMAC/s).
            // @64 stays (1,1) A4 segs1 — gemmbench liked segs4/A0 (8.6 vs 6.9) but it
            // ignores reduce_seg overhead, which made the real engine SLOWER (25.8 vs 25.2ms).
            GemmPlan { tm, tn, wm: 1, ahead: 4, segs: 1 }
        } else if !small && rows != h {
            // gate/up @512: (4,4) tiles with AHEAD=4 (36.1 vs 34.1 TMAC/s)
            GemmPlan { tm: 4, tn: 4, wm: 1, ahead: 4, segs: 1 }
        } else {
            // q/o, gate/up, down: AHEAD=4 prefetch is the big win at both benchpoints
            GemmPlan { tm, tn, wm: 1, ahead: 4, segs: 1 }
        }
    }

    /// Record `C[n_pad][m] = A_tiles · pack(x)` per the shape's tuned plan. `segs > 1` splits K
    /// across grid-z into partials in `red`, summed into C by `reduce_seg`.
    fn record_mul(&self, r: &mut Recorder<'_>, w: &Weight, rows: u64, k: u64, b: u64, x: u64, x_stride: u64, c: u64, c_stride: u64, n: usize) {
        self.record_mul_at(r, w, rows, k, b, x, x_stride, c, c_stride, n as u64, self.n_pad as u64);
    }

    /// Like [`record_mul`], but for an arbitrary token-row count `np_eff` (pack grid, GEMM
    /// `n`, tuned plan) with `n_real` valid rows packed (rest zero-filled) — block decode
    /// calls this with np_eff = n_real = block size, writing C at any device offset.
    fn record_mul_at(&self, r: &mut Recorder<'_>, w: &Weight, rows: u64, k: u64, b: u64, x: u64, x_stride: u64, c: u64, c_stride: u64, n_real: u64, np_eff: u64) {
        let np = np_eff;
        let kg = k / 16;
        // pack activations
        r.dispatch(
            &self.k_pack,
            [(np * kg).div_ceil(256) as u32, 1, 1],
            &PackArgs { x, dst: b, stride: x_stride as u32, n: n_real as u32, n_pad: np as u32, kg: kg as u32, lo: 0, idx: 0, pad1: 0 },
        );
        r.barrier();
        if let Weight::Q4K(tb, row_bytes) = w {
            // raw Q4_K weights: decode in-kernel, no f16 tiles
            if let Some(kern) = &self.k_q4_dense {
                // MAD-style dense GEMM: 64-row workgroups, all waves live. Row counts
                // (512 / 3584 / 18944) are all multiples of 64.
                let m = rows.next_multiple_of(TILE);
                debug_assert!(m % 64 == 0);
                r.dispatch(
                    kern,
                    [1, (m / 64) as u32, 1],
                    &DenseArgs {
                        a: tb.addr,
                        b,
                        c,
                        m: m as u32,
                        k: k as u32,
                        c_stride: c_stride as u32,
                        row_bytes: *row_bytes,
                        pad1: 0,
                        pad2: 0,
                    },
                );
                r.barrier();
                return;
            }
            let tn = if np_eff <= 128 { 1 } else { 2 };
            let kern = self
                .q4_gemms
                .iter()
                .find(|e| e.0 == tn)
                .map(|e| &e.1)
                .expect("q4 gemm pipeline precreated");
            let m = rows.next_multiple_of(TILE);
            let token_blocks = np.div_ceil(16 * tn as u64 * WAVES as u64) as u32;
            let row_blocks = (m / 16) as u32;
            r.dispatch(
                kern,
                [token_blocks, row_blocks, 1],
                &Q4Args {
                    a: tb.addr,
                    b,
                    c,
                    m: m as u32,
                    n: np as u32,
                    k: k as u32,
                    c_stride: c_stride as u32,
                    row_bytes: *row_bytes,
                    pad1: 0,
                    pad2: 0,
                },
            );
            r.barrier();
            return;
        }
        let a = match w {
            Weight::F16(tb) => tb.addr,
            Weight::Q4K(..) => unreachable!(),
        };
        let m = rows.next_multiple_of(TILE);
        let p = Engine::gemm_plan(&self.cfg, rows, k, np_eff);
        let kern = self
            .gemm_kernel(p.tm, p.tn, p.wm, p.ahead)
            .expect("gemm pipeline precreated");
        let wn = (WAVES / p.wm) as u64; // waves along tokens per workgroup
        let token_blocks = np.div_ceil(16 * p.tn as u64 * wn) as u32;
        let row_blocks = m.div_ceil(16 * p.tm as u64 * p.wm as u64) as u32;
        let (c_out, kseg, c_seg) = if p.segs > 1 {
            (self.red.addr, kg.div_ceil(p.segs as u64) as u32, (np * m) as u32)
        } else {
            (c, 0, 0)
        };
        r.dispatch(
            kern,
            [token_blocks, row_blocks, p.segs],
            &MulArgs { a, b, c: c_out, m: m as u32, n: np as u32, k: k as u32, c_stride: c_stride as u32, a_lo: 0, b_lo: 0, kseg, c_seg },
        );
        r.barrier();
        if p.segs > 1 {
            let total = (np * m) as u32;
            self.dsp(
                r,
                &self.k_reduce,
                [total.div_ceil(256), 1, 1],
                &RedArgs { src: self.red.addr, dst: c, total, nseg: p.segs, stride: total, pad1: 0 },
            );
        }
    }

    /// Dispatch with a full memory barrier after it: every following dispatch sees its writes
    /// (MAD-Engine convention — compute→compute visibility is not implied without a barrier).
    fn dsp<A: Args>(&self, r: &mut Recorder<'_>, k: &Kernel, groups: [u32; 3], args: &A) {
        r.dispatch(k, groups, args);
        r.barrier();
    }

    /// Device address of layer `li`'s K rows in the persistent f16 cache (`[n_pad][kv]`).
    fn ck(&self, li: usize) -> u64 {
        let kv = (self.cfg.n_kv_heads * self.cfg.head_dim) as u64;
        self.kvc.addr + (li as u64) * 2 * self.n_pad as u64 * kv * 2
    }

    /// Device address of layer `li`'s V rows in the persistent f16 cache.
    fn cv(&self, li: usize) -> u64 {
        let kv = (self.cfg.n_kv_heads * self.cfg.head_dim) as u64;
        self.ck(li) + self.n_pad as u64 * kv * 2
    }

    const XNAMES: [&'static str; 28] = [
        "x00", "x01", "x02", "x03", "x04", "x05", "x06", "x07", "x08", "x09", "x10", "x11",
        "x12", "x13", "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23",
        "x24", "x25", "x26", "x27",
    ];

    /// Record the whole forward for the current `n` (padded) into replayable commands.
    /// With `dbg`, copies key intermediates into the debug buffer (timed recording).
    /// `bucket`: Some(b) records the compact final — the logits GEMM covers only the
    /// `b` gathered rows named by `log_idx` instead of all n_pad rows.
    fn emit(&self, r: &mut Recorder<'_>, mut dbg: Option<&mut Dbg>, bucket: Option<u64>) -> Result<()> {
        let cfg = &self.cfg;
        self.emit_embed(r, dbg.as_deref_mut())?;
        for li in 0..cfg.n_layers {
            self.emit_layer(r, li, dbg.as_deref_mut())?;
        }
        self.emit_final(r, dbg.as_deref_mut(), bucket)?;
        Ok(())
    }

    /// embed: tok → x rows [0, n)
    fn emit_embed(&self, r: &mut Recorder<'_>, mut dbg: Option<&mut Dbg>) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden as u64;
        let n = self.n as u32;
        let nr = self.n as u64;
        self.dsp(r, 
            &self.k_embed,
            [(n as u64 * h).div_ceil(256) as u32, 1, 1],
            &EmbedArgs { tok: self.tok.addr, emb: self.emb.addr, x: self.x.addr, n, h: h as u32, pad1: 0, pad2: 0 },
        );
        if let Some(d) = dbg.as_mut() {
            d.copy(r, &self.x.buf, 0, nr * h, "embed.x");
        }
        Ok(())
    }

    /// One transformer layer: attention block + ffn block with residual adds.
    fn emit_layer(&self, r: &mut Recorder<'_>, li: usize, mut dbg: Option<&mut Dbg>) -> Result<()> {
        self.emit_attn_block(r, li, dbg.as_deref_mut())?;
        self.emit_ffn_block(r, li, dbg.as_deref_mut())
    }

    /// Attention block: norm + q/k/v gemm + biases + rope + attention + o gemm + residual.
    fn emit_attn_block(&self, r: &mut Recorder<'_>, li: usize, mut dbg: Option<&mut Dbg>) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden as u64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as u64;
        let np = self.n_pad as u64;
        let n = self.n as u32;
        let nr = self.n as u64;
        let nh = cfg.n_heads as u32;
        let nkv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        {
            let l = &self.layers[li];
            let off = self.small_off[li];
            let s = self.small.addr;
            let norm_w = s + off[0] * 4;
            let qb = s + off[2] * 4;
            let kb = s + off[3] * 4;
            let vb = s + off[4] * 4;
            // attention
            self.dsp(r, 
                &self.k_rms,
                [self.n_pad as u32, 1, 1],
                &RmsArgs { x: self.x.addr, w: norm_w, y: self.xn.addr, n: self.n_pad as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
            );
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.xn.buf, 0, nr * h, "l0.xn");
                }
            }
            self.record_mul(r, &l.q, h, h, self.b1.addr, self.xn.addr, h, self.q.addr, h, self.n);
            self.record_mul(r, &l.k, kv, h, self.b1.addr, self.xn.addr, h, self.k.addr, kv, self.n);
            self.record_mul(r, &l.v, kv, h, self.b1.addr, self.xn.addr, h, self.v.addr, kv, self.n);
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    // v straight out of the GEMM, BEFORE bias_add — isolates gemm vs bias
                    d.copy(r, &self.v.buf, 0, nr * kv, "l0.v_gemm");
                    // biases as they live in the small VRAM buffer
                    d.copy(r, &self.small.buf, qb - self.small.addr, kv, "l0.qbias");
                    d.copy(r, &self.small.buf, kb - self.small.addr, kv, "l0.kbias");
                    d.copy(r, &self.small.buf, vb - self.small.addr, kv, "l0.vbias");
                    // first 1024 f16 of the layer-0 v and k weight tiles, read back from VRAM
                    // (f16-tiled weights only — Q4_K tensors hold raw GGUF bytes)
                    let wk_dump = self.k_dump.clone();
                    if let Weight::F16(tb) = &l.v {
                        d.dump_f16(r, &wk_dump, tb.addr, 0, 1024, "w0.v_f16");
                    }
                    if let Weight::F16(tb) = &l.k {
                        d.dump_f16(r, &wk_dump, tb.addr, 0, 1024, "w0.k_f16");
                    }
                }
            }
            self.dsp(r, &self.k_bias, [(np * h).div_ceil(256) as u32, 1, 1], &BiasArgs { c: self.q.addr, b: qb, d16: 0, total: (np * h) as u32, rows: h as u32, f16out: 0, pad1: 0, pad2: 0 });
            self.dsp(r, &self.k_bias, [(np * kv).div_ceil(256) as u32, 1, 1], &BiasArgs { c: self.k.addr, b: kb, d16: 0, total: (np * kv) as u32, rows: kv as u32, f16out: 0, pad1: 0, pad2: 0 });
            // v bias also emits the f16 twin attention reads — straight into the
            // persistent per-layer K/V cache (block decode keeps these rows frozen)
            self.dsp(r, &self.k_bias, [(np * kv).div_ceil(256) as u32, 1, 1], &BiasArgs { c: self.v.addr, b: vb, d16: self.cv(li), total: (np * kv) as u32, rows: kv as u32, f16out: 1, pad1: 0, pad2: 0 });
            self.dsp(r, 
                &self.k_rope,
                [(n as u64 * (nh as u64 + nkv as u64) * (hd / 2) as u64).div_ceil(256) as u32, 1, 1],
                &RopeArgs { q: self.q.addr, k: self.k.addr, k16: self.ck(li), cos: self.cos_sin.addr, sin: self.cos_sin.addr + np * (hd / 2) as u64 * 4, n, nh, nkv, hd },
            );
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.q.buf, 0, nr * h, "l0.q");
                    d.copy(r, &self.k.buf, 0, nr * kv, "l0.k");
                    d.copy(r, &self.v.buf, 0, nr * kv, "l0.v");
                }
            }
            // attn_bidir processes 8 query positions per workgroup
            // attention reads the f16 K/V twins (written by rope / v bias_add)
            self.dsp(r, &self.k_attn, [(n + 7) / 8, nh, 1], &AttnArgs { q: self.q.addr, k: self.ck(li), v: self.cv(li), o: self.att.addr, n, nh, nkv, hd, scale, group: nh / nkv, nq: n, pad2: 0 });
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.att.buf, 0, nr * h, "l0.att");
                }
            }
            self.record_mul(r, &l.o, h, h, self.b1.addr, self.att.addr, h, self.o_out.addr, h, self.n);
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.o_out.buf, 0, nr * h, "l0.o_out");
                }
            }
            self.dsp(r, &self.k_axpy, [(np * h).div_ceil(256) as u32, 1, 1], &AxpyArgs { c: self.x.addr, d: self.o_out.addr, total: (np * h) as u32, pad1: 0, pad2: 0, pad3: 0 });
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.x.buf, 0, nr * h, "l0.x_attn");
                }
            }
        }
        Ok(())
    }

    /// FFN block: norm + gate/up gemm + swiglu + down gemm + residual.
    fn emit_ffn_block(&self, r: &mut Recorder<'_>, li: usize, mut dbg: Option<&mut Dbg>) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden as u64;
        let ffn = cfg.ffn as u64;
        let np = self.n_pad as u64;
        let nr = self.n as u64;
        {
            let l = &self.layers[li];
            let off = self.small_off[li];
            let s = self.small.addr;
            let ffn_norm_w = s + off[1] * 4;
            // ffn
            self.dsp(r, 
                &self.k_rms,
                [self.n_pad as u32, 1, 1],
                &RmsArgs { x: self.x.addr, w: ffn_norm_w, y: self.xn.addr, n: self.n_pad as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
            );
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.xn.buf, 0, nr * h, "l0.xn2");
                }
            }
            self.record_mul(r, &l.gate, ffn, h, self.b2.addr, self.xn.addr, h, self.gate.addr, ffn, self.n);
            self.record_mul(r, &l.up, ffn, h, self.b2.addr, self.xn.addr, h, self.up.addr, ffn, self.n);
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.gate.buf, 0, 8192, "l0.gate");
                    d.copy(r, &self.up.buf, 0, 8192, "l0.up");
                }
            }
            self.dsp(r, &self.k_swiglu, [(np * ffn / 256) as u32, 1, 1], &SwigluArgs { g: self.gate.addr, u: self.up.addr, h: self.act.addr, n: (np * ffn) as u32, pad: 0 });
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.act.buf, 0, 8192, "l0.act");
                }
            }
            self.record_mul(r, &l.down, h, ffn, self.b2.addr, self.act.addr, ffn, self.d_out.addr, h, self.n);
            if let Some(d) = dbg.as_mut() {
                if li == 0 {
                    d.copy(r, &self.d_out.buf, 0, nr * h, "l0.d_out");
                }
            }
            self.dsp(r, &self.k_axpy, [(np * h).div_ceil(256) as u32, 1, 1], &AxpyArgs { c: self.x.addr, d: self.d_out.addr, total: (np * h) as u32, pad1: 0, pad2: 0, pad3: 0 });
            if let Some(d) = dbg.as_mut() {
                d.copy(r, &self.x.buf, 0, nr * h, Self::XNAMES[li]);
            }
        }
        Ok(())
    }

    /// Final norm + logits GEMM for all padded positions — or, with `bucket`, only the
    /// `bucket` rows gathered through `log_idx` (compact path; compact row t = xn row
    /// log_idx[t], written to logits row t).
    fn emit_final(&self, r: &mut Recorder<'_>, mut dbg: Option<&mut Dbg>, bucket: Option<u64>) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden as u64;
        let vocab = cfg.vocab as u64;
        let nr = self.n as u64;
        // final norm for all padded positions (cheap; the gather happens in the pack)
        self.dsp(r, 
            &self.k_rms,
            [self.n_pad as u32, 1, 1],
            &RmsArgs { x: self.x.addr, w: self.small.addr + self.out_norm_off * 4, y: self.xn.addr, n: self.n_pad as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
        );
        if let Some(d) = dbg.as_mut() {
            d.copy(r, &self.xn.buf, 0, nr * h, "xn_final");
        }
        match bucket {
            None => {
                self.record_mul(r, &self.out_w, vocab, h, self.b1.addr, self.xn.addr, h, self.logits.addr, vocab, self.n);
            }
            Some(b) => {
                self.record_mul_gather(r, &self.out_w, vocab, h, self.b1.addr, self.xn.addr, h, self.logits.addr, vocab, b);
            }
        }
        if let Some(d) = dbg.as_mut() {
            d.copy(r, &self.logits, 0, vocab, "logits0");
        }
        Ok(())
    }

    /// F16-only GEMM over `bucket` gathered token rows: pack16 reads row `log_idx[t]` of x
    /// for compact token t (all `bucket` entries valid — the host pads the list), and the
    /// GEMM grid covers `bucket` tokens instead of n_pad. Used exclusively for out_w.
    fn record_mul_gather(&self, r: &mut Recorder<'_>, w: &Weight, rows: u64, k: u64, b: u64, x: u64, x_stride: u64, c: u64, c_stride: u64, bucket: u64) {
        let kg = k / 16;
        r.dispatch(
            &self.k_pack,
            [(bucket * kg).div_ceil(256) as u32, 1, 1],
            &PackArgs { x, dst: b, stride: x_stride as u32, n: bucket as u32, n_pad: bucket as u32, kg: kg as u32, lo: 0, idx: self.log_idx.addr, pad1: 0 },
        );
        r.barrier();
        let a = match w {
            Weight::F16(tb) => tb.addr,
            Weight::Q4K(..) => unreachable!("out_w is always f16 tiles"),
        };
        let m = rows.next_multiple_of(TILE);
        let p = Engine::gemm_plan(&self.cfg, rows, k, bucket);
        let kern = self
            .gemm_kernel(p.tm, p.tn, p.wm, p.ahead)
            .expect("gemm pipeline precreated");
        debug_assert_eq!(p.segs, 1, "gather path has no segmented reduce");
        let wn = (WAVES / p.wm) as u64;
        let token_blocks = bucket.div_ceil(16 * p.tn as u64 * wn) as u32;
        let row_blocks = m.div_ceil(16 * p.tm as u64 * p.wm as u64) as u32;
        r.dispatch(
            kern,
            [token_blocks, row_blocks, 1],
            &MulArgs { a, b, c, m: m as u32, n: bucket as u32, k: k as u32, c_stride: c_stride as u32, a_lo: 0, b_lo: 0, kseg: 0, c_seg: 0 },
        );
        r.barrier();
    }

    /// M3 block decode: record the forward for block rows [lo, lo+b) only.
    /// Reads/writes the residual stream `x` at row offset `lo` (full-size buffer, rows
    /// outside the block untouched); attention queries are the block rows, keys are the
    /// WHOLE cached sequence [0, n) — prompt K/V frozen from the prefill forward, the
    /// block's own K/V rewritten into the cache at offset `lo` every step. This is the
    /// documented approximation: prompt hidden states were computed once with the mask
    /// region present and never refreshed.
    fn emit_block(&self, r: &mut Recorder<'_>, lo: u64, b: u64) -> Result<()> {
        let cfg = &self.cfg;
        let h = cfg.hidden as u64;
        let kv = (cfg.n_kv_heads * cfg.head_dim) as u64;
        let ffn = cfg.ffn as u64;
        let vocab = cfg.vocab as u64;
        let half = (cfg.head_dim / 2) as u64;
        let np = self.n_pad as u64;
        let nb = self.n as u64; // key rows in the cache (padded tail never read)
        let nh = cfg.n_heads as u32;
        let nkv = cfg.n_kv_heads as u32;
        let hd = cfg.head_dim as u32;
        let scale = 1.0 / (hd as f32).sqrt();
        let bs = self.blk.as_ref().expect("block scratch allocated");
        let xb = self.x.addr + lo * h * 4; // residual stream at the block offset
        // embed: tok_b -> x rows [lo, lo+b)
        self.dsp(r,
            &self.k_embed,
            [(b * h).div_ceil(256) as u32, 1, 1],
            &EmbedArgs { tok: bs.tok.addr, emb: self.emb.addr, x: xb, n: b as u32, h: h as u32, pad1: 0, pad2: 0 },
        );
        for li in 0..cfg.n_layers {
            let l = &self.layers[li];
            let off = self.small_off[li];
            let s = self.small.addr;
            let (ck, cv) = (self.ck(li), self.cv(li));
            // attention norm + q/k/v projections (block rows only)
            self.dsp(r,
                &self.k_rms,
                [b as u32, 1, 1],
                &RmsArgs { x: xb, w: s + off[0] * 4, y: bs.xn.addr, n: b as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
            );
            self.record_mul_at(r, &l.q, h, h, bs.b1.addr, bs.xn.addr, h, bs.q.addr, h, b, b);
            self.record_mul_at(r, &l.k, kv, h, bs.b1.addr, bs.xn.addr, h, bs.k.addr, kv, b, b);
            self.record_mul_at(r, &l.v, kv, h, bs.b1.addr, bs.xn.addr, h, bs.v.addr, kv, b, b);
            // biases; v's f16 twin lands in the cache at the block's rows
            self.dsp(r, &self.k_bias, [(b * h).div_ceil(256) as u32, 1, 1], &BiasArgs { c: bs.q.addr, b: s + off[2] * 4, d16: 0, total: (b * h) as u32, rows: h as u32, f16out: 0, pad1: 0, pad2: 0 });
            self.dsp(r, &self.k_bias, [(b * kv).div_ceil(256) as u32, 1, 1], &BiasArgs { c: bs.k.addr, b: s + off[3] * 4, d16: 0, total: (b * kv) as u32, rows: kv as u32, f16out: 0, pad1: 0, pad2: 0 });
            self.dsp(r, &self.k_bias, [(b * kv).div_ceil(256) as u32, 1, 1], &BiasArgs { c: bs.v.addr, b: s + off[4] * 4, d16: cv + lo * kv * 2, total: (b * kv) as u32, rows: kv as u32, f16out: 1, pad1: 0, pad2: 0 });
            // rope at ABSOLUTE positions lo..lo+b (cos/sin tables offset by lo rows);
            // the f16 K twin is written into the cache at the block's rows
            self.dsp(r,
                &self.k_rope,
                [(b * (nh as u64 + nkv as u64) * (hd / 2) as u64).div_ceil(256) as u32, 1, 1],
                &RopeArgs { q: bs.q.addr, k: bs.k.addr, k16: ck + lo * kv * 2, cos: self.cos_sin.addr + lo * half * 4, sin: self.cos_sin.addr + np * half * 4 + lo * half * 4, n: b as u32, nh, nkv, hd },
            );
            // attention: queries = block rows [0, b), keys = whole cache [0, nb)
            self.dsp(r, &self.k_attn, [((b + 7) / 8) as u32, nh, 1], &AttnArgs { q: bs.q.addr, k: ck, v: cv, o: bs.att.addr, n: nb as u32, nh, nkv, hd, scale, group: nh / nkv, nq: b as u32, pad2: 0 });
            // o proj + residual into x at the block offset
            self.record_mul_at(r, &l.o, h, h, bs.b1.addr, bs.att.addr, h, bs.o_out.addr, h, b, b);
            self.dsp(r, &self.k_axpy, [(b * h).div_ceil(256) as u32, 1, 1], &AxpyArgs { c: xb, d: bs.o_out.addr, total: (b * h) as u32, pad1: 0, pad2: 0, pad3: 0 });
            // ffn (block rows only)
            self.dsp(r,
                &self.k_rms,
                [b as u32, 1, 1],
                &RmsArgs { x: xb, w: s + off[1] * 4, y: bs.xn.addr, n: b as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
            );
            self.record_mul_at(r, &l.gate, ffn, h, bs.b2.addr, bs.xn.addr, h, bs.gate.addr, ffn, b, b);
            self.record_mul_at(r, &l.up, ffn, h, bs.b2.addr, bs.xn.addr, h, bs.up.addr, ffn, b, b);
            self.dsp(r, &self.k_swiglu, [(b * ffn / 256) as u32, 1, 1], &SwigluArgs { g: bs.gate.addr, u: bs.up.addr, h: bs.act.addr, n: (b * ffn) as u32, pad: 0 });
            self.record_mul_at(r, &l.down, h, ffn, bs.b2.addr, bs.act.addr, ffn, bs.d_out.addr, h, b, b);
            self.dsp(r, &self.k_axpy, [(b * h).div_ceil(256) as u32, 1, 1], &AxpyArgs { c: xb, d: bs.d_out.addr, total: (b * h) as u32, pad1: 0, pad2: 0, pad3: 0 });
        }
        // final norm + logits over the block rows — into the shared logits buffer, rows [0, b)
        self.dsp(r,
            &self.k_rms,
            [b as u32, 1, 1],
            &RmsArgs { x: xb, w: self.small.addr + self.out_norm_off * 4, y: bs.xn.addr, n: b as u32, h: h as u32, eps: cfg.rms_eps, pad: 0 },
        );
        self.record_mul_at(r, &self.out_w, vocab, h, bs.b1.addr, bs.xn.addr, h, self.logits.addr, vocab, b, b);
        Ok(())
    }

    /// Record the replayable forward (no instrumentation).
    fn record(&mut self) -> Result<()> {
        let mut r = self.gpu.record(false)?;
        self.emit(&mut r, None, None)?;
        self.cmds = Some(r.finish()?);
        // Chunked by default from n_pad >= 3072: the single big recording hangs the queue at
        // 4096 (run #29 — big CB @2048 fine, @4096 hangs; per-layer CBs survive @4096).
        let chunked = match std::env::var("DIF_CHUNKED") {
            Ok(v) => v != "0",
            Err(_) => self.n_pad >= 3072,
        };
        if chunked {
            self.cmds_chunks.push({
                let mut r = self.gpu.record(false)?;
                self.emit_embed(&mut r, None)?;
                r.finish()?
            });
            for li in 0..self.cfg.n_layers {
                self.cmds_chunks.push({
                    let mut r = self.gpu.record(false)?;
                    self.emit_layer(&mut r, li, None)?;
                    r.finish()?
                });
            }
            self.cmds_chunks.push({
                let mut r = self.gpu.record(false)?;
                self.emit_final(&mut r, None, None)?;
                r.finish()?
            });
        }
        Ok(())
    }

    /// Record a timed, instrumented forward that copies intermediates to a BAR debug buffer.
    pub fn record_debug(&mut self) -> Result<()> {
        let np = self.n_pad as u64;
        let h = self.cfg.hidden as u64;
        let mut used = 0u64;
        used += np * h * 4; // embed.x
        used += 9 * np * h * 4 + 2 * np * (self.cfg.n_kv_heads * self.cfg.head_dim) as u64 * 4; // l0 stages
        used += 3 * 8192 * 4; // gate/up/act samples
        used += self.cfg.n_layers as u64 * np * h * 4; // x per layer
        used += np * h * 4 + self.cfg.vocab as u64 * 4; // xn_final + logits0
        used += 1 << 20;
        let buf = self.gpu.buffer(Heap::Bar, used)?;
        let mut d = Dbg { buf, slots: Vec::new(), used: 0 };
        let mut r = self.gpu.record(true)?;
        self.emit(&mut r, Some(&mut d), None)?;
        self.dbg_cmds = Some(r.finish()?);
        self.dbg = Some(d);
        Ok(())
    }

    /// Run the instrumented forward and wait.
    pub fn debug_run(&self, tokens: &[u32]) -> Result<Option<gpu::Timings>> {
        assert_eq!(tokens.len(), self.n);
        let ptr = self.tok.mapped().expect("tok buffer mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, self.n);
            dst.copy_from_slice(tokens);
        }
        self.gpu
            .run(self.dbg_cmds.as_ref().expect("debug forward recorded"))
    }

    /// Print per-stage stats (NaN/Inf counts, L2, max) of the last debug run.
    pub fn debug_report(&self) {
        let d = self.dbg.as_ref().expect("record_debug first");
        let ptr = d.buf.mapped().expect("dbg mapped");
        for (name, off, elems) in &d.slots {
            let s = unsafe {
                std::slice::from_raw_parts((ptr as *const f32).add(*off as usize / 4), *elems as usize)
            };
            let mut nan = 0usize;
            let mut inf = 0usize;
            let mut l2 = 0f64;
            let mut mx = 0f32;
            for &v in s {
                if v.is_nan() {
                    nan += 1;
                } else if v.is_infinite() {
                    inf += 1;
                } else {
                    l2 += (v as f64) * (v as f64);
                    mx = mx.max(v.abs());
                }
            }
            let first: Vec<f32> = s.iter().copied().take(4).collect();
            let pct = 100.0 * nan as f64 / s.len().max(1) as f64;
            println!(
                "{name:>10}: n={n} nan={nan} ({pct:.1}%) inf={inf} l2={l2:.3} max={mx:.3} first={first:?}",
                n = s.len(),
                nan = nan,
                pct = pct,
                inf = inf,
                l2 = l2.sqrt(),
                mx = mx,
                first = first,
            );
        }
    }

    /// Write `tokens` (len == n) into the token buffer, run the recorded forward, wait.
    pub fn forward(&self, tokens: &[u32]) -> Result<()> {
        assert_eq!(tokens.len(), self.n);
        let ptr = self.tok.mapped().expect("tok buffer mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, self.n);
            dst.copy_from_slice(tokens);
        }
        if !self.cmds_chunks.is_empty() {
            for c in &self.cmds_chunks {
                self.gpu.run(c)?;
            }
            return Ok(());
        }
        self.gpu
            .run(self.cmds.as_ref().expect("forward recorded"))?;
        Ok(())
    }

    /// Forward whose final logits GEMM covers only the rows in `srcs` (the positions the
    /// caller will sample): compact row t of the logits buffer / argmax output corresponds
    /// to `srcs[t]`. Greedy path only — `srcs` must be non-empty and ≤ n_pad. The list is
    /// padded to a 64-row bucket (last entry repeated); padded rows compute duplicates that
    /// the caller never reads.
    pub fn forward_masked(&self, tokens: &[u32], srcs: &[u32]) -> Result<()> {
        assert_eq!(tokens.len(), self.n);
        assert!(!srcs.is_empty() && srcs.len() <= self.n_pad);
        let bucket = srcs.len().next_multiple_of(64).min(self.n_pad);
        let ptr = self.log_idx.mapped().expect("log_idx mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, bucket);
            let last = srcs[srcs.len() - 1];
            for (t, d) in dst.iter_mut().enumerate() {
                *d = if t < srcs.len() { srcs[t] } else { last };
            }
        }
        let ptr = self.tok.mapped().expect("tok buffer mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, self.n);
            dst.copy_from_slice(tokens);
        }
        if bucket as usize == self.n_pad && !self.cmds_chunks.is_empty() {
            for c in &self.cmds_chunks {
                self.gpu.run(c)?;
            }
            return Ok(());
        }
        let cmds = if bucket as usize == self.n_pad {
            self.cmds.as_ref().expect("forward recorded")
        } else {
            &self
                .cmds_mask
                .iter()
                .find(|(b, _)| *b as usize == bucket)
                .expect("bucket variant recorded")
                .1
        };
        self.gpu.run(cmds)?;
        Ok(())
    }

    /// M3 block decode: run the recorded forward for block rows [lo, lo+block_b).
    /// `tokens` = the current seq slice seq[lo..lo+block_b]. Requires the prefill
    /// (`forward`) to have run first so the K/V cache holds the prompt rows.
    pub fn forward_block(&self, lo: usize, tokens: &[u32]) -> Result<()> {
        let b = self.block_b;
        assert!(b > 0, "engine built without DIF_BLOCK");
        assert!(lo % b == 0 && lo + b <= self.n, "forward_block: lo out of range");
        assert_eq!(tokens.len(), b);
        let bs = self.blk.as_ref().expect("block scratch");
        let ptr = bs.tok.mapped().expect("tok_b mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, b);
            dst.copy_from_slice(tokens);
        }
        let cmds = &self
            .cmds_blocks
            .iter()
            .find(|(l, _)| *l as usize == lo)
            .expect("block variant recorded")
            .1;
        self.gpu.run(cmds)?;
        Ok(())
    }

    /// Per-row argmax of the block logits from the last `forward_block`: rows [0, block_b)
    /// correspond to positions lo+j (j = 0..block_b).
    pub fn argmax_block(&self) -> Result<Vec<(f32, u32)>> {
        let b = self.block_b;
        assert!(b > 0, "engine built without DIF_BLOCK");
        self.gpu
            .run(self.argmax_b_cmds.as_ref().expect("block argmax recorded"))?;
        let ptr = self.argmax_out.mapped().expect("argmax_out mapped");
        unsafe {
            let vals = ptr as *const f32;
            Ok((0..b)
                .map(|r| {
                    let v = *vals.add(r * 2);
                    let i = f32::to_bits(*vals.add(r * 2 + 1));
                    (v, i)
                })
                .collect())
        }
    }

    /// Run the forward split into phases (embed / each layer / final+logits) as separate
    /// command buffers, timing each with the GPU fence clock. One-off profiling tool: no
    /// timestamps, so no per-dispatch overhead — but each phase pays a submit+drain.
    pub fn forward_phases(&self, tokens: &[u32]) -> Result<Vec<(String, f64)>> {
        assert_eq!(tokens.len(), self.n);
        let ptr = self.tok.mapped().expect("tok buffer mapped");
        unsafe {
            let dst = std::slice::from_raw_parts_mut(ptr as *mut u32, self.n);
            dst.copy_from_slice(tokens);
        }
        let mut out: Vec<(String, f64)> = Vec::new();
        // DIF_TRACE: stream one flushed line per phase, so a mid-run device loss leaves the
        // last completed phase on the console (the default only prints at the very end).
        let trace = std::env::var("DIF_TRACE").is_ok();
        let mut phase = |name: String, rec: &dyn Fn(&mut Recorder<'_>) -> Result<()>| -> Result<()> {
            let c0 = self.gpu.clock();
            let cmds = {
                let mut r = self.gpu.record(false)?;
                rec(&mut r)?;
                r.finish()?
            };
            self.gpu.run(&cmds)?;
            let c1 = self.gpu.clock();
            let ms = (c1.wait_s - c0.wait_s) * 1e3;
            if trace {
                eprintln!("phase {name:>8}: {ms:8.1} ms");
            }
            out.push((name, ms));
            Ok(())
        };
        phase("embed".into(), &|r| self.emit_embed(r, None))?;
        for li in 0..self.cfg.n_layers {
            phase(format!("attn{li:02}"), &|r| self.emit_attn_block(r, li, None))?;
            phase(format!("ffn{li:02}"), &|r| self.emit_ffn_block(r, li, None))?;
        }
        phase("final".into(), &|r| self.emit_final(r, None, None))?;
        Ok(out)
    }

    /// Per-row argmax of the logits from the last forward: `[n_pad]` of (max value, index).
    /// Runs a tiny kernel over the VRAM logits so the CPU never reads them.
    pub fn argmax(&self) -> Result<Vec<(f32, u32)>> {
        self.gpu
            .run(self.argmax_cmds.as_ref().expect("argmax recorded"))?;
        let ptr = self.argmax_out.mapped().expect("argmax_out mapped");
        let n = self.n_pad;
        unsafe {
            let vals = ptr as *const f32;
            Ok((0..n)
                .map(|r| {
                    let v = *vals.add(r * 2);
                    let i = f32::to_bits(*vals.add(r * 2 + 1));
                    (v, i)
                })
                .collect())
        }
    }

    /// Row `pos` of the logits from the last forward, copied down from VRAM: `[vocab]` f32.
    /// Slow path (only for temp > 0 sampling / parity tests) — greedy uses [`Engine::argmax`].
    pub fn logits(&self, pos: usize) -> Vec<f32> {
        let mut out = vec![0f32; self.cfg.vocab];
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        self.gpu
            .download(&self.logits, (pos * self.cfg.vocab) as u64 * 4, bytes)
            .expect("download logits row");
        out
    }
}

fn gpu_err(msg: String) -> gpu::Error {
    gpu::Error::Shader(msg)
}