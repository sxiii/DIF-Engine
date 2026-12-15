//! Dream-Coder: a diffusion LLM on the Qwen2-7B body.
//!
//! Same transformer as Qwen2 (RMSNorm, RoPE, GQA with q/k/v biases, SwiGLU) but:
//! - attention is **bidirectional** (`dream.attention.causal = false`),
//! - generation is iterative denoising over a sequence padded with `mask_token_id`,
//! - logits are **shifted**: the token at position `pos` is predicted from hidden[pos-1]
//!   (position 0 predicts itself) — see Dream's official `generation_utils.py`
//!   (`torch.cat([logits[:,:1], logits[:, :-1]], dim=1)`) and llama.cpp's
//!   `diffusion.shift_logits = true` default.
//!
//! This crate is the CPU reference: correctness first. GPU kernels (MAD-Engine's Vulkan layer)
//! come in the next milestone.

use gguf::{Model, TensorInfo};

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn bad<T>(msg: impl std::fmt::Display) -> Result<T> {
    Err(Error(msg.to_string()))
}

/// Model hyperparameters, read from the GGUF `dream.*` keys.
#[derive(Debug, Clone)]
pub struct Config {
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub mask_token: u32,
    pub bos: u32,
    pub eos: u32,
    pub max_pos: usize,
}

impl Config {
    pub fn from_gguf(m: &Model) -> Result<Config> {
        let u = |k: &str| m.kv_u64(k).map_err(|e| Error(e.to_string()));
        let f = |k: &str| m.kv_f64(k).map_err(|e| Error(e.to_string()));
        let arch = m.kv_str("general.architecture").unwrap_or("");
        if arch != "dream" {
            return bad(format!("expected dream architecture, got {arch:?}"));
        }
        if let Some(v) = m.kv("dream.attention.causal")
            && v.as_bool() != Some(false)
        {
            return bad("dream.attention.causal is true; only bidirectional diffusion is supported");
        }
        let head_dim =
            u("dream.embedding_length")? as usize / u("dream.attention.head_count")? as usize;
        Ok(Config {
            n_layers: u("dream.block_count")? as usize,
            n_heads: u("dream.attention.head_count")? as usize,
            n_kv_heads: u("dream.attention.head_count_kv")? as usize,
            head_dim,
            hidden: u("dream.embedding_length")? as usize,
            ffn: u("dream.feed_forward_length")? as usize,
            vocab: m
                .tensor("output.weight")
                .ok_or(Error("no output.weight".into()))?
                .n_rows() as usize,
            rms_eps: f("dream.attention.layer_norm_rms_epsilon")? as f32,
            rope_theta: f("dream.rope.freq_base")? as f32,
            mask_token: m
                .kv_u64("tokenizer.ggml.mask_token_id")
                .map_err(|e| Error(e.to_string()))? as u32,
            bos: m.kv_u64("tokenizer.ggml.bos_token_id").map_err(|e| Error(e.to_string()))? as u32,
            eos: m
                .kv_u64("tokenizer.ggml.eos_token_id")
                .map_err(|e| Error(e.to_string()))? as u32,
            max_pos: u("dream.context_length")? as usize,
        })
    }
}

/// One transformer layer's weights, as views into the GGUF.
#[derive(Clone)]
struct Layer {
    attn_norm: TensorInfo,
    q: TensorInfo,
    q_bias: TensorInfo,
    k: TensorInfo,
    k_bias: TensorInfo,
    v: TensorInfo,
    v_bias: TensorInfo,
    o: TensorInfo,
    ffn_norm: TensorInfo,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
}

pub struct Weights {
    pub m: Model,
    pub cfg: Config,
    embd: TensorInfo,
    out: TensorInfo,
    out_norm: TensorInfo,
    layers: Vec<Layer>,
    /// Dequantised `output.weight` cached on first logits call (f32, vocab×hidden ≈ 2.2 GiB).
    out_f32: std::sync::OnceLock<Vec<f32>>,
}

impl Weights {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Weights> {
        let m = Model::open(path).map_err(|e| Error(e.to_string()))?;
        let cfg = Config::from_gguf(&m)?;
        let t = |name: &str| {
            m.tensor(name)
                .cloned()
                .ok_or_else(|| Error(format!("missing tensor {name}")))
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("blk.{i}.");
            layers.push(Layer {
                attn_norm: t(&format!("{p}attn_norm.weight"))?,
                q: t(&format!("{p}attn_q.weight"))?,
                q_bias: t(&format!("{p}attn_q.bias"))?,
                k: t(&format!("{p}attn_k.weight"))?,
                k_bias: t(&format!("{p}attn_k.bias"))?,
                v: t(&format!("{p}attn_v.weight"))?,
                v_bias: t(&format!("{p}attn_v.bias"))?,
                o: t(&format!("{p}attn_output.weight"))?,
                ffn_norm: t(&format!("{p}ffn_norm.weight"))?,
                gate: t(&format!("{p}ffn_gate.weight"))?,
                up: t(&format!("{p}ffn_up.weight"))?,
                down: t(&format!("{p}ffn_down.weight"))?,
            });
        }
        Ok(Weights {
            embd: t("token_embd.weight")?,
            out: t("output.weight")?,
            out_norm: t("output_norm.weight")?,
            m,
            cfg,
            layers,
            out_f32: std::sync::OnceLock::new(),
        })
    }

    /// Dequantise a 1-D f32 tensor (norms, biases).
    fn vec_f32(&self, t: &TensorInfo) -> Vec<f32> {
        let mut y = vec![0.0f32; t.n_elements() as usize];
        quant::dequantize(t.ty, self.m.data(t), &mut y);
        y
    }

    /// `out[p][r] = dot(W[r], x[p]) + bias[r]`, W row-major [rows][cols].
    /// Dequantises each weight row once and reuses it across all positions.
    /// Rows are split across threads; each thread merges its results back into `out`.
    fn matmul(&self, w: &TensorInfo, bias: Option<&[f32]>, x: &[f32], n: usize, out: &mut [f32]) {
        let cols = w.row_len() as usize;
        let rows = w.n_rows() as usize;
        for p in 0..n {
            out[p * rows..(p + 1) * rows]
                .iter_mut()
                .enumerate()
                .for_each(|(r, o)| *o = bias.map_or(0.0, |b| b[r]));
        }
        let rb = w.ty.row_bytes(w.row_len()) as usize;
        let data = self.m.data(w);
        let ty = w.ty;
        let nthreads = rayon::current_num_threads().min(rows);
        let chunk = rows.div_ceil(nthreads);
        let mut locals: Vec<Vec<f32>> = (0..nthreads).map(|_| vec![0.0; chunk * n]).collect();
        rayon::scope(|s| {
            let mut it = locals.iter_mut();
            for ti in 0..nthreads {
                let r0 = ti * chunk;
                if r0 >= rows {
                    break;
                }
                let r1 = rows.min(r0 + chunk);
                let local = it.next().unwrap();
                s.spawn(move |_| {
                    let mut y = vec![0.0f32; cols];
                    for r in r0..r1 {
                        let start = r * rb;
                        quant::dequantize(ty, &data[start..start + rb], &mut y);
                        for p in 0..n {
                            let xp = &x[p * cols..(p + 1) * cols];
                            let mut dot = 0.0f32;
                            for i in 0..cols {
                                dot += y[i] * xp[i];
                            }
                            local[(r - r0) * n + p] = dot;
                        }
                    }
                });
            }
        });
        for ti in 0..nthreads {
            let r0 = ti * chunk;
            if r0 >= rows {
                break;
            }
            let r1 = rows.min(r0 + chunk);
            for r in r0..r1 {
                for p in 0..n {
                    out[p * rows + r] += locals[ti][(r - r0) * n + p];
                }
            }
        }
    }

    /// Full forward over `tokens`. Final hidden states end up in `sc.x` ([n][hidden]).
    /// `stats` (if non-empty target) receives (layer, ||x[last]||, cos(x[0], x[2])) per layer.
    pub fn forward(&self, tokens: &[u32], sc: &mut Scratch, stats: &mut Vec<(f64, f64)>) {
        let cfg = &self.cfg;
        let n = tokens.len();
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;
        let nkv = cfg.n_kv_heads;
        let kv = nkv * hd;
        let group = nh / nkv;
        let half = hd / 2;
        // Per-stage l2 stats in the same format/names as the GPU debug_report, for the first
        // `n` rows only (GPU captures now cover the real tokens, not the padded block).
        let stage = std::env::var("DIF_STAGE_STATS").is_ok();
        let l2 = |v: &[f32]| -> f64 {
            v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
        };
        let st = |name: &str, v: &[f32]| {
            if stage {
                println!("{name:>10}: n={} l2={:.3}", v.len(), l2(v));
            }
        };

        // token embedding
        {
            let t = &self.embd;
            let rb = t.ty.row_bytes(t.row_len()) as usize;
            let data = self.m.data(t);
            for (p, &tok) in tokens.iter().enumerate() {
                let start = tok as usize * rb;
                quant::dequantize(t.ty, &data[start..start + rb], &mut sc.x[p * h..(p + 1) * h]);
            }
            if std::env::var("DIF_DEBUG").is_ok() {
                for p in 0..tokens.len().min(8) {
                    let xn: f64 = sc.x[p * h..(p + 1) * h]
                        .iter()
                        .map(|v| (*v as f64) * (*v as f64))
                        .sum::<f64>()
                        .sqrt();
                    eprintln!("emb: pos={p} tok={} norm={xn:.3}", tokens[p]);
                }
            }
        }

        st("embed.x", &sc.x[0..n * h]);
        // RoPE tables (rotate-half convention)
        sc.cos.clear();
        sc.sin.clear();
        for p in 0..n {
            for i in 0..half {
                let freq = 1.0 / cfg.rope_theta.powf(i as f32 / half as f32);
                let ang = p as f32 * freq;
                sc.cos.push(ang.cos());
                sc.sin.push(ang.sin());
            }
        }

        let dbg = std::env::var("DIF_DEBUG").is_ok();
        for li in 0..cfg.n_layers {
            let l = &self.layers[li];
            let norm_w = self.vec_f32(&l.attn_norm);
            for p in 0..n {
                rms_norm(
                    &sc.x[p * h..(p + 1) * h],
                    &norm_w,
                    cfg.rms_eps,
                    &mut sc.norm,
                );
                sc.xn[p * h..(p + 1) * h].copy_from_slice(&sc.norm);
            }
            if li == 0 {
                st("l0.xn", &sc.xn[0..n * h]);
            }
            let qb = self.vec_f32(&l.q_bias);
            let kb = self.vec_f32(&l.k_bias);
            let vb = self.vec_f32(&l.v_bias);
            self.matmul(&l.q, Some(&qb), &sc.xn, n, &mut sc.q);
            self.matmul(&l.k, Some(&kb), &sc.xn, n, &mut sc.k);
            self.matmul(&l.v, Some(&vb), &sc.xn, n, &mut sc.v);
            if std::env::var("DIF_DEBUG").is_ok() && li < 3 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                eprintln!(
                    "layer {li}: |x_normed0|={} |q0|={} |k0|={} |v0|={}",
                    nrm(&sc.xn[0..h]),
                    nrm(&sc.q[0..h]),
                    nrm(&sc.k[0..kv]),
                    nrm(&sc.v[0..kv])
                );
                // per-head norms BEFORE rope for head 0..2 (q), 0..3 (k, v), position 0
                for hh in 0..nkv.min(4) {
                    eprintln!(
                        "  layer {li} p0: head{hh} |q|={:.3} |k|={:.3} |v|={:.3}",
                        nrm(&sc.q[hh * hd..(hh + 1) * hd]),
                        nrm(&sc.k[hh * hd..(hh + 1) * hd]),
                        nrm(&sc.v[hh * hd..(hh + 1) * hd])
                    );
                }
                eprintln!(
                    "  layer {li} q_bias[:3]={:?} k_bias_norm={:.3}",
                    &qb[..3.min(qb.len())],
                    nrm(&kb)
                );
            }
            // RoPE
            for p in 0..n {
                for head in 0..nh {
                    let base = p * h + head * hd;
                    rotate_half(
                        &mut sc.q[base..base + hd],
                        &sc.cos[p * half..(p + 1) * half],
                        &sc.sin[p * half..(p + 1) * half],
                    );
                }
                for head in 0..nkv {
                    let base = p * kv + head * hd;
                    rotate_half(
                        &mut sc.k[base..base + hd],
                        &sc.cos[p * half..(p + 1) * half],
                        &sc.sin[p * half..(p + 1) * half],
                    );
                }
            }
            if li == 0 {
                st("l0.q", &sc.q[0..n * h]);
                st("l0.k", &sc.k[0..n * kv]);
                st("l0.v", &sc.v[0..n * kv]);
            }
            if std::env::var("DIF_DEBUG").is_ok() && li == 0 {
                eprintln!("  l0 qrope head0 p0 first6: {:?}", &sc.q[0..6]);
                eprintln!("  l0 qrope head0 p1 first6: {:?}", &sc.q[h..h + 6]);
            }
            // bidirectional attention, GQA
            let scale = 1.0 / (hd as f32).sqrt();
            for head in 0..nh {
                let kvh = head / group;
                for pq in 0..n {
                    let mut row_max = f32::NEG_INFINITY;
                    for pk in 0..n {
                        let qo = pq * h + head * hd;
                        let ko = pk * kv + kvh * hd;
                        let mut s = 0.0f32;
                        for i in 0..hd {
                            s += sc.q[qo + i] * sc.k[ko + i];
                        }
                        sc.scores[pq * n + pk] = s * scale;
                        row_max = row_max.max(sc.scores[pq * n + pk]);
                    }
                    if std::env::var("DIF_DEBUG").is_ok() && li == 0 && head == 0 && pq == 0 {
                        eprintln!(
                            "  l0 raw scores head0 q0 first8: {:?}",
                            &sc.scores[0..n.min(8)]
                        );
                        eprintln!("  l0 raw scores head0 q0: max={row_max:.4}");
                    }
                    let mut sum = 0.0f32;
                    for pk in 0..n {
                        let e = (sc.scores[pq * n + pk] - row_max).exp();
                        sc.scores[pq * n + pk] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    if std::env::var("DIF_DEBUG").is_ok() && li == 0 && head == 0 && pq == 0 {
                        // raw scores (pre-softmax) are gone for this row; recompute is cheap enough? No —
                        // capture happened below after normalization. For now print post-softmax row.
                        let row = &sc.scores[0..n];
                        eprintln!("  l0 probs head0 q0 first8: {:?}", &row[..n.min(8)]);
                        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        eprintln!("  l0 probs head0 q0: max={mx:.6}");
                    }
                    for pk in 0..n {
                        sc.scores[pq * n + pk] *= inv;
                    }
                    // GQA: all heads' outputs are concatenated → [n][nh*hd] = [n][hidden]
                    let ao = pq * h + head * hd;
                    sc.att[ao..ao + hd].fill(0.0);
                    for pk in 0..n {
                        let wgt = sc.scores[pq * n + pk];
                        let vo = pk * kv + kvh * hd;
                        for i in 0..hd {
                            sc.att[ao + i] += wgt * sc.v[vo + i];
                        }
                    }
                }
            }
            // o projection + residual
            if std::env::var("DIF_DEBUG").is_ok() && n > 1 {
                // scores stats for head 0, query position 0 (last head computed is nh-1; recompute-free approx:
                // use the scores buffer as left by the final head)
                let row = &sc.scores[0..n];
                let mean: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                let var: f64 = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mn = row.iter().cloned().fold(f32::INFINITY, f32::min);
                eprintln!(
                    "layer {li}: attn scores(head-last,q0) mean={mean:.4} std={:.4} min={mn:.3} max={mx:.3}",
                    var.sqrt()
                );
            }
            if std::env::var("DIF_DEBUG").is_ok() && li == 0 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                let (xa, xb) = (&sc.att[0..h], &sc.att[2 * h..3 * h]);
                let mut d = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for i in 0..h {
                    d += xa[i] as f64 * xb[i] as f64;
                    na += xa[i] as f64 * xa[i] as f64;
                    nb += xb[i] as f64 * xb[i] as f64;
                }
                eprintln!(
                    "  l0 attn_out: norm_p0={:.4} cos02={:.6}",
                    nrm(xa),
                    d / (na.sqrt() * nb.sqrt())
                );
            }
            if li == 0 {
                st("l0.att", &sc.att[0..n * h]);
            }
            self.matmul(&l.o, None, &sc.att, n, &mut sc.o_out);
            if dbg && li == 0 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                eprintln!(
                    "  l0 o_out: |p0|={:.4} |p2|={:.4} |last|={:.4}",
                    nrm(&sc.o_out[0..h]),
                    nrm(&sc.o_out[2 * h..3 * h]),
                    nrm(&sc.o_out[(n - 1) * h..n * h])
                );
            }
            if li == 0 {
                st("l0.o_out", &sc.o_out[0..n * h]);
            }
            for i in 0..n * h {
                sc.x[i] += sc.o_out[i];
            }
            if dbg && li == 0 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                let cos02 = {
                    let (xa, xb) = (&sc.x[0..h], &sc.x[2 * h..3 * h]);
                    let mut d = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for i in 0..h {
                        d += xa[i] as f64 * xb[i] as f64;
                        na += xa[i] as f64 * xa[i] as f64;
                        nb += xb[i] as f64 * xb[i] as f64;
                    }
                    d / (na.sqrt() * nb.sqrt())
                };
                eprintln!(
                    "  l0 after-attn-residual: |p0|={:.4} |p2|={:.4} |last|={:.4} cos02={:.6}",
                    nrm(&sc.x[0..h]),
                    nrm(&sc.x[2 * h..3 * h]),
                    nrm(&sc.x[(n - 1) * h..n * h]),
                    cos02
                );
            }
            // FFN
            let norm_w = self.vec_f32(&l.ffn_norm);
            for p in 0..n {
                rms_norm(
                    &sc.x[p * h..(p + 1) * h],
                    &norm_w,
                    cfg.rms_eps,
                    &mut sc.norm,
                );
                sc.xn[p * h..(p + 1) * h].copy_from_slice(&sc.norm);
            }
            if li == 0 {
                st("l0.xn2", &sc.xn[0..n * h]);
            }
            if dbg && li == 0 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                eprintln!(
                    "  l0 ffn_normed: |p0|={:.4} |p2|={:.4}",
                    nrm(&sc.xn[0..h]),
                    nrm(&sc.xn[2 * h..3 * h])
                );
            }
            self.matmul(&l.gate, None, &sc.xn, n, &mut sc.gate);
            self.matmul(&l.up, None, &sc.xn, n, &mut sc.up);
            if li == 0 {
                let gsn = (n * cfg.ffn).min(8192);
                st("l0.gate", &sc.gate[0..gsn]);
                st("l0.up", &sc.up[0..gsn]);
            }
            for i in 0..n * cfg.ffn {
                let g = sc.gate[i];
                let silu = g / (1.0 + (-g).exp());
                sc.gate[i] = silu * sc.up[i];
            }
            if li == 0 {
                let gsn = (n * cfg.ffn).min(8192);
                st("l0.act", &sc.gate[0..gsn]);
            }
            self.matmul(&l.down, None, &sc.gate, n, &mut sc.o_out);
            if dbg && li == 0 {
                let nrm = |s: &[f32]| -> f64 {
                    s.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt()
                };
                eprintln!(
                    "  l0 ffn_out(down): |p0|={:.4} |p2|={:.4} |last|={:.4}",
                    nrm(&sc.o_out[0..h]),
                    nrm(&sc.o_out[2 * h..3 * h]),
                    nrm(&sc.o_out[(n - 1) * h..n * h])
                );
            }
            if li == 0 {
                st("l0.d_out", &sc.o_out[0..n * h]);
            }
            for i in 0..n * h {
                sc.x[i] += sc.o_out[i];
            }
            if dbg {
                let p = n - 1;
                let xn: f64 = sc.x[p * h..(p + 1) * h]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                let cos02 = {
                    let (xa, xb) = (&sc.x[0..h], &sc.x[2 * h..3 * h]);
                    let mut d = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for i in 0..h {
                        d += xa[i] as f64 * xb[i] as f64;
                        na += xa[i] as f64 * xa[i] as f64;
                        nb += xb[i] as f64 * xb[i] as f64;
                    }
                    d / (na.sqrt() * nb.sqrt())
                };
                eprintln!("layer {li}: hidden[last] norm = {xn:.3}, cos(x0,x2) = {cos02:.6}");
            }
            st(&format!("x{li:02}"), &sc.x[0..n * h]);
            stats.push((
                sc.x[(n - 1) * h..n * h]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt(),
                {
                    let (xa, xb) = if n > 2 {
                        (&sc.x[0..h], &sc.x[2 * h..3 * h])
                    } else {
                        (&sc.x[0..h.min(sc.x.len())], &sc.x[0..h.min(sc.x.len())])
                    };
                    let mut d = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for i in 0..h.min(xb.len()) {
                        d += xa[i] as f64 * xb[i] as f64;
                        na += xa[i] as f64 * xa[i] as f64;
                        nb += xb[i] as f64 * xb[i] as f64;
                    }
                    if na > 0.0 && nb > 0.0 {
                        d / (na.sqrt() * nb.sqrt())
                    } else {
                        0.0
                    }
                },
            ));
        }

        // final norm
        let norm_w = self.vec_f32(&self.out_norm);
        for p in 0..n {
            rms_norm(&sc.x[p * h..(p + 1) * h], &norm_w, cfg.rms_eps, &mut sc.norm);
            sc.x[p * h..(p + 1) * h].copy_from_slice(&sc.norm);
        }
        st("xn_final", &sc.x[0..n * h]);
    }

    /// Logits for `positions` (hidden-state indices, before the caller's shift), written to
    /// `logits` as [len][vocab]. Uses a cached f32 copy of `output.weight`.
    pub fn logits(&self, sc: &Scratch, positions: &[usize], logits: &mut [f32]) {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        let vocab = cfg.vocab;
        let out_w = self.out_f32.get_or_init(|| {
            let t = &self.out;
            let mut y = vec![0.0f32; t.n_elements() as usize];
            quant::dequantize(t.ty, self.m.data(t), &mut y);
            y
        });
        use rayon::prelude::*;
        positions
            .par_iter()
            .zip(logits.par_chunks_exact_mut(vocab))
            .for_each(|(&pos, out)| {
                let xp = &sc.x[pos * h..(pos + 1) * h];
                out.iter_mut()
                    .enumerate()
                    .for_each(|(r, o)| {
                        let row = &out_w[r * h..(r + 1) * h];
                        let mut dot = 0.0f32;
                        for i in 0..h {
                            dot += row[i] * xp[i];
                        }
                        *o = dot;
                    });
            });
    }
}

/// Scratch for one forward pass; reuse across steps to avoid reallocating.
pub struct Scratch {
    pub x: Vec<f32>,  // [n][hidden] residual stream
    xn: Vec<f32>,     // [n][hidden] layernorm output (input to qkv / ffn matmuls)
    q: Vec<f32>,      // [n][hidden]
    k: Vec<f32>,      // [n][kv]
    v: Vec<f32>,      // [n][kv]
    att: Vec<f32>,    // [n][hidden] (all heads concatenated)
    scores: Vec<f32>, // [n][n]
    gate: Vec<f32>,   // [n][ffn]
    up: Vec<f32>,     // [n][ffn]
    o_out: Vec<f32>,  // [n][hidden]
    cos: Vec<f32>,    // [n][hd/2]
    sin: Vec<f32>,
    norm: Vec<f32>, // [hidden]
}

impl Scratch {
    pub fn new(cfg: &Config, n: usize) -> Scratch {
        let h = cfg.hidden;
        let kv = cfg.n_kv_heads * cfg.head_dim;
        Scratch {
            x: vec![0.0; n * h],
            xn: vec![0.0; n * h],
            q: vec![0.0; n * h],
            k: vec![0.0; n * kv],
            v: vec![0.0; n * kv],
            att: vec![0.0; n * h],
            scores: vec![0.0; n * n],
            gate: vec![0.0; n * cfg.ffn],
            up: vec![0.0; n * cfg.ffn],
            o_out: vec![0.0; n * h],
            cos: vec![0.0; n * cfg.head_dim / 2],
            sin: vec![0.0; n * cfg.head_dim / 2],
            norm: vec![0.0; h],
        }
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / ((ss / n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * scale * w[i];
    }
}

/// Qwen2 rotate-half: split [x0 | x1], out = [x0·cos − x1·sin | x1·cos + x0·sin].
fn rotate_half(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    let (a, b) = x.split_at_mut(half);
    let a_old = a.to_vec();
    let b_old = b.to_vec();
    for i in 0..half {
        a[i] = a_old[i] * cos[i] - b_old[i] * sin[i];
        b[i] = b_old[i] * cos[i] + a_old[i] * sin[i];
    }
}