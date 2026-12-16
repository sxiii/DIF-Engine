//! dif-run-gpu: Dream-Coder diffusion generation on the GPU engine.
//!
//! Mirrors dif-run (CPU reference): same CLI, same sampling, same shifted-logit semantics.
//! `DIF_PARITY=1` runs a single forward and prints the top logits at the first masked
//! position (compare with `DIF_REF_DUMP` of dif-run).

use std::time::Instant;

#[allow(clippy::needless_range_loop)]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model = None;
    let mut prompt = None;
    let mut chat = false;
    let mut params = dif::Params::default();
    let mut blocks_flag = 0usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model = Some(args[i].clone());
            }
            "-p" | "--prompt" => {
                i += 1;
                prompt = Some(args[i].clone());
            }
            "--chat" => chat = true,
            "--steps" => {
                i += 1;
                params.steps = args[i].parse().unwrap();
            }
            "--eps" => {
                i += 1;
                params.eps = args[i].parse().unwrap();
            }
            "--temp" => {
                i += 1;
                params.temp = args[i].parse().unwrap();
            }
            "--top-k" => {
                i += 1;
                params.top_k = args[i].parse().unwrap();
            }
            "--top-p" => {
                i += 1;
                params.top_p = args[i].parse().unwrap();
            }
            "--seed" => {
                i += 1;
                params.seed = args[i].parse().unwrap();
            }
            "--max-len" => {
                i += 1;
                params.max_len = args[i].parse().unwrap();
            }
            "--blocks" => {
                i += 1;
                blocks_flag = args[i].parse().unwrap();
            }
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    let model = model.expect("--model required");
    // M3 block decode: --blocks B (or DIF_BLOCKS env) — the engine records block
    // forwards of B rows; generation prefills once, then denoises block by block
    // over the cached K/V (approximate prefix cache, greedy only).
    let blocks: usize = blocks_flag
        .max(std::env::var("DIF_BLOCKS").ok().and_then(|s| s.parse().ok()).unwrap_or(0));
    if blocks > 0 {
        // safe here: single-threaded, before any thread spawn
        unsafe { std::env::set_var("DIF_BLOCK", blocks.to_string()) };
    }
    let text = match prompt {
        Some(p) => p,
        None => {
            let mut s = String::new();
            use std::io::Read;
            std::io::stdin().read_to_string(&mut s).unwrap();
            s
        }
    };
    let text = if chat {
        format!("<|user|>\n{text}<|assistant|>\n")
    } else {
        text
    };

    let m = gguf::Model::open(&model).expect("open model");
    let tok = tokenizer::Tokenizer::from_gguf(&m).expect("tokenizer");
    let prompt_ids = tok.encode(&text, true);
    eprintln!("prompt: {} tokens", prompt_ids.len());

    let gpu = gpu::Gpu::new().expect("gpu");
    eprintln!("gpu: {}", gpu.name);
    let t0 = Instant::now();
    let eng = engine::Engine::new(&gpu, &model, params.max_len).unwrap_or_else(|e| {
        eprintln!("engine: {e}");
        std::process::exit(1);
    });
    eprintln!(
        "engine ready in {:.1}s (n={}, padded {})",
        t0.elapsed().as_secs_f64(),
        eng.n,
        eng.n_pad
    );

    let cfg = eng.cfg.clone();
    let vocab = cfg.vocab;
    let mask = cfg.mask_token;
    let n = params.max_len.min(cfg.max_pos);
    assert!(prompt_ids.len() < n, "prompt longer than max-len");

    // sequence: prompt + masks
    let mut seq: Vec<u32> = prompt_ids.clone();
    seq.resize(n, mask);

    if std::env::var("DIF_TIME_PHASES").is_ok() {
        // per-phase GPU time (embed / each layer / final+logits), separate command buffers
        // DIF_TRACE: single pass with per-phase streaming (see Engine::forward_phases);
        // afterwards repeat the dif-server crash sequence — a logits-row download.
        let trace = std::env::var("DIF_TRACE").is_ok();
        let reps = if trace { 1 } else { 3 };
        for i in 0..reps {
            let ph = eng.forward_phases(&seq).expect("forward_phases");
            if trace {
                let row = eng.logits(prompt_ids.len().min(n - 1)).expect("logits download");
                let l2: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
                eprintln!("phase  logitsDL: ok (norm {l2:.3})");
                eprintln!("trace complete");
            }
            if i == reps - 1 && !trace {
                let total: f64 = ph.iter().map(|(_, ms)| *ms).sum();
                let attn: Vec<f64> = ph.iter().filter(|(n, _)| n.starts_with("attn")).map(|(_, ms)| *ms).collect();
                let ffn: Vec<f64> = ph.iter().filter(|(n, _)| n.starts_with("ffn")).map(|(_, ms)| *ms).collect();
                let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                println!(
                    "embed {:5.1} ms | attn avg {:6.2} (first {:6.2} last {:6.2}) | ffn avg {:6.2} (first {:6.2} last {:6.2}) | final {:5.1} ms | sum {:6.1} ms",
                    ph[0].1,
                    avg(&attn), attn[0], attn[attn.len() - 1],
                    avg(&ffn), ffn[0], ffn[ffn.len() - 1],
                    ph[ph.len() - 1].1,
                    total
                );
            }
        }
        return;
    }

    if std::env::var("DIF_TIME").is_ok() {
        // steady-state forward timing: wall vs GPU fence-wait, no sampling
        for i in 0..5 {
            let t0 = Instant::now();
            let c0 = gpu.clock();
            eng.forward(&seq).expect("forward");
            let c1 = gpu.clock();
            println!(
                "forward {i}: wall {:8.1} ms | gpu wait {:8.1} ms",
                t0.elapsed().as_secs_f64() * 1e3,
                (c1.wait_s - c0.wait_s) * 1e3
            );
        }
        return;
    }

    let parity = std::env::var("DIF_PARITY").is_ok();
    let debug = std::env::var("DIF_ENG_DEBUG").is_ok();
    let mut rng = dif::Rng::new(params.seed);
    let mut probs = vec![0f32; vocab];

    if debug {
        // instrumented forward: per-stage NaN/L2/max report + per-kernel GPU timings
        let mut eng = eng;
        eng.record_debug().expect("record_debug");
        let timings = eng.debug_run(&seq).expect("debug_run");
        eng.debug_report();
        if let Some(t) = timings {
            println!("--- per-kernel GPU times (one forward) ---");
            let mut rows = t.by_label();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (label, ms, n) in rows {
                println!("{label:>12}: {ms:9.3} ms x{n}");
            }
        }
        return;
    }

    if parity {
        eng.forward(&seq).expect("forward");
        // first masked position, shifted logits (pos predicts from pos-1; pos 0 from itself)
        let pos = prompt_ids.len();
        let row = eng.logits(if pos > 0 { pos - 1 } else { 0 }).expect("logits download");
        let mut top: Vec<(usize, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v))
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let norm: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        println!("first_masked_pos: {pos}");
        println!("logit_norm: {norm:.4}");
        for &(id, l) in top.iter().take(8) {
            println!("  top {id:>6} {l:>8.4} {:?}", tok.decode(&[id as u32]));
        }
        return;
    }

    // -- M3 block decode --------------------------------------------------------------
    // Prefill once (full forward fills the K/V cache), then denoise the mask region in
    // blocks of `b` rows: each block runs `steps` block-forwards whose attention reads
    // the WHOLE cached sequence but recomputes only its own rows. Prompt K/V stay
    // frozen at their prefill state — the documented approximation. Greedy only.
    if blocks > 0 {
        assert!(params.temp <= 0.0, "--blocks: greedy only (temp must be <= 0)");
        let b = eng.block_b;
        assert!(b > 0, "engine did not record block variants (DIF_BLOCK not applied?)");
        if b != blocks {
            eprintln!("note: block size rounded to {b} (multiple of 64)");
        }
        let p_len = prompt_ids.len();
        let fill_min: usize = std::env::var("DIF_FILL").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let t1 = Instant::now();
        let f0 = Instant::now();
        eng.forward(&seq).expect("prefill forward");
        let mut ms = vec![f0.elapsed().as_secs_f64() * 1e3];
        let mut forwards = 1usize;
        // shifted source for a block's j==0 candidate: the logits row of position lo-1.
        // For the first block it only exists in the PREFILL logits (the buffer is
        // overwritten by every block forward), so grab it now; for later blocks it is
        // row b-1 of the previous block's last forward (carried at the bottom).
        let mut prev_src: Vec<f32> = if p_len >= b {
            eng.logits(p_len - 1).expect("logits download")
        } else {
            Vec::new()
        };
        let mut lo = (p_len / b) * b;
        while lo < n {
            let mut bmask: Vec<usize> = (lo..(lo + b).min(n)).filter(|p| *p >= p_len).collect();
            if !bmask.is_empty() {
                for step in 0..params.steps {
                    let count = dif::transfer_count(step, params.steps, bmask.len(), params.eps)
                        .max(fill_min.min(bmask.len()));
                    if count == 0 {
                        continue; // lossless: nothing changes this step
                    }
                    let f0 = Instant::now();
                    eng.forward_block(lo, &seq[lo..lo + b]).expect("block forward");
                    ms.push(f0.elapsed().as_secs_f64() * 1e3);
                    forwards += 1;
                    let am = eng.argmax_block().expect("block argmax");
                    let mut cands: Vec<(f32, usize, u32)> = Vec::with_capacity(bmask.len());
                    for (ci, &pos) in bmask.iter().enumerate() {
                        let j = pos - lo;
                        if j == 0 {
                            // source row is outside the block — prefill/prev-block logits
                            let (conf, t) = prev_src
                                .iter()
                                .enumerate()
                                .map(|(ix, &v)| (v, ix))
                                .max_by(|a, x| a.0.total_cmp(&x.0))
                                .expect("prev_src non-empty");
                            cands.push((conf, ci, t as u32));
                        } else {
                            let (conf, t) = am[j - 1];
                            cands.push((conf, ci, t));
                        }
                    }
                    cands.sort_by(|a, x| x.0.total_cmp(&a.0).then(a.1.cmp(&x.1)));
                    // never commit EOS ("endoftext") or the mask itself into an answer
                    // slot; those positions stay masked and the text ends there
                    cands.retain(|c| !dif::is_stop_token(c.2, cfg.eos, mask));
                    let mut filled = std::collections::HashSet::new();
                    for c in cands.into_iter().take(count) {
                        seq[bmask[c.1]] = c.2;
                        filled.insert(c.1);
                    }
                    bmask = bmask
                        .into_iter()
                        .enumerate()
                        .filter(|(ix, _)| !filled.contains(&ix))
                        .map(|(_, p)| p)
                        .collect();
                }
                // next block's j==0 source: row b-1 of this block's last-forward logits
                if lo + b < n {
                    prev_src = eng.logits(b - 1).expect("logits download");
                }
            }
            lo += b;
        }
        let secs = t1.elapsed().as_secs_f64();
        let out: Vec<u32> = dif::visible_prefix(&seq[p_len..], cfg.eos, mask);
        let text = String::from_utf8_lossy(&tok.decode(&out)).to_string();
        println!("{text}");
        let mean = ms.iter().sum::<f64>() / ms.len().max(1) as f64;
        eprintln!(
            "stats: {} tokens in {:.2}s -> {:.1} tok/s | {} forwards (1 prefill + {} blocks of {b})",
            out.len(),
            secs,
            out.len() as f64 / secs,
            forwards,
            (n - (p_len / b) * b + b - 1) / b
        );
        eprintln!("per forward: mean {mean:.1} ms (prefill included)");
        return;
    }

    let mut remaining = n - prompt_ids.len();
    let mut mask_pos: Vec<usize> = (prompt_ids.len()..n).collect();
    let mut forwards = 0usize;
    // DIF_FILL=B: force at least B tokens per forward (fewer forwards = more tok/s,
    // quality trade-off: positions are still filled highest-confidence-first).
    let fill_min: usize = std::env::var("DIF_FILL")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let t1 = Instant::now();
    let mut ms = Vec::new();
    let mut gw = Vec::new();
    // greedy path: the final logits GEMM runs only on the rows the sampler reads
    // (shifted src rows of masked positions), gathered via the engine's compact path.
    let greedy = params.temp <= 0.0;
    for step in 0..params.steps {
        let count = dif::transfer_count(step, params.steps, remaining, params.eps)
            .max(fill_min.min(remaining));
        if count == 0 {
            continue; // lossless: nothing changes this step
        }
        // shifted sources: pos predicts from pos-1 (pos 0 from itself)
        let srcs: Vec<u32> = if greedy {
            mask_pos.iter().map(|&p| (p.max(1) - 1) as u32).collect()
        } else {
            Vec::new()
        };
        // The engine only takes the compact path when the rounded bucket is BELOW n_pad;
        // otherwise the full forward ran and argmax rows are the original positions.
        let compact = greedy && srcs.len().next_multiple_of(64) < eng.n_pad;
        let f0 = Instant::now();
        let c0 = gpu.clock();
        if compact {
            eng.forward_masked(&seq, &srcs).expect("forward");
        } else {
            eng.forward(&seq).expect("forward");
        }
        let c1 = gpu.clock();
        // forward-only timing: wall and the GPU fence-wait, sampling excluded
        ms.push(f0.elapsed().as_secs_f64() * 1000.0);
        gw.push((c1.wait_s - c0.wait_s) * 1000.0);
        forwards += 1;
        // sample every masked position from shifted logits
        // greedy: one GPU argmax over the compact rows (logits never leave VRAM);
        // conf = raw logit as a monotone confidence proxy (fill order may differ
        // from the softmax path's prob-based order; top-1 per position is identical).
        let am = if greedy {
            Some(eng.argmax().expect("argmax"))
        } else {
            None
        };
        let mut cands: Vec<(f32, usize, u32)> = Vec::with_capacity(mask_pos.len());
        for (ci, &pos) in mask_pos.iter().enumerate() {
            let src = if pos > 0 { pos - 1 } else { 0 };
            if let Some(am) = &am {
                // compact: row ci of the argmax output IS mask_pos[ci]'s prediction;
                // full forward: the row is the shifted source itself.
                let (conf, t) = if compact { am[ci] } else { am[src] };
                cands.push((conf, ci, t));
            } else {
                let row = eng.logits(src).expect("logits download");
                dif::softmax_topk(&row, params.top_k, &mut probs);
                dif::top_p_filter(&mut probs, params.top_p);
                let (t, conf) = dif::sample(&mut probs, params.temp, &mut rng);
                cands.push((conf, ci, t as u32));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // never commit EOS ("endoftext") or the mask itself; those positions stay
        // masked (the schedule retries them) and the visible text ends there
        cands.retain(|c| !dif::is_stop_token(c.2, cfg.eos, mask));
        let take = cands.into_iter().take(count).collect::<Vec<_>>();
        // fill highest-confidence first; filled positions leave the mask set
        let mut filled = std::collections::HashSet::new();
        for c in &take {
            seq[mask_pos[c.1]] = c.2;
            filled.insert(c.1);
        }
        mask_pos = mask_pos
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !filled.contains(&i))
            .map(|(_, p)| p)
            .collect();
        remaining = mask_pos.len();
    }
    let secs = t1.elapsed().as_secs_f64();
    let out: Vec<u32> = dif::visible_prefix(&seq[prompt_ids.len()..], cfg.eos, mask);
    let text = String::from_utf8_lossy(&tok.decode(&out)).to_string();
    println!("{text}");
    let mean = ms.iter().sum::<f64>() / ms.len().max(1) as f64;
    let mean_gw = gw.iter().sum::<f64>() / gw.len().max(1) as f64;
    let sample_ms = (t1.elapsed().as_secs_f64() * 1e3 - ms.iter().sum::<f64>()) / ms.len().max(1) as f64;
    eprintln!(
        "stats: {} tokens in {:.2}s -> {:.1} tok/s | {} forwards (of {} steps)",
        out.len(),
        secs,
        out.len() as f64 / secs,
        forwards,
        params.steps
    );
    eprintln!(
        "per step: forward wall {mean:.1} ms (gpu {mean_gw:.1} ms) | sampling ~{sample_ms:.1} ms"
    );
}