//! Diffusion decoding loop: eps-timestep schedule + confidence-based remasking,
//! compatible with llama.cpp's `examples/diffusion` (algorithm CONFIDENCE_BASED,
//! schedule TIMESTEP_BASED) and Dream's official `generation_utils.py`.

use dream::{Scratch, Weights};

pub struct Params {
    pub steps: usize,
    pub eps: f32,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    /// Total sequence length (prompt + generated). Must be <= cfg.max_pos.
    pub max_len: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            steps: 64,
            eps: 0.001,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
            max_len: 512,
        }
    }
}

/// Number of tokens to transfer (unmask) at `step`, llama.cpp timestep schedule.
pub fn transfer_count(step: usize, total_steps: usize, remaining: usize, eps: f32) -> usize {
    if step >= total_steps - 1 {
        return remaining;
    }
    let t = 1.0 - step as f32 / total_steps as f32 * (1.0 - eps);
    let s = 1.0 - (step + 1) as f32 / total_steps as f32 * (1.0 - eps);
    let p_transfer = 1.0 - s / t;
    (remaining as f32 * p_transfer) as usize
}

/// True if `t` ends the visible answer: EOS or the mask placeholder.
///
/// NOTE (run #33): Dream's EOS is a NORMAL-looking token — in the Instruct GGUF
/// `tokenizer.ggml.eos_token_id = 151643` which decodes to "is" (HF generation_config:
/// bos = eos = pad = 151643). llama-diffusion-cli stops the moment it is sampled, and so
/// do we: EOS is committed like any token (visible_prefix then truncates the answer there).
/// The OLD behaviour — refusing to commit EOS and retrying the position — made the model
/// loop: every remaining slot wanted EOS, nothing was filled, and the schedule degenerated
/// into "is is is..." / repetition collapse. The mask token is never a sampled candidate.
pub fn is_stop_token(t: u32, eos: u32, mask: u32) -> bool {
    t == eos || t == mask
}

/// Output tokens up to (excluding) the first EOS/mask — the visible answer.
pub fn visible_prefix(tokens: &[u32], eos: u32, mask: u32) -> Vec<u32> {
    tokens
        .iter()
        .copied()
        .take_while(|&t| !is_stop_token(t, eos, mask))
        .collect()
}

/// Softmax over logits with top-k masking; returns probabilities.
pub fn softmax_topk(logits: &[f32], top_k: usize, buf: &mut [f32]) {
    let n = logits.len();
    buf.copy_from_slice(logits);
    let mut max = f32::NEG_INFINITY;
    for &l in buf.iter() {
        max = max.max(l);
    }
    if top_k > 0 && top_k < n {
        // partial select of top-k via a simple threshold pass (n is large; use sort of indices)
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.sort_unstable_by(|&a, &b| buf[b as usize].total_cmp(&buf[a as usize]));
        for &i in &idx[top_k..] {
            buf[i as usize] = f32::NEG_INFINITY;
        }
    }
    let mut sum = 0.0f64;
    for v in buf.iter_mut() {
        if *v == f32::NEG_INFINITY {
            continue;
        }
        let e = (*v - max).exp() as f64;
        *v = e as f32;
        sum += e;
    }
    let inv = 1.0 / sum as f32;
    for v in buf.iter_mut() {
        *v *= inv;
    }
}

/// Nucleus (top-p) filtering + renormalise, in place.
pub fn top_p_filter(p: &mut [f32], top_p: f32) {
    if top_p >= 1.0 {
        return;
    }
    let mut idx: Vec<u32> = (0..p.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| p[b as usize].total_cmp(&p[a as usize]));
    let mut cum = 0.0f32;
    let mut keep_upto = 0;
    for (rank, &i) in idx.iter().enumerate() {
        cum += p[i as usize];
        keep_upto = rank + 1;
        if cum >= top_p {
            break;
        }
    }
    // zero out everything past the nucleus
    for (rank, &i) in idx.iter().enumerate() {
        if rank >= keep_upto {
            p[i as usize] = 0.0;
        }
    }
    let sum: f32 = p.iter().sum();
    if sum > 0.0 {
        for v in p.iter_mut() {
            *v /= sum;
        }
    }
}

/// Sample one position from probabilities. temp <= 0 → argmax.
pub fn sample(p: &mut [f32], temp: f32, rng: &mut Rng) -> (usize, f32) {
    if temp <= 0.0 {
        let mut best = 0;
        let mut bp = p[0];
        for i in 1..p.len() {
            if p[i] > bp {
                bp = p[i];
                best = i;
            }
        }
        return (best, bp);
    }
    // scale by 1/temp in log space: p^(1/temp), renormalise
    let inv_t = 1.0 / temp;
    let mut sum = 0.0f64;
    for v in p.iter_mut() {
        if *v > 0.0 {
            let e = (*v as f64).ln() * inv_t as f64;
            *v = e.exp() as f32;
            sum += *v as f64;
        } else {
            *v = 0.0;
        }
    }
    if sum == 0.0 {
        return sample(p, 0.0, rng);
    }
    let inv = 1.0 / sum as f32;
    for v in p.iter_mut() {
        *v *= inv;
    }
    let r = rng.next_f32();
    let mut cum = 0.0f32;
    for (i, &pi) in p.iter().enumerate() {
        cum += pi;
        if r < cum {
            return (i, pi);
        }
    }
    (p.len() - 1, p[p.len() - 1])
}

/// Small xorshift RNG (deterministic, no deps).
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 11) as f32) / ((1u64 << 53) as f32)
    }
}

pub struct Generator<'a> {
    pub w: &'a Weights,
    pub sc: Scratch,
    pub seq: Vec<u32>,
    pub n_input: usize,
    probs: Vec<f32>,
    logits: Vec<f32>,
    rng: Rng,
    /// First-step reference data for comparing against the PyTorch reference.
    pub ref_layers: Vec<(f64, f64)>,
    pub ref_top: Vec<(u32, f32)>,
    pub ref_logit_norm: f64,
    pub ref_pos: usize,
    ref_captured: bool,
}

impl<'a> Generator<'a> {
    pub fn new(w: &'a Weights, prompt: Vec<u32>, params: &Params) -> dream::Result<Generator<'a>> {
        let max_len = params.max_len.min(w.cfg.max_pos);
        if prompt.len() >= max_len {
            return Err(dream::Error("prompt does not fit in max_len".into()));
        }
        let mut seq = prompt;
        let n_input = seq.len();
        seq.resize(max_len, w.cfg.mask_token);
        let cfg = w.cfg.clone();
        Ok(Generator {
            sc: Scratch::new(&cfg, max_len),
            w,
            n_input,
            seq,
            probs: vec![0.0; cfg.vocab],
            logits: vec![0.0; cfg.vocab],
            rng: Rng::new(params.seed),
            ref_layers: Vec::new(),
            ref_top: Vec::new(),
            ref_logit_norm: 0.0,
            ref_pos: 0,
            ref_captured: false,
        })
    }

    /// Run the diffusion loop. Returns (tokens, stats).
    pub fn generate(&mut self, params: &Params) -> (Vec<u32>, Stats) {
        let cfg = &self.w.cfg;
        let mask = cfg.mask_token;
        let mut stats = Stats::default();
        let mut step = 0;
        while step < params.steps {
            let mask_pos: Vec<usize> = (0..self.seq.len())
                .filter(|&i| self.seq[i] == mask)
                .collect();
            if mask_pos.is_empty() {
                break;
            }
            let mut count = transfer_count(step, params.steps, mask_pos.len(), params.eps);
            // Lossless optimisation: a step that transfers nothing is a no-op — skip the forward.
            if count == 0 {
                step += 1;
                continue;
            }
            count = count.min(mask_pos.len());
            let t0 = std::time::Instant::now();
            self.ref_layers.clear();
            self.w.forward(&self.seq, &mut self.sc, &mut self.ref_layers);
            stats.forwards += 1;
            // Dream shift: position pos reads hidden[pos-1]; position 0 reads hidden[0].
            // (DIF_NOSHIFT=1 for A/B testing against llama.cpp.)
            let shift = std::env::var("DIF_NOSHIFT").is_err();
            let src: Vec<usize> = mask_pos
                .iter()
                .map(|&p| if shift && p > 0 { p - 1 } else { p })
                .collect();
            self.logits
                .resize(mask_pos.len() * cfg.vocab, 0.0);
            self.w.logits(&self.sc, &src, &mut self.logits);
            if std::env::var("DIF_DEBUG").is_ok() {
                let h = cfg.hidden;
                let cos = |a: usize, b: usize| -> f64 {
                    let (xa, xb) = (&self.sc.x[a * h..(a + 1) * h], &self.sc.x[b * h..(b + 1) * h]);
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
                eprintln!("debug: cos(hidden[0], hidden[2]) = {:.4}", cos(0, 2));
                eprintln!("debug: cos(hidden[0], hidden[5]) = {:.4}", cos(0, 5));
                for p in 0..self.n_input.min(8) {
                    let xn: f64 = self.sc.x[p * h..(p + 1) * h]
                        .iter()
                        .map(|v| (*v as f64) * (*v as f64))
                        .sum::<f64>()
                        .sqrt();
                    eprintln!("debug: hidden[pos={p}] norm = {xn:.3}");
                }
                let p = src.first().copied().unwrap_or(0);
                let xn: f64 = self.sc.x[p * h..(p + 1) * h]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                eprintln!("debug: hidden[pos={p}] norm = {xn:.3}");
                eprintln!("debug: top logits at first masked pos: {:?}", topk(&self.logits, cfg.vocab));
            }
            if !self.ref_captured {
                self.ref_top = topk(&self.logits, cfg.vocab);
                self.ref_logit_norm = self.logits[..cfg.vocab]
                    .iter()
                    .map(|v| (*v as f64) * (*v as f64))
                    .sum::<f64>()
                    .sqrt();
                self.ref_pos = self.n_input;
                self.ref_captured = true;
            }
            // sample each masked position, rank by confidence
            let mut cands: Vec<(f32, usize, u32)> = Vec::with_capacity(mask_pos.len());
            for (ci, &pos) in mask_pos.iter().enumerate() {
                softmax_topk(
                    &self.logits[ci * cfg.vocab..(ci + 1) * cfg.vocab],
                    params.top_k,
                    &mut self.probs,
                );
                top_p_filter(&mut self.probs, params.top_p);
                let (tok, conf) = sample(&mut self.probs, params.temp, &mut self.rng);
                cands.push((conf, ci, tok as u32));
                let _ = pos;
            }
            // highest confidence first, ties by mask order (llama.cpp partial_sort semantics)
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for c in cands.into_iter().take(count) {
                self.seq[mask_pos[c.1]] = c.2;
            }
            stats.ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            step += 1;
        }
        // stop at the first EOS/mask (llama-diffusion-cli semantics: EOS ends the answer)
        let out: Vec<u32> = self.seq[self.n_input..]
            .iter()
            .copied()
            .take_while(|&t| !is_stop_token(t, cfg.eos, mask))
            .collect();
        (out, stats)
    }
}

#[derive(Default)]
pub struct Stats {
    pub forwards: usize,
    pub ms: Vec<f64>,
}

impl<'a> Generator<'a> {
    /// Write first-step reference data as JSON (same shape as ref-dream.py output).
    pub fn dump_ref(&self, path: &str, w: &Weights, prompt_ids: &[u32]) {
        let mut s = String::new();
        s.push_str(&format!("{{\"prompt_ids\": {prompt_ids:?}, \"layers\": [\n"));
        let nl = self.ref_layers.len();
        for (i, (norm, cos)) in self.ref_layers.iter().enumerate() {
            s.push_str(&format!(" {{\"layer\": {i}, \"norm_last\": {norm:.4}, \"cos_0_2\": {cos:.6}}}"));
            if i + 1 < nl {
                s.push_str(",");
            }
            s.push('\n');
        }
        s.push_str("], \"first_masked_pos\": ");
        s.push_str(&self.ref_pos.to_string());
        s.push_str(", \"logit_norm\": ");
        s.push_str(&format!("{:.4}", self.ref_logit_norm));
        s.push_str(", \"top_logits\": [");
        for (i, (id, l)) in self.ref_top.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{{\"id\": {id}, \"logit\": {l:.4}}}"));
        }
        s.push_str("]}\n");
        let _ = w;
        std::fs::write(path, s).expect("write dump");
        eprintln!("ref dump written to {path}");
    }
}

/// Top-8 (id, logit) pairs of the first `vocab` entries.
pub fn topk(logits: &[f32], vocab: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..vocab as u32).collect();
    idx.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.into_iter()
        .take(8)
        .map(|i| (i, logits[i as usize]))
        .collect()
}