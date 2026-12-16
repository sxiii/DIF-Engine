//! dif-server: OpenAI-compatible /v1 HTTP server for the Dream diffusion engine.
//!
//! Zero external dependencies (matching the workspace style): hand-rolled HTTP/1.1
//! (Connection: close semantics) and a minimal JSON parser (src/json.rs). Endpoints:
//!
//!   GET  /v1/models              model list
//!   GET  /health                liveness
//!   POST /v1/chat/completions   chat (Dream user/assistant template; system folded into context)
//!   POST /v1/completions        raw prompt continuation
//!
//! Streaming: SSE (text/event-stream), selected per request by the OpenAI `stream`
//! field. Diffusion generation commits tokens in bursts (one forward unmasks several
//! positions), so the stream emits the longest newly-committed *contiguous prefix*
//! after each forward — position order is the only order a diffusion model can
//! stream in. `--no-stream` disables SSE entirely (backup mode: always full JSON).
//!
//! Threading: the Engine (Vulkan handles) is not Send, so it never crosses threads.
//! The main thread owns it and serves a job queue; connection threads parse the
//! request, hand it over, and write response chunks as the engine emits them.

mod json;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use json::J;

// ---------------------------------------------------------------- options -----

#[derive(Clone)]
struct Opts {
    model: String,
    host: String,
    port: u16,
    max_len: usize,
    /// M3 block-decode block size (0 = off). Engine records block forwards; generation
    /// prefills once and denoises block-by-block over the cached K/V (greedy only).
    blocks: usize,
    steps: usize,
    eps: f32,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    fill_min: usize,
    no_stream: bool,
    /// Clamp every request's temperature to 0 (greedy). Run #35: temp>0 needs ~128
    /// diffusion steps on this model (llama.cpp degenerates at 32 too) AND the CPU
    /// sampler costs 1.5-12 s/step there, so greedy + compact logits path is the only
    /// viable mode for chat clients that send temperature unconditionally (Goose).
    force_greedy: bool,
}

fn parse_args() -> Opts {
    let args: Vec<String> = std::env::args().collect();
    let mut o = Opts {
        model: String::new(),
        host: "127.0.0.1".into(),
        port: 8420,
        max_len: 512,
        blocks: 0,
        steps: 32,
        eps: 0.001,
        temp: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
        fill_min: 0,
        no_stream: false,
        force_greedy: false,
    };
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        // fetch the next argv as the flag's value
        let next = |i: &mut usize| -> String {
            *i += 1;
            if *i >= args.len() {
                panic!("missing value for flag");
            }
            args[*i].clone()
        };
        match arg {
            "--model" => o.model = next(&mut i),
            "--host" => o.host = next(&mut i),
            "--port" => { let v: u16 = next(&mut i).parse().expect("--port: number"); o.port = v; }
            "--max-len" => { let v: usize = next(&mut i).parse().expect("--max-len: number"); o.max_len = v; }
            "--blocks" => { let v: usize = next(&mut i).parse().expect("--blocks: number"); o.blocks = v; }
            "--steps" => { let v: usize = next(&mut i).parse().expect("--steps: number"); o.steps = v; }
            "--eps" => { let v: f32 = next(&mut i).parse().expect("--eps: number"); o.eps = v; }
            "--temp" => { let v: f32 = next(&mut i).parse().expect("--temp: number"); o.temp = v; }
            "--top-k" => { let v: usize = next(&mut i).parse().expect("--top-k: number"); o.top_k = v; }
            "--top-p" => { let v: f32 = next(&mut i).parse().expect("--top-p: number"); o.top_p = v; }
            "--seed" => { let v: u64 = next(&mut i).parse().expect("--seed: number"); o.seed = v; }
            "--fill" => { let v: usize = next(&mut i).parse().expect("--fill: number"); o.fill_min = v; }
            "--force-greedy" => o.force_greedy = true,
            "--no-stream" => o.no_stream = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    if o.model.is_empty() {
        panic!("--model required");
    }
    o
}

// ------------------------------------------------------------------ jobs ------

/// A parsed request, ready for the engine thread.
enum Job {
    /// Chat: (role, content) pairs; template built engine-side.
    Chat {
        messages: Vec<(String, String)>,
        stream: bool,
        max_tokens: Option<usize>,
        temp: Option<f32>,
        out: Sender<Out>,
    },
    /// Raw completion: prompt text as-is (no chat template).
    Completions {
        prompt: String,
        stream: bool,
        max_tokens: Option<usize>,
        temp: Option<f32>,
        out: Sender<Out>,
    },
}

/// Engine → connection thread messages.
enum Out {
    /// One streaming delta of assistant text.
    Delta(String),
    /// Generation finished: (full text, prompt tokens, completion tokens).
    Done(String, usize, usize),
    /// HTTP error with JSON body.
    Err(u16, String),
}

/// Sendable per-connection state (the Engine itself never crosses threads — it stays
/// a local of the engine thread, which owns the Vulkan handles).
#[derive(Clone)]
struct ConnState {
    opts: Opts,
    model_id: String,
    job_tx: Sender<Job>,
    req_no: Arc<std::sync::atomic::AtomicU64>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn main() {
    if std::env::args().any(|a| a == "--selftest") {
        selftest();
        return;
    }
    let o = parse_args();
    let tok_path = o.model.clone();
    let gpu = gpu::Gpu::new().expect("gpu");
    eprintln!("gpu: {}", gpu.name);
    let t0 = std::time::Instant::now();
    if o.blocks > 0 {
        // engine reads DIF_BLOCK to record block-forward variants
        unsafe { std::env::set_var("DIF_BLOCK", o.blocks.to_string()) };
    }
    let eng = engine::Engine::new(&gpu, &tok_path, o.max_len).unwrap_or_else(|e| {
        eprintln!("engine: {e}");
        std::process::exit(1);
    });
    eprintln!(
        "engine ready in {:.1}s (n={}, padded {}) — serving on http://{}:{}",
        t0.elapsed().as_secs_f64(),
        eng.n,
        eng.n_pad,
        o.host,
        o.port
    );
    let model_id = std::path::Path::new(&o.model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dream-coder")
        .to_string();

    // tokenizer is cheap to rebuild from the GGUF; the engine thread owns it
    let m = gguf::Model::open(&o.model).expect("open model");
    let tok = tokenizer::Tokenizer::from_gguf(&m).expect("tokenizer");

    let (jt, jr) = channel::<Job>();
    let conn = ConnState {
        opts: o.clone(),
        model_id,
        job_tx: jt,
        req_no: Arc::new(std::sync::atomic::AtomicU64::new(0)),
    };
    let listener = TcpListener::bind((o.host.as_str(), o.port)).expect("bind");
    eprintln!("listening on {}:{}", o.host, o.port);
    // accept thread: TcpStream/TcpListener are Send; each connection gets its own thread
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stream {
                Ok(s) => {
                    let st = conn.clone();
                    std::thread::spawn(move || {
                        if let Err(e) = handle_conn(st, s) {
                            eprintln!("conn: {e}");
                        }
                    });
                }
                Err(e) => eprintln!("accept: {e}"),
            }
        }
    });

    // THE MAIN THREAD is the engine thread: it owns the Engine (Vulkan handles are
    // not Send) and serves the job queue forever.
    for job in jr.iter() {
        serve_job(&eng, &tok, &o, job);
    }
}

// ------------------------------------------------------------- engine side ----

fn serve_job(eng: &engine::Engine<'_>, tok: &tokenizer::Tokenizer, o: &Opts, job: Job) {
    match job {
        Job::Chat { messages, stream, max_tokens, temp, out } => {
            let text = build_chat_text(&messages);
            run_generation(eng, tok, o, &text, stream, max_tokens, temp, out);
        }
        Job::Completions { prompt, stream, max_tokens, temp, out } => {
            run_generation(eng, tok, o, &prompt, stream, max_tokens, temp, out);
        }
    }
}

/// Dream chat template, mirroring dif-gpu --chat: <|user|> / <|assistant|> markers.
/// System/developer turns are folded into the context before the first user turn.
fn build_chat_text(messages: &[(String, String)]) -> String {
    let mut s = String::new();
    let mut sys: Vec<&str> = Vec::new();
    for (role, content) in messages {
        match role.as_str() {
            "system" | "developer" => sys.push(content),
            "user" => {
                if !sys.is_empty() {
                    s.push_str(&sys.join("\n"));
                    s.push('\n');
                    sys.clear();
                }
                s.push_str("<|user|>\n");
                s.push_str(content);
                s.push('\n');
            }
            "assistant" => {
                s.push_str("<|assistant|>\n");
                s.push_str(content);
                s.push('\n');
            }
            _ => {}
        }
    }
    if !sys.is_empty() {
        s.push_str(&sys.join("\n"));
        s.push('\n');
    }
    // Prime the assistant slot, mirroring dif-gpu --chat ("<|user|>\n{text}<|assistant|>\n").
    // Without this trailing marker the mask region starts immediately after the user
    // text and the model fills it with junk instead of an answer.
    if messages.last().map(|(r, _)| r == "user").unwrap_or(false) {
        s.push_str("<|assistant|>\n");
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn run_generation(
    eng: &engine::Engine<'_>,
    tok: &tokenizer::Tokenizer,
    o: &Opts,
    text: &str,
    stream: bool,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    out: Sender<Out>,
) {
    let mask = eng.cfg.mask_token;
    let eos = eng.cfg.eos;
    let prompt_ids = tok.encode(text, true);
    let n = eng.n;
    let pl = prompt_ids.len();
    if pl == 0 || pl >= n {
        let _ = out.send(Out::Err(400, format!("prompt must tokenize to 1..{n} tokens (got {pl}; engine max-len {})", o.max_len)));
        return;
    }
    let remaining_all = n - pl;
    // Goose (and other OpenAI clients) often omit max_tokens; an uncapped budget lets the
    // diffusion model keep denoising long after the answer ends. Cap the default at 1024
    // new tokens; explicit max_tokens from the client is still honored up to `remaining`.
    const DEFAULT_MAX_NEW: usize = 1024;
    let budget = max_tokens.unwrap_or(remaining_all.min(DEFAULT_MAX_NEW)).min(remaining_all);
    if budget == 0 {
        let _ = out.send(Out::Done(String::new(), pl, 0));
        return;
    }

    let temp = if o.force_greedy { 0.0 } else { temp.unwrap_or(o.temp) };
    let mut seq = prompt_ids.clone();
    seq.resize(n, mask);
    let mut remaining = budget;
    // only the first `budget` mask positions are ever candidates
    let mut mask_pos: Vec<usize> = (pl..pl + budget).collect();
    let mut emitted = 0usize; // contiguous committed prefix beyond the prompt
    let mut probs = vec![0f32; eng.cfg.vocab];
    let mut rng = dif::Rng::new(o.seed);

    fn delta(seq: &[u32], tok: &tokenizer::Tokenizer, pl: usize, mask: u32, eos: u32,
            stream: bool, emitted: &mut usize, out: &Sender<Out>) {
        let mut idx = pl + *emitted;
        // stop at the first mask (still-empty slot) or EOS (end of text)
        while idx < seq.len() && seq[idx] != mask && seq[idx] != eos {
            idx += 1;
        }
        if idx > pl + *emitted {
            let chunk = tok.decode(&seq[pl + *emitted..idx]);
            let txt = String::from_utf8_lossy(&chunk).to_string();
            *emitted = idx - pl;
            if stream {
                let _ = out.send(Out::Delta(txt));
            }
        }
    }

    // M3 block decode (--blocks): prefill once — that fills the K/V cache — then
    // denoise the budget region block-by-block over the cached K/V. Rows outside the
    // current block keep their prefill/previous-block K/V (approximate prefix cache).
    // Greedy only; streaming granularity is per-block-prefix like the full path.
    // With temp > 0 the sampled path needs per-position logits downloads, so fall
    // back to the (slower, but correct) full path rather than refusing the request —
    // Goose sends a nonzero temperature by default.
    if eng.block_b > 0 && temp <= 0.0 {
        let b = eng.block_b;
        if let Err(e) = eng.forward(&seq) {
            let _ = out.send(Out::Err(500, format!("prefill failed: {e:?}")));
            return;
        }
        // j==0 source row (position lo-1) for a block: for the first block it exists
        // only in the PREFILL logits; for later blocks it is carried from the previous
        // block's last forward (row b-1 of the block-local logits).
        let mut prev_src: Vec<f32> = if pl >= b {
            match eng.logits(pl - 1) {
                Ok(row) => row,
                Err(e) => {
                    let _ = out.send(Out::Err(500, format!("logits download failed: {e:?}")));
                    return;
                }
            }
        } else {
            Vec::new()
        };
        let mut lo = (pl / b) * b;
        while lo < n && remaining > 0 {
            let bmask: Vec<usize> =
                mask_pos.iter().copied().filter(|p| (lo..lo + b).contains(p)).collect();
            if !bmask.is_empty() {
                for step in 0..o.steps {
                    if bmask.is_empty() {
                        break;
                    }
                    let count = dif::transfer_count(step, o.steps, bmask.len(), o.eps)
                        .max(o.fill_min.min(bmask.len()));
                    if count == 0 {
                        continue;
                    }
                    if let Err(e) = eng.forward_block(lo, &seq[lo..lo + b]) {
                        let _ = out.send(Out::Err(500, format!("block forward failed: {e:?}")));
                        return;
                    }
                    let am = match eng.argmax_block() {
                        Ok(a) => a,
                        Err(e) => {
                            let _ = out.send(Out::Err(500, format!("argmax failed: {e:?}")));
                            return;
                        }
                    };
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
                    // EOS is a real stop token: commit it, delta() truncates there
                    cands.retain(|c| c.2 != mask);
                    let mut filled_pos = std::collections::HashSet::new();
                    for c in cands.into_iter().take(count) {
                        let pos = bmask[c.1];
                        seq[pos] = c.2;
                        filled_pos.insert(pos);
                    }
                    mask_pos = mask_pos.into_iter().filter(|p| !filled_pos.contains(p)).collect();
                    remaining = mask_pos.len();
                    delta(&seq, tok, pl, mask, eos, stream, &mut emitted, &out);
                }
                // next block's j==0 source: row b-1 of this block's last-forward logits
                if lo + b < n {
                    match eng.logits(b - 1) {
                        Ok(row) => prev_src = row,
                        Err(e) => {
                            let _ = out.send(Out::Err(500, format!("logits download failed: {e:?}")));
                            return;
                        }
                    }
                }
            }
            lo += b;
        }
        delta(&seq, tok, pl, mask, eos, stream, &mut emitted, &out);
        let full = tok.decode(&seq[pl..pl + emitted]);
        let _ = out.send(Out::Done(String::from_utf8_lossy(&full).to_string(), pl, emitted));
        return;
    }

    for step in 0..o.steps {
        if remaining == 0 {
            break;
        }
        let count =
            dif::transfer_count(step, o.steps, remaining, o.eps).max(o.fill_min.min(remaining));
        if count == 0 {
            continue;
        }
        // shifted sources: pos predicts from pos-1 (pos 0 from itself)
        let srcs: Vec<u32> = mask_pos.iter().map(|&p| (p.max(1) - 1) as u32).collect();
        let compact = temp <= 0.0 && srcs.len().next_multiple_of(64) < eng.n_pad;
        let r = if temp <= 0.0 {
            if compact {
                eng.forward_masked(&seq, &srcs)
            } else {
                eng.forward(&seq)
            }
        } else {
            eng.forward(&seq)
        };
        if let Err(e) = r {
            let _ = out.send(Out::Err(500, format!("forward failed: {e:?}")));
            return;
        }
        let mut cands: Vec<(f32, usize, u32)> = Vec::with_capacity(mask_pos.len());
        if temp <= 0.0 {
            let am = match eng.argmax() {
                Ok(a) => a,
                Err(e) => {
                    let _ = out.send(Out::Err(500, format!("argmax failed: {e:?}")));
                    return;
                }
            };
            for (ci, &pos) in mask_pos.iter().enumerate() {
                let src = if pos > 0 { pos - 1 } else { 0 };
                let (conf, t) = if compact { am[ci] } else { am[src] };
                cands.push((conf, ci, t));
            }
        } else {
            for (ci, &pos) in mask_pos.iter().enumerate() {
                let src = if pos > 0 { pos - 1 } else { 0 };
                let row = match eng.logits(src) {
                    Ok(row) => row,
                    Err(e) => {
                        let _ = out.send(Out::Err(500, format!("logits download failed: {e:?}")));
                        return;
                    }
                };
                dif::softmax_topk(&row, o.top_k, &mut probs);
                dif::top_p_filter(&mut probs, o.top_p);
                let (t, conf) = dif::sample(&mut probs, temp, &mut rng);
                cands.push((conf, ci, t as u32));
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // EOS is a real stop token: commit it, delta() truncates there
        cands.retain(|c| c.2 != mask);
        let mut filled = std::collections::HashSet::new();
        for c in cands.into_iter().take(count) {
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
        delta(&seq, tok, pl, mask, eos, stream, &mut emitted, &out);
    }
    delta(&seq, tok, pl, mask, eos, stream, &mut emitted, &out);
    let full = tok.decode(&seq[pl..pl + emitted]);
    let _ = out.send(Out::Done(String::from_utf8_lossy(&full).to_string(), pl, emitted));
}

// ------------------------------------------------------------ conn side -------

fn handle_conn(st: ConnState, mut s: TcpStream) -> std::io::Result<()> {
    let mut br = BufReader::new(s.try_clone()?);
    // request line
    let mut line = String::new();
    if br.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    // headers
    let mut content_length = 0usize;
    loop {
        let mut h = String::new();
        if br.read_line(&mut h)? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        br.read_exact(&mut body)?;
    }
    let body = String::from_utf8_lossy(&body).to_string();

    let cors = "Access-Control-Allow-Origin: *\r\n";
    if method == "OPTIONS" {
        return write_response(
            &mut s,
            "204 No Content",
            Some(cors),
            None,
            b"",
        );
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") | ("GET", "/models") => {
            let id = st.model_id.clone();
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{id}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"dif-engine\"}}]}}",
                now()
            );
            write_response(&mut s, "200 OK", Some(cors), Some("application/json"), body.as_bytes())
        }
        ("GET", "/health") | ("GET", "/") => {
            write_response(&mut s, "200 OK", Some(cors), Some("text/plain"), b"ok")
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => match parse_chat(&body, &st.opts) {
            Ok((messages, stream, max_tokens, temp)) => {
                serve_chat(st, s, messages, stream, max_tokens, temp, cors)
            }
            Err(e) => bad_request(&mut s, &e, cors),
        },
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            match parse_completions(&body, &st.opts) {
                Ok((prompt, stream, max_tokens, temp)) => {
                    serve_completions(st, s, prompt, stream, max_tokens, temp, cors)
                }
                Err(e) => bad_request(&mut s, &e, cors),
            }
        }
        ("POST", _) => bad_request(&mut s, "unknown endpoint", cors),
        _ => bad_request(
            &mut s,
            &format!("no route for {method} {}", path.split('?').next().unwrap_or(&path)),
            cors,
        ),
    }
}

fn bad_request(s: &mut TcpStream, msg: &str, cors: &str) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
        json::esc(msg)
    );
    write_response(s, "400 Bad Request", Some(cors), Some("application/json"), body.as_bytes())
}

/// (messages, stream, max_tokens, temperature)
fn parse_chat(body: &str, o: &Opts) -> Result<(Vec<(String, String)>, bool, Option<usize>, Option<f32>), String> {
    let v = json::parse(body).map_err(|e| format!("bad JSON: {e}"))?;
    let messages = v
        .get("messages")
        .and_then(|m| m.as_arr())
        .ok_or("missing 'messages'")?;
    let mut msgs = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user").to_string();
        // content may be a string or an array of {type:text} parts
        let content = match m.get("content") {
            Some(J::Str(s)) => s.clone(),
            Some(J::Arr(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        msgs.push((role, content));
    }
    if msgs.is_empty() {
        return Err("empty 'messages'".into());
    }
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(!o.no_stream) && !o.no_stream;
    let max_tokens = v.get("max_tokens").and_then(|t| t.as_f64()).map(|t| t as usize);
    let temp = v.get("temperature").and_then(|t| t.as_f64()).map(|t| t as f32);
    Ok((msgs, stream, max_tokens, temp))
}

fn parse_completions(body: &str, o: &Opts) -> Result<(String, bool, Option<usize>, Option<f32>), String> {
    let v = json::parse(body).map_err(|e| format!("bad JSON: {e}"))?;
    let prompt = match v.get("prompt") {
        Some(J::Str(s)) => s.clone(),
        Some(J::Arr(parts)) => parts
            .iter()
            .filter_map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(""),
        _ => return Err("missing 'prompt'".into()),
    };
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(!o.no_stream) && !o.no_stream;
    let max_tokens = v.get("max_tokens").and_then(|t| t.as_f64()).map(|t| t as usize);
    let temp = v.get("temperature").and_then(|t| t.as_f64()).map(|t| t as f32);
    Ok((prompt, stream, max_tokens, temp))
}

/// Drive one generation: forward deltas to the socket (SSE) or buffer for one JSON.
#[allow(clippy::too_many_arguments)]
fn serve_chat(
    st: ConnState,
    mut s: TcpStream,
    messages: Vec<(String, String)>,
    stream: bool,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    cors: &str,
) -> std::io::Result<()> {
    let id = format!("chatcmpl-{}", st.req_no.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now();
    let model = st.model_id.clone();
    let (tx, rx) = channel();
    let _ = st.job_tx.send(Job::Chat { messages, stream, max_tokens, temp, out: tx });
    if stream {
        let mut w = s;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n"
        );
        w.write_all(head.as_bytes())?;
        w.flush()?;
        let mut full = String::new();
        for ev in rx {
            match ev {
                Out::Delta(d) => {
                    full.push_str(&d);
                    let chunk = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
                        json::esc(&d)
                    );
                    w.write_all(chunk.as_bytes())?;
                    w.flush()?;
                }
                Out::Done(text, pt, ct) => {
                    full = text;
                    let fin = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{pt},\"completion_tokens\":{ct},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        pt + ct
                    );
                    w.write_all(fin.as_bytes())?;
                    w.flush()?;
                    break;
                }
                Out::Err(_, msg) => {
                    // headers are already sent; report the failure as an SSE event
                    let chunk = format!("data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n", json::esc(&msg));
                    let _ = w.write_all(chunk.as_bytes());
                    break;
                }
            }
        }
        let _ = full;
        use std::net::Shutdown;
        let _ = w.shutdown(Shutdown::Both);
        Ok(())
    } else {
        let mut full = String::new();
        let mut usage = (0usize, 0usize);
        let mut err = None;
        for ev in rx {
            match ev {
                Out::Delta(d) => full.push_str(&d),
                Out::Done(text, pt, ct) => {
                    full = text;
                    usage = (pt, ct);
                }
                Out::Err(code, msg) => err = Some((code, msg)),
            }
        }
        if let Some((code, msg)) = err {
            let body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", json::esc(&msg));
            return write_response(&mut s, &status(code), Some(cors), Some("application/json"), body.as_bytes());
        }
        let body = format!(
            "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json::esc(&full),
            usage.0,
            usage.1,
            usage.0 + usage.1
        );
        write_response(&mut s, "200 OK", Some(cors), Some("application/json"), body.as_bytes())
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_completions(
    st: ConnState,
    mut s: TcpStream,
    prompt: String,
    stream: bool,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    cors: &str,
) -> std::io::Result<()> {
    let id = format!("cmpl-{}", st.req_no.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let created = now();
    let model = st.model_id.clone();
    let (tx, rx) = channel();
    let _ = st
        .job_tx
        .send(Job::Completions { prompt, stream, max_tokens, temp, out: tx });
    if stream {
        let mut w = s;
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n"
        );
        w.write_all(head.as_bytes())?;
        w.flush()?;
        for ev in rx {
            match ev {
                Out::Delta(d) => {
                    let chunk = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"text\":\"{}\"}}]}}\n\n",
                        json::esc(&d)
                    );
                    w.write_all(chunk.as_bytes())?;
                    w.flush()?;
                }
                Out::Done(_, pt, ct) => {
                    let fin = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{pt},\"completion_tokens\":{ct},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        pt + ct
                    );
                    w.write_all(fin.as_bytes())?;
                    w.flush()?;
                    break;
                }
                Out::Err(_, msg) => {
                    // headers are already sent; report the failure as an SSE event
                    let chunk = format!("data: {{\"error\":{{\"message\":\"{}\"}}}}\n\ndata: [DONE]\n\n", json::esc(&msg));
                    let _ = w.write_all(chunk.as_bytes());
                    break;
                }
            }
        }
        use std::net::Shutdown;
        let _ = w.shutdown(Shutdown::Both);
        Ok(())
    } else {
        let mut full = String::new();
        let mut usage = (0usize, 0usize);
        let mut err = None;
        for ev in rx {
            match ev {
                Out::Delta(d) => full.push_str(&d),
                Out::Done(text, pt, ct) => {
                    full = text;
                    usage = (pt, ct);
                }
                Out::Err(code, msg) => err = Some((code, msg)),
            }
        }
        if let Some((code, msg)) = err {
            let body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", json::esc(&msg));
            return write_response(&mut s, &status(code), Some(cors), Some("application/json"), body.as_bytes());
        }
        let body = format!(
            "{{\"id\":\"{id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json::esc(&full),
            usage.0,
            usage.1,
            usage.0 + usage.1
        );
        write_response(&mut s, "200 OK", Some(cors), Some("application/json"), body.as_bytes())
    }
}

fn status(code: u16) -> String {
    match code {
        400 => "400 Bad Request".into(),
        500 => "500 Internal Server Error".into(),
        _ => "200 OK".into(),
    }
}

fn write_response(
    s: &mut TcpStream,
    status_line: &str,
    extra_headers: Option<&str>,
    content_type: Option<&str>,
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {status_line}\r\n");
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    if let Some(extra) = extra_headers {
        head.push_str(extra);
    }
    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()?;
    use std::net::Shutdown;
    let _ = s.shutdown(Shutdown::Both);
    Ok(())
}
// ----------------------------------------------------------------- selftest ---

/// GPU-free sanity check of parsing / template / JSON-escaping logic:
///   cargo run --release -p dif-server -- --selftest
fn selftest() {
    // JSON parse: chat request
    let body = r#"{"model":"x","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi \"quote\" \u0041"},{"role":"assistant","content":"Hello!"},{"role":"user","content":[{"type":"text","text":"Bye"}]}],"stream":true,"max_tokens":64,"temperature":0.7}"#;
    let v = json::parse(body).expect("parse chat body");
    let msgs = v.get("messages").and_then(|m| m.as_arr()).expect("messages");
    assert_eq!(msgs.len(), 4);
    // full request parsing path
    let o = Opts { model: "x".into(), host: "127.0.0.1".into(), port: 1, max_len: 512,
                   blocks: 0, steps: 32, eps: 0.001, temp: 0.0, top_k: 0, top_p: 1.0, seed: 42,
                   fill_min: 0, no_stream: false, force_greedy: false };
    let (msgs, stream, max_tokens, temp) = parse_chat(body, &o).expect("parse_chat");
    assert!(stream);
    assert_eq!(max_tokens.unwrap(), 64);
    assert_eq!(temp.unwrap(), 0.7f32);
    // escaping
    assert_eq!(json::esc("a\"b\nc\u{1}"), "a\\\"b\\nc\\u0001");
    // chat template
    let text = build_chat_text(&msgs);
    assert!(text.contains("Be brief."), "system folded: {text:?}");
    assert!(text.contains("<|user|>\nHi \"quote\" A\n"), "user turn: {text:?}");
    assert!(text.contains("<|assistant|>\nHello!\n"), "assistant turn: {text:?}");
    assert!(text.ends_with("<|user|>\nBye\n<|assistant|>\n"), "parts content: {text:?}");
    // bad JSON is rejected
    assert!(json::parse("{\"a\": }").is_err());
    println!("selftest: OK");
}
