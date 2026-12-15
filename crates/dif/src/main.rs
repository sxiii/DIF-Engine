//! dif-run: Dream-Coder diffusion inference on the CPU reference path.

use std::time::Instant;

const USAGE: &str = "\
dif-run: Dream-Coder diffusion text generation (CPU reference)

  dif-run --model FILE.gguf [options]

  --model FILE       model GGUF (required)
  -p, --prompt TEXT  prompt (default: stdin)
  --chat             wrap the prompt in the Dream chat template (<|user|>...<|assistant|>)
  --steps N          diffusion steps (default 64)
  --eps F            timestep schedule eps (default 0.001)
  --temp F           sampling temperature, 0 = greedy (default 0)
  --top-k N          top-k (0 = off)
  --top-p F          nucleus p (1.0 = off)
  --seed N           RNG seed (default 42)
  --max-len N        total sequence length, prompt + generated (default 512)
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model = None;
    let mut prompt: Option<String> = None;
    let mut chat = false;
    let mut params = dif::Params::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| {
                eprintln!("dif-run: {a} needs a value");
                std::process::exit(2)
            })
        };
        match a {
            "--model" => model = Some(next(&mut i)),
            "-p" | "--prompt" => prompt = Some(next(&mut i)),
            "--chat" => chat = true,
            "--steps" => params.steps = next(&mut i).parse().unwrap(),
            "--eps" => params.eps = next(&mut i).parse().unwrap(),
            "--temp" => params.temp = next(&mut i).parse().unwrap(),
            "--top-k" => params.top_k = next(&mut i).parse().unwrap(),
            "--top-p" => params.top_p = next(&mut i).parse().unwrap(),
            "--seed" => params.seed = next(&mut i).parse().unwrap(),
            "--max-len" => params.max_len = next(&mut i).parse().unwrap(),
            "--help" | "-h" => {
                print!("{USAGE}");
                return;
            }
            other => {
                eprintln!("dif-run: unknown argument {other:?}");
                std::process::exit(2)
            }
        }
        i += 1;
    }
    let model = model.unwrap_or_else(|| {
        eprintln!("dif-run: --model is required\n{USAGE}");
        std::process::exit(2)
    });
    let prompt = prompt
        .or_else(|| {
            let mut s = String::new();
            use std::io::Read;
            std::io::stdin().read_to_string(&mut s).ok()?;
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        })
        .unwrap_or_else(|| "def hello():".to_string());

    let t0 = Instant::now();
    let w = dream::Weights::open(&model).expect("open model");
    let m = &w.m;
    let tok = tokenizer::Tokenizer::from_gguf(m).expect("tokenizer");
    eprintln!(
        "model loaded in {:.1}s: {} layers, hidden {}, vocab {}",
        t0.elapsed().as_secs_f64(),
        w.cfg.n_layers,
        w.cfg.hidden,
        w.cfg.vocab
    );

    let text = if chat {
        format!("<|user|>\n{prompt}<|assistant|>\n")
    } else {
        prompt.clone()
    };
    let prompt_ids = tok.encode(&text, true);
    eprintln!("prompt ids: {prompt_ids:?}");
    for &id in &prompt_ids {
        eprintln!("  prompt token {id}: {:?}", String::from_utf8_lossy(&tok.decode(&[id])));
    }
    eprintln!(
        "prompt: {} tokens (max-len {})",
        prompt_ids.len(),
        params.max_len
    );

    let mut generator = dif::Generator::new(&w, prompt_ids.clone(), &params).expect("generator");
    let t1 = Instant::now();
    let (out, stats) = generator.generate(&params);
    if let Ok(path) = std::env::var("DIF_REF_DUMP") {
        generator.dump_ref(&path, &w, &prompt_ids);
    }
    let secs = t1.elapsed().as_secs_f64();
    let text = String::from_utf8_lossy(&tok.decode(&out)).to_string();
    println!("{text}");
    eprintln!("debug: first 10 out ids: {:?}, mask={}", &out[..out.len().min(10)], w.cfg.mask_token);
    for &id in out.iter().take(20) {
        let s = String::from_utf8_lossy(&tok.decode(&[id])).to_string();
        eprintln!("  token {id}: {:?}", s);
    }
    let gen_tokens = out.iter().filter(|&&t| t != w.cfg.mask_token).count();
    eprintln!(
        "\nstats: {} tokens in {:.2}s -> {:.2} tok/s | {} forwards (of {} steps), mean {:.0} ms/forward",
        gen_tokens,
        secs,
        gen_tokens as f64 / secs,
        stats.forwards,
        params.steps,
        stats.ms.iter().sum::<f64>() / stats.ms.len().max(1) as f64
    );
}