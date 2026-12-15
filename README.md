# DIF-Engine

Super-fast custom inference engine for **text diffusion LLMs** — currently [Dream-Coder-7B](https://huggingface.co/stepfun-ai) (Qwen2-7B body, bidirectional attention, iterative denoising with mask tokens) — written in Rust on top of raw **Vulkan compute** (no llama.cpp, no MolMoFlow, no SYCL).

Target hardware: **AMD Radeon RX 7900 XTX** (gfx1100, Mesa radv). The GPU layer reuses the Vulkan compute plumbing of [MAD-Engine](https://github.com/lilvane/MAD-Engine)'s `gpu` crate (ash + push-constant BDA, GLSL→SPIR-V at build time).

## Benchmarks (all verified, RDNA3 / radv Mesa 27)

Dream-Coder-7B, Q4_K_M GGUF (weights dequantized to f16 tiles at load), greedy sampling:

| mode | tok/s | forward | notes |
|---|---|---|---|
| max-len 64, 32 steps | 74.9 | 25.2 ms | weight-bandwidth bound (~557 GB/s) |
| max-len 64 + `DIF_FILL=4` | 145.2 | 26.0 ms | 16 forwards, quality intact |
| max-len 512, 32 steps | **111.1** | 137.4 ms | schedule yields ~15 tok/forward |
| max-len 512, 16 steps | 204+ | ~139 ms | quality ≈ 32-step baseline on tested prompts |

llama.cpp diffusion baseline on the same hardware/prompt: **71 tok/s @512** → **1.56×** at 512, **2.05×** at 64+fill.

Numerics are validated stage-by-stage against a CPU reference (`ref-dream.py`, itself checked vs HF transformers): all intermediate L2 norms match within 0.3–0.4%, top-logit parity exact.

## Public comparison (surveyed 2026-12)

No public report of Dream/Dream-Coder 7B running on RDNA3 was found; the only same-card
reference is the llama.cpp diffusion baseline measured locally. Published dLLM speed work
(Fast-dLLM, d3LLM) lives on NVIDIA datacenter GPUs and mostly changes the *algorithm*
(KV cache, parallel decoding, distillation), not the GPU kernels.

| engine / method | model | hardware | tok/s | notes |
|---|---|---|---|---|
| **DIF-Engine (this repo)** | Dream-Coder 7B, Q4_K_M tiles | RX 7900 XTX (Vulkan/radv) | **111.1** @512/32 steps · 74.9 @64 · 145.2 @64+fill4 · 204+ @16 steps | quality-verified vs CPU/HF reference |
| llama.cpp diffusion merge | same model, same card | RX 7900 XTX (Vulkan) | 71 @512/32 steps | local baseline → this engine is 1.56× |
| Fast-dLLM, vanilla Dream | Dream-Base 7B (bf16, HF pipeline) | A100 80GB | 7.7–9.1 | unoptimized reference pipeline (arXiv 2505.22618, Tab. 2) |
| Fast-dLLM (+cache+parallel) | Dream-Base 7B | A100 80GB | 42.9–48.2 (5.3–5.6×) | algorithmic speedups, NVIDIA |
| d3LLM-Dream (distilled) | retrained 7B diffusion model | H100 / A100 | 235.3 / 128.2 | different weights + quality trade-off; vLLM/SGLang |
| codegen study | Dream-Coder-v0-Instruct-7B | NVIDIA (unspecified) | 24.4 @256 steps | stock pipeline (arXiv 2511.x, "Diffusion LLMs in Code Generation") |

Caveats: hardware, quantization, step counts and generation lengths differ across rows —
only the first two rows are directly comparable. Fast-dLLM's KV-cache/parallel-decoding
tricks don't transfer trivially to bidirectional diffusion with remasking (committed-KV
invalidation), which is why this engine optimizes the dense-forward path instead.

## How it works

Diffusion LLM decoding: start from prompt + mask tokens, run the full bidirectional transformer, fill the highest-confidence masked positions (Dream logit shift: the token at `pos` is predicted from hidden state `pos-1`), repeat for N steps. Each step is one dense forward over the whole padded sequence — so the engine is a **prefill-style batched GEMM pipeline**, not incremental decode.

Per forward, per layer (28 layers, hidden 3584, GQA 28q/4kv, head_dim 128):

```
rmsnorm → q/k/v GEMM (f16 coop-matrix) → biases → RoPE → bidirectional attention
        → o GEMM → residual → rmsnorm → gate/up GEMM → SwiGLU → down GEMM → residual
final: rmsnorm → logits GEMM (152064×3584) → GPU-side per-row argmax (logits never leave VRAM)
```

Key kernels (all in `kernels/`, GLSL → SPIR-V via glslangValidator in `crates/gpu/build.rs`):

- **`gemm_f16`** — cooperative-matrix (`GL_KHR_cooperative_matrix`) GEMM, one wave owns TM×TN 16×16 accumulator tiles, optional AHEAD prefetch of B tiles into WMMA registers, optional segmented-K with `reduce_seg`. Per-shape tuned configs (`Engine::gemm_plan`, swept by `crates/engine/examples/gemmbench.rs`).
- **`attn_bidir`** — 8 queries per workgroup (256 threads): each K/V row read once feeds 8 query dot products (two `subgroupAdd(vec4)`); probs [8][512] in shared (16 KB); softmax warp-per-query; K/V stored as **f16** (halved traffic), q stays f32.
- **`pack16`** — activation f32→f16 packing into the GEMM's B-tile order; supports a gather-index list.
- **Compact logits path** — greedy sampling only needs logits at masked positions: `forward_masked` runs a pre-recorded variant whose final GEMM covers only the gathered rows (bucketed recordings, one per 64-token bucket), via `pack16`'s index gather.

Whole forwards are **recorded once into Vulkan command buffers and replayed** — steady state is a single submit per forward, CPU sampling cost ~0.3 ms.

## Repo layout

```
crates/
  gpu/        Vulkan compute layer (vendored/adapted from MAD-Engine): devices, heaps,
              recorders, GLSL→SPIR-V build script, GPU page-fault detector
  engine/     the Dream inference engine: weight loading (GGUF → f16 tiles), recorded
              forward, gemm_plan tuning, debug stage dumps; examples: gemmbench, chainbench
  dif/        diffusion schedule, sampling (greedy/top-k/top-p), shared params
  dream/      model config
  gguf/       GGUF reader
  tokenizer/  BPE tokenizer from GGUF
  dif-gpu/    CLI (mirrors the CPU reference CLI)
  dif-server/ OpenAI-compatible /v1 HTTP server (SSE streaming + backup non-stream mode)
  quant/      weight comparison tools
kernels/      GLSL compute kernels (+ inc/ shared headers)
run-gpu.sh    full verification + benchmark suite (stages, parity, generations, benches)
ref-dream.py  CPU reference forward (validated vs HF)
```

## Usage

```sh
cargo build --release
./run-gpu.sh   # full suite: stage diagnostics, CPU-vs-GPU parity, gen @64/@512, benches
```

Model path is passed by `run-gpu.sh` (`models/Dream-Coder-v0-Base-7B.i1-Q4_K_M.gguf`, not in this repo — get it from Hugging Face).

### HTTP server (OpenAI-compatible API)

`dif-server` exposes the engine over standard `/v1` API, so anything that speaks the
OpenAI protocol (Goose, Opencode, curl, …) can point at it:

```sh
cargo run --release -p dif-server -- --model models/Dream-Coder-v0-Base-7B.i1-Q4_K_M.gguf
# serving on http://127.0.0.1:8420
```

Endpoints: `GET /v1/models`, `GET /health`, `POST /v1/chat/completions`,
`POST /v1/completions`. Streaming is the default and follows the OpenAI `stream`
field (SSE, `data:` chunks + `[DONE]`); per-request `"stream": false` returns one
plain JSON response. `--no-stream` disables streaming entirely (backup mode:
everything is one JSON response). Server-side knobs: `--port`, `--max-len`,
`--steps`, `--eps`, `--temp`, `--top-k`, `--top-p`, `--seed`, `--fill`, `--host`.
`--selftest` verifies parsing/template logic without touching the GPU.

Diffusion streaming note: the model commits tokens in bursts (one forward unmasks
several positions), and only positions can stream in order — so each SSE delta is
the longest newly-committed *contiguous prefix*. You'll see text arrive in chunks,
not one token at a time.

Goose / Opencode as a custom provider (OpenAI-compatible):

```yaml
# example: point a custom OpenAI provider at the engine
base_url: http://127.0.0.1:8420/v1
api_key: not-needed
model: Dream-Coder-v0-Base-7B.i1-Q4_K_M
```

Quality caveat: this is the **Base** model, not instruction/chat-tuned. It's fine
for completion-style prompts and simple chat, but agent system prompts ("you are
an assistant that uses tools…") are beyond what it was trained for — expect
completion behavior more than agentic behavior. Requests are serialized (one
generation at a time) since the engine owns the whole GPU.

### Speed knobs (quality trade-offs, your call)

- `DIF_FILL=B` — force ≥B tokens committed per forward. 4 is safe; 8 breaks quality.
- `--steps N` — fewer denoising steps; 16 ≈ 32-step quality on degenerate/simple prompts, untested on hard ones.

### Debug knobs

`DIF_ENG_DEBUG=1` (per-stage NaN/L2/max report + per-kernel timings), `DIF_PARITY=1` (top logits at first masked position), `DIF_TIME=1` / `DIF_TIME_PHASES=1` (forward / per-phase timing), `DIF_Q4=1|2` (in-kernel Q4_K GEMM variants — kept for reference; correct but slower than pre-decoded f16 tiles on radv, see below).

## What didn't work (documented so you don't retry)

- **In-kernel Q4_K decode for dense GEMMs** (`gemm_dense_q4_k`, MAD-style): correct, but 33.6 vs 25.2 ms @64 — on radv the decode+LDS+coop-matrix pipeline is the bottleneck, not weight bandwidth. Pre-decoded f16 tiles win for 64-token dense shapes.
- **Segmented-K for small GEMMs**: gemmbench loves it, but it doubles dispatch count (reduce_seg) and regresses the real engine. Bench-only wins don't survive contact with dispatch overhead.
- **f16 K/V didn't speed up attention** after the 8-query rewrite: attention stopped being bandwidth-bound; the rewrite (K/V read once per 8 queries instead of once per query) had already removed the 7.5 GB/layer L2 traffic.

## Status / next steps

@512 budget is ~90 ms of FFN GEMMs (≈53% of f16 peak — near the practical ceiling for this coop-matrix kernel on radv), ~35 ms attention blocks, ~10 ms final+logits. The remaining big lever (FFN GEMM micro-optimization) has uncertain payoff; see `TODO.md` and `STATUS.md` for the full engineering log.