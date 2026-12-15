# Kernels

GLSL compute shaders, compiled to SPIR-V by `crates/gpu/build.rs` (`glslangValidator --target-env vulkan1.3`).
Each `X.comp` becomes `gpu::kernels::X` (upper case). Shared headers live in `inc/`.

## Contract (TODO 4.4)

Every kernel family follows the same rules:

1. **Arguments**: one push-constant block, `layout(push_constant, scalar)`, at most 256 bytes. It holds
   only 64-bit device addresses (`uint64_t` or `buffer_reference` types) and 32-bit scalars. The Rust side
   has a `#[repr(C)]` struct with the same fields in the same order, no padding, `unsafe impl gpu::Args`.
   There are no descriptor sets anywhere, and all pipelines share one pipeline layout.
2. **Wave size** is fixed per pipeline (`Gpu::kernel(.., subgroup, ..)`, full subgroups required). Use
   wave32 unless a measurement says otherwise. Tuning knobs are specialization constants 0, 1, … .
3. **Recording**: the host function `record(&self, r: &mut Recorder, …)` only appends dispatches. It never
   waits for the GPU. Dependencies between kernels are explicit `r.barrier()` calls by the caller.
4. **Reference**: every family has a CPU reference in Rust, in f64 or f32, built on the bit-exact
   `quant` dequantisers and the formulas that the `reference` crate proved against llama.cpp.
5. **Test**: an `#[ignore]`d test (`-- --ignored`, the GPU must be free) runs the kernel on real model
   weights and compares it with the reference. The tolerance is written next to the test and the measured
   worst case goes into `TODO.md`. Rows that the kernel never wrote are caught by pre-filling outputs with NaN.
6. **Per-token values** (token id, position, PLE rows, sampler parameters, draft ids) are read by kernels
   from the device step buffer (BAR heap), never passed as push constants. That way a recorded command
   buffer can be replayed for every token without re-recording.
7. **Alignment**: tensors start 256-byte aligned. Q8_0 (34 B), Q6_K (210 B) and BF16/F16 blocks are only
   2-byte aligned inside a row; kernels use whole aligned units (Q8_0 block pairs) or u16 loads (Q6_K).

## Families

| File(s) | What | Reference | Test |
| --- | --- | --- | --- |
| `test_*.comp` | gpu crate self-tests (axpy, subgroup sums, stream bandwidth) | inline | `crates/gpu/tests/device.rs` |
| `checksum.comp` | order-independent hash of a byte range (load verification) | `engine::weights::cpu_hash` | `crates/engine/tests/load.rs` |
| `mv_{f32,bf16,q8_0,q4_k,q5_k,q6_k,iq4_xs}.comp` + `inc/matvec.glsl` | `y = W x`, f32 activations, native weight blocks decoded in registers; `LPR` lanes per row; optional batched/indexed mode (grid y = slot, matrix id read from a device buffer) | `engine::matvec::reference` | `crates/engine/tests/matvec.rs` |
| `hc_{norm,act,mix,combine}.comp` | hyper-connection mixer pieces and combine | traced tensors of the `reference` crate (`hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine`, `l_last`, `result_norm`) | `crates/engine/tests/hc.rs` |
| `gdn_{conv,delta,gnorm}.comp` | GDN layer pieces: conv + SiLU + q/k L2 norm, gated delta rule (state in place), gated RMS norm; projections use `mv_*` | traced tensors of the `reference` crate (`q/k/v_conv_predelta`, `attn_output`, `final_output`, `linear_attn_out`, `new_state`, `linear_attn_qkvz`) | `crates/engine/tests/gdn.rs` |
| `moe_route.comp`, `swiglu.comp`, `moe_combine.comp` | MoE routing (softmax + top-8 + weight norm), SwiGLU, weighted expert sum + gated shared expert; expert mat-vecs use `mv_*` in indexed mode | traced tensors of the `reference` crate (`ffn_moe_logits`, `ffn_moe_topk`, `ffn_moe_weights_norm`, `ffn_moe_out`, `ffn_shexp`, `ffn_out`) | `crates/engine/tests/moe.rs` |
| `attn_{prep,score,topk,sparse,combine}.comp` + `inc/rope.glsl` | attention: norms + RoPE (f64 cos/sin) + F16 KV append + indexer key ring / pooled keys, block scores, top-512 radix select, sparse flash-decoding over the selected cells, chunk merge + gate; projections use `mv_*` | traced tensors of the `reference` crate (`Qcur`, `Kcur`, `Vcur`, `indexer_q`, `indexer_k_raw`, `indexer_pool_k_new`, `indexer_score_ours`, `indexer_topk_ours`, `attn_gated`, `attn_output`) plus CPU recomputations from the GPU's own inputs | `crates/engine/tests/attn.rs` |
| `sample_{pen,topk,pick}.comp` + `inc/sample.glsl` | sampler: penalties in place over the last ≤ 64 tokens; stage 1 sorts 4096 logits per workgroup (u64 keys: ordered logit bits, ~token) and keeps 64; stage 2 merges and runs llama.cpp's chain top_k → top_p → min_p → temperature → dist with the host's mt19937 draw. Head = `output_hc` mixer + `mv_q6_k` | oracle logits (`reference` crate) for the head; `engine::sample::reference` (llama-sampler.cpp step by step) for the sampler | `crates/engine/tests/sample.rs` |
| `embed.comp`, `ple_mix.comp` | token embedding (Q5_K row → 4 streams, ggml's arithmetic order) and the layer-1 PLE injection (gate, gated value, norm, dilated causal conv over a 9-step device history, residual add); PLE projections use `mv_bf16` | traced tensors of the `reference` crate (`hc_init`, `l_last-0`, `ple_gated_value-1`, `ple_conv_out-1`) | `crates/engine/tests/ple.rs` |

Pitfall (found in 4.9): the compiler may fold `float(float16_t(x))` back to `x` even under `precise`. When an f16-rounded value must be used in arithmetic, read it back from memory through a `volatile` buffer reference.
| `gemm_f16.comp`, `dq_*.comp` + `inc/dq.glsl` + `inc/w16_*.glsl`, `pack16.comp`, `inc/f16split.glsl` | prefill GEMM (TODO 7.2): weights decoded to f16 tiles `[tile of 64][K / 16][row][16]`, activations packed likewise, product on the 16×16×16 cooperative-matrix path with f32 accumulation; optional split operands (hi + lo / 4096, 3 products). **Different number format from the decode path** | decode / pack bit for bit against `quant::dequantize_rows` + RTNE f16; product against f64 on the same operands; distance to the exact product reported | `crates/engine/tests/gemm.rs` |
| `pf_*.comp` + `inc/pf.glsl`, `gemm_exp_*.comp` + `inc/gemm_exp.glsl` | prefill chunk (TODO 7.1–7.4): mixer pieces around the GEMMs, combine, GDN conv and sequential delta rule over the chunk, PLE mix / conv, MoE slot sort by expert + input gather + expert GEMM with the weights decoded into shared memory; the per-token attention, routing and norm kernels above run with grid y = token | token-by-token decoding (`Decoder::step`): exact mode `PF_EXACT=1` for the structure, logits KL / NLL for the f16 modes | `crates/engine/tests/prefill.rs` |

Pitfall (found in 7.2): `packHalf2x16` truncates on this driver; use `packFloat2x16(f16vec2(v))` (round to nearest even). f32 → f16 conversions truncate in the f16 subnormal range either way.
