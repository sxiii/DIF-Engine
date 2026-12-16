# DIF-Engine status

## M1 — CPU reference (Dream-Coder 7B): DONE, verified

### Verified vs PyTorch/HF fp32 reference (ref-dream.py, Q4_K_M GGUF vs fp32 safetensors)
- Layer-by-layer hidden-state norms and cos(x0,x2) match within quantization error across all 28 layers
  (e.g. L0: norm_last 10.58 vs 10.62, cos02 0.4470 vs 0.4435; L13: 37.76 vs 37.76).
- First-step top logits at the first masked position match by token ids and values:
  mine [671:9.12, 871:8.95, 715:8.71, 220:8.55, 2303:8.11] vs HF [671:9.21, 715:8.97, 220:8.78, 871:8.77, 2303:8.23],
  logit norm 2231 vs 2228.

### The bug that caused the earlier collapse (fixed)
The residual stream was being destroyed: `sc.x` was overwritten in-place with the RMSNorm output
before qkv/ffn matmuls, and the attention/ffn residuals were added on top of the *normalized*
values instead of the original embedding stream. Fix: separate `xn` buffer for layernorm outputs
(`crates/dream/src/lib.rs`, `Scratch.xn`); `sc.x` is now only the residual stream.

### End-to-end generation sanity
`dif-run --model models/Dream-Coder-v0-Base-7B.i1-Q4_K_M.gguf -p 'def hello():' --steps 32 --eps 0.001 --temp 0 --max-len 64`:

    def hello():
         
        return "Hello World!"

    print(hello())

llama-diffusion-cli on the same model/settings produces `def hello():\n    print("Hello, world!")`
then degenerates similarly. Both base-model outputs drift to repetition after the completion —
expected for a base (non-instruct) diffusion model; Instruct GGUF is available too.

### CPU reference speed (RX 7900 XTX host, 16 cores, release)
~24 s per 64-token forward (all weights dequantized on the fly, scalar inner loops).
This is a correctness reference only — GPU port is next.

## M2 — GPU port: CODE COMPLETE, verified as far as possible without free VRAM

### First GPU run result (user, 2026-12-15): NaN logits + ~60x too slow (1.57 s/forward @ 64 tok)
Root causes found by review:
1. **No memory barriers between dispatches** — MAD-Engine puts `r.barrier()` between every
   producer→consumer pair ("p.x32 must be complete when this is recorded (a barrier after its
   writer)"); this engine had none → inter-dispatch visibility undefined on radv → NaN.
   Fixed: every dispatch now goes through `Engine::dsp` (dispatch + barrier), record_mul barriers
   after pack and after gemm.
2. Slowness undiagnosed — added `DIF_ENG_DEBUG=1` mode: timed recording + copies of every layer-0
   stage, every layer's residual `xNN`, final norm and logits row to a BAR buffer; prints
   nan/inf/L2/max per stage and per-kernel GPU ms. Run it first after the barrier fix.

Host-side conversion fully verified (`cargo run -p engine --example tiles`): Q4_K tiles, Q6_K
(output.weight), emb f16 rows — all within f16 rounding (≤5e-4).

### What was verified without the GPU
- All kernels compile (glslang via gpu build.rs).
- f16-tile layout round-trip (`cargo run --release -p engine --example tiles -- models/...gguf`):
  worst rel err 4.8e-4 = pure f16 rounding, on q/k/gate/down shapes → tile addressing matches
  the `gemm_f16` formula exactly.
- Whole workspace builds (`cargo build --release`).
- Push-constant blocks re-checked against shader layouts (sizes, field order, ≤256 B, mult of 4).

### HOW TO RUN (after MAD-Engine exits and VRAM is free — needs ~16 GiB)
    ./run-gpu.sh
1. Parity: `DIF_PARITY=1 ... --max-len 64` → expect top ids {671, 715, 220, 871, 2303},
   logit_norm ≈ 2230 (CPU ref: norm 2231; HF fp32: 2228).
2. Generation: `--steps 32 --eps 0.001 --temp 0 --max-len 64` → coherent code + tok/s line.
3. Bench: red-black-tree prompt, `--max-len 512` → compare vs llama.cpp 71 tok/s @ 32 steps.
First run converts+uploads ~15.5 GiB of f16 weights (a couple of minutes).

### Known-good expectations
- CPU reference (verified vs HF): dif-run 'def hello():' 32 steps → `return "Hello World!"` + `print(hello())`.
- llama-diffusion-cli baseline: 71 tok/s @ 32 steps, 512 tok prompt.

### What was implemented
- 6 new kernels in `kernels/`: `rmsnorm`, `rope`, `attn_bidir` (bidirectional GQA, no mask/cache),
  `bias_add`, `axpy`, `embed_f16`.
- `crates/engine`: GGUF → f16 tiles (MAD-Engine gemm-A layout) via the same `quant::dequantize`
  as the CPU reference, upload (~15.5 GiB), whole 28-layer forward recorded once and replayed
  per denoising step; tokens in / logits out via mapped BAR buffers.
- `crates/dif-gpu`: CLI mirroring dif-run (same sampling, shifted logits, empty-step skip);
  `DIF_PARITY=1` prints top logits at the first masked position.
- VRAM precheck with a clear OutOfBudget message.

## Later
- M3: block/semi-autonomous decoding, approximate prefix K/V cache, release benches (target 150-400 tok/s)
- Optional: Basil-1B (safetensors→GGUF + looped blocks), ZAYA1.5-8B (MoE + draft head)
## 2026-12-15 (после diagnostic-прогона №2)
- NaN локализован: l0.v — 32704/32768 NaN (64 конечных), l2=152737. q/k чистые при том же
  входе/форме.Barrier'ы не помогли ни по NaN, ни по скорости (1573→1587 ms).
- Скорость: 13 GB весов / 1.57 s = 8.3 GB/s ≈ скорость чтения из GTT/system RAM → главная
  гипотеза: веса не резидентны в VRAM (TTM eviction) либо allocation уехал в GTT.
  run-gpu.sh теперь логирует пик VRAM/GTT (sysfs mem_info_vram_used / mem_info_gtt_used, 0.5 s).
- Исправлен warning named_arguments_used_positionally в debug_report (теперь все args именованные;
  max= больше не показывает счётчик NaN; добавлен процент NaN).
- Новая изоляция NaN (step 0 печатает дополнительно):
  * `l0.v_gemm` — v сразу после GEMM, ДО bias_add (gemm vs bias);
  * `l0.qbias/kbias/vbias` — bias'ы как они лежат в small-буфере VRAM;
  * `w0.v_f16/w0.k_f16` — первые 1024 f16 тайлов весов l0 v/k, прочитанные с GPU (кернел dump_f16)
    → проверка, что реально лежит в VRAM после upload.
  * хост-скан `scan_f16`: при загрузке печатает WARN, если в сконвертированных f16-весах есть
    NaN/Inf (ловит битый dequantize/source до GPU).
- Интерпретация step 0:
  * l0.v_gemm NaN → проблема в GEMM/весах v (смотри w0.v_f16 + WARN host);
  * l0.v_gemm чист, l0.v NaN → битый v_bias или bias_add;
  * w0.v_f16 NaN, но host-скан чист → битый upload/staging.

## 2026-12-15 (после diagnostic-прогона №3) — CORRENCE CORRECTED
- NaN НАЙДЕН И ИСПРАВЛЕН: в GGUF 29 тензоров лежат как **Q6_K**, а не Q4_K
  (у некоторых слоёв attn_v.weight + ffn_down.weight). Engine хардкодил Q4_K при декоде →
  мусор в scales → Inf/NaN в f16-весах. CPU reference использовал t.ty, поэтому был чист.
  Фикс: up_tiles берёт t.ty из файла. scan_f16 теперь должен молчать.
- Скорость: пик VRAM 18.6 GiB, GTT всего 1.6 GiB → веса РЕЗИДЕНТНЫ в VRAM, гипотеза GTT-eviction
  ОТВЕРГНУТА. 13 GB за ~1.05 s = ~13 GB/s при VRAM-резидентности → узкое место в самом gemm
  при n=64: wave_tile всегда даёт (1,1) (мелые тайлы), AHEAD=0 (нет prefetch k-шагов), kseg=0
  (нет K-сегментации для длинного K при малом числе токенов — logits GEMM особенно).
- Новый examples/gemmbench.rs: замер TMAC/s gemm_f16 на shape-наборе Dream-Coder ×
  конфигурации (TM,TN,WM,AHEAD,segs). Буферы <1.5 GiB — можно гонять даже при занятой карте.
  Запуск: cargo run --release -p engine --example gemmbench
  → выбрать лучшую конфигурацию и проставить в Engine::wave_tile/record_mul + spec AHEAD/kseg.
- grid в record_mul проверен: token_blocks уже делится на WAVES — корректен для WM=1.

## 2026-12-15 (прогон №4) — ВТОРОЙ БАГ НАЙДЕН: small_off
- Q6_K-фикс сработал: l0 все stage'и совпали с CPU до третьего знака (embed.x 2.780, xn 85.47,
  q 1628.8, k 4549.5, v 26.0, att 62.2, o_out 77.6, x00 86.86 — GPU≈CPU).
- Расхождение началось с x01 (GPU 446 vs CPU 114). Причина: `base = small_off.len()` в цикле
  загрузки small-буфера — это НОМЕР СЛОЯ, а не смещение; у слоя li все norm/bias'ы съезжали
  на li f32-элементов. Фикс: смещение = small_bytes.len()/4 (base убран).
- Добавлено: DIF_STAGE_STATS=1 в dif-run (l2 всех stage в формате GPU debug_report, n строк);
  GPU-снапшоты теперь тоже по n строкам; run-gpu.sh step 0b автоматически сравнивает CPU vs GPU
  и флагает строки с ratio вне 0.97–1.03.
- gemmbench: баг отчёта — gpu.run() при timed=false возвращает Ok(None), мой `??` превращал
  это в "skipped". Починено (.expect). Бенч ещё не прогнён пользователем.
- Ожидание следующего прогона: parity {671,715,220,871,2303} norm ~2230, осмысленная генерация.
  Скорость пока ~1-2 tok/s (ждём gemmbench → AHEAD/kseg/тайлы).

## 2026-12-15 (прогон №5) — CORRECTNESS DONE, скорость: структурный разрыв
- small_off-фикс подтверждён: GPU == CPU на всех stage до xn_final (x01 113.96/113.97 ...
  x27 3145.26/3145.50, xn_final 2248.18/2248.14). Математика GPU теперь корректна.
- run-gpu.sh step 0b: пофикшен awk (division by zero — экстрактор печатал "l2=X" целиком;
  теперь sub(/^l2=/) и guard NF>=3). Прогон дошёл до 0b и упал, parity/generation не запускались.
- gemmbench (n=64, TMAC/s, лучше всего): kv(512×3584) A4+segs4=3.6 (было 1.04); q/o(3584²)
  A4=11.0 (6.5); gate/up(18944×3584) A4=20.9 (15.2); down(3584×18944) A4=20.7 (7.0, 3x!);
  logits(152064×3584) A0=20.6 (A4 хуже). n=512: тайлы (2,2) для средних, A4 для 18944-ших,
  logits (1,1) A0=28.5.
- НО: сумма изолированных gemm ≈ 62 ms/forward, реальный forward ≈ 1050 ms — 17x структурный
  разрыв, конфигурация тайлов его не объяснит. Кандидаты: барьеры (676), переключение шейдеров/
  форм, либо реальные буферы (14 GiB в ~200 аллокациях, TLB/eviction).
- Новый examples/chainbench.rs: A=197 gemm+676 барьеров, B=то же без барьеров, C=197 одинаковых
  gemm+барьеры, D=676 барьеров без диспатчей. ~1.5 GiB, можно гонять при занятой карте.
  A≈B≈C≈60ms → проблема в реальных буферах; A>>B → барьеры; C>>60ms → диспатч-структура.
- Дальше по данным: перераспределить AHEAD/segs/тайлы в Engine (таблица по (m,k,np)), при
  необходимости — один большой буфер весов вместо ~200 аллокаций.

## 2026-12-15 (прогон №6) — M2 CORRECTNESS ПОЛНОСТЬЮ ГОТОВА
- Parity: logit_norm 2230.6, top ids {671, 871, 715, 220, 2303} — точное совпадение с CPU/HF.
- Генерация: `return "Hello World!"` + `print(hello())` — когерентный код, как CPU-ref.
- Все 37 stage-сравнений CPU vs GPU: ratio 1.000 ok.
- chainbench (малые буферы): A=24.2 ms, B=17.4, C=39.5, D=0.0 → структура диспатчей/барьеров
  НЕ причина (реальный forward 1082 ms — в 45x медленнее той же последовательности на малых
  буферах). Остались два кандидата: (E) размер/число аллокаций (~200 шт, 14.2 GiB),
  (G) 479 малых кернелов (pack16/rmsnorm/bias/rope/attn/axpy/swiglu/embed).
- chainbench расширен: E20/E200 (та же цепь по 20/200 буферам весов ~1.4/13.6 GiB) и G (точная
  по-слоевая последовательность движка на малых буферах, ~680 диспатчей). Запуск:
  cargo run --release -p engine --example chainbench
- Генерация пока 1.8 tok/s @ 64 tok, 1.3 @ 512 — ждём E/G, потом чиним Cause, потом
  конфигурации AHEAD/segs из gemmbench (down 3x, kv 3.5x, q/o 1.7x).

## 2026-12-15 (прогон №7) — СКОРОСТЬ: бутылочное горлышко найдено (CPU-sampling, не GPU!)
- chainbench финал: A=23.8, B=17.4, C=39.4, D=0.0, G=30.3 (вся смесь кернелов движка!),
  E20=24.9, E100=25.0 ms (12.6 GiB в 100 аллокациях — БЫСТРО).
  Вывод: GPU-последовательность, малые кернелы и большие аллокации — все быстры.
- Настоящая причина "1082 ms/forward": в dif-gpu таймер ms мерял forward ВМЕСТЕ с CPU
  семплингом всех mask-позиций (ms.push после цикла семплинга). n=64 → 61 позиция,
  n=512 → 491 позиция: 61×~17ms≈1.08s, 491×~24ms≈12s — точь-в-точь оба числа.
  На позицию: чтение 0.6MB логоитов из BAR + max/exp/normalize по 152064 + argmax.
- Фиксы: ms.push сразу после forward; добавлен gpu.clock() (HostClock.wait_s = GPU fence-wait);
  новый режим DIF_TIME=1 (5 последовательных forward, wall vs gpu wait); статистика печатает
  "forward wall X ms (gpu Y ms) | sampling ~Z ms".
- Ожидание: gpu ~30-60ms @ n=64 → реальные ~15-30 tok/s уже сейчас; дальше оптимизируем
  семплинг (bulk-чтение строк логоитов, дешёвый argmax-путь при temp=0) и внедряем
  GEMM-конфигурации (AHEAD/segs/тайлы) для n=512.

## Sampling speed fixes (post-M2)
- Diagnosis: GPU forward itself is fast (42-57ms wall@n=64, 570ms@n=512, HostClock wait≈wall).
  The slowness was CPU sampling: ~1017ms/step@64, ~11848ms/step@512 (61/491 masked pos × ~17-24ms
  each = logits rows read from uncached BAR window at ~50MB/s + 152064-elem copy+exp per position).
- Fix 1: engine logits buffer Heap::Bar → Heap::Host (GTT, cached CPU reads; GPU writes 39-311MB
  into GTT, small extra cost).
- Fix 2: dif-gpu generation loop — temp<=0 (default greedy) now takes a fast path: direct argmax
  over the logits row, conf = raw logit as monotone proxy. Skips softmax_topk's full-vocab copy+exp.
  Fill order may differ from CPU ref's prob-based order; top-1 token per position is identical.
  Full softmax/top-p path kept for temp>0.
- Build clean, no warnings.
- Expected: sampling ~5ms/step@64 → ~15-16 tok/s; ~25ms@512 → ~25 tok/s (forward-bound).
- Next: GEMM config table from gemmbench (AHEAD=4 for gate/up+down+q/o+kv @64, segs=4 kv@64,
  (2,2) tiles @512, logits keep A0) → ~1.5-3x on gemm portion; then M3 (block decoding/KV cache).

## Sampling fixes — VERIFIED, huge win
- ./run-gpu.sh @64: 45.1 tok/s (was 1.8), sampling 1017→1.9ms/step, forward 40.3ms (was 57.8 — GTT
  logits even cut BAR-write cost). @512: 26.4 tok/s (was 1.2), sampling 11848→15.2ms, forward 567ms.
- Generation text differs slightly from CPU ref (conf=logit proxy changes fill order) — top-1 per
  position identical, parity test still exact ({671,871,715,220,2303}, norm 2230.6). All 37 stages ok.

## GEMM config table (from gemmbench) — implemented, pending GPU verification
- New kernels/reduce_seg.comp: sums K-segment partials (dst[i] = sum_s src[s*stride+i]).
- Engine::gemm_plan(rows,k,np) replaces wave_tile; per-shape tuned plans:
  * kv (512×3584): (1,1) A4; segs=4 at np<=128 (partials in red scratch + reduce_seg)
  * logits (152064×3584): (1,1) A0 (prefetch hurts)
  * q/o (3584×3584): (1,1) A4 at np<=128; (2,2) A0 at np>=512
  * gate/up/down: (1,1) A4 at np<=128; (2,2) A4 at np>=512
- record_mul: grid from plan (gx=ceil(np/(16·tn·WN)), gy=ceil(m/(16·tm·wm)), z=segs), kseg/c_seg
  wired; segs>1 → gemm into red, reduce_seg into C. Engine field gemms keyed (tm,tn,wm,ahead).
- Expected: n=64 gemm time ~-40-50% (down 6.96→~20.7 TMAC/s is the biggest), forward ~40→~25ms;
  n=512 forward 567→~350-400ms hopefully. VERIFY: run-gpu.sh (parity + stages must stay ratio 1.000).

## GEMM table results: @64 big win, @512 zero change — investigating
- run-gpu.sh: @64 65.5 tok/s (forward 40.3→27.1ms; 14.2GiB weights / 27ms ≈ 530GB/s — now
  weight-bandwidth-bound). @512 UNCHANGED 574ms (567→574, noise) despite all configs changing →
  np=512 time is dominated by something GEMM-config-independent. attn_bidir inspected: only ~512
  serial iters/workgroup, unlikely quadratic culprit.
- Added Engine::forward_phases (embed / layer00..27 / final as separate Commands, HostClock per
  phase — no timestamps, no 90ms overhead). New dif-gpu mode DIF_TIME_PHASES=1 prints
  embed / layer avg+first+last / final+logits / sum. emit() refactored into emit_embed/layer/final.
- NEXT: user runs DIF_TIME_PHASES=1 at max-len 64 and 512 → find the 574ms.

## Phase timings @512: layers dominate (19.25ms each = 6.2 TMAC/s vs 30-40 bench)
- DIF_TIME_PHASES: @64 layer avg 0.92ms (bandwidth-bound, fine); @512 layer avg 19.25ms,
  final+logits 25.2ms, sum 564ms. Layers = 95% of @512.
- Split emit_layer into emit_attn_block/emit_ffn_block; forward_phases now reports attn/ffn
  separately. Next: user runs DIF_TIME_PHASES=1 @512 to see attn vs ffn split.

## attn_bidir rewrite (the @512 bottleneck)
- Phases @512: attn block 15.86ms/layer vs ffn 3.17ms (= gemmbench speed, GEMMs fine).
  Culprit: old attn_bidir score loop = 512-long dependent FMA chain per thread (thread-per-key,
  serial head_dim loop) → ~1.88G FMA/layer at 0.2% of peak.
- New kernels/attn_bidir.comp: one key per warp — lane-parallel dot (32 lanes × 4 chunks,
  subgroupAdd), q preloaded to registers; context 4-way unrolled. head_dim==128 assumed.
- Expect @512: forward 564→~150ms if attn drops to <1ms/layer → ~90 tok/s. Also note final+logits
  = 25ms (11 TMAC/s vs 28.5 bench) — second target after attn.

## attn rewrite verified + GPU argmax (logits stay in VRAM)
- New attn_bidir: 15.86→2.76ms/layer @512 (5.7x). Sum 558→190ms. (Gotcha found: build.rs only
  tracked kernels/ dir mtime — in-place file edits didn't trigger recompile; fixed with
  per-.comp rerun-if-changed.)
- Remaining @512: final+logits 24.7ms (GTT write of 311MB logits + gemm).
- New kernels/argmax_rows.comp: per-row (max, argmax) over logits in VRAM → 4KB to BAR.
- Engine: logits buffer → Heap::Device; new Engine::argmax() (runs pre-recorded argmax cmds,
  reads [n_pad][2] results); Engine::logits(pos) now returns Vec<f32> via staged download
  (slow path: temp>0 sampling + parity only).
- dif-gpu greedy: one eng.argmax() per step, cands from (conf=logit, idx) — no CPU row reads.
- Expect: @512 ~180ms/step → ~85 tok/s; @64 ~25ms → ~70 tok/s. VERIFY run-gpu.sh (stages/parity).

## attn NaN bug (my mistake in the rewrite) — FIXED
- run-gpu after argmax change: 76.8 tok/s @64 (fwd 24.6ms), 86.7 tok/s @512 (fwd 176.3ms,
  sampling 0.2-0.8ms!) BUT l0.att 96.6% NaN → parity/generation broken.
- Root cause: new attn tracked rowmax over UNSCALED scores while exp uses probs=s*scale
  → all exp() underflow → sum=0 → inv=inf → 0*inf=NaN. (Timing runs don't check values,
  so it went unnoticed until run-gpu.)
- Fix: scale before max: `s = subgroupAdd(s) * p.scale; probs[j] = s; rowmax = max(rowmax, s);`
- Speed targets already proven: 86.7 tok/s @512 > llama.cpp baseline 71. Re-verify correctness.

## M2+ COMPLETE — verified fast AND correct
- run-gpu.sh final: ALL 37 stages ratio 1.000; parity exact (norm 2229.4, top {671,871,715,220,2303});
  generation coherent.
- **@64: 74.1 tok/s** (forward 25.5ms, sampling 0.2ms) — weight-bandwidth-bound (14.2GiB f16 @ ~560GB/s).
- **@512: 81.6 tok/s** (forward 187ms: ffn 88 + attn 77 + final/logits ~10, sampling 0.8ms).
- vs llama.cpp diffusion baseline 71 tok/s @512: **1.15x** there, and the bench shape grows
  (attention is O(n^2), GEMMs linear — longer contexts favor us more).
- Journey this session: 1.8 → 45 → 65 → 74/82 tok/s via: GTT logits, greedy argmax fast path,
  GEMM config table (AHEAD/segs/tiles), attn_bidir rewrite (warp-per-key), GPU per-row argmax
  (logits never leave VRAM).
- Remaining bottlenecks: @64 = f16 weight bandwidth (native Q4_K GEMM would ~3x — MAD has
  gemm_exp_q4_k to adapt); @512 = GEMM compute at 30-40 TMAC/s (kernel-level work) + attn 2.76ms/layer.
- Next options: (a) native Q4_K weights on GPU, (b) attn/GEMM micro-tuning, (c) M3 block decoding.

## Q4_K in-kernel GEMM — implemented, pending GPU verification
Queue decision: (1) attn vec2 tweak, (2) Q4_K, (3) attn deeper tune, (4) M3.
- attn_bidir: scores now do TWO keys per subgroupAdd(vec2) (halves shuffle latency; second key
  clamped for odd n, duplicate store harmless).
- New kernels/gemm_q4_k.comp: raw Q4_K GGUF bytes in VRAM, workgroup decodes its 16-row × 256-col
  block into shared f16 (MAD's w16_q4_k.glsl + wbuf/kquant inc files), waves multiply via coopmat
  (WM=TM=1, TN spec const: 1 for np<=128, 2 above; no segs/AHEAD). Idle waves (past last token
  tile) still hit barriers — decode+store uniform, products guarded by `live`.
- Engine: Weight enum {F16(tiles), Q4K(raw addr, row_bytes)}; up_w() sends Q4_K tensors as raw
  bytes (assert size == rows*k/256*144), everything else (Q6_K etc.) stays f16 tiles. record_mul
  branches; out_w/embed stay f16. Debug w0 dumps skip Q4 tensors.
- VRAM should drop ~14.2→~8GiB; @64 forward 25.5ms is weight-BW-bound so expect ~15-18ms →
  ~100 tok/s. @512 compute-bound — may be flat or slightly slower (decode overhead).
- VERIFY: run-gpu.sh — stages/parity must stay ok (decode is f32→f16, same as CPU path).

## Q4_K speed fix — w2 workgroup mapping + Q4 restricted to short seqs
- Diagnosis of 30.0ms @64 Q4 forward: at np=64 the TN=1 gemm_q4_k leaves waves 4-7 with
  n0 >= N; they can't early-return (barriers) so they idle-spin holding wave slots —
  effective occupancy halved. @512 Q4 is pure decode-ALU overhead (compute-bound).
- New kernels/gemm_q4_k_w2.comp: workgroup = 32 rows × 64 tokens; wave w owns rows
  [w/4·16,+16) × tokens [w%4·16,+16) — ALL 8 waves live at np=64. Each thread decodes two
  raw row-streams (rows r and r+16 of the 32-row tile) into a 16KiB shared [kstep][row][16]
  tile; same WAHEAD fetch-after-barrier pattern.
- Engine: `k_q4_w2: Option<Kernel>` precreated only when n_pad <= 64; record_mul dispatches
  it (grid [ceil(np/64), m/32]) ahead of the TN1/TN2 fallback.
- `use_q4 = n_pad <= 128` in Engine::new: at np > 128 up_w converts Q4_K to f16 tiles like
  before — the proven 187ms f16 path stays for @512, and raw Q4 bytes don't waste VRAM.
- Expect: @64 Q4 forward 30 → ~17-20ms (~100-110 tok/s); @512 back to f16 (~81 tok/s).
  If @64 Q4 still loses to the 25.5ms f16 baseline, fall back to f16 by default.
- BUGFIX (hang): w2 decoded raw rows from `m0` (wave-half offset) instead of workgroup base
  `mb` — each wave read 32 rows shifted by its half: lds races within a workgroup + OOB past
  the last row block (GPU hang, no page-fault kill). Fixed: fetches use `mb + r`.

## Q4 rollback: f16 default again; Q4 opt-in via DIF_Q4 for later debugging
Run #14 (w2 first attempt): HANG — decode used wave-half offset `m0` as the raw-row base
instead of workgroup base `mb`: every wave read 32 rows shifted by its half → lds races +
OOB past the last row block. Fixed (fetches use `mb + r`), but run #15 then gave WRONG
results (l0.gate ratio 0.086, l0.q 0.889 on clean input; error grows with row-block count;
gate vs up — identical shape — differ 0.086 vs 0.652 ⇒ data/concurrency-dependent, i.e.
driver/compiler-level, not index math) AND slower (33.6ms vs TN=1's 30.0 vs f16's 25.5).
- Index math re-verified 4x against MAD's proven gemm_exp pattern (wave-dependent
  coopMatLoad offset from shared `(ks*64+16*it)*16` is exactly MAD's; w16_fetch/w16_from
  consistent for any g0; lds coverage exact; C tiles disjoint). Bug is below our level.
- Perf insight: the whole Q4 kernel family is ~20% SLOWER than f16 tiles despite 3.5x less
  traffic — it lacks gemm_f16's AHEAD B-tile prefetch (synchronous B loads cost 240-470ns
  per wave per MAD's F24 captures) and decodes in 256-col blocks with 2 barriers each.
  To beat f16 the Q4 GEMM needs a MAD-style redesign: 64-row workgroups, AHEAD B prefetch,
  WAHEAD — port of inc/gemm_exp.glsl to the dense case. Deferred.
- Engine now: default f16 everywhere (verified 74.1/81.6 state restored). DIF_Q4=1 →
  TN=1 Q4 (correct, slow), DIF_Q4=2 → w2 (buggy, debugging aid). use_q4 also gates upload.
- @512 in run #15 already back on f16: 80.6 tok/s ✓ (confirms the use_q4 gating works).

## Attn rewrite (8 queries/workgroup) + DIF_FILL knob — pending GPU verification
- Diagnosis @512: attn was 2.76ms/layer = 77ms of 187ms. Old kernel read K+V rows per
  (query, head): 512×28×512×512B×2 = 7.5GB/layer of L2 traffic ⇒ ~2.7TB/s implied — it was
  100% K/V re-read bound (compute only ~1.4 TFLOP/s, 2% of peak).
- New attn_bidir: workgroup = (8 queries, head), 256 threads. Each K row read once per
  workgroup feeds 8 query dots (two subgroupAdd(vec4) reductions per key); probs query-major
  [8][512] in shared (16KB); softmax warp-per-query (sum/inv in registers); context: thread
  (col, half) owns 4 queries' column, every V load feeds 4 FMAs, 2-way unrolled. K+V traffic
  drops 8x ⇒ expect ~0.5-0.7ms/layer ⇒ @512 forward ~130ms ⇒ ~115-125 tok/s.
  GLSL gotcha: `half` is reserved — renamed `hlf`.
- Engine: attn grid [n, nh] → [ceil(n/8), nh].
- DIF_FILL=B (dif-gpu): count = max(transfer_count, min(B, remaining)) — fewer forwards,
  quality trade-off, filled highest-confidence-first. run-gpu.sh gains steps 2b/3b (B=4).
- VERIFY: stages/parity must stay ok (same math, scale-before-exp preserved); watch
  generation quality at 2b/3b vs 2/3.

## Attn 8-queries rewrite VERIFIED + DIF_FILL — new bests
Run #17: all stages 1.000, parity exact (norm 2231.4, top {671,871,715,220,2303}).
- **@64: 75.3 tok/s** (25.1ms) — unchanged, attn not dominant there.
- **@64 + DIF_FILL=4: 144.7 tok/s** (16 forwards, 26.1ms each) — coherent output.
- **@512: 102.8 tok/s** (148.5ms, was 191.7) — attn rewrite saved ~43ms (77 → ~34ms,
  i.e. 2.76 → ~1.2ms/layer; K/V re-read bound confirmed, 8x less traffic).
- 3b (DIF_FILL=4 @512): no change — schedule already transfers ~15 tok/forward at 491
  remaining; the fill floor never binds. vs llama.cpp baseline 71: **1.45x @512, 2x @64+fill**.
- attn_bidir per-kernel debug time dropped 1325 → 1089 (unreliable metric, but direction right).

## MAD-style dense Q4 GEMM (gemm_dense_q4_k) — ported, pending GPU verification
Port of MAD's inc/gemm_exp.glsl (MoE indirection stripped) to the dense case:
- Workgroup = 64-row tile; thread L decodes row L/4, k-groups (L%4)*4..+4 (g0 multiple of 4,
  MAD's WAHEAD requirement) into 32KiB shared [k-step][row][16] f16 — each weight decoded
  exactly once per forward.
- Wave w owns row tile w%4 × token tiles (w/4)+2i → nacc = 2 (NPT=4, np=64) or 4 (NPT=8,
  np=128); ALL waves live, no idle-spin.
- AHEAD=2 B-tile prefetch into coopmat registers (the thing gemm_q4_k lacked — synchronous
  B loads cost 240-470ns/wave/tile per MAD F24); WAHEAD raw-word fetch after the barrier.
- Spec constants [NPT, AHEAD] baked at creation; engine creates it only for DIF_Q4=2 &&
  np <= 128 (longer seqs stay f16 — compute-bound). DIF_Q4=1 keeps the old TN=1 path.
- record_mul Q4 branch: dense first (grid [1, m/64]), TN=1 fallback. DenseArgs push consts.
- run-gpu.sh: 0c = stage-l2 comparison with DIF_Q4=2 (correctness of the decode path),
  2c = generation @64 with DIF_Q4=2 + DIF_FILL=4 (speed).
- Expectations: 0c all ok; 2c forward < 25.1ms → >144.7 tok/s (weight bytes 4.2GB; if it
  lands ≥25ms the Q4-via-coopmat approach is compute-capped and we stop here for good).

## Dense Q4 VERIFIED correct but SLOWER — Q4 direction closed
Run #19: 0c (DIF_Q4=2) all stages 1.000 — the MAD-style decode + AHEAD + WAHEAD port is
CORRECT. But 2c: 33.6ms forward @64 vs f16's 25.2ms (112.6 vs 143.8 tok/s with fill=4).
Both all-waves-live Q4 variants (w2, dense) land at exactly 33.6ms — the bottleneck is the
decode+LDS+coopmat pipeline itself, not weight bandwidth (4.2GB would be ~7.6ms at peak).
VERDICT: in-kernel Q4_K decode cannot beat pre-decoded f16 tiles for this shape (64-token
batch, dense GEMMs) on radv/gfx1100. Q4 closed; f16 tiles are the right representation.
Code stays behind DIF_Q4 (1=TN1, 2=dense) for reference; default f16 unaffected.

## STATE OF THE UNION (all verified correct: stages 1.000, parity exact)
- @64:  74.9 tok/s (25.2ms fwd) | DIF_FILL=4: 143.8 tok/s (16 fwd, 26.3ms)
- @512: 102.8 tok/s (148.5ms fwd) — fill floor doesn't bind (schedule ~15 tok/fwd)
- vs llama.cpp diffusion baseline 71 tok/s @512: 1.45x, and 2x @64 with fill.
- @512 budget: ~90ms ffn GEMMs (already ~65 TFLOP/s = 53% of f16 peak) + ~40ms attn
  blocks (attn kernel ~0.6ms/layer, 4 GEMMs ~0.5ms/layer) + ~20ms final/logits.
- Remaining levers: (A) schedule/quality experiments (DIF_FILL=8 @64, --steps 16-24 @512),
  (B) attn @512 deeper (16 q/workgroup or f16 K/V — ~8-15ms), (C) GEMM config sweep @512
  via gemmbench (65 → 75+ TFLOP/s — ~20ms), (D) masked-rows-only logits GEMM (~4ms).

## Direction A (schedule experiments, user-run) — recorded
- DIF_FILL=8 @64: 274.2 tok/s (8 forwards) BUT quality broken (#-garbage) — fill=4 is the
  safe optimum for @64.
- --steps 16 @512: 204.4 tok/s (16 forwards) — quality ≈ baseline (both degenerate on this
  prompt). Real trade-off knob for users who want speed over coherence.
- Best sustainable combo so far: @64 fill=4 → 143.8; @512 steps=16 → 204.4 (quality permitting).
- TODO.md created with plans B (GEMM config sweep @512 — gemmbench ready to run), C (attn
  deeper), D (masked-rows-only logits) + gotchas list for restarts.

## GEMM plan update from gemmbench run #20 — pending full verification
Bench winners adopted in Engine::gemm_plan:
- q/o @64: (1,1) AHEAD=0 segs=4 — 8.61 vs 6.91 TMAC/s (was A4 segs1) [+25%]
- q/o @512: (2,2) AHEAD=4 — 33.67 vs 19.26 (was A0!) [+75%] → ~8ms saved @512
- gate/up @512: (4,4) AHEAD=4 — 36.10 vs 34.06 (was (2,2)A4) [+6%] → ~3ms saved
- unchanged (already optimal): kv both np (A4, segs4@64), down (2,2)A4@512, logits (1,1)A0.
Expect: @512 148.5 → ~137ms (~112 tok/s); @64 25.2 → ~24ms (~78 tok/s). VERIFY with full run-gpu.sh.

## Run #21 (run-gpu.sh после adoption gemmbench plan B)
- @512: 107.7 tok/s (141.7ms fwd) — ЦЕЛЬ B ПОДТВЕРЖДЕНА (148.5→141.7ms). Stages 1.000, parity точный.
  3b (fill=4 @512): 107.3 — floor не биндит, как и ожидалось.
- @64: 73.2 tok/s (25.8ms) — РЕГРЕССИЯ с 74.9. Виновник: q/o (1,1) A0 segs4, взятый по gemmbench
  (8.61 vs 6.91 TMAC/s). В живом движке segs4 удваивает число GEMM-диспатчей (reduce_seg
  56→112/forward) и это съедает выигрыш. УРОК: gemmbench не моделирует reduce overhead.
- ДЕЙСТВИЕ: q/o откачены к (1,1) A4 segs1 на всех np (ветка rows==h&&k==h в gemm_plan).
  @512-улучшения (q/o A4, gate/up (4,4)) сохранены — они без segs.
- 2c (DIF_Q4=2 fill=4): 112.6 tok/s — Q4 по-прежнему медленнее f16 (140.7), направление закрыто.
- Реализован план C (f16 K/V): rope пишет k16-твин, bias_add пишет v16-твин (флаг f16out),
  attn_bidir читает k/v как F16Buf с float() в dot. chainbench синхронизирован (+ починен
  его устаревший attn grid). Ожидание: @64 ~74.9 (откат), @512 ~112-115.

## Run #22 (откат q/o + план C: f16 K/V) — VERIFIED
- @64: 74.8 tok/s (25.2ms) — откат segs4 подтверждён, регрессия закрыта. fill=4: 144.3.
- @512: 107.4 tok/s (142.0ms) — БЕЗ ИЗМЕНЕНИЙ (141.7→142.0 = шум). Вывод: после 8-query rewrite
  attn-кернел больше НЕ bandwidth-bound; f16 K/V (трафик 0.9→0.45GB/layer) ускорения не дал.
  Идеи C-2 (16 query/workgroup) и C-3 (chunked LDS) тоже закрыты как бесперспективные.
- Точность f16 K/V ок: stages 0.996-1.003 (drift накапливается через слои, но в пределах),
  parity top-ids точные, логика генерации идентична. План C остаётся в коде ( трафик вдвое
  меньше, стоимость ~0), но как оптимизация — NEUTRAL.
- Итог: B+C закрыты. @64 74.8 / @64+fill4 144.3 / @512 107.4. Следующий lever — D (logits
  только mask-строки) и, крупнее всего, ffn GEMM (~90ms из 142 @512, уже 53% f16-пика).

## План D реализован (logits только mask-строки), ждёт прогона
- pack16: поле idx (U32Buf) — gather-упаковка token t из строки idx[t].
- Engine: log_idx (BAR), record_mul_gather, bucketed recordings (64..np-1 шаг 64) в cmds_mask,
  forward_masked(tokens, srcs). Greedy в dif-gpu: srcs = mask_pos.map(|p| (p.max(1)-1));
  am[ci] <-> mask_pos[ci]; temp>0 path не тронут.
- Бит-идентичность: тайлы GEMM на compact-строке те же, что и в full → выбор токена не меняется.
- Ожидание: @512 ~136ms (110-113 tok/s), @64 без изменений.

## Run #23 (план D v1) — СКОРОСТЬ ЕСТЬ, КАЧЕСТВО СЛОМАНО → баг найден и исправлен
- @512: 138.8ms (109.9 tok/s) — компактный logits GEMM дал ~3ms. Но Вывод изменён (#-мусор @64).
- Баг: при бакете == n_pad (всегда @64; @512 ранние шаги) forward_masked использует ПОЛНЫЙ
  forward, где argmax-строки = исходные позиции, а dif-gpu читал am[ci] (компактный индекс).
  Stages/parity были зелёные — они ходят через full-путь, баг только в индексации сэмплера.
- Фикс: compact = round64(srcs.len()) < n_pad; am[ci] только при compact, иначе am[src].
  Ожидание: @64 текст вернулся к "Hello, World!" (~74.8), @512 ~138-139ms с прежним выводом.

## Run #24 (фикс индексации плана D) — ВСЁ ЗЕЛЁНОЕ, B/C/D ЗАКРЫТЫ
- @64: 74.9 tok/s, вывод "Hello, World!" восстановлен дословно. 2b (fill=4): 145.2.
- @512: 137.4ms → 111.1 tok/s (32 steps), вывод дословно прежний ("The tutorial should...").
- Stages 0.996-1.003, parity точный, 0c (Q4 dense) корректен.
- ИТОГ ПРОТИВ БАЗЫ: @512 102.8→111.1 (+8%) за B (GEMM-конфиги) + C (f16 K/V, neutral по
  скорости) + D (компактные logits). vs llama.cpp 71 tok/s: 1.56x @512, 2.05x @64+fill4.
- @512 бюджет (~137ms): ffn GEMM ~90ms (53% f16-пика — потолок coopmat на radv для этих
  форм), attn-блоки ~35ms, final ~10ms. Все easy-lever'ы выбраны.
- Возможные дальнейшие (тяжёлые) направления: (1) ffn GEMM — единственный крупный остаток,
  но 53% пика уже близко к практическому потолку; (2) документировать DIF_FILL/--steps как
  speed-опции (trade-off качества, решение пользователя); (3) спекулятивное декодирование —
  не применимо к diffusion-итерациям.

## Long context: attn_bidir → tiled online softmax (napisano, ЖДЁТ прогона на GPU)
- Задача: Goose упрёлся в "prompt must tokenize to 1..512". Лимит был НЕ в модели
  (max_position_embeddings = 32768), а в attn_bidir: `shared float probs[8*512]` (16KB LDS)
  + assert в Engine::new.
- Сделано: attn_bidir.comp переписан на tiled online softmax (flash-style): LDS держит только
  тайл из 496 ключей (8×496×4 + 384 B = 16256 B ≤ 16KB — влезает в минимальный
  maxComputeSharedMemorySize любого Vulkan-устройства), O-аккумуляторы и bежущий max/sum —
  в регистрах/LDS[8]. Математика та же (точность ~fp reassociation). Интерфейс (push consts,
  grid [ceil(n/8), nh]) НЕ изменён — chainbench/движок не тронуты. assert в Engine::new
  поднят до 32768 (санитарный). glslang + cargo check зелёные.
- НЕ ПРОГОНЯЛОСЬ на GPU (VRAM занята). VERIFY по грабле-листе: полный ./run-gpu.sh —
  stages 1.000 / parity точный / вывод дословно прежний, затем @64 и @512 тайминги
  (ожидаемо ~как раньше: та же работа + 4 барьера на тайл).
- Грабли нового кернела: тайл 496 (не 512 — иначе LDS > 16KB); scale ДО exp (как раньше);
  первый тайл corr = exp(-3.4e38 - newm) = 0; stale-записи в probs ≥ nt nunca не читаются.
- Честная скорость на длинном контексте: движок пишет ОДИН forward ровно на n=max_len и
  dif-server паддит каждый запрос до n. @2048 forward ≈ 700-800ms (ffn ~360 линейно,
  attn-кернел ~270 квадратично) → realistically ~25-50 tok/s, НЕ 117. 117+ tok/s при
  2K+ промпте требует M3 (prefix K/V cache + block decoding) — единственный большой рычаг.

## M3-v1: block decode + prefix K/V cache — РЕАЛИЗОВАНО (код), ЖДЁТ прогона на GPU
Цель: 2K+ промпты (Goose) без full-size forward'а на каждый шаг диффузии.
### Что сделано
- **attn_bidir**: new push const `nq` (pad1 заменён) — queries rows [0,nq) q/o, keys rows [0,n)
  k/v. Full forward: nq==n (поведение прежнее). Block: nq=b, n=весь кэш. Interface остальных
  кернелов не тронут; chainbench синхронизирован.
- **Engine**: k16/v16-скретч заменён персистентным K/V-кэшем `kvc` [n_layers][2][n_pad][kv] f16
  (~29MB @512, ~235MB @4096). Полный forward теперь пишет K/V сразу в кэш (prefill).
  `record_mul_at` — обобщение record_mul по числу токов (блочный путь). `emit_block(lo, b)`:
  embed→x[lo..lo+b), per-layer rms/qkv/bias/rope(absolute pos через offset cos_sin)/attn
  (queries=блок, keys=весь кэш)/o/axpy/ffn — всё только по строкам блока, residual x полный.
  DIF_BLOCK=B: записи block-forward'ов на каждый lo + блочный argmax; GEMM-пайплайны и red
  буфер покрывают ПЛАН И БЛОКА TOO (иначе OOB при b<=128 — поймано на review).
- **dif-gpu `--blocks B`** и **dif-server `--blocks B`**: prefill (1 полный forward) → блоки
  [lo,lo+b) по schedule transfer_count внутри каждого блока; greedy-only (temp>0 → 400).
  j==0-кандидат блока использует logits row lo-1 ВНЕШНЕГО источника: для первого блока —
  prefill-logits (качается сразу), для остальных — row b-1 последнего forward'а прошлого
  блока (position lo+b-1, его финальное committed-состояние). При переносе блока кэш K/V
  следующего блока уже содержит свежие K/V предыдущего — лучше, чем freeze.
- Approximation (задокументировано): prompt K/V заморожены в состоянии prefill (все маски);
  скрытые состояния prompt-токенов не обновляются по мере commit'ов. Это цена кэша.
- assert: max-len % 64 == 0 и % block_b == 0; DIF_Q4 + blocks несовместимы (use_q4 gated).
### VERIFY (пользователь, когда VRAM свободна)
1. Полный ./run-gpu.sh — stages/parity/выводы 0-3b ДОЛЖНЫ быть дословно прежними
   (attn nq-изменение нейтрально для full-пути; kvc вместо k16/v16 — та же математика).
2. 3c/3d (новые): --max-len 2048 --blocks 512, steps 32/16 — скорость + ОСМЫСЛЕННОСТЬ вывода.
3. Сравнение quality block vs full на одном промпте (full @2048 медленный, но это эталон).
### Ожидаемая скорость @2048/blocks512
block-forward ≈ GEMM@512 (~120ms) + attn 512q×2048k (~70ms) + logits ~15ms ≈ 200-250ms;
~15 токенов/forward → ~60-75 tok/s при steps=32, ~120-150 при steps=16 + prefill амортизирован.
Цель 117+ достижима при steps=16/DIF_FILL. Точные числа — после прогона.

## Run #25 (tiled attn + M3 block decode впервые на GPU) — NaN, 2 бага найдены и исправлены
- СКОРОСТЬ подтверждена: @64 77.5 / @64+fill4 148.7 / @512 117.8 tok/s (база не просела);
  BLOCK @2048: 203.5ms/forward → 76.8 tok/s (steps=32), 149.2 tok/s (steps=16). Цель по
  скорости достигнута, но вывод мусор — весь из-за NaN в attn.
- Баг 1: фаза B читала tmax.transpose'ом (t*8+w вместо w*8+t) → неверный running max →
  exp overflow/underflow → lsum=0/inf → inv=inf → NaN/inf в l0.att (8.9% NaN, 3062 inf).
  Лив-цепочка была чиста (l0.q/k/v ratio 1.000) — локализовало сразу.
- Баг 2: sed-пропуск в фазе D — смещения queries 2/3 остались 1024u/1536u вместо 992u/1488u
  (OOB-чтение LDS до 4015 > 3967 при hlf=1). Исправлены оба; glslang ок.
- ЖДЁТ: повторный полный ./run-gpu.sh (stages/parity/выводы должны восстановиться дословно;
  затем 3c/3d — блочный режим впервые с валидным prefill).

## Run #26 (после фикса tmax + офсетов фазы D) — ВСЁ ЗЕЛЁНОЕ, M3-v1 ВЕРИФИЦИРОВАН
- Stages: все 0.996-1.003 (тот же допуск, что у run #24 с f16 K/V — онлайн-softmax меняет
  порядок суммирования exp). Parity: top-ids {671,871,715,220,2303} — набор эталонный,
  norm 2220.75 (~-0.4% от 2229 — реассоциация, ок).
- Выводы дословно как run #24: "Hello, World!" @64; "The tutorial should include..." @512
  (вырождение в повторы — поведение БАЗОВОЙ модели на этом промпте, было и до M3).
- СКОРОСТЬ: @64 75.2 (25.1ms) | fill4 145.2 | @512 112.6 (135.4ms) |
  BLOCK @2048 steps=32: 73.7 tok/s (212ms/fwd) | steps=16: 143.2 tok/s (217ms/fwd).
  Цель «117+ tok/s на 2K+» ДОСТИГНУТА (steps=16). Пик VRAM 18.6 GiB.
- Качество блока @2048: первая фраза связная («The tutorial should include the the
  following topics:»), потом запятые — НО промпт тут 21 токен: замороженный prompt K/V
  почти не задействован, вырождение = базовая модель (в full-пути то же). ХОЛОДНУЮ
  аппроксимацию (длинный промпт + генерация) прогон НЕ проверял — следующий стенд.
- УРОК (записать в грабли): sed-правки по всему файлу кернела дали ДВА бага (транспозиция
  tmax, пропущенные офсеты 1024/1536) — после любой массовой правки кернела читать файл
  ЦЕЛИКОМ, не по rg-выборке.
- Грабли блочного режима для Goose: dif-server --blocks требует temp<=0 (иначе 400) —
  если провайдер шлёт temperature, выставлять 0; для чата пробовать Instruct GGUF
  (models/Dream-Coder-v0-Instruct-7B.i1-Q4_K_M.gguf) — база вырождается в повторы.

## Run #28 (2026-12-16): @4096 device-lost SOLVED — external VRAM overcommit, engine innocent
- Isolation run `DIF_TIME=1 dif-gpu --max-len 4096 --blocks 512`: **forward 0 (full 4096-token
  prefill) COMPLETED** (2046 ms wall, fence signaled) — crash hit the *second* forward, replaying
  the identical recording. A deterministic compute bug cannot do that; resource-state dependence can.
- Meanwhile the box's other resident LLM (qwen4 backend) was loading ~25 GB of weights onto the same
  card (sysfs: 25.14/25.75 GB VRAM used). Kernel evicted dif-gpu's BOs to GTT mid-run (GTT 10.5 GB);
  the eviction storm on the second forward's weight re-faults tripped radv hard recovery.
  This also explains run #27's dif-server prefill crash (identical signature).
- The VRAM precheck works: with the card full, dif-gpu now fails fast
  `OutOfBudget { need: 20.06 GiB, free: 0.73 GiB }` instead of bricking the context.
  `examples/budget` (new) prints heap size / radv budget / kernel-free without allocating.
- Fix shipped: dif-gpu + dif-server print the engine error in human-readable GiB and exit(1)
  instead of panicking with raw Debug bytes.
- UNTESTED: the 4096 path under free VRAM (prefill proved fine once; block forwards @4096 cache
  still never ran to completion). Next: run dif-server --max-len 4096 --blocks 512 --steps 16
  with >= 21 GiB free (other LLM idle), then Goose request with temperature=0.

## Run #29 (2026-12-16): @4096 root cause isolated — big-recording queue hang; DIF_CHUNKED fixes it
- Clean card (22 GiB free), deterministic repro via scripts/test-4096.sh:
  - Big pre-recorded full forward @4096: first submit "completes" (wall ~2044 ms — the documented
    fake fence completion after the kernel's 2 s queue reset), NEXT submit gets DEVICE_LOST.
    Same for dif-server (died at the logits(pl-1) download right after prefill).
  - forward_phases (58 small CBs, identical kernels/args via the same emit_* functions): ALL pass,
    including the logits-row download. Big CB @2048 (5x DIF_TIME): fine (790 ms).
  => trigger is the single-big-CB packaging at n=4096 specifically (2048 fine, 4096 hangs);
     per-dispatch args are exonerated (same dispatches survive in small CBs).
- FIX: DIF_CHUNKED — engine records the full forward as 30 per-layer CBs (embed / 28 layers / final)
  and forward()/forward_masked() run them back-to-back. Verified: 5x forward @4096 pass, 2517-2557 ms
  (real compute; phases summed ~2500 ms). Now DEFAULT for n_pad >= 3072 (DIF_CHUNKED=0 disables,
  DIF_CHUNKED=1 forces). Overhead ~30 submits — negligible vs 2.5 s.
- Open: block CBs (emit_block, one per block start) still single-CB and never ran at n=4096 —
  stage B of test-4096.sh is the test; chunk emit_block per layer if it hangs too.

## Run #30 (2026-12-16): ALL GREEN at 4096 — goal achieved
- scripts/test-4096.sh on a clean card (22.1 GiB free), all stages exit 0:
  - A: 5x chunked forward @4096 — 2520-2563 ms each, stable.
  - B: long prompt 2531 tokens, block decode @4096 — 1565 tokens in 7.40 s = **211.5 tok/s**
    (1 prefill + 16 block forwards across 4 blocks of 512). Target was >= 117 tok/s on 2K+ input.
  - C: explicit DIF_CHUNKED=1 — same numbers as A (default kicked in).
  - D: big recording @2048 — 789-798 ms, still fine (threshold is between 2048 and 4096).
- Original error is resolved: Goose can now send prompts up to 4096 tokens (model supports 32768;
  VRAM precheck caps max-len before allocation, with a clear OutOfBudget message if the card is busy).

## Run #31 (2026-12-16): endoftext fix + DeviceLost hardening (code; GPU tests pending)
- Stage B rerun of test-4096.sh died INTERMITTENTLY: prompt 2531 tokens, chunked prefill "completed"
  (fake fence), next submit (logits download) got VK_ERROR_DEVICE_LOST + radv "CS cancelled / hard
  recovery". Same via dif-server (uncaught panic in Engine::logits killed the engine thread).
  Stages A/C/D passed. Run #30's Stage B had passed at 211.5 tok/s — so the @4096 prefill is
  flaky under the shared card (qwen4 resident), not deterministically broken.
- Fixes this round (no kernel changes; full ./run-gpu.sh still required before trusting):
  1. Engine::logits returns Result (was .expect panic). dif-server maps any download failure to
     HTTP 500 (Out::Err) instead of killing the engine thread; dif-gpu propagates as clean exit.
  2. Gpu::run now queries VK_EXT_device_fault EVEN WHEN the run fails — a page fault behind a
     DeviceLost gets named with its faulting address instead of guessed at (radv answers the
     fault query even on a lost device; check_fault used to run only after successful runs).
  3. Stop-token policy (the "outputs endoftext / empty answer" bug): EOS 151643 and mask 151666 are
     never committed into answer slots (dif::is_stop_token filter on all candidate paths — greedy
     argmax, block argmax, sampled). Those positions stay masked; the schedule retries them; the
     visible text ends there (dif::visible_prefix for CLI output; delta() stops at first mask/EOS).
     Root cause of "endoftext": EOS is a CONTROL token whose literal text ("endoftext") was decoded
     into the reply when committed, and delta() then stopped at the first remaining mask.
  4. dif-server block mode with temp > 0: falls back to the full (slow, sampled) path instead of
     HTTP 400 — Goose sends nonzero temperature by default. Greedy (temp=0) still uses blocks.
  5. dif-server/dif-gpu candidate bookkeeping: remaining = mask_pos.len() after filtering (was
     -= count, which drifted when candidates were skipped).
- Still open: intermittent Stage B DeviceLost root cause (fault address will now be printed);
  big-CB@4096 root cause; DIF_TRACE logit-norm 3.47e6 semantics.
