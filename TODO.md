# DIF-Engine TODO — планы оптимизации (обновлять при закрытии пунктов)

Последнее полное состояние: см. STATUS.md (все проверки зелёные: stages 1.000, parity точный).

## Замеренная база (все числа проверены прогонами пользователя; обновлено после run #24)
| режим | tok/s | forward | заметки |
|---|---|---|---|
| @64 (default) | 74.9 | 25.2ms | weight-BW bound, ~557GB/s |
| @64 + DIF_FILL=4 | 145.2 | 26.0ms | 16 forward'ов, качество ок |
| @64 + DIF_FILL=8 | 274.2 | 27.6ms | 8 forward'ов, КАЧЕСТВО СЛОМАНО (#-мусор) — не использовать |
| @512 (32 steps) | 111.1 | 137.4ms | schedule сам даёт ~15 токенов/forward |
| @512 (16 steps) | 204.4 | ~139ms | качество ≈ baseline (оба вырожденные); замерено до B/C/D |
| llama.cpp baseline | 71 @512 | — | превышение: 1.56x @512, 2.05x @64+fill4 |

Бюджет @512 (148.5ms): ffn GEMM ~90ms (уже ~65 TFLOP/s = 53% f16-пика) + attn-блоки ~40ms
(attn-кернел ~0.6ms/layer после rewrite на 8 query/workgroup + 4 GEMM ~0.5ms/layer) +
final/logits ~20ms.

## Env-ручки
- `DIF_FILL=B` — форс ≥B токенов на forward (dif-gpu main.rs). 4 — безопасно, 8 — ломиет качество.
- `DIF_Q4=1|2` — in-kernel Q4_K GEMM (TN=1 / dense MAD-style). ЗАКРЫТО: корректно но медленнее
  f16 (33.6 vs 25.2ms @64) — декод+LDS+coopmat на radv не бьёт преддекодированные тайлы.
- `DIF_ENG_DEBUG=1`, `DIF_PARITY=1`, `DIF_TIME=1`, `DIF_TIME_PHASES=1`, `DIF_STAGE_STATS=1` — отладка.

## B. GEMM-конфиги — ЗАКРЫТО (run #21)
Итог свипа, принятого в `Engine::gemm_plan`:
- q/o @512: (2,2) A4 (33.67 vs 19.26, +75%) — ПРИНЯТО, @512 148.5→141.7ms (107.7 tok/s) ✓
- gate/up @512: (4,4) A4 (+6%) — ПРИНЯТО (в том же прогоне)
- q/o @64 segs4/A0: gemmbench показал 8.61 vs 6.91, но в живом движке РЕГРЕССИЯ
  (25.2→25.8ms, 73.2 tok/s) — bench не моделирует overhead reduce_seg диспатчей (56→112/forward).
  ОТКАЧЕНО: q/o снова (1,1) A4 segs1 на всех np. УРОК: доверять gemmbench только configs без segs.
Итог run #21: @512 107.7 ✓ (stages 1.000, parity точный), @64 73.2 (регрессия — откат уже в коде,
ждёт подтверждения ~74.9 в следующем прогоне).

## C. f16 K/V для attention — РЕАЛИЗОВАНО, ждёт прогона
Что сделано:
- rope.comp: пишет f16-твин k16 рядом с in-place f32 rotate (f32 k остаётся для stage-дампов).
- bias_add.comp: опциональный f16-выход d16 (флаг f16out) — v-bias сразу пишет v16, доп. диспатчей нет.
- attn_bidir.comp: k/v теперь F16Buf, конвертация float() в dot-продуктах; q остаётся f32.
- Engine: буферы k16/v16 (np*kv*2 байт каждый), диспатчи обновлены; chainbench синхронизирован
  (заодно починен там устаревший attn grid [NP,NH] → [(NP+7)/8,NH]).
Ожидание: @512 ~137ms → ~132-135ms (~112-115 tok/s), @64 почти без изменений (attn мал).
Риск: f16-округление K/V (k max ~160, eps f16 ~0.1 на таком) — stage-ратис l0.att могут слегка
покачаться; parity top-ids должны выдержать. Если stages поплывут >3% — откатить attn на f32 k/v.
Остальные идеи C (если не хватит): 16 query/workgroup; chunked K-staging (flash-подобно).
Метрика: DIF_TIME_PHASES=1 @512, attn avg.

## D. Logits только для mask-строк — РЕАЛИЗОВАНО, ждёт прогона
Как сделано (без gather-буфера, через idx в pack16):
- pack16.comp: новое поле push `U32Buf idx` (0 = identity). Token t пакует строку idx[t].
- Engine: BAR-буфер log_idx [n_pad] u32 (host пишет src-строки перед forward);
  record_mul_gather (pack по idx + GEMM на bucket токенов); emit_final(bucket);
  при new() записаны вариантy forward на каждый bucket 64..np-1 (шаг 64) — cmds_mask.
  forward_masked(tokens, srcs): bucket = round64(srcs.len()), список дополняется последним
  src, выбирается записанный вариант.
- dif-gpu: greedy-путь (temp<=0) зовёт forward_masked со srcs = mask_pos.map(p→p-1);
  argmax читает компактные строки [0, m), am[ci] <-> mask_pos[ci]. temp>0 — старый full путь.
- Логиты для mask-строк бит-идентичны full-пути (те же тайлы) → вывод не меняется.
ЗАКРЫТО (run #24): @512 142.0→137.4ms (111.1 tok/s), вывод дословно прежний, @64 74.9 без
изменений (бакет==np → full путь), все stages/parity зелёные.
Грабля run #23 (записано как урок): при бакете==n_pad выполняется ПОЛНЫЙ forward —
компактная индексация am[ci] там неверна, нужен am[src]. Условие compact должно точно
зеркалить решение движка: round64(len) < n_pad.

## Открытые вопросы / грабли (важно перед любой GPU-работой)
- w2-кернел (gemm_q4_k_w2.comp): НЕ ОБЪЯСНЁННАЯ ошибка результатов на radv при структурно
  корректной индексации (run #15). Не использовать как образец; dense (MAD-style) — использовать.
- build.rs трекать каждый .comp отдельно (иначе stale SPIR-V — был инцидент).
- `half`, `out` — reserved words в GLSL.
- barrier-containing кернелы: волны за границей НЕ могут early-return (только spin);
  f16-кернел безопасен через early return (без барьеров).
- scale attention применять ДО rowmax/exp (иначе NaN — был инцидент).
- После ЛЮБОЙ zmiany кернела — полный ./run-gpu.sh, не только тайминги.
- VRAM занята MAD-Engine (хостит ассистента) — GPU-тесты только пользователю, между сессиями.
## E. длинный контекст — кернел готов, ждёт верификации и решения по M3
- attn_bidir переписан на tiled online softmax (тайл 496 ключей, LDS ≤16KB), n до 32768.
  Первый шаг: полный ./run-gpu.sh (stages/parity/вывод дословно), затем тайминги @64/@512.
- Затем: dif-server --max-len 2048/4096 прога для Goose (VRAM: scratch растёт ~×n_pad;
  при 4096 ~+1.5GB к 14.2GB весов).
- Решение пользователя: M3 (prefix K/V cache + block decode) — иначе 117+ tok/s на 2K+
  контексте недостижимы (каждый forward паддит до max_len, ffn линейно ×4-8, attn ×16-64).

## M3-v1 block decode — код готов, ждёт GPU-верификации (см. STATUS.md)
- [ ] Полный ./run-gpu.sh: stages 1.000 / parity точный / выводы 0-3b дословно прежние.
- [ ] 3c/3d: --blocks 512 @2048 — tok/s + качество; сравнить с full-путём на том же промпте.
- [ ] Если качество block-режима плохое: варианты — refresh prompt K/V каждые N шагов
      (дороже), или semi-autonomous с меньшим перекрытием блоков, или откат к full @2048.
- [ ] Goose: dif-server --max-len 4096 --blocks 512 --steps 16 (+ следить за ростом промпта;
      при pl+b > max-len сервер ответит 400 — нужно рестарт-политика или больший max-len).
- [ ] Грабля: record_mul_at должен использовать ПЛАН по np_eff (сделано); red-буфер и
      GEMM-пайплайны покрывают оба np (сделано); при добавлении новых планов не забыть.

## M3-v1 ВЕРИФИЦИРОВАН (run #26): full-путь прежний, блок @2048 = 143 tok/s (steps=16)
- [ ] Стенд «холодной аппроксимации»: ДЛИННЫЙ промпт (1000-1500 токенов) + генерация,
      block vs full на одном промпте — проверка качества замороженных prompt K/V.
      (Сейчас bench-промпт 21 токен — аппроксимация не нагружена.)
- [ ] Goose-конфиг: dif-server --model Instruct.gguf --max-len 4096 --blocks 512 --steps 16;
      проверить, что Goose шлёт temperature=0 (иначе block-режим 400-ит).
- [ ] Если холодная аппроксимация проседает: periodic refresh prompt K/V (раз в N шагов
      полный forward) или overlap-блоки.
- [ ] Опционально: block-forward 212ms — большая часть attn (512q x 2048k); можно пробовать
      блоки 256 (дешевле prefill-амортизация? нет — больше forward'ов) или sliding-window
      ключей для далёких блоков. Не раньше, чем качество подтвердит usefulness.

## Run #27: prefill @4096 → VK_ERROR_DEVICE_LOST (hard recovery) — диагностика
- Сервер поднялся (нужно 18.4 GiB), первый запрос (prefill full-forward @4096) уронил
  контекст. После краша VRAM показывает ~23.2 GiB used при отсутствующих процессах —
  похоже на зомби-BO после context loss (лечится только ребутом) ИЛИ на eviction-hang
  (STATUS ужеdocumented: radv+GTT eviction «has hung the card twice»).
- Гипотезы: H1 — багCompute на 4096 (полный forward @4096 не прогонялся ни разу;
  @2048 prefill ок); H2 — нехватка VRAM: ~20.8 GiB аллокаций + десктоп (Goose Electron
  ~1-2 GiB) впритык к 24 GiB → eviction → hang.
- План: ребут → повтор dif-server @4096. Упало снова → H1: DIF_TIME=1 dif-gpu
  --max-len 4096 (изолированный full forward), затем DIF_ENG_DEBUG=1 (per-kernel times).
- Если H2 (ёмкость): compact-prefill — в block-режиме prefill'у нужны логиты только
  строки pl-1: звать forward_masked(&seq, &[pl-1]) (bucket-64 запись уже существует)
  и читать eng.logits(0); тогда logits-буфер в block-режиме можно ужать до block_b
  строк (-2 GiB @4096), НО: полный emit_final пишет n строк — нужно в block-режиме
  не записывать bucket-варианты > block_b и запретить full-пути (или аллоцировать
  max(block_b, ...) с гейтом). Аккуратно.
- Запасной конфиг, если 4096 не влезает: --max-len 2048 --blocks 512 (verified, пик
  18.6 GiB в run #26) — для Goose-сессий до ~2K промпта.

## Run #28 verdict (@4096)
- [x] Device-lost diagnosed: external VRAM overcommit (qwen4 backend sharing the card), NOT an engine bug.
      Evidence: forward 0 completed; crash on identical forward 1; fail-fast OutOfBudget with full card.
- [ ] Re-verify when card is free (>=21 GiB): dif-server --max-len 4096 --blocks 512 --steps 16,
      then Goose chat request at temperature=0. Block forwards @4096 still untested end-to-end.
- [ ] If it still dies with a truly free card: DIF_ENG_DEBUG=1 dif-gpu --max-len 4096 (last-kernel trace).

## Run #29 follow-ups
- [x] Big-recording @4096 hang isolated; DIF_CHUNKED default >=3072; 5x forward passes.
- [ ] test-4096.sh Stage B: block forwards @4096 (chunked prefill now) — verify no hang; if it hangs,
      chunk emit_block per layer like record() does.
- [ ] Then: dif-server --max-len 4096 --blocks 512 --steps 16 + Goose (temperature=0) end-to-end.
- [ ] Later: figure out WHY the big CB hangs only at 4096 (radv? grid 152064x4096 = 622M WGs? VRAM
      placement?) — chunking is a workaround, root cause still unknown. Also the odd logit norm
      3.47e6 from DIF_TRACE row download vs 2220 parity — check row semantics.

## Run #31 (2026-12-16) — endoftext fix + hardening; user runs GPU tests
- [x] Engine::logits -> Result; dif-server 500s instead of crashing the engine thread.
- [x] Fault-info query on FAILED runs (DeviceLost now carries the page-fault address if there was one).
- [x] EOS/mask never committed into answer slots; delta()/output stop at first mask/EOS (fixes
      literal "endoftext" replies and empty answers).
- [x] dif-server: temp>0 with --blocks falls back to full path (Goose sends temp!=0 by default).
- [ ] RUN: ./scripts/test-4096.sh — Stage B may still die; the new error message should now name
      the faulting buffer if it's a page fault. If it dies with NO fault info + radv "CS cancelled":
      VRAM contention with qwen4, not an engine bug — rerun when the backend is idle, or use
      --max-len 2048 --blocks 512 (verified run #26, peak 18.6 GiB).
- [ ] RUN: ./run-gpu.sh (full suite — no kernel changes this round, but cheap insurance).
- [ ] RUN: dif-server --model models/Dream-Coder-v0-Instruct-7B.i1-Q4_K_M.gguf --max-len 4096
      --blocks 512 --steps 16; curl /health; curl chat completion (temp 0 AND temp 0.7).
- [ ] Goose end-to-end: point Goose at http://127.0.0.1:8420/v1, expect real text, no "endoftext".
- [ ] Later: big-CB@4096 root cause; DIF_TRACE logit-norm 3.47e6 row semantics; cold-approximation
      test (long prompt, block vs full).

## Run #32 (2026-12-16) — разбор «сетка отвечает мусором»
- [x] НАЙДЕНО: dif-server build_chat_text НЕ добавлял `<|assistant|>\n` после последнего
      user-хода (dif-gpu --chat добавляет). Mask-регион стартовал сразу после текста
      пользователя → модель заполняла слоты мусором ("||end|>\n||<<||||..."). Исправлено
      + selftest обновлён. Длина промпта к этому отношения не имела.
- [ ] Открытый вопрос: коллапс в запятые при max-len>=512 в dif-gpu raw-пути (test 3/3b).
      Это НЕ chunking (порог 3072) и не длина промпта. Коррелирует с n_pad>=512, где:
      a) attn_bidir впервые уходит в multi-tile online softmax (тайл 496: n=64 — 1 тайл,
         n=512 — 2 тайла) — этот путь НИ РАЗУ не сверялся с CPU (run-gpu.sh 0b только n=64);
      b) wave_tile переключается на (2,2)/(4,4)+AHEAD=4/kseg для np>=512.
      План: 1) DIF_STAGE_STATS + CPU-сравнение при --max-len 512 (ловит ли 0b расхождение
      l0.att/x00); 2) контрольный dif-run (CPU) на том же 512-промпте — если CPU тоже
      в запятых, вопрос закрыт (качество модели/schedule, не GPU); 3) A/B: форс одного
      тайла при n<=512 (RDNA3 даёт 64KB LDS, 8*512*4=16KB влезает с aux).
- [x] КОНТРОЛЬ CPU (run #32, dif-run 128 tok / 32 steps / temp 0, same chat prompt):
      CPU reference выдаёт «Hello» + 112x "is" — ТА ЖЕ деградация, что и GPU/сервер.
      Движок exonerated: распад на коротких OOD-промптах — свойство модели/DIF-schedule
      (greedy, temp 0), не баг GPU-пути. Комма/"|"поток/"assist" — всё один и тот же
      repetition-collapse на разных sink-токенах.
- [ ] Для Goose: slать max_tokens (иначе бюджет n-prompt), пробовать temp>0 + top-k,
      длинные структурированные промпты. Сверка multi-tile attention (n>=512) vs CPU —
      отложена: приоритет низкий, пока CPU-reference воспроизводит ту же деградацию.
- [x] НАЙДЕНО (run #33, llama.cpp контроль): GGUF eos_token_id = 151643 = обычный токен "is"
      (HF generation_config: bos=eos=pad=151643). llama-diffusion-cli при ТЕХ ЖЕ параметрах
      (32 steps/eps 0.001/temp 0) выдаёт чистое "Hello" и стопает на EOS. Наш движок (run #31)
      запрещал коммитить EOS и ретраил позицию → модель везде хотела EOS, слоты не заполнялись,
      schedule вырождался ("is is is" на CPU, коллапсы на GPU). Multi-tile attention НЕ виноват.
- [x] ФИКС: EOS коммитится как обычный токен; вывод обрезается на первом EOS/mask
      (dif::Generator::generate, dif-gpu full+block, dif-server full+block). visible_prefix/delta
      уже стопались на EOS — теперь до них доходит дело. Билд + selftest OK.
- [ ] RUN (нужна свободная карта, ~14.6 GiB): dif-gpu --chat 'Say hello in one word' → ожидаем "Hello";
      dif-server + curl + Goose (temp 0 и 0.7); затем прогон run-gpu.sh целиком (регрессия parity).
- [ ] llama-diffusion-cli дефолтный пресет падает: GGML_ASSERT((eps==0)^(block_length==0)) —
      для чистых дефолтов нужен --diffusion-block-length 512 (или eps != 0). Не наш баг.
- [x] Run #34: при 128 steps/temp 0.8 оба движка (llama-diffusion-cli и dif-gpu) дают связный
      ответ без зацикливания → «model model model» у Goose = дефицит шагов (--steps 16),
      не баг движка. Рекомендация: сервер на --steps 32–64.
- [ ] ПЕРФ: temp>0 full-path сэмплер ~1.5 s/step (CPU softmax_topk+top_p по 152k вокабу на
      каждую mask-позицию; 189s из 210s прогона @512/128 steps). Greedy compact path — 0.3ms.
      Варианты: GPU-кернел softmax/argmax по gathered-строкам; или кламп temp→0 в dif-server
      (обсудить с пользователем).
- [x] Run #35 (карта освободилась): контроль llama-diffusion-cli 32 steps/temp 0.7 gives
      "I'm a a version model model that'm on to and your" — ТА ЖЕ деградация, что и dif-gpu.
      Вывод: 32 steps @ temp>0 недостаточно для Dream (оба движка); при 128 steps оба чисты.
      Multi-tile attention оправдан окончательно. DIF-Engine паритетен llama.cpp везде.
- [x] dif-server: флаг --force-greedy (клампит temp запросов в 0). Для Goose: temp>0 = 1.5-12s
      sampling/step + нужен 128 steps; greedy+compact = 0.3ms/step. Рекомендация Goose-режим:
      --force-greedy --steps 32-64. ПРОВЕРИТЬ: greedy-качество 32 vs 64 vs 128 steps когда карта свободна.
