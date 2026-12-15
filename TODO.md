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