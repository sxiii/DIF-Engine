#!/bin/bash
# GPU-прогон DIF-Engine (Dream-Coder 7B) на RX 7900 XTX.
# Запускать ПОСЛЕ выхода MAD-Engine / освобождения VRAM (нужно ~16 GiB свободных).
set -e
cd "$(dirname "$0")"
MODEL=models/Dream-Coder-v0-Base-7B.i1-Q4_K_M.gguf

echo "=== VRAM before ==="
cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || true

# фоновый мониторинг VRAM и GTT (проверка гипотезы: веса читаются из GTT, а не VRAM)
MON=/tmp/dif-mem.log
rm -f "$MON" /tmp/dif-stop
(
  while [ ! -f /tmp/dif-stop ]; do
    echo "VRAM $(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null)"
    echo "GTT  $(cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null)"
    sleep 0.5
  done
) > "$MON" 2>&1 &
MONPID=$!

cargo build --release -p dif-gpu

echo
echo "=== 0. ДИАГНОСТИКА: поstage-отчёт + тайминги кернелов (1 forward) ==="
echo "Смотрим: где первый nan/inf (l0.* → x00 → x01 ...), и какое время у GEMM_F16/ATTN_BIDIR"
DIF_ENG_DEBUG=1 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' --max-len 64

echo
echo "=== 0b. Сравнение stage-l2: CPU (эталон, проверен vs HF) vs GPU ==="
extract_l2() { awk '{for(i=1;i<=NF;i++) if($i ~ /^l2=/){v=$i; sub(/^l2=/,"",v); print $1, v}}' | tr -d ':' | sort -k1,1; }
cmp_l2() { join /tmp/stage-cpu.txt "$1" | awk 'NF>=3 {
  c=$2+0; g=$3+0; r=(c>0)?g/c:((g>0)?999:1);
  flag=(r>0.97 && r<1.03) ? "ok" : "<<< DIFF";
  printf "%10s cpu=%12.3f gpu=%12.3f ratio=%6.3f %s\n", $1, c, g, r, flag
}'; }
DIF_STAGE_STATS=1 ./target/release/dif-run --model "$MODEL" -p 'def hello():' --steps 1 --max-len 64 2>/dev/null | extract_l2 > /tmp/stage-cpu.txt
DIF_ENG_DEBUG=1 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' --max-len 64 2>/dev/null | extract_l2 > /tmp/stage-gpu.txt
cmp_l2 /tmp/stage-gpu.txt

echo
echo "=== 0c. То же с DIF_Q4=2 (dense Q4 kernel, MAD-style) — проверка корректности декода ==="
DIF_Q4=2 DIF_ENG_DEBUG=1 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' --max-len 64 2>/dev/null | extract_l2 > /tmp/stage-gpu-q4.txt
cmp_l2 /tmp/stage-gpu-q4.txt

echo
echo "=== 1. Parity test (top logits на первой mask-позиции) ==="
echo "Ожидается: top ids {671, 715, 220, 871, 2303}, logit_norm ~2230"
DIF_PARITY=1 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' --max-len 64

echo
echo "=== 2. Генерация 32 шага, max-len 64 ==="
./target/release/dif-gpu --model "$MODEL" -p 'def hello():' \
    --steps 32 --eps 0.001 --temp 0 --max-len 64

echo
echo "=== 2b. Генерация 32 шага, max-len 64, DIF_FILL=4 (форс ≥4 токенов/forward) ==="
DIF_FILL=4 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' \
    --steps 32 --eps 0.001 --temp 0 --max-len 64

echo
echo "=== 2c. Генерация 32 шага, max-len 64, DIF_Q4=2 + DIF_FILL=4 (dense Q4 GEMM) ==="
DIF_Q4=2 DIF_FILL=4 ./target/release/dif-gpu --model "$MODEL" -p 'def hello():' \
    --steps 32 --eps 0.001 --temp 0 --max-len 64

echo
echo "=== 3. Бенч: длинный промпт, max-len 512, 32 шага ==="
./target/release/dif-gpu --model "$MODEL" \
    -p 'Write a detailed tutorial on how to implement a red-black tree in Rust, with full code and explanations.' \
    --steps 32 --eps 0.001 --temp 0 --max-len 512

echo
echo "=== 3b. Бенч max-len 512, DIF_FILL=4 (форс ≥4 токенов/forward) ==="
DIF_FILL=4 ./target/release/dif-gpu --model "$MODEL" \
    -p 'Write a detailed tutorial on how to implement a red-black tree in Rust, with full code and explanations.' \
    --steps 32 --eps 0.001 --temp 0 --max-len 512

echo
echo "=== 3c. M3 block decode: max-len 2048, блоки 512 (prefill + блочный decode по KV-кэшу) ==="
echo "Внимание: quality-approximate (prompt K/V заморожены на prefill); сравни вывод с 3/3b осмысленно"
./target/release/dif-gpu --model "$MODEL" \
    -p 'Write a detailed tutorial on how to implement a red-black tree in Rust, with full code and explanations.' \
    --steps 32 --eps 0.001 --temp 0 --max-len 2048 --blocks 512

echo
echo "=== 3d. То же, --steps 16 (скорость vs качество) ==="
./target/release/dif-gpu --model "$MODEL" \
    -p 'Write a detailed tutorial on how to implement a red-black tree in Rust, with full code and explanations.' \
    --steps 16 --eps 0.001 --temp 0 --max-len 2048 --blocks 512

echo
echo "=== VRAM after ==="
cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || true

touch /tmp/dif-stop
wait $MONPID 2>/dev/null || true
echo
echo "=== пик VRAM / GTT за прогон (байты) ==="
awk '/^VRAM/{if($2>m)m=$2} /^GTT/{if($2>g)g=$2} END{printf "max VRAM: %d (%.1f GiB)\nmax GTT:  %d (%.1f GiB)\n  лог: %s\n", m, m/2^30, g, g/2^30, "'"$MON"'"}' "$MON"