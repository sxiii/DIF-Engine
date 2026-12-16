#!/usr/bin/env bash
# Run #29: reproduce the dif-server @4096 crash sequence inside dif-gpu.
# Stage A: five consecutive big-recording forwards (DIF_TIME) — died at forward 1 before.
# Stage B: block-mode run with a LONG prompt (>=512 tokens) so the server's exact
#          sequence executes: prefill -> logits(pl-1) download -> block forwards.
set -u
cd "$(dirname "$0")/.."
MODEL=models/Dream-Coder-v0-Instruct-7B.i1-Q4_K_M.gguf

echo "=== budget (need >= 20 GiB free) ==="
./target/release/examples/budget || exit 1

echo
echo "=== Stage A: five forwards @4096 (chunked by default since n_pad>=3072) ==="
DIF_TIME=1 ./target/release/dif-gpu \
  --model "$MODEL" \
  -p 'Write a detailed tutorial about Vulkan compute shaders.' \
  --steps 16 --temp 0 --max-len 4096 --blocks 512
echo "Stage A exit: $?"

echo
echo "=== Stage B: long prompt (2531 tokens) — chunked prefill + BLOCK forwards @4096 ==="
python3 -c "print('The quick brown fox jumps over the lazy dog. Vulkan compute shaders run on GPU workgroups with local memory.', end=' ')" | \
  python3 -c "import sys; sys.stdout.write(sys.stdin.read() * 115)" > /tmp/dif_long_prompt.txt
echo "prompt bytes: $(wc -c < /tmp/dif_long_prompt.txt)"
./target/release/dif-gpu \
  --model "$MODEL" \
  -p "$(cat /tmp/dif_long_prompt.txt)" \
  --steps 4 --temp 0 --max-len 4096 --blocks 512
echo "Stage B exit: $?"

echo
echo "=== Stage C: DIF_CHUNKED (per-layer command buffers), five forwards @4096 ==="
DIF_CHUNKED=1 DIF_TIME=1 ./target/release/dif-gpu \
  --model "$MODEL" \
  -p 'Write a detailed tutorial about Vulkan compute shaders.' \
  --steps 16 --temp 0 --max-len 4096 --blocks 512
echo "Stage C exit: $?"

echo
echo "=== Stage D: bisect — big recording @2048 (five forwards) ==="
DIF_TIME=1 ./target/release/dif-gpu \
  --model "$MODEL" \
  -p 'Write a detailed tutorial about Vulkan compute shaders.' \
  --steps 16 --temp 0 --max-len 2048 --blocks 512
echo "Stage D exit: $?"