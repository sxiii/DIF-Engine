#!/bin/bash
# Bench llama-diffusion-cli (Dream-Coder 7B) on RX 7900 XTX
# usage: ./bench-dream.sh [runs_per_steps...]
LLAMA=/home/sn/ai-models/llama.cpp/build/bin/llama-diffusion-cli
MODEL=/home/sn/ai-models/DIF-Engine/models/Dream-Coder-v0-Instruct-7B.i1-Q4_K_M.gguf
PROMPT="${PROMPT:-Write a detailed tutorial on how to implement a red-black tree in Rust, with full code and explanations.}"
UB="${UB:-512}"
RUNS="${RUNS:-2}"

printf "%-8s %-10s %-10s %-10s\n" steps "tok/s (run1)" "tok/s (run2)" "median tok/s"
for STEPS in 32 64 128 256; do
  vals=()
  for i in $(seq "$RUNS"); do
    out=$("$LLAMA" -m "$MODEL" -p "$PROMPT" -ub "$UB" --diffusion-steps "$STEPS" \
          --diffusion-eps 0.001 --diffusion-algorithm 4 --temp 0 -ngl 99 2>&1)
    v=$(echo "$out" | grep -o 'timings:.*-> [0-9.]* tok/s' | grep -o '[0-9.]* tok/s' | cut -d' ' -f1)
    vals+=("$v")
  done
  # median of sorted vals
  med=$(printf '%s\n' "${vals[@]}" | sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  printf "%-8s %-10s %-10s %-10s\n" "$STEPS" "${vals[0]}" "${vals[1]}" "$med"
done