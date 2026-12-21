#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/build-apple-sme2-bench}"
mkdir -p "$OUT"

echo "[apple-sme2] Compiling Apple Silicon SME2 small-M benchmark..."
clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK -framework Accelerate "$ROOT/tests/test-apple-sme2-smallm.cpp" -o "$OUT/test-apple-sme2-smallm"

SWAP0=$(vm_stat | awk '/Swapouts:/ {gsub(/\./,"",$2); print $2}')
echo "[apple-sme2] Running default-OFF (GGML_CPU_APPLE_SME2=0) parity check..."
GGML_CPU_APPLE_SME2=0 "$OUT/test-apple-sme2-smallm" > "$OUT/sme2_off.json"
cat "$OUT/sme2_off.json"

echo "[apple-sme2] Running opt-in ON (GGML_CPU_APPLE_SME2=1) parity + 40x8 MoE bench..."
GGML_CPU_APPLE_SME2=1 "$OUT/test-apple-sme2-smallm" > "$OUT/sme2_on.json"
cat "$OUT/sme2_on.json"

SWAP1=$(vm_stat | awk '/Swapouts:/ {gsub(/\./,"",$2); print $2}')
SW_DELTA=$((SWAP1 - SWAP0))
echo "[apple-sme2] vm_stat swapout delta: sw_d=$SW_DELTA"

if command -v llama-bench >/dev/null 2>&1 && [[ -n "${LLAMA_BENCH_MODEL:-}" ]]; then
  echo "[apple-sme2] Optional llama-bench hook (off vs on)..."
  GGML_CPU_APPLE_SME2=0 llama-bench -m "$LLAMA_BENCH_MODEL" -p 512 -n 128 -r 1 > "$OUT/llama_bench_off.txt"
  GGML_CPU_APPLE_SME2=1 llama-bench -m "$LLAMA_BENCH_MODEL" -p 512 -n 128 -r 1 > "$OUT/llama_bench_on.txt"
else
  echo "[apple-sme2] llama-bench hook skipped (binary or LLAMA_BENCH_MODEL not set)."
fi
