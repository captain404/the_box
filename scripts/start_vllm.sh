#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-32B}"
SERVED="${SERVED:-qwen3-32b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAXLEN="${MAXLEN:-32768}"
GPU_UTIL="${GPU_UTIL:-0.90}"
QUANT="${QUANT:-}"          # e.g. awq; leave empty for auto/bf16
TP="${TP:-1}"
REASONING_PARSER="${REASONING_PARSER:-}"  # e.g. qwen3

ARGS=(
  --served-model-name "$SERVED"
  --host "$HOST"
  --port "$PORT"
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --tensor-parallel-size "$TP"
)

if [ -n "$QUANT" ]; then
  ARGS+=(--quantization "$QUANT")
fi

if [ -n "$REASONING_PARSER" ]; then
  ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi

if command -v vllm >/dev/null 2>&1; then
  exec vllm serve "$MODEL" "${ARGS[@]}"
else
  exec python -m vllm.entrypoints.openai.api_server --model "$MODEL" "${ARGS[@]}"
fi
