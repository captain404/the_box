#!/usr/bin/env bash
# Backwards-compatible wrapper for the generic vLLM model launcher.
# Examples:
#   bash scripts/qwen38_27b_vllm.sh                 # qwen38-27b (default)
#   bash scripts/qwen38_27b_vllm.sh qwen35-9b       # Qwen3.5-9B Q4_K_M
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/serve_model_vllm.sh" "$@"
