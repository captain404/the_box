#!/usr/bin/env bash
# Download a GGUF model and serve it with vLLM for THE BOX.
#
# Profiles:
#   qwen38-27b   lmstudio-community/Qwen3.8-27B-GGUF Q4_K_M  (32 GB, 262k, fp8 KV)
#   qwen35-9b    unsloth/Qwen3.5-9B-GGUF Q4_K_M             (32 GB, 262k, auto KV)
#
# Usage:
#   bash scripts/serve_model_vllm.sh qwen38-27b
#   bash scripts/serve_model_vllm.sh qwen35-9b
#   bash scripts/qwen38_27b_vllm.sh qwen35-9b      # compatibility wrapper
#   KV_DTYPE=fp8 PORT=8001 bash scripts/serve_model_vllm.sh qwen35-9b
#
# vLLM does not implement llama.cpp's q4_0 KV-cache dtype.  For the 27B model
# fp8 is the supported cache that fits 262k on 32 GB.  The 9B model's KV cache
# is small enough to use the model's native bf16 cache ("auto") on 32 GB.
#
# Environment overrides:
#   MODEL_REPO, GGUF_FILE, BASE_MODEL, MODEL_DIR, TOKENIZER_DIR
#   SERVED_NAME, HOST, PORT, MAXLEN, KV_DTYPE, GPU_UTIL, TP
#   REASONING_PARSER, INSTALL_DEPS, PYTHON

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: serve_model_vllm.sh [PROFILE] [extra vLLM args...]

Profiles:
  qwen38-27b   Qwen3.8-27B Q4_K_M GGUF  (default)
  qwen35-9b    Qwen3.5-9B  Q4_K_M GGUF

Environment overrides:
  MODEL_REPO GGUF_FILE BASE_MODEL MODEL_DIR TOKENIZER_DIR
  SERVED_NAME HOST PORT MAXLEN KV_DTYPE GPU_UTIL TP
  REASONING_PARSER INSTALL_DEPS PYTHON
EOF
}

MODEL_PROFILE="${MODEL_PROFILE:-}"
EXTRA_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --profile)
      MODEL_PROFILE="${2:?missing profile name}"
      shift 2
      ;;
    --profile=*)
      MODEL_PROFILE="${1#*=}"
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -*)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      if [ -z "$MODEL_PROFILE" ]; then
        MODEL_PROFILE="$1"
      else
        EXTRA_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done
MODEL_PROFILE="${MODEL_PROFILE:-qwen38-27b}"

case "$MODEL_PROFILE" in
  qwen38-27b|qwen3.8-27b|3.8-27b|27b)
    MODEL_PROFILE="qwen38-27b"
    DEFAULT_MODEL_REPO="lmstudio-community/Qwen3.8-27B-GGUF"
    DEFAULT_GGUF_FILE="Qwen3.8-27B-Q4_K_M.gguf"
    DEFAULT_MMPROJ_FILE="mmproj-Qwen3.8-27B-BF16.gguf"
    DEFAULT_BASE_MODEL="Qwen/Qwen3.8-27B"
    DEFAULT_MODEL_DIR="/opt/models/qwen3.8-27b-gguf"
    DEFAULT_TOKENIZER_DIR="/opt/models/qwen3.8-27b-tokenizer"
    DEFAULT_SERVED_NAME="qwen3.8-27b"
    DEFAULT_MAXLEN="262144"
    DEFAULT_KV_DTYPE="fp8"
    DEFAULT_GPU_UTIL="0.92"
    DEFAULT_REASONING_PARSER="qwen3"
    DEFAULT_REASONING_NOTE="set model_reasoning_effort=xhigh in the run config"
    ;;
  qwen35-9b|qwen3.5-9b|3.5-9b|9b)
    MODEL_PROFILE="qwen35-9b"
    DEFAULT_MODEL_REPO="unsloth/Qwen3.5-9B-GGUF"
    DEFAULT_GGUF_FILE="Qwen3.5-9B-Q4_K_M.gguf"
    DEFAULT_MMPROJ_FILE="mmproj-BF16.gguf"
    DEFAULT_BASE_MODEL="Qwen/Qwen3.5-9B"
    DEFAULT_MODEL_DIR="/opt/models/qwen3.5-9b-gguf"
    DEFAULT_TOKENIZER_DIR="/opt/models/qwen3.5-9b-tokenizer"
    DEFAULT_SERVED_NAME="qwen3.5-9b"
    DEFAULT_MAXLEN="262144"
    DEFAULT_KV_DTYPE="auto"
    DEFAULT_GPU_UTIL="0.90"
    DEFAULT_REASONING_PARSER="qwen3"
    DEFAULT_REASONING_NOTE="leave model_reasoning_effort empty; enable_thinking=true is its max"
    ;;
  *)
    echo "error: unknown model profile '$MODEL_PROFILE'" >&2
    echo "known profiles: qwen38-27b, qwen35-9b" >&2
    exit 2
    ;;
esac

MODEL_REPO="${MODEL_REPO:-$DEFAULT_MODEL_REPO}"
GGUF_FILE="${GGUF_FILE:-$DEFAULT_GGUF_FILE}"
MMPROJ_FILE="${MMPROJ_FILE:-$DEFAULT_MMPROJ_FILE}"
BASE_MODEL="${BASE_MODEL:-$DEFAULT_BASE_MODEL}"
MODEL_DIR="${MODEL_DIR:-$DEFAULT_MODEL_DIR}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$DEFAULT_TOKENIZER_DIR}"
SERVED_NAME="${SERVED_NAME:-$DEFAULT_SERVED_NAME}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAXLEN="${MAXLEN:-$DEFAULT_MAXLEN}"
KV_DTYPE="${KV_DTYPE:-$DEFAULT_KV_DTYPE}"
GPU_UTIL="${GPU_UTIL:-$DEFAULT_GPU_UTIL}"
TP="${TP:-1}"
REASONING_PARSER="${REASONING_PARSER:-$DEFAULT_REASONING_PARSER}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi
# PyPI vllm-gguf-plugin 0.0.5 predates Qwen3.5/3.6 GGUF support; main has it.
GGUF_PLUGIN_SPEC="${GGUF_PLUGIN_SPEC:-git+https://github.com/vllm-project/vllm-gguf-plugin.git@main}"

log() { printf '[%s] %s\n' "$MODEL_PROFILE" "$*"; }

if [ "${DRY_RUN:-0}" = "1" ]; then
  cat <<EOF
profile=$MODEL_PROFILE
model_repo=$MODEL_REPO
gguf_file=$GGUF_FILE
mmproj_file=$MMPROJ_FILE
base_model=$BASE_MODEL
model_dir=$MODEL_DIR
tokenizer_dir=$TOKENIZER_DIR
served_name=$SERVED_NAME
endpoint=http://$HOST:$PORT/v1
max_model_len=$MAXLEN
kv_cache_dtype=$KV_DTYPE
gpu_memory_utilization=$GPU_UTIL
reasoning_parser=$REASONING_PARSER
reasoning_note=$DEFAULT_REASONING_NOTE
EOF
  exit 0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
else
  log "warning: nvidia-smi not found; vLLM needs a CUDA GPU"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: $PYTHON not found" >&2
  exit 1
fi

plugin_has_qwen35() {
  "$PYTHON" - <<'PY' >/dev/null 2>&1
import pathlib
import vllm_gguf_plugin

p = pathlib.Path(vllm_gguf_plugin.__file__).resolve().parent / "weights_adapter" / "qwen3_5.py"
raise SystemExit(0 if p.is_file() else 1)
PY
}

if [ "$INSTALL_DEPS" = "1" ]; then
  if ! "$PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
    log "installing huggingface_hub"
    "$PYTHON" -m pip install -U "huggingface_hub[cli]"
  fi
  if ! "$PYTHON" -c "import vllm" >/dev/null 2>&1; then
    log "installing vLLM (this can take a while)"
    "$PYTHON" -m pip install -U vllm
  fi
  if ! plugin_has_qwen35; then
    log "installing vllm-gguf-plugin from main (PyPI 0.0.5 lacks Qwen3.5/3.8 GGUF support)"
    if ! command -v nvcc >/dev/null 2>&1; then
      echo "error: nvcc not found. Building vllm-gguf-plugin from source needs a CUDA toolkit matching torch." >&2
      echo "       Use scripts/serve_model_llama.sh instead; it uses prebuilt CUDA binaries and only needs the driver." >&2
      exit 1
    fi
    if ! command -v git >/dev/null 2>&1; then
      echo "error: git is required to install vllm-gguf-plugin from GitHub." >&2
      exit 1
    fi
    "$PYTHON" -m pip install --force-reinstall --no-deps --no-build-isolation --no-cache-dir "$GGUF_PLUGIN_SPEC"
  fi
else
  "$PYTHON" -c "import huggingface_hub, vllm" >/dev/null 2>&1 || {
    echo "error: huggingface_hub and vllm are required (INSTALL_DEPS=0)" >&2
    exit 1
  }
  plugin_has_qwen35 || {
    echo "error: vllm-gguf-plugin with Qwen3.5 support is required (install from git main)" >&2
    exit 1
  }
fi

mkdir -p "$MODEL_DIR" "$TOKENIZER_DIR"
GGUF_PATH="$MODEL_DIR/$GGUF_FILE"
MMPROJ_PATH="$MODEL_DIR/$MMPROJ_FILE"

if [ ! -s "$GGUF_PATH" ]; then
  log "downloading $MODEL_REPO/$GGUF_FILE -> $MODEL_DIR"
  "$PYTHON" - "$MODEL_REPO" "$GGUF_FILE" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download

repo, filename, local_dir = sys.argv[1:4]
print(hf_hub_download(repo_id=repo, filename=filename, local_dir=local_dir))
PY
else
  log "using existing GGUF: $GGUF_PATH"
fi

if [ ! -s "$MMPROJ_PATH" ]; then
  log "downloading $MODEL_REPO/$MMPROJ_FILE -> $MODEL_DIR"
  "$PYTHON" - "$MODEL_REPO" "$MMPROJ_FILE" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download

repo, filename, local_dir = sys.argv[1:4]
print(hf_hub_download(repo_id=repo, filename=filename, local_dir=local_dir))
PY
else
  log "using existing mmproj: $MMPROJ_PATH"
fi

if [ ! -s "$TOKENIZER_DIR/tokenizer.json" ] || [ ! -s "$TOKENIZER_DIR/config.json" ]; then
  log "downloading tokenizer/config from $BASE_MODEL -> $TOKENIZER_DIR"
  "$PYTHON" - "$BASE_MODEL" "$TOKENIZER_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, local_dir = sys.argv[1:3]
snapshot_download(
    repo_id=repo,
    local_dir=local_dir,
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "preprocessor_config.json",
    ],
)
PY
else
  log "using existing tokenizer/config: $TOKENIZER_DIR"
fi

if command -v vllm >/dev/null 2>&1; then
  SERVE_CMD=(vllm serve "$GGUF_PATH")
else
  SERVE_CMD=("$PYTHON" -m vllm.entrypoints.openai.api_server --model "$GGUF_PATH")
fi

MMPROJ_CONFIG=$(printf '{"mm_proj": "%s"}' "$MMPROJ_PATH")

ARGS=(
  --served-model-name "$SERVED_NAME"
  --tokenizer "$TOKENIZER_DIR"
  --hf-config-path "$TOKENIZER_DIR"
  --model-loader-extra-config "$MMPROJ_CONFIG"
  --language-model-only
  --host "$HOST"
  --port "$PORT"
  --max-model-len "$MAXLEN"
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GPU_UTIL"
  --tensor-parallel-size "$TP"
  --max-num-seqs 1
  --enable-prefix-caching
  --reasoning-parser "$REASONING_PARSER"
  --disable-log-requests
)

log "starting vLLM: model=$SERVED_NAME max_model_len=$MAXLEN kv_cache=$KV_DTYPE gpu_util=$GPU_UTIL"
log "reasoning parser: $REASONING_PARSER; $DEFAULT_REASONING_NOTE"
log "endpoint will be http://$HOST:$PORT/v1"
exec "${SERVE_CMD[@]}" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
