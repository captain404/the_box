#!/usr/bin/env bash
# Download a GGUF model and serve it with llama.cpp's llama-server for THE BOX.
#
# Profiles:
#   qwen38-27b   lmstudio-community/Qwen3.8-27B-GGUF Q4_K_M  (262k, q4_0 KV)
#   qwen35-9b    unsloth/Qwen3.5-9B-GGUF Q4_K_M             (262k, q8_0 KV)
#
# This uses the prebuilt llama.cpp Ubuntu x64 CUDA release binary plus its
# bundled CUDA runtime libraries.  Only the NVIDIA driver is required; no CUDA
# toolkit and no source build are needed.  Defaults to CUDA 12.8, which works
# with driver 570 and newer.  Override LLAMA_CUDA_FLAVOR=cuda-13.5 if wanted.
#
# Usage:
#   bash scripts/serve_model_llama.sh qwen38-27b
#   bash scripts/serve_model_llama.sh qwen35-9b
#   DRY_RUN=1 bash scripts/serve_model_llama.sh qwen35-9b
#   KV_K=q8_0 KV_V=q8_0 bash scripts/serve_model_llama.sh qwen38-27b
#
# Environment overrides:
#   MODEL_REPO, GGUF_FILE, MODEL_DIR, SERVED_NAME, HOST, PORT, MAXLEN
#   KV_K, KV_V, NGL, THREADS, BATCH, UBATCH
#   LLAMA_BUILD, LLAMA_CUDA_FLAVOR, LLAMA_DIR, LLAMA_SERVER
#   REASONING_EFFORT, INSTALL_DEPS, PYTHON

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

usage() {
  cat <<'EOF'
Usage: serve_model_llama.sh [PROFILE] [extra llama-server args...]

Profiles:
  qwen38-27b   Qwen3.8-27B Q4_K_M GGUF  (default, q4_0 KV for 32 GB)
  qwen35-9b    Qwen3.5-9B  Q4_K_M GGUF  (q8_0 KV)

Environment overrides:
  MODEL_REPO GGUF_FILE MODEL_DIR SERVED_NAME HOST PORT MAXLEN
  KV_K KV_V NGL THREADS BATCH UBATCH
  LLAMA_BUILD LLAMA_CUDA_FLAVOR LLAMA_DIR LLAMA_SERVER
  REASONING_EFFORT INSTALL_DEPS PYTHON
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
    DEFAULT_MODEL_DIR="/opt/models/qwen3.8-27b-gguf"
    DEFAULT_SERVED_NAME="qwen3.8-27b"
    DEFAULT_MAXLEN="262144"
    DEFAULT_KV_K="q4_0"
    DEFAULT_KV_V="q4_0"
    DEFAULT_REASONING_EFFORT="xhigh"
    DEFAULT_MIN_FREE_MIB="26000"
    DEFAULT_REASONING_NOTE="reasoning on, effort xhigh, unrestricted budget"
    ;;
  qwen35-9b|qwen3.5-9b|3.5-9b|9b)
    MODEL_PROFILE="qwen35-9b"
    DEFAULT_MODEL_REPO="unsloth/Qwen3.5-9B-GGUF"
    DEFAULT_GGUF_FILE="Qwen3.5-9B-Q4_K_M.gguf"
    DEFAULT_MODEL_DIR="/opt/models/qwen3.5-9b-gguf"
    DEFAULT_SERVED_NAME="qwen3.5-9b"
    DEFAULT_MAXLEN="262144"
    DEFAULT_KV_K="q8_0"
    DEFAULT_KV_V="q8_0"
    DEFAULT_REASONING_EFFORT=""
    DEFAULT_MIN_FREE_MIB="14000"
    DEFAULT_REASONING_NOTE="reasoning on, unrestricted budget"
    ;;
  *)
    echo "error: unknown model profile '$MODEL_PROFILE'" >&2
    echo "known profiles: qwen38-27b, qwen35-9b" >&2
    exit 2
    ;;
esac

MODEL_REPO="${MODEL_REPO:-$DEFAULT_MODEL_REPO}"
GGUF_FILE="${GGUF_FILE:-$DEFAULT_GGUF_FILE}"
MODEL_DIR="${MODEL_DIR:-$DEFAULT_MODEL_DIR}"
SERVED_NAME="${SERVED_NAME:-$DEFAULT_SERVED_NAME}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAXLEN="${MAXLEN:-$DEFAULT_MAXLEN}"
KV_K="${KV_K:-$DEFAULT_KV_K}"
KV_V="${KV_V:-$DEFAULT_KV_V}"
REASONING_EFFORT="${REASONING_EFFORT:-$DEFAULT_REASONING_EFFORT}"
NGL="${NGL:-999}"
THREADS="${THREADS:--1}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-512}"
INSTALL_DEPS="${INSTALL_DEPS:-1}"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

# Prebuilt llama.cpp release.  b13733 is the 2026-12-27 nightly (v1.2.0 line).
LLAMA_BUILD="${LLAMA_BUILD:-b13733}"
LLAMA_CUDA_FLAVOR="${LLAMA_CUDA_FLAVOR:-cuda-12.8}"
LLAMA_DIR="${LLAMA_DIR:-/opt/llama.cpp}"
LLAMA_BIN_DIR="$LLAMA_DIR/llama-${LLAMA_BUILD}"
LLAMA_SERVER="${LLAMA_SERVER:-$LLAMA_BIN_DIR/llama-server}"

log() { printf '[%s] %s\n' "$MODEL_PROFILE" "$*"; }

if [ "${DRY_RUN:-0}" = "1" ]; then
  cat <<EOF
profile=$MODEL_PROFILE
model_repo=$MODEL_REPO
gguf_file=$GGUF_FILE
model_dir=$MODEL_DIR
served_name=$SERVED_NAME
endpoint=http://$HOST:$PORT/v1
max_model_len=$MAXLEN
kv_k=$KV_K
kv_v=$KV_V
ngl=$NGL
llama_build=$LLAMA_BUILD
llama_cuda_flavor=$LLAMA_CUDA_FLAVOR
llama_server=$LLAMA_SERVER
reasoning_effort=${REASONING_EFFORT:-default}
reasoning_note=$DEFAULT_REASONING_NOTE
EOF
  exit 0
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader || true
  free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || true)"
  if [ -n "$free_mib" ] && [ "$free_mib" -lt "$DEFAULT_MIN_FREE_MIB" ] 2>/dev/null; then
    log "warning: only ${free_mib} MiB VRAM free; ${DEFAULT_MIN_FREE_MIB} MiB recommended for $MAXLEN context"
  fi
else
  log "warning: nvidia-smi not found; llama-server will fall back to CPU or fail CUDA init"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: $PYTHON not found" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# llama.cpp prebuilt binary (no CUDA toolkit / compilation required)
# ---------------------------------------------------------------------------
base="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}"
llama_tgz="llama-${LLAMA_BUILD}-bin-ubuntu-${LLAMA_CUDA_FLAVOR}-x64.tar.gz"
cudart_tgz="cudart-llama-${LLAMA_BUILD}-bin-ubuntu-${LLAMA_CUDA_FLAVOR}-x64.tar.gz"
cuda_major="${LLAMA_CUDA_FLAVOR#cuda-}"
cuda_major="${cuda_major%%.*}"

if [ ! -x "$LLAMA_SERVER" ]; then
  if [ "$INSTALL_DEPS" != "1" ]; then
    echo "error: llama-server not found at $LLAMA_SERVER (INSTALL_DEPS=0)" >&2
    echo "       set LLAMA_SERVER=/path/to/llama-server or LLAMA_BUILD/LLAMA_DIR" >&2
    exit 1
  fi
  command -v curl >/dev/null 2>&1 || { echo "error: curl is required to download llama.cpp" >&2; exit 1; }
  command -v tar >/dev/null 2>&1 || { echo "error: tar is required to unpack llama.cpp" >&2; exit 1; }
  mkdir -p "$LLAMA_DIR"
  log "downloading llama.cpp ${LLAMA_BUILD} (${LLAMA_CUDA_FLAVOR})"
  curl -fL --retry 5 --retry-delay 3 -o "$LLAMA_DIR/$llama_tgz" "$base/$llama_tgz"
  tar -xzf "$LLAMA_DIR/$llama_tgz" -C "$LLAMA_DIR"
  rm -f "$LLAMA_DIR/$llama_tgz"
  if [ ! -x "$LLAMA_BIN_DIR/llama-server" ]; then
    found="$(find "$LLAMA_DIR" -maxdepth 2 -type f -name llama-server -perm -111 | head -n1 || true)"
    if [ -z "$found" ]; then
      echo "error: llama-server not found after extracting $llama_tgz" >&2
      exit 1
    fi
    LLAMA_BIN_DIR="$(dirname "$found")"
    LLAMA_SERVER="$found"
  fi
fi

# The release binary has $ORIGIN rpath; keep the bundled CUDA runtime next to it.
if [ "$LLAMA_SERVER" = "$LLAMA_BIN_DIR/llama-server" ] && [ ! -f "$LLAMA_BIN_DIR/libcudart.so.${cuda_major}" ]; then
  if [ "$INSTALL_DEPS" != "1" ]; then
    echo "error: bundled CUDA runtime missing beside $LLAMA_SERVER (INSTALL_DEPS=0)" >&2
    exit 1
  fi
  command -v curl >/dev/null 2>&1 || { echo "error: curl is required to download CUDA runtime" >&2; exit 1; }
  log "downloading bundled CUDA runtime libraries"
  curl -fL --retry 5 --retry-delay 3 -o "$LLAMA_DIR/$cudart_tgz" "$base/$cudart_tgz"
  tar -xzf "$LLAMA_DIR/$cudart_tgz" -C "$LLAMA_BIN_DIR" --strip-components=1
  rm -f "$LLAMA_DIR/$cudart_tgz"
fi

if [ ! -x "$LLAMA_SERVER" ]; then
  echo "error: llama-server is not executable: $LLAMA_SERVER" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# Model download (GGUF includes tokenizer + chat template)
# ---------------------------------------------------------------------------
if ! "$PYTHON" -c "import huggingface_hub" >/dev/null 2>&1; then
  if [ "$INSTALL_DEPS" = "1" ]; then
    log "installing huggingface_hub"
    "$PYTHON" -m pip install -U "huggingface_hub[cli]"
  else
    echo "error: huggingface_hub is required to download the GGUF (INSTALL_DEPS=0)" >&2
    exit 1
  fi
fi

mkdir -p "$MODEL_DIR"
GGUF_PATH="$MODEL_DIR/$GGUF_FILE"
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

# ---------------------------------------------------------------------------
# Serve
# ---------------------------------------------------------------------------
ARGS=(
  -m "$GGUF_PATH"
  --alias "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  -c "$MAXLEN"
  -np 1
  -ngl "$NGL"
  -fa on
  -ctk "$KV_K"
  -ctv "$KV_V"
  -b "$BATCH"
  -ub "$UBATCH"
  -t "$THREADS"
  --jinja
  --reasoning on
  --reasoning-format deepseek
  --reasoning-budget -1
  --chat-template-kwargs '{"enable_thinking": true}'
  --fit off
)
if [ -n "$REASONING_EFFORT" ]; then
  ARGS+=(--reasoning-effort "$REASONING_EFFORT")
fi

log "starting llama-server: model=$SERVED_NAME ctx=$MAXLEN kv=${KV_K}/${KV_V} ngl=$NGL"
log "reasoning: $DEFAULT_REASONING_NOTE; format=deepseek"
log "endpoint will be http://$HOST:$PORT/v1"
exec "$LLAMA_SERVER" "${ARGS[@]}" "${EXTRA_ARGS[@]}"
