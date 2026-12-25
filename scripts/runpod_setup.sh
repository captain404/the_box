#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[setup] project: $ROOT"

if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
  $SUDO apt-get update
  $SUDO apt-get install -y bubblewrap python3 python3-venv python3-pip curl jq
else
  echo "[setup] apt-get not found; install bubblewrap and Python 3.10+ manually"
fi

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --upgrade pip
pip install -e .

echo "[setup] checking bubblewrap"
if bwrap --unshare-all --ro-bind / / -- /bin/true 2>/dev/null; then
  echo "[setup] bwrap OK"
else
  echo "[setup] WARNING: bwrap cannot create a user namespace on this pod."
  echo "[setup] Do not run a real generation with --sandbox subprocess."
fi

echo "[setup] running acceptance checks"
python -m box acceptance

cat <<'EOF'

Next:
  1. start vLLM (see scripts/start_vllm.sh)
  2. python -m box init --run-id run01 --model <served-name>
  3. python -m box doctor --run-id run01
  4. python -m box run --run-id run01 --gen 0 --minutes 10
EOF
