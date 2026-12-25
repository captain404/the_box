#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:-run01}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p "runs/$RUN_ID"
exec python -m box.verifier \
  --socket "runs/$RUN_ID/verifier.sock" \
  --key-file secrets/verifier.key \
  --log "runs/$RUN_ID/verifier.log"
