#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:?usage: collect_run.sh <run-id>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="runs/${RUN_ID}-archive.tar.gz"
if [ ! -d "runs/$RUN_ID" ]; then
  echo "no such run: runs/$RUN_ID" >&2
  exit 1
fi

# The ledger key is deliberately not inside the archive.  Keep it separately.
tar -czf "$OUT" "runs/$RUN_ID"
echo "wrote $OUT"
echo "ledger key: secrets/ledger.key (keep separate; needed to re-verify)"
