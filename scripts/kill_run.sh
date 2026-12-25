#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${1:?usage: kill_run.sh <run-id>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -f "runs/$RUN_ID/verifier.pid" ]; then
  kill "$(cat "runs/$RUN_ID/verifier.pid")" 2>/dev/null || true
fi
pkill -f "box.verifier --socket runs/$RUN_ID" 2>/dev/null || true

# Guest processes are normally killed at death.  This catches a stuck bwrap
# whose command line contains this run's guest path.
pkill -f "bwrap.*runs/$RUN_ID" 2>/dev/null || true

echo "stopped verifier and any guest processes for runs/$RUN_ID"
