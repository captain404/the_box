#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m box init --run-id local --model demo
python -m box acceptance
python -m box demo --run-id local --time-scale 50 --minutes 2

echo
echo "demo result: runs/local/gen_000/result.json"
echo "ledger:      runs/local/ledger.jsonl"
