#!/usr/bin/env bash
# Rerun the configs affected by the BM25 title fix (hybrid onward). naive/closed_book are dense-only
# and were already produced by the same code path.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}
N=${N:-1000}
W=${W:-16}

for c in hybrid hybrid_rerank agentic agentic_verify; do
  echo "=== $c ($N questions) ==="
  "$PY" "$ROOT/scripts/run_eval.py" --config "$c" --n "$N" --workers "$W" \
    --out "$ROOT/results/preds_$c.jsonl" 2>&1 | tail -5
done
echo "REMAINING_CONFIGS_DONE"
