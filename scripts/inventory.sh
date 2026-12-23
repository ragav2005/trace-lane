#!/usr/bin/env bash
# inventory every source video
# usage: bash scripts/inventory.sh <meteor|bengaluru|straight>
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-geo/bin/python
OUT=runs/p2_inventory
mkdir -p "$OUT/tmp"
case "${1:-}" in
  meteor)
    K="${2:-0}"; N="${3:-1}"
    $PY -m labelling.ingest.inventory meteor --worker "$K" --workers "$N" --tmp-dir "$OUT/tmp" \
      --out "$OUT/meteor_w$K.csv" 2>&1 | tee -a "$OUT/meteor_w$K.log" ;;
  bengaluru)
    $PY -m labelling.ingest.inventory bengaluru --out "$OUT/bengaluru.csv" 2>&1 | tee -a "$OUT/bengaluru.log" ;;
  straight)
    $PY -m labelling.ingest.inventory straight --out-dir runs/p2_straight 2>&1 | tee runs/p2_straight.log ;;
  *)
    sed -n 2,3p "$0"; exit 1 ;;
esac
