#!/usr/bin/env bash
# P2 data ingest on a VM, from the repo root (CPU only; no GPU needed). Run the steps in order:
#   bash scripts/p2_ingest.sh meteor [K N]   # inventory every METEOR clip from the split archive (worker K of N;
#                                            #   run N copies in tmux windows; finished clips are skipped)
#   bash scripts/p2_ingest.sh bengaluru      # inventory the Bengaluru drive videos on disk
#   bash scripts/p2_ingest.sh straight       # straight-line check after undistortion: 16 METEOR + 4 Bengaluru frames
# Summary (results/p2_inventory.csv, candidates) runs on the laptop from runs/p2_inventory/*.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-geo/bin/python
OUT=runs/p2_inventory
mkdir -p "$OUT/tmp"
case "${1:-}" in
  meteor)
    K="${2:-0}"; N="${3:-1}"
    $PY labelling/p2_inventory.py meteor --worker "$K" --workers "$N" --tmp-dir "$OUT/tmp" \
      --out "$OUT/meteor_w$K.csv" 2>&1 | tee -a "$OUT/meteor_w$K.log" ;;
  bengaluru)
    $PY labelling/p2_inventory.py bengaluru --out "$OUT/bengaluru.csv" 2>&1 | tee -a "$OUT/bengaluru.log" ;;
  straight)
    $PY labelling/p2_inventory.py straight --out-dir runs/p2_straight 2>&1 | tee runs/p2_straight.log ;;
  *)
    sed -n 2,7p "$0"; exit 1 ;;
esac
