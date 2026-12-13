#!/usr/bin/env bash
# P4 ego-label set, on the CPU VM with the data disk at /workspace.
#   bash scripts/p4_labels.sh build K N   # shard K of N (run N of them side by side); finished clips are skipped
#   bash scripts/p4_labels.sh merge       # manifest.csv (the last shard to finish also does this)
#   bash scripts/p4_labels.sh report      # rejection report + horizon check over every label -> results/p4.json
#   bash scripts/p4_labels.sh audit       # 100 stratified + 20 slope/bump frames -> runs/labels_p4/audit
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
OUT=runs/labels_p4
GEO=("runs/p3_geometry_meteor/*_geometry.npz" "runs/p1_geometry_bengaluru/*_geometry.npz")
case "${1:-}" in
  build)  $PY labelling/ego_labels.py build --geometry "${GEO[@]}" --out "$OUT" --shard "${2:-0}" "${3:-1}" ;;
  merge)  $PY labelling/ego_labels.py merge --geometry "${GEO[@]}" --out "$OUT" ;;
  report) $PY labelling/p4_labels.py report --out "$OUT" ;;
  audit)  $PY labelling/p4_labels.py audit --out "$OUT" --geometry "${GEO[@]}" ;;
  *) echo "usage: $0 build K N | merge | report | audit" >&2; exit 2 ;;
esac
