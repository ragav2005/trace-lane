#!/usr/bin/env bash
# build and audit the ego lane labels
# usage: bash scripts/ego_labels.sh <build|merge|report|audit>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
OUT=runs/labels_p4
GEO=("runs/p3_geometry_meteor/*_geometry.npz" "runs/p1_geometry_bengaluru/*_geometry.npz")
case "${1:-}" in
  build)  $PY -m labelling.autolabel.ego_lane build --geometry "${GEO[@]}" --out "$OUT" --shard "${2:-0}" "${3:-1}" ;;
  merge)  $PY -m labelling.autolabel.ego_lane merge --geometry "${GEO[@]}" --out "$OUT" ;;
  report) $PY -m labelling.autolabel.label_report report --out "$OUT" ;;
  audit)  $PY -m labelling.autolabel.label_report audit --out "$OUT" --geometry "${GEO[@]}" ;;
  *) echo "usage: $0 build K N | merge | report | audit" >&2; exit 2 ;;
esac
