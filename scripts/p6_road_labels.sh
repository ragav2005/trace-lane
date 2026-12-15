#!/usr/bin/env bash
# P6 road labels over the P4 label set (runs/labels_p4) -> runs/labels_p6.
#   bash scripts/p6_road_labels.sh features   # GPU VM: DINOv2 similarity maps per clip; finished clips are skipped
#   bash scripts/p6_road_labels.sh build K N  # CPU: road + demoted ego PNGs, shard K of N (run N side by side)
#   bash scripts/p6_road_labels.sh report     # label statistics -> results/p6.json
# The validation gate runs on the laptop: python labelling/road_labels.py val
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  features) $PY labelling/road_labels.py features ;;
  build)    $PY labelling/road_labels.py build --shard "${2:-0}" "${3:-1}" ;;
  report)   $PY labelling/road_labels.py report ;;
  *) echo "usage: $0 features | build K N | report" >&2; exit 2 ;;
esac
