#!/usr/bin/env bash
# P9 opposite lane from the ego + road model and a road map, from the repo root on the laptop. Every step can be repeated.
#   bash scripts/p9_map.sh data    # GPS tracks; roads around them from a southern India OpenStreetMap extract (0.6 GB)
#   bash scripts/p9_map.sh val     # offset fit, map against the layout tags, score on the 50 validation frames
#   bash scripts/p9_map.sh test    # score on the test frames, once
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-laptop/bin/python}
case "${1:-}" in
  data)
    $PY labelling/road_map.py gps
    URL=$($PY -c "import sys; sys.path.insert(0, 'labelling'); import road_map; print(road_map.EXTRACT_URL)")
    mkdir -p data/raw/osm
    [ -f "data/raw/osm/${URL##*/}" ] || { curl -fL "$URL" -o data/raw/osm/part.tmp && mv data/raw/osm/part.tmp "data/raw/osm/${URL##*/}"; }
    $PY labelling/road_map.py tiles ;;
  val)
    $PY labelling/road_map.py offset
    $PY labelling/road_map.py check
    $PY eval/p9_map_eval.py --split val ;;
  test) $PY eval/p9_map_eval.py --split test ;;
  *) echo "usage: $0 data | val | test" >&2; exit 2 ;;
esac
