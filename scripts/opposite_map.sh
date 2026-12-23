#!/usr/bin/env bash
# opposite lane from a road map
# usage: bash scripts/opposite_map.sh <data|val|test>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-laptop/bin/python}
case "${1:-}" in
  data)
    $PY -m labelling.autolabel.road_map gps
    URL=$($PY -c "from labelling.autolabel import road_map; print(road_map.EXTRACT_URL)")
    mkdir -p data/raw/osm
    [ -f "data/raw/osm/${URL##*/}" ] || { curl -fL "$URL" -o data/raw/osm/part.tmp && mv data/raw/osm/part.tmp "data/raw/osm/${URL##*/}"; }
    $PY -m labelling.autolabel.road_map tiles ;;
  val)
    $PY -m labelling.autolabel.road_map offset
    $PY -m labelling.autolabel.road_map check
    $PY -m evaluation.score_road_map --split val ;;
  test) $PY -m evaluation.score_road_map --split test ;;
  *) echo "usage: $0 data | val | test" >&2; exit 2 ;;
esac
