#!/usr/bin/env bash
# opposite lane labels from oncoming vehicles
# usage: bash scripts/opposite_tracks.sh <screen|labels|audit|score>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  screen) $PY -m labelling.autolabel.opposite_from_tracks screen ;;
  labels)
    $PY -m labelling.autolabel.opposite_from_tracks tracks --workers "${WORKERS:-4}" | grep --line-buffered -v "^recording\|not accepted"
    $PY -m labelling.autolabel.opposite_from_tracks report | grep -v "^recording\|not accepted" ;;
  audit) $PY -m labelling.autolabel.opposite_from_tracks audit | tail -1 ;;
  score) $PY -m labelling.autolabel.opposite_from_tracks score ;;
  *) echo "usage: $0 screen | labels | audit | score" >&2; exit 2 ;;
esac
