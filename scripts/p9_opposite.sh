#!/usr/bin/env bash
# P9 opposite-lane labels, from the repo root. Finished clips are skipped, so it can be restarted.
#   bash scripts/p9_opposite.sh screen   # extra clips with oncoming traffic -> results/p9_extra_clips.csv
#   bash scripts/p9_opposite.sh labels   # tracks and strips for the training and extra clips, then the report
#   bash scripts/p9_opposite.sh audit    # track cards; needs the videos of the drawn clips
#   bash scripts/p9_opposite.sh score    # after is_oncoming is filled in runs/labels_p9b/audit/tracks.csv
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  screen) $PY labelling/opposite_labels.py screen ;;
  labels)
    $PY labelling/opposite_labels.py tracks --workers "${WORKERS:-4}" | grep --line-buffered -v "^recording\|not accepted"
    $PY labelling/opposite_labels.py report | grep -v "^recording\|not accepted" ;;
  audit) $PY labelling/opposite_labels.py audit | tail -1 ;;
  score) $PY labelling/opposite_labels.py score ;;
  *) echo "usage: $0 screen | labels | audit | score" >&2; exit 2 ;;
esac
