#!/usr/bin/env bash
# P5 hand-label set, on the CPU VM with the data disk at /workspace.
#   bash scripts/p5_testset.sh fetch   # held-out METEOR videos by range reads (resumable: finished videos are skipped)
#   bash scripts/p5_testset.sh sheet   # day/night thumbnails per clip -> runs/p5/conditions, results/clip_conditions.csv
#   bash scripts/p5_testset.sh draw    # ordered val/test frames for hand labelling -> data/p5_val, data/p5_test
#   bash scripts/p5_testset.sh check   # label progress, oncoming count, self-agreement -> results/p5.json
#   bash scripts/p5_testset.sh lockbox # hash the finished test set and move it to data/lockbox
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  fetch) $PY labelling/p5_testset.py fetch ;;
  sheet) $PY labelling/p5_testset.py sheet ;;
  draw) $PY labelling/p5_testset.py draw ;;
  check) $PY labelling/p5_testset.py check ;;
  lockbox) $PY labelling/p5_testset.py lockbox ;;
  *) echo "usage: $0 fetch | sheet | draw | check | lockbox" >&2; exit 2 ;;
esac
