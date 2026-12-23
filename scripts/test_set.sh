#!/usr/bin/env bash
# draw, check and lock the hand-labelled frames
# usage: bash scripts/test_set.sh <fetch|sheet|draw|check|lockbox>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  fetch) $PY -m labelling.handlabel.test_set fetch ;;
  sheet) $PY -m labelling.handlabel.test_set sheet ;;
  draw) $PY -m labelling.handlabel.test_set draw ;;
  check) $PY -m labelling.handlabel.test_set check ;;
  lockbox) $PY -m labelling.handlabel.test_set lockbox ;;
  *) echo "usage: $0 fetch | sheet | draw | check | lockbox" >&2; exit 2 ;;
esac
