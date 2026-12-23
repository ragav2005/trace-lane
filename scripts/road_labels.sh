#!/usr/bin/env bash
# build the road labels
# usage: bash scripts/road_labels.sh <features|build|report>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  features) $PY -m labelling.autolabel.road features ;;
  build)    $PY -m labelling.autolabel.road build --shard "${2:-0}" "${3:-1}" ;;
  report)   $PY -m labelling.autolabel.road report ;;
  *) echo "usage: $0 features | build K N | report" >&2; exit 2 ;;
esac
