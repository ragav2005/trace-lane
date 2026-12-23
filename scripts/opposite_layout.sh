#!/usr/bin/env bash
# opposite lane from road layout tags
# usage: bash scripts/opposite_layout.sh <check|train>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  check)
    for d in runs/labels_p4/images runs/labels_p6/ego runs/labels_p8c/road; do echo "$d: $(ls "$d" | wc -l) files (49182 expected)"; done
    for f in weights/PIDNet_S_ImageNet.pth.tar runs/p8/c/final.pt runs/labels_p8c/probe.npz results/p9_clip_layout.csv; do
      [ -f "$f" ] && echo "ok   $f" || { echo "MISSING $f" >&2; exit 1; }; done
    $PY -c "
import yaml
from collections import Counter
from training.dataset import epoch_sample, frame_list
g = yaml.safe_load(open('configs/gates.yaml'))
c = g['p8_ego_road']
r = frame_list('runs/labels_p4/manifest.csv', 'results/p5_clip_conditions.csv', 'results/p6_ego_exclude.csv', 'results/p9_clip_layout.csv', g['p9_layout'])
i = epoch_sample(r, c['group_share'], c['steps_per_epoch'] * c['batch'], c['seed'], 0)
print('one epoch', len(i), 'frames by layout:', sorted(Counter((r[k]['group'], r[k]['layout']) for k in i).items()))"
    $PY -m labelling.autolabel.opposite_from_layout sheet
    $PY -m labelling.autolabel.opposite_from_layout check ;;
  train)
    $PY -m training.train --road runs/labels_p8c/road --layout results/p9_clip_layout.csv --out runs/p9/opposite --workers "$(nproc)"
    $PY -m evaluation.score_opposite --weights runs/p9/opposite/final.pt ;;
  *) echo "usage: $0 check | train" >&2; exit 2 ;;
esac
