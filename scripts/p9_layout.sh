#!/usr/bin/env bash
# P9 opposite lane from road layout tags, from the repo root on a VM. Every step can be repeated after a stop.
#   bash scripts/p9_layout.sh check     # files and frame counts, label check on the validation frames, label sheet
#   bash scripts/p9_layout.sh train     # ego + road + opposite lane, then the comparison with its limits
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
case "${1:-}" in
  check)
    for d in runs/labels_p4/images runs/labels_p6/ego runs/labels_p8c/road; do echo "$d: $(ls "$d" | wc -l) files (49182 expected)"; done
    for f in weights/PIDNet_S_ImageNet.pth.tar runs/p8/c/final.pt runs/labels_p8c/probe.npz results/clip_layout.csv; do
      [ -f "$f" ] && echo "ok   $f" || { echo "MISSING $f" >&2; exit 1; }; done
    PYTHONPATH=training $PY -c "
import yaml
from collections import Counter
from p8_data import epoch_sample, frame_list
g = yaml.safe_load(open('configs/gates.yaml'))
c = g['p8_ego_road']
r = frame_list('runs/labels_p4/manifest.csv', 'results/clip_conditions.csv', 'results/p6_ego_exclude.csv', 'results/clip_layout.csv', g['p9_layout'])
i = epoch_sample(r, c['group_share'], c['steps_per_epoch'] * c['batch'], c['seed'], 0)
print('one epoch', len(i), 'frames by layout:', sorted(Counter((r[k]['group'], r[k]['layout']) for k in i).items()))"
    $PY labelling/opposite_layout.py sheet
    $PY labelling/opposite_layout.py check ;;
  train)
    $PY training/train_p8.py --road runs/labels_p8c/road --layout results/clip_layout.csv --out runs/p9/opposite --workers "$(nproc)"
    $PY eval/p9_eval.py --weights runs/p9/opposite/final.pt ;;
  *) echo "usage: $0 check | train" >&2; exit 2 ;;
esac
