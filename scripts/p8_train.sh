#!/usr/bin/env bash
# P8 ego + road model, from the repo root on the GPU VM. Every step can be repeated after a preemption.
#   bash scripts/p8_train.sh check      # files, packages and frame counts (nothing is written)
#   bash scripts/p8_train.sh a          # version A: train on the P6 labels, then score
#   bash scripts/p8_train.sh b          # version B: fill undecided road with A, train again, score, compare with A
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
W=$(nproc)
case "${1:-}" in
  check)
    for m in torch cv2 yaml mlflow sqlalchemy; do $PY -c "import $m" 2>/dev/null && echo "ok   $m" || echo "MISSING $m"; done
    $PY -c "import torch; print('cuda', torch.cuda.is_available())"
    for d in runs/labels_p4/images runs/labels_p6/ego runs/labels_p6/road; do echo "$d: $(ls "$d" | wc -l) files (49182 expected)"; done
    for f in weights/PIDNet_S_ImageNet.pth.tar runs/labels_p4/manifest.csv data/virtual/idd/manifest.csv results/p7.json; do
      [ -f "$f" ] && echo "ok   $f" || echo "MISSING $f"; done
    PYTHONPATH=training $PY -c "
import yaml
from collections import Counter
from p8_data import epoch_sample, frame_list
c = yaml.safe_load(open('configs/gates.yaml'))['p8_ego_road']
r = frame_list('runs/labels_p4/manifest.csv', 'results/clip_conditions.csv', 'results/p6_ego_exclude.csv')
i = epoch_sample(r, c['group_share'], c['steps_per_epoch'] * c['batch'], c['seed'], 0)
print(len(r), 'frames', dict(Counter(x['group'] for x in r)))
print('one epoch', len(i), 'frames,', len(set(i)), 'different,', dict(Counter(r[k]['group'] for k in i)))"
    df -h . | tail -1 ;;
  a)
    $PY training/train_p8.py --road runs/labels_p6/road --out runs/p8/a --workers "$W"
    $PY eval/p8_eval.py score --name a --weights runs/p8/a/final.pt ;;
  b)
    $PY training/p8_relabel.py --model runs/p8/a/final.pt --out runs/labels_p8b --workers "$W"
    $PY training/train_p8.py --road runs/labels_p8b/road --out runs/p8/b --workers "$W"
    $PY eval/p8_eval.py score --name b --weights runs/p8/b/final.pt
    $PY eval/p8_eval.py compare --first a --second b ;;
  *) echo "usage: $0 check | a | b" >&2; exit 2 ;;
esac
