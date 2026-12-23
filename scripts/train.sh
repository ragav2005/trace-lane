#!/usr/bin/env bash
# train and score the ego and road model
# usage: bash scripts/train.sh <check|a|labels-c|c>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
W=$(nproc)
case "${1:-}" in
  check)
    for m in torch timm cv2 yaml skimage mlflow sqlalchemy; do $PY -c "import $m" 2>/dev/null && echo "ok   $m" || echo "MISSING $m"; done
    $PY -c "import torch; print('cuda', torch.cuda.is_available())"
    for d in runs/labels_p4/images runs/labels_p6/ego runs/labels_p6/road; do echo "$d: $(ls "$d" | wc -l) files (49182 expected)"; done
    for f in weights/PIDNet_S_ImageNet.pth.tar runs/labels_p4/manifest.csv data/virtual/idd/manifest.csv results/p7_baselines.json; do
      [ -f "$f" ] && echo "ok   $f" || echo "MISSING $f"; done
    $PY -c "
import yaml
from collections import Counter
from training.dataset import epoch_sample, frame_list
c = yaml.safe_load(open('configs/gates.yaml'))['p8_ego_road']
r = frame_list('runs/labels_p4/manifest.csv', 'results/p5_clip_conditions.csv', 'results/p6_ego_exclude.csv')
i = epoch_sample(r, c['group_share'], c['steps_per_epoch'] * c['batch'], c['seed'], 0)
print(len(r), 'frames', dict(Counter(x['group'] for x in r)))
print('one epoch', len(i), 'frames,', len(set(i)), 'different,', dict(Counter(r[k]['group'] for k in i)))"
    df -h . | tail -1 ;;
  a)
    $PY -m training.train --road runs/labels_p6/road --out runs/p8/a --workers "$W"
    $PY -m evaluation.score_model score --name a --weights runs/p8/a/final.pt ;;
  labels-c)
    $PY -m labelling.autolabel.road_classifier fit --workers "$W"
    $PY -m labelling.autolabel.road_classifier check
    $PY -m labelling.autolabel.road_classifier build --workers "$W" ;;
  c)
    n=$(find runs/labels_p8c/road -name '*.png' -size +0 | wc -l)
    [ "$n" -eq 49182 ] || { echo "runs/labels_p8c/road has $n of 49182 labels: run labels-c first" >&2; exit 1; }
    $PY -m training.train --road runs/labels_p8c/road --out runs/p8/c --workers "$W"
    $PY -m evaluation.score_model score --name c --weights runs/p8/c/final.pt
    $PY -m evaluation.score_model compare --first a --second c ;;
  *) echo "usage: $0 check | a | labels-c | c" >&2; exit 2 ;;
esac
