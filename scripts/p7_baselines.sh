#!/usr/bin/env bash
# P7 baselines, from the repo root on a VM. Every step can be repeated: finished work is skipped or continued.
#   IDD_URL='<link>' bash scripts/p7_baselines.sh download   # CPU: IDD Segmentation Part I (18.5 GB); resumes
#   bash scripts/p7_baselines.sh extract   # CPU: unpack and count the images
#   bash scripts/p7_baselines.sh check     # packages, weights, GPU, frame counts (prints what is missing)
#   bash scripts/p7_baselines.sh weights   # PIDNet-S ImageNet + Cityscapes weights (official, sha256 pinned)
#   bash scripts/p7_baselines.sh calib     # GPU: focal length per IDD drive (look at it before build)
#   bash scripts/p7_baselines.sh build     # CPU: IDD on the virtual camera + sheet.jpg (look at it before train)
#   bash scripts/p7_baselines.sh train     # GPU: supervised PIDNet-S; continues after a preemption
#   bash scripts/p7_baselines.sh eval      # both baselines + gate -> results/p7.json
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
RAW=data/raw/idd
TAR=$RAW/idd_segmentation.tar.gz
IDD=${IDD:-$RAW/IDD_Segmentation}
VIRT=data/virtual/idd
RUN=runs/p7/idd_supervised
CS=weights/PIDNet_S_Cityscapes_val.pt     # trained on the Cityscapes train split
CS_SHA=b51aa935bdb64a0779d776f38267fd49f7cce59413910abbbf0a74934b3d7c01
CS_URL="https://drive.usercontent.google.com/download?id=1wnMVQOmTEkSm8dB2A9TsSHG-yCgpGN0b&export=download&confirm=t"
IN=weights/PIDNet_S_ImageNet.pth.tar
case "${1:-}" in
  download)
    mkdir -p "$RAW"
    curl -fL --retry 5 -C - "${IDD_URL:?set IDD_URL to the link copied from the IDD download page}" -o "$TAR"
    ls -lh "$TAR"; file "$TAR" ;;
  extract)
    tar xzf "$TAR" -C "$RAW"
    ls "$RAW"
    $PY labelling/idd_prep.py check --root "$IDD" ;;
  check)
    for m in torch cv2 yaml PIL geocalib mlflow sqlalchemy alembic; do
      $PY -c "import $m" 2>/dev/null && echo "ok   $m" || echo "MISSING $m"; done
    $PY -c "import torch; print('cuda', torch.cuda.is_available())"
    for f in "$CS" "$IN"; do [ -f "$f" ] && echo "ok   $f" || echo "MISSING $f (run: weights)"; done
    echo "validation frames: $(ls data/p5_val/*.jpg 2>/dev/null | grep -vc _future) images (50 labelled ones are needed)"
    $PY labelling/idd_prep.py check --root "$IDD"
    df -h . | tail -1 ;;
  weights)
    bash scripts/p1_test3.sh weights
    [ -f "$CS" ] || curl -fsL --max-time 300 "$CS_URL" -o "$CS"
    echo "$CS_SHA  $CS" | sha256sum -c - || { echo "checksum mismatch: delete $CS and retry"; exit 1; } ;;
  calib) $PY labelling/idd_prep.py calib --root "$IDD" --out "$VIRT" ;;
  build)
    $PY labelling/idd_prep.py build --root "$IDD" --out "$VIRT" --workers "$(nproc)"
    $PY labelling/idd_prep.py sheet --out "$VIRT" ;;
  train) $PY training/train_idd.py --data "$VIRT" --pretrained "$IN" --out "$RUN" --workers "$(nproc)" ;;
  eval)
    $PY eval/road_eval.py --name cityscapes_transfer --kind cityscapes --weights "$CS"
    $PY eval/road_eval.py --name idd_supervised --kind road --weights "$RUN/final.pt"
    $PY eval/road_eval.py --gate ;;
  *) echo "usage: $0 download | extract | check | weights | calib | build | train | eval" >&2; exit 2 ;;
esac
