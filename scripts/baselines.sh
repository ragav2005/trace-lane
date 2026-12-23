#!/usr/bin/env bash
# train and score the two baselines
# usage: bash scripts/baselines.sh <download|extract|check|weights|calib|build|train|eval>
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-geo/bin/python}
RAW=data/raw/idd
TAR=$RAW/idd_segmentation.tar.gz
IDD=${IDD:-$RAW/IDD_Segmentation}
VIRT=data/virtual/idd
RUN=runs/p7/idd_supervised
CS=weights/PIDNet_S_Cityscapes_val.pt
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
    $PY -m labelling.ingest.idd check --root "$IDD" ;;
  check)
    for m in torch cv2 yaml PIL geocalib mlflow sqlalchemy alembic; do
      $PY -c "import $m" 2>/dev/null && echo "ok   $m" || echo "MISSING $m"; done
    $PY -c "import torch; print('cuda', torch.cuda.is_available())"
    for f in "$CS" "$IN"; do [ -f "$f" ] && echo "ok   $f" || echo "MISSING $f (run: weights)"; done
    echo "validation frames: $(ls data/p5_val/*.jpg 2>/dev/null | grep -vc _future) images (50 labelled ones are needed)"
    $PY -m labelling.ingest.idd check --root "$IDD"
    df -h . | tail -1 ;;
  weights)
    bash scripts/learnability.sh weights
    [ -f "$CS" ] || curl -fsL --max-time 300 "$CS_URL" -o "$CS"
    echo "$CS_SHA  $CS" | sha256sum -c - || { echo "checksum mismatch: delete $CS and retry"; exit 1; } ;;
  calib) $PY -m labelling.ingest.idd calib --root "$IDD" --out "$VIRT" ;;
  build)
    $PY -m labelling.ingest.idd build --root "$IDD" --out "$VIRT" --workers "$(nproc)"
    $PY -m labelling.ingest.idd sheet --out "$VIRT" ;;
  train) $PY -m training.train_baseline --data "$VIRT" --pretrained "$IN" --out "$RUN" --workers "$(nproc)" ;;
  eval)
    $PY -m evaluation.score_baselines --name cityscapes_transfer --kind cityscapes --weights "$CS"
    $PY -m evaluation.score_baselines --name idd_supervised --kind road --weights "$RUN/final.pt"
    $PY -m evaluation.score_baselines --gate ;;
  *) echo "usage: $0 download | extract | check | weights | calib | build | train | eval" >&2; exit 2 ;;
esac
