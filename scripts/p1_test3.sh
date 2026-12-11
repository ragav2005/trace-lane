#!/usr/bin/env bash
# P1 Test 3 (learnability) on the GPU VM, from the repo root. Run the steps in order:
#   bash scripts/p1_test3.sh check      # tools and packages the steps need (prints what is missing)
#   bash scripts/p1_test3.sh download   # the Bengaluru drives in $DRIVES that are not on disk yet (HF dataset)
#   bash scripts/p1_test3.sh chunks     # cut every drive into 60 s chunks (video + GPS CSV)
#   bash scripts/p1_test3.sh geometry   # geometry check + --save-geometry on every chunk (skips done chunks)
#   bash scripts/p1_test3.sh labels     # Bengaluru ego training set (YOLO11 boxes as ignore) + sheet.jpg
#   bash scripts/p1_test3.sh weights    # PIDNet-S ImageNet weights (official file, checksum-verified)
#   bash scripts/p1_test3.sh train      # PIDNet-S on the Bengaluru labels (resumes after an interruption)
#   bash scripts/p1_test3.sh frames     # the ordered METEOR test-frame candidates for hand labelling
# Attempt 2 (owner: add METEOR self-labels from drives that share no session with the test frames):
#   bash scripts/p1_test3.sh meteorclips  # seeded draw of $N_MET clips from the test-free sessions
#   bash scripts/p1_test3.sh meteorgeo    # extract + geometry (Plan C lens, f 1000, auto pitch) on them
#        (two workers: "meteorgeo 0 2" and "meteorgeo 1 2" in two tmux windows; clips already done are skipped)
#   bash scripts/p1_test3.sh labels2      # Bengaluru + Plan C-accepted METEOR ego training set + sheet.jpg
#   bash scripts/p1_test3.sh train2       # same model and recipe on the mixed set
# Learnability evaluation set (after Test 3; ego label = driven path; tolerance fixed in gates.yaml):
#   bash scripts/p1_test3.sh evalframes   # ordered METEOR candidates from never-trained drives, away from Test 3 frames
#   bash scripts/p1_test3.sh evalnight    # night top-up: clips near the night drives -> geometry -> data/p1_eval_night
# Hand labelling and scoring run on the laptop (hand_label_ego.py, eval/p1_learnability.py).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-geo/bin/python
BR="${BR:-data/raw/bengaluru/dataset/android}"
DRIVES="${DRIVES:-1652937970859 1653972957447 1654493684259}"   # owner: first drive + 2 long drives
CH="data/virtual/bengaluru_chunks"
GEO="runs/p1_geometry_bengaluru"
SET="data/labels/p1_bengaluru"
RUN="${RUN:-runs/p1_train/bengaluru_ego}"
M="data/raw/meteor/extracted/METEOR_Dataset"
N_MET="${N_MET:-60}"
MCLIPS="runs/p1_test3/meteor_train_clips.txt"
MGEO="runs/p1_geometry_meteor_train"
SET2="data/labels/p1_mixed"
RUN2="${RUN2:-runs/p1_train/mixed_ego}"
W_FILE="weights/PIDNet_S_ImageNet.pth.tar"
W_SHA="f96e2c96b1aca1400a6f54ac41093d98b4817f6008a5d869abe6248551a5f359"
W_URL="https://drive.usercontent.google.com/download?id=1Rr2vtrtTujGFohvg9AYbdfgjbWqFWXNQ&export=download&confirm=t"

# meteor_geo LISTFILE OUTDIR K NW: extract missing videos (worker 0 only), then geometry (Plan C lens, f 1000,
# auto pitch) on every NW-th clip from K. N workers in separate tmux windows split the list without overlap;
# each clip is processed exactly as with one worker. Clips with geometry are skipped.
meteor_geo() {
  local LIST="$1" OUTD="$2" K="$3" NW="$4" I=-1 C MISSING=""
  mkdir -p "$OUTD"
  local CLIPS; CLIPS=$(cat "$LIST")
  for C in $CLIPS; do [ -f "$M/Raw Videos/$C.MP4" ] || MISSING="$MISSING $C"; done
  [ -n "$MISSING" ] && [ "$K" = 0 ] && $PY labelling/extract_meteor_split.py --clips $MISSING 2>&1 | tail -3
  for C in $CLIPS; do
    I=$((I + 1)); [ $((I % NW)) -eq "$K" ] || continue
    echo "== $C"
    if [ -f "$OUTD/meteor_${C}_geometry.npz" ]; then echo "geometry exists, skipped"; continue; fi
    [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing"; continue; }
    $PY labelling/p1_geometry_check.py --dataset meteor --video "$M/Raw Videos/$C.MP4" \
      --meta "$M/Frame XML Annotations/$C.zip" --out-dir "$OUTD" --calib lens --lens-file runs/meteor_lens/lens_f1000.json \
      --virtual-pitch auto --save-geometry --tag "_${C}" 2>&1 | tee "$OUTD/meteor_${C}.log" | grep -E "OVERALL|geometry ->|Traceback|Error"
  done
}

case "${1:-}" in
  check)
    for t in ffmpeg ffprobe; do command -v $t >/dev/null && echo "ok   $t" || echo "MISSING $t  (sudo apt-get install -y ffmpeg)"; done
    for m in torch cv2 yaml ultralytics; do
      $PY -c "import $m" 2>/dev/null && echo "ok   $m" || echo "MISSING $m  ($PY -m pip install ultralytics==8.3.20)"; done
    $PY -c "import huggingface_hub" 2>/dev/null && echo "ok   huggingface_hub" || echo "MISSING huggingface_hub  ($PY -m pip install huggingface_hub)"
    $PY -c "import torch; print('cuda', torch.cuda.is_available(), torch.__version__)"
    for D in $DRIVES; do ls "$BR/$D/$D.mp4" "$BR/$D/$D.csv" 2>&1; done ;;
  download)
    for D in $DRIVES; do
      for F in "$D.mp4" "$D.csv"; do
        [ -f "$BR/$D/$F" ] && { echo "have $F"; continue; }
        $PY -c "from huggingface_hub import hf_hub_download as h; print(h(repo_id='AdityaNG/BengaluruDrivingDatasetRaw', repo_type='dataset', filename='dataset/android/$D/$F', local_dir='data/raw/bengaluru'))"
      done
    done ;;
  chunks)
    for D in $DRIVES; do
      $PY labelling/bengaluru_chunks.py --video "$BR/$D/$D.mp4" --csv "$BR/$D/$D.csv" --out "$CH"
    done ;;
  geometry)
    mkdir -p "$GEO"
    for V in "$CH"/*_c*.mp4; do
      C=$(basename "$V" .mp4)
      case "$C" in *.part) continue ;; esac  # unfinished chunk from an interrupted run
      echo "== $C"
      if [ -f "$GEO/bengaluru_${C}_geometry.npz" ]; then echo "geometry exists, skipped"; continue; fi
      $PY labelling/p1_geometry_check.py --dataset bengaluru --video "$V" --meta "$CH/$C.csv" --out-dir "$GEO" \
        --save-geometry --tag "_$C" 2>&1 | tee "$GEO/bengaluru_${C}.log" | grep -E "GPS time offset|geometry ->|OVERALL|Traceback|Error"
    done ;;
  labels)
    rm -rf "$SET"  # rebuilt from scratch: the label definition lives in configs/gates.yaml
    $PY labelling/ego_labels.py build --geometry "$GEO/*_geometry.npz" --out "$SET" ;;
  weights)
    mkdir -p weights
    [ -f "$W_FILE" ] || curl -sL --max-time 300 "$W_URL" -o "$W_FILE"
    echo "$W_SHA  $W_FILE" | sha256sum -c - || { echo "checksum mismatch: delete $W_FILE and retry"; exit 1; } ;;
  train)
    $PY training/train_p1.py --data "$SET" --pretrained "$W_FILE" --out "$RUN" ;;
  frames)
    $PY labelling/p1_test3_frames.py --geometry "runs/p1_geometry_labels/*_geometry.npz" \
      "runs/p1_geometry_oncoming/*_geometry.npz" --out data/p1_test3 ;;
  meteorclips)
    $PY labelling/p1_meteor_train_clips.py --eligible runs/plan_c/eligible_clips.txt --test-order data/p1_test3/order.csv \
      --n "$N_MET" --out "$MCLIPS" ;;
  meteorgeo)
    meteor_geo "$MCLIPS" "$MGEO" "${2:-0}" "${3:-1}" ;;
  labels2)
    rm -rf "$SET2"
    $PY labelling/ego_labels.py build --geometry "$GEO/*_geometry.npz" "$MGEO/*_geometry.npz" --out "$SET2" ;;
  train2)
    $PY training/train_p1.py --data "$SET2" --pretrained "$W_FILE" --out "$RUN2" ;;
  evalframes)
    # Plan C clips of the Test 3 sessions (no training clip comes from them), >= 10 s from any Test 3 candidate
    $PY labelling/p1_test3_frames.py --geometry "runs/p1_geometry_labels/*_geometry.npz" \
      "runs/p1_geometry_oncoming/*_geometry.npz" --out data/p1_eval --n-day 45 --n-night 15 --per-clip 4 \
      --min-gap-s 5 --seed 4 --exclude-order data/p1_test3/order.csv --exclude-gap-s 10 --exclude-clips "$MCLIPS" ;;
  evalnight)
    # 15 night frames for the evaluation set: clips near the night drives found by evalframes (fixed rule),
    # geometry on them, then a night-only draw (away from Test 3 and from data/p1_eval frames)
    $PY labelling/p1_eval_night_clips.py --eligible runs/plan_c/eligible_clips.txt --night-order data/p1_eval/order.csv \
      --have "runs/p1_geometry_labels/*_geometry.npz" "runs/p1_geometry_oncoming/*_geometry.npz" \
      --exclude-clips "$MCLIPS" --out runs/p1_test3/eval_night_clips.txt
    meteor_geo runs/p1_test3/eval_night_clips.txt runs/p1_geometry_evalnight 0 1
    $PY labelling/p1_test3_frames.py --geometry "runs/p1_geometry_labels/*_geometry.npz" \
      "runs/p1_geometry_oncoming/*_geometry.npz" "runs/p1_geometry_evalnight/*_geometry.npz" --out data/p1_eval_night \
      --n-day 0 --n-night 15 --per-clip 4 --min-gap-s 5 --seed 4 --exclude-order data/p1_test3/order.csv \
      data/p1_eval/order.csv --exclude-gap-s 10 --exclude-clips "$MCLIPS" ;;
  egoaudit)
    # Test 2 (ego) redrawn under the 30 m label definition: the same Plan C clips, a fresh 100-frame audit
    rm -rf runs/labels_p1/ego30
    $PY labelling/ego_labels.py audit --geometry "runs/p1_geometry_labels/*_geometry.npz" --out runs/labels_p1/ego30 ;;
  *) echo "usage: $0 check|download|chunks|geometry|labels|weights|train|frames|egoaudit|meteorclips|meteorgeo|labels2|train2|evalframes|evalnight"; exit 2 ;;
esac
