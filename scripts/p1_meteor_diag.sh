#!/usr/bin/env bash
# P1 Test 1 runs on the GPU VM (from the repo root). Usage:
#   bash scripts/p1_meteor_diag.sh bengaluru  # official Bengaluru clip under the current gates
#   bash scripts/p1_meteor_diag.sh rerun      # the 4 METEOR clips studied so far (DPVO, 15 fps)
#   bash scripts/p1_meteor_diag.sh sample     # 10 random usable-GPS METEOR clips (seed 0): pooled yield
#   bash scripts/p1_meteor_diag.sh summary    # one table + pooled usable yield for every report in $OUT
#   bash scripts/p1_meteor_diag.sh focal      # (diagnostic) DPVO focal sweep on two turning clips
#   bash scripts/p1_meteor_diag.sh mast3r30   # (diagnostic) MASt3R-SLAM on 30 fps frames
#   bash scripts/p1_meteor_diag.sh lensshape  # fixed METEOR lens, step 1: shape from straight edges (CPU)
#   bash scripts/p1_meteor_diag.sh lensscale  # step 2: focal from image yaw vs GPS course on held-out turn clips (CPU)
#   bash scripts/p1_meteor_diag.sh lensrerun  # the same 14 clips (rerun + sample) with the fixed lens -> $OUT (default v8)
#   bash scripts/p1_meteor_diag.sh lensfixed  # lens at a fixed focal (LENS_F, default 1000; LENS_PITCH=auto re-aims) -> v9/v10
#   bash scripts/p1_meteor_diag.sh planc      # Plan C: fresh 30-clip sample, usable-hours estimate vs target
#   bash scripts/p1_meteor_diag.sh plancscore # re-score the Plan C sample under the current gates (no rerun)
#   bash scripts/p1_meteor_diag.sh egolabels  # Test 2 (ego): geometry + labels on Plan C clips, 100-frame audit sheets
#   bash scripts/p1_meteor_diag.sh oncoming   # Test 2 (oncoming): classify METEOR tracks, side check, 30 track cards
#   bash scripts/p1_meteor_diag.sh audit      # GPS cadence over every XML zip + video/clock timing for clips on disk (CPU)
set -uo pipefail
cd "$(dirname "$0")/.."
M="${M:-data/raw/meteor/extracted/METEOR_Dataset}"
B="${B:-data/raw/bengaluru/dataset/android/1652937970859}"
OUT="${OUT:-runs/p1_geometry_v6}"
SEED="${SEED:-0}"
PY=.venv-geo/bin/python
LENS_DIR="${LENS_DIR:-runs/meteor_lens}"
STUDIED="REC_2020_07_12_02_51_27_F REC_2021_01_29_23_24_42_F REC_2020_09_09_19_33_43_F REC_2020_10_12_17_51_12_F"
# The 10 clips drawn by `sample` (seed 0) for v6/v7, pinned: the GPS reader fix can change which clips the
# seeded draw picks, and v8 must be scored on the same clips to be comparable.
SAMPLE10="REC_2020_09_08_04_52_57_F REC_2020_09_08_05_26_32_F REC_2020_09_09_19_53_16_F REC_2020_10_10_19_37_20_F REC_2020_10_11_05_19_02_F REC_2020_10_11_07_34_10_F REC_2020_10_29_02_31_04_F REC_2021_01_04_03_55_48_F REC_2021_01_28_20_46_04_F REC_2021_01_28_21_19_01_F"
# The 12 held-out turn clips the lens scale step ran on (lensscale), also kept out of the Plan C sample.
LENSSCALE12="REC_2020_10_12_18_35_55_F REC_2021_01_28_21_17_01_F REC_2020_10_29_00_40_12_F REC_2021_01_28_21_15_01_F REC_2021_01_04_03_45_56_F REC_2021_01_30_02_00_12_F REC_2020_10_12_18_24_36_F REC_2020_10_11_23_30_21_F REC_2020_10_12_18_31_55_F REC_2020_10_29_04_33_55_F REC_2021_01_28_21_14_01_F REC_2020_10_12_17_52_12_F"
mkdir -p "$OUT" runs/slamlog

sample_clips() { $PY labelling/meteor_find_turn_clips.py --xml-dir "$M/Frame XML Annotations" --sample 10 --seed "$SEED"; }

extract_missing() {  # extract_missing CLIP...
  local MISSING=""
  for C in "$@"; do [ -f "$M/Raw Videos/$C.MP4" ] || MISSING="$MISSING $C"; done
  if [ -n "$MISSING" ]; then $PY labelling/extract_meteor_split.py --clips $MISSING 2>&1 | tail -3; fi
}

geo() {  # geo CLIP [extra args...]
  local c="$1"; shift
  $PY labelling/p1_geometry_check.py --dataset meteor --video "$M/Raw Videos/$c.MP4" \
    --meta "$M/Frame XML Annotations/$c.zip" --out-dir "$OUT" "$@"
}

case "${1:-}" in
  bengaluru)
    $PY labelling/p1_geometry_check.py --dataset bengaluru --video "$B/1652937970859.mp4" \
      --meta "$B/1652937970859.csv" --out-dir "$OUT" 2>&1 | grep -E "WARNING|GPS:|OVERALL" ;;
  rerun)
    for C in $STUDIED; do
      echo "== $C"
      geo "$C" --tag "_${C}" 2>&1 | grep -E "WARNING|GPS:|OVERALL"
    done ;;
  sample)
    CLIPS=$(sample_clips)
    echo "sample (seed $SEED): $(echo $CLIPS | tr '\n' ' ')"
    extract_missing $CLIPS
    for C in $CLIPS; do
      echo "== $C"
      [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing after extraction"; continue; }
      geo "$C" --tag "_${C}" 2>&1 | grep -E "WARNING|GPS:|OVERALL"
    done ;;
  summary)
    $PY labelling/p1_summarize.py $(ls "$OUT"/*_report.json) ;;
  focal)
    for C in REC_2021_01_29_23_24_42_F REC_2020_09_09_19_33_43_F; do
      for F in 950 1100 1250; do
        echo "== $C dpvo15 f=$F"
        geo "$C" --override-focal "$F" --tag "_${C}_f${F}" 2>&1 | grep -E "WARNING|OVERALL|yaw slope"
      done
    done ;;
  mast3r30)
    C=REC_2021_01_29_23_24_42_F; D="runs/slam/${C}_30"; R="${C}__30_drive"
    geo "$C" --fps 30 --export-frames "$D" 2>&1 | tail -1
    (cd external/MASt3R-SLAM && /workspace/trace-lane/.venv-mast3r/bin/python main.py \
      --dataset "/workspace/trace-lane/$D/images" --config /workspace/trace-lane/configs/mast3r_slam_driving.yaml \
      --no-viz --save-as "$R" > "/workspace/trace-lane/runs/slamlog/$R.log" 2>&1)
    T="external/MASt3R-SLAM/logs/$R/images.txt"; L="runs/slamlog/$R.log"
    [ -f "$T" ] || { echo "no trajectory written; see $L"; tail -20 "$L"; exit 1; }
    LAST=$(tail -1 "$T" | awk '{printf "%d", $1*30+0.5}')
    echo "kf=$(wc -l < "$T") last_frame=$LAST of 1799 skipped=$(grep -c 'Skipped frame' "$L") first_fail: $(grep -m1 -E 'Skipped|Cholesky' "$L")"
    if [ "$LAST" -ge 1620 ]; then
      geo "$C" --fps 30 --pose-file "$T" --tag "_${C}_mast3r30" 2>&1 | grep -E "WARNING|OVERALL"
    fi ;;
  lensshape)
    $PY labelling/meteor_lens_fit.py shape --video-dir "$M/Raw Videos" --n-clips 30 --seed "$SEED" --out-dir "$LENS_DIR" ;;
  lensscale)
    # Turn-rich clips, excluding every clip the geometry test is scored on (no fitting on the test set).
    EXCL=" $STUDIED $SAMPLE10 "
    CLIPS=""
    for C in $($PY labelling/meteor_find_turn_clips.py --xml-dir "$M/Frame XML Annotations" --names-only 40); do
      case "$EXCL" in *" $C "*) continue ;; esac
      CLIPS="$CLIPS $C"
      [ $(echo $CLIPS | wc -w) -ge 12 ] && break
    done
    echo "scale clips:$CLIPS"
    extract_missing $CLIPS
    $PY labelling/meteor_lens_fit.py scale --shape "$LENS_DIR/shape.json" --video-dir "$M/Raw Videos" \
      --xml-dir "$M/Frame XML Annotations" --clips $CLIPS --out "$LENS_DIR/lens.json" ;;
  lensrerun)
    OUT="${RERUN_OUT:-runs/p1_geometry_v8}"; mkdir -p "$OUT"
    [ -f "$LENS_DIR/lens.json" ] || { echo "run lensshape and lensscale first"; exit 1; }
    for C in $STUDIED $SAMPLE10; do
      echo "== $C"
      [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing"; continue; }
      geo "$C" --calib lens --lens-file "$LENS_DIR/lens.json" --tag "_${C}" 2>&1 | grep -E "WARNING|GPS:|OVERALL|yaw slope"
    done
    $PY labelling/p1_summarize.py $(ls "$OUT"/*_report.json) ;;
  lensfixed)
    # Focal from the DPVO yaw slope on well-tracked clips (v6 and v8 bracket it), k1 from the valley.
    # LENS_PITCH=auto re-aims the virtual camera per clip from the image-only FOE (v10).
    F="${LENS_F:-1000}"; P="${LENS_PITCH:-0}"; OUT="${RERUN_OUT:-runs/p1_geometry_v9}"; LF="$LENS_DIR/lens_f${F}.json"; mkdir -p "$OUT"
    $PY labelling/meteor_lens_fit.py fixed --shape "$LENS_DIR/shape.json" --f "$F" --reason "dpvo yaw slope" --out "$LF"
    for C in $STUDIED $SAMPLE10; do
      echo "== $C"
      [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing"; continue; }
      geo "$C" --calib lens --lens-file "$LF" --virtual-pitch "$P" --tag "_${C}" 2>&1 | grep -E "GPS:|OVERALL|yaw slope|virtual pitch"
    done
    $PY labelling/p1_summarize.py $(ls "$OUT"/*_report.json)
    # DPVO repeatability: two clips again with the same lens.
    OUT="${OUT}_repeat"; mkdir -p "$OUT"
    for C in REC_2020_10_29_02_31_04_F REC_2021_01_29_23_24_42_F; do
      echo "== repeat $C"
      geo "$C" --calib lens --lens-file "$LF" --virtual-pitch "$P" --tag "_${C}" 2>&1 | grep -E "OVERALL|yaw slope|virtual pitch"
    done
    $PY labelling/p1_summarize.py $(ls "$OUT"/*_report.json) ;;
  planc)
    # Plan C (owner-approved): fresh seeded sample of 1 Hz-GPS clips, none used for tuning; lens f=1000 + auto
    # pitch; score usable hours with a clip-bootstrap lower bound against configs/gates.yaml plan_c.
    OUT="${RERUN_OUT:-runs/p1_geometry_planc}"; LF="$LENS_DIR/lens_f1000.json"; mkdir -p "$OUT" runs/plan_c
    [ -f "$LF" ] || { echo "missing $LF: run lensfixed first"; exit 1; }
    [ -f runs/meteor_audit/xml_all.csv ] || { echo "missing runs/meteor_audit/xml_all.csv: run audit first"; exit 1; }
    TUNED="$STUDIED $SAMPLE10 $LENSSCALE12 $($PY -c "import json;print(' '.join(json.load(open('$LENS_DIR/shape.json'))['clips']))")"
    CLIPS=$($PY labelling/p1_plan_c.py sample --audit runs/meteor_audit/xml_all.csv --seed "$SEED" --exclude $TUNED)
    echo "$CLIPS" > runs/plan_c/sample_clips.txt
    echo "plan C sample ($(echo $CLIPS | wc -w) clips): $CLIPS"
    extract_missing $CLIPS
    for C in $CLIPS; do
      echo "== $C"
      if [ -f "$OUT/meteor_${C}_p1_geometry_report.json" ]; then echo "report exists, skipped"; continue; fi
      [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing"; continue; }
      geo "$C" --calib lens --lens-file "$LF" --virtual-pitch auto --tag "_${C}" 2>&1 | grep -E "GPS:|OVERALL|virtual pitch"
    done
    $PY labelling/p1_summarize.py $(ls "$OUT"/*_report.json)
    $PY labelling/p1_plan_c.py score --audit runs/meteor_audit/xml_all.csv --clips $CLIPS --report-dir "$OUT" \
      --out runs/plan_c/plan_c.json ;;
  plancscore)
    # Re-score the Plan C sample from its reports under the current gates.yaml (no geometry rerun).
    $PY labelling/p1_plan_c.py score --audit runs/meteor_audit/xml_all.csv --clips $(cat runs/plan_c/sample_clips.txt) \
      --report-dir "${RERUN_OUT:-runs/p1_geometry_planc}" --out runs/plan_c/plan_c_height.json ;;
  egolabels)
    # P1 Test 2 (ego part): rerun geometry with --save-geometry on the clips Plan C accepted, then draw
    # 100 audit frames (clips take turns, >= 1 s apart) with overlays, contact sheets and audit.csv.
    OUT="${RERUN_OUT:-runs/p1_geometry_labels}"; LF="$LENS_DIR/lens_f1000.json"; mkdir -p "$OUT"
    CLIPS=$($PY -c "import json;print(' '.join(r['clip'] for r in json.load(open('runs/plan_c/plan_c_height.json'))['clips'] if r['accepted']))")
    echo "clips ($(echo $CLIPS | wc -w)): $CLIPS"
    for C in $CLIPS; do
      echo "== $C"
      if [ -f "$OUT/meteor_${C}_geometry.npz" ]; then echo "geometry exists, skipped"; continue; fi
      geo "$C" --calib lens --lens-file "$LF" --virtual-pitch auto --save-geometry --tag "_${C}" 2>&1 | grep -E "OVERALL|geometry ->"
    done
    $PY labelling/ego_labels.py audit --geometry "$OUT"/*_geometry.npz --n 100 --seed "$SEED" --out runs/labels_p1/ego ;;
  oncoming)
    # P1 Test 2 (oncoming part). The 13 Plan C clips hold too little oncoming traffic within 40 m, so first
    # screen every eligible clip's boxes + GPS (no video), run geometry on the top ONC_TOP not yet done
    # (separate folder, so the ego audit is unaffected), then card 30 labelled + up to 15 ignored tracks.
    ONC="runs/p1_geometry_oncoming"; LF="$LENS_DIR/lens_f1000.json"; mkdir -p "$ONC"
    DONE=$(ls runs/p1_geometry_labels/*_geometry.npz 2>/dev/null | sed 's#.*/meteor_##; s#_geometry.npz##')
    CLIPS=$($PY labelling/meteor_oncoming_screen.py --xml-dir "$M/Frame XML Annotations" --clips-file runs/plan_c/eligible_clips.txt \
      --exclude $DONE --top "${ONC_TOP:-40}" --names-only)
    echo "screened; geometry on ($(echo $CLIPS | wc -w)): $CLIPS"
    extract_missing $CLIPS
    for C in $CLIPS; do
      echo "== $C"
      if [ -f "$ONC/meteor_${C}_geometry.npz" ]; then echo "geometry exists, skipped"; continue; fi
      [ -f "$M/Raw Videos/$C.MP4" ] || { echo "video missing"; continue; }
      OUT="$ONC" geo "$C" --calib lens --lens-file "$LF" --virtual-pitch auto --save-geometry --tag "_${C}" 2>&1 | grep -E "OVERALL|geometry ->"
    done
    $PY labelling/oncoming_labels.py audit --geometry "runs/p1_geometry_labels/*_geometry.npz" "$ONC/*_geometry.npz" \
      --n 30 --n-left 15 --seed "$SEED" --out runs/labels_p1/oncoming ;;
  audit)
    echo "XML pass over every clip (progress every 100):"
    $PY labelling/meteor_audit.py --video-dir "$M/Raw Videos" --xml-dir "$M/Frame XML Annotations" --no-video \
      --out runs/meteor_audit/xml_all.csv | grep -E "^\[[0-9]*00/|GPS cadence|^->"
    echo "video pass over clips on disk:"
    $PY labelling/meteor_audit.py --video-dir "$M/Raw Videos" --xml-dir "$M/Frame XML Annotations" \
      --out runs/meteor_audit/video.csv ;;
  *) echo "usage: $0 bengaluru|rerun|sample|summary|focal|mast3r30|lensshape|lensscale|lensrerun|lensfixed|planc|plancscore|egolabels|oncoming|audit"; exit 2 ;;
esac
