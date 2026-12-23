#!/usr/bin/env bash
# camera pose, scale and ground for every clip
# usage: bash scripts/geometry.sh <meteor|bdownload|bchunks|bgeometry|dash>
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-geo/bin/python
M="data/raw/meteor/extracted/METEOR_Dataset"
OUT="runs/p3_geometry_meteor"
MARK="$OUT/extracted_by_p3.txt"
MIN_FREE_GB=8
EXTRA=$($PY -c "import yaml; print(' '.join(str(d) for d in yaml.safe_load(open('configs/gates.yaml'))['data_selection']['bengaluru_extra_drives']))")

case "${1:-}" in
  meteor)
    K="${2:-0}"; N="${3:-1}"; I=-1
    mkdir -p "$OUT"; touch "$MARK"
    CLIPS=$($PY -c "import csv; print(' '.join(r['clip'] for r in csv.DictReader(open('results/p2_inventory.csv')) if r['dataset']=='meteor' and r['candidate']=='True'))")
    for C in $CLIPS; do
      I=$((I + 1)); [ $((I % N)) -eq "$K" ] || continue
      R="$OUT/meteor_${C}_p1_geometry_report.json"
      V="$M/Raw Videos/$C.MP4"
      if [ -f "$R" ] && $PY -m labelling.geometry.batch_geometry done "$R"; then
        if [ -f "$V" ] && grep -qx "$C" "$MARK" && ! $PY -m labelling.geometry.batch_geometry accept "$R" >/dev/null; then
          rm -f "$V"; echo "$C: rejected clip's video removed (left by an interrupted run)"
        fi
        continue
      fi
      [ -f "$R" ] && echo "$C: result incomplete (interrupted run): redone"
      FREE=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
      [ "$FREE" -lt "$MIN_FREE_GB" ] && { echo "only ${FREE} GB free (< $MIN_FREE_GB): stopping"; exit 1; }
      echo "== [$I] $C"
      if [ ! -s "$V" ]; then
        rm -f "$V"
        $PY -m labelling.geometry.batch_geometry extract "$C" || continue
        echo "$C" >> "$MARK"
      fi
      $PY -m labelling.geometry.run_geometry --dataset meteor --video "$V" --meta "$M/Frame XML Annotations/$C.zip" \
        --out-dir "$OUT" --calib lens --lens-file runs/meteor_lens/lens_f1000.json --virtual-pitch auto \
        --save-geometry --tag "_${C}" > "$OUT/meteor_${C}.log" 2>&1
      grep -E "OVERALL|Traceback" "$OUT/meteor_${C}.log" | tail -2
      if [ -f "$R" ] && $PY -m labelling.geometry.batch_geometry accept "$R"; then
        :
      elif grep -qx "$C" "$MARK"; then
        [ -f "$R" ] && echo "rejected: video removed" || echo "no report: video removed (rerun retries)"
        rm -f "$V"
      fi
    done ;;
  bdownload) DRIVES="$EXTRA" bash scripts/learnability.sh download ;;
  bchunks)   DRIVES="$EXTRA" bash scripts/learnability.sh chunks ;;
  bgeometry) bash scripts/learnability.sh geometry ;;
  dash)      $PY -m labelling.geometry.batch_geometry dash ;;
  *) sed -n 2,3p "$0"; exit 1 ;;
esac
