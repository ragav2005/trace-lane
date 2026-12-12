#!/usr/bin/env bash
# P3 on the GPU VM, from the repo root. Steps (each resumes: finished clips are skipped):
#   bash scripts/p3_geometry.sh meteor [K N]    # geometry (Plan C lens, f 1000, auto pitch) on every P2 candidate,
#                                               #   worker K of N (tmux window each). A clip is unpacked from the
#                                               #   archive, kept if it passes the Plan C clip checks, else deleted.
#   bash scripts/p3_geometry.sh bdownload       # the 4 extra Bengaluru drives (data_selection.bengaluru_extra_drives)
#   bash scripts/p3_geometry.sh bchunks         # cut them into 60 s chunks
#   bash scripts/p3_geometry.sh bgeometry       # geometry on every chunk without it (old drives are skipped)
#   bash scripts/p3_geometry.sh dash            # one dashboard image per clip -> runs/p3_dash
# The P3 gates are scored on the laptop (labelling/p3_geometry.py summary) from the reports.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-geo/bin/python
M="data/raw/meteor/extracted/METEOR_Dataset"
OUT="runs/p3_geometry_meteor"
MARK="$OUT/extracted_by_p3.txt"      # videos this step unpacked (only these are ever deleted)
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
      if [ -f "$R" ] && $PY labelling/p3_geometry.py done "$R"; then
        # finished earlier; a hard stop may have come between the result and the keep/delete step
        if [ -f "$V" ] && grep -qx "$C" "$MARK" && ! $PY labelling/p3_geometry.py accept "$R" >/dev/null; then
          rm -f "$V"; echo "$C: rejected clip's video removed (left by an interrupted run)"
        fi
        continue
      fi
      [ -f "$R" ] && echo "$C: result incomplete (interrupted run): redone"
      FREE=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9)
      [ "$FREE" -lt "$MIN_FREE_GB" ] && { echo "only ${FREE} GB free (< $MIN_FREE_GB): stopping"; exit 1; }
      echo "== [$I] $C"
      if [ ! -s "$V" ]; then                                  # missing or empty (a damaged earlier unpack)
        rm -f "$V"
        $PY labelling/p3_geometry.py extract "$C" || continue
        echo "$C" >> "$MARK"
      fi
      $PY labelling/p1_geometry_check.py --dataset meteor --video "$V" --meta "$M/Frame XML Annotations/$C.zip" \
        --out-dir "$OUT" --calib lens --lens-file runs/meteor_lens/lens_f1000.json --virtual-pitch auto \
        --save-geometry --tag "_${C}" > "$OUT/meteor_${C}.log" 2>&1
      grep -E "OVERALL|Traceback" "$OUT/meteor_${C}.log" | tail -2
      if [ -f "$R" ] && $PY labelling/p3_geometry.py accept "$R"; then
        :                                                   # accepted: the video stays for labels
      elif grep -qx "$C" "$MARK"; then
        [ -f "$R" ] && echo "rejected: video removed" || echo "no report: video removed (rerun retries)"
        rm -f "$V"
      fi
    done ;;
  bdownload) DRIVES="$EXTRA" bash scripts/p1_test3.sh download ;;
  bchunks)   DRIVES="$EXTRA" bash scripts/p1_test3.sh chunks ;;
  bgeometry) bash scripts/p1_test3.sh geometry ;;
  dash)      $PY labelling/p3_geometry.py dash ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac
