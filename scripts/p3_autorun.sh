#!/usr/bin/env bash

# Watch: tmux attach -t p3     Log: runs/p3_geometry_meteor/autorun.log
cd "$(dirname "$0")/.." || exit 1
FINISH="${1:-}"
export PATH="/snap/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"   # cron starts with a minimal PATH
D=runs/p3_geometry_meteor
LOG=$D/autorun.log
JOB=start-train-l4
PROJECT=project-8069b8ac-d166-434f-9dc
LOCATION=us-central1
mkdir -p "$D"
if [ "$FINISH" = "--finish" ]; then
  until [ -f "$D/worker0.status" ] && [ -f "$D/worker1.status" ]; do sleep 60; done
  S0=$(cat "$D/worker0.status"); S1=$(cat "$D/worker1.status")
  if [ "$S0" != 0 ] || [ "$S1" != 0 ]; then
    echo "$(date -u +%FT%TZ) workers ended with status $S0/$S1 (disk low?): VM left running" >> "$LOG"; exit 1
  fi
  echo "$(date -u +%FT%TZ) both workers done; reports: $(ls $D/*_report.json | wc -l)" >> "$LOG"
  bash scripts/p3_geometry.sh dash >> "$LOG" 2>&1
  if gcloud scheduler jobs pause "$JOB" --project="$PROJECT" --location="$LOCATION" >> "$LOG" 2>&1; then
    echo "$(date -u +%FT%TZ) scheduler job paused; shutting down" >> "$LOG"
    sudo shutdown -h now
  else
    echo "$(date -u +%FT%TZ) could not pause the scheduler job: VM left running (a shutdown would just be undone)" >> "$LOG"
  fi
  exit 0
fi
tmux has-session -t p3 2>/dev/null && exit 0
for i in $(seq 1 30); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done   # GPU driver up after boot
rm -f "$D"/worker*.status
echo "boot $(date -u +%FT%TZ): starting workers" >> "$LOG"
for K in 0 1; do
  W="bash -c 'bash scripts/p3_geometry.sh meteor $K 2 2>&1 | tee -a $D/worker$K.out; echo \${PIPESTATUS[0]} > $D/worker$K.status'"
  if [ "$K" = 0 ]; then tmux new-session -d -s p3 -n w0 "$W"; else tmux new-window -t p3 -n w1 "$W"; fi
done
tmux new-window -t p3 -n finish "bash scripts/p3_autorun.sh --finish"
exit 0
