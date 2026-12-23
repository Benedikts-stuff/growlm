#!/bin/bash
# Keep a pretrain run going until final.pt exists: after a crash, resume from the last checkpoint (saved every
# --save-every steps; log lines after it are written twice). Gives up after 30 restarts.
#   scripts/run_unattended.sh /mnt/mimo/growlm/runs/m3_long --tokens 15e9 --hours 200
set -u
out=$1; shift
cd "$(dirname "$0")/.."
mkdir -p "$out"
for try in $(seq 1 30); do
  [ -f "$out/final.pt" ] && exit 0
  resume=""; [ -f "$out/last.pt" ] && resume="--resume"
  PYTHONPATH=. /mnt/mimo/growlm/venv/bin/python -m growlm.pretrain --out "$out" "$@" $resume >> "$out.out" 2>&1
  [ -f "$out/final.pt" ] && exit 0
  echo "!! run exited without final.pt (try $try), restarting in 60s" >> "$out.out"
  sleep 60
done
exit 1
