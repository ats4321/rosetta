#!/bin/sh
# Tonight's run on the Mac (results/training/PROTOCOL.md, "Changes after the first commit"):
# the learning-rate pilot, then topk_k64 and the ReLU replica at 300M tokens.
#   caffeinate -i nohup scripts/overnight.sh > "$HOME/.cache/rosetta/training/overnight.log" 2>&1 &
# Rerunning resumes from the last checkpoints.
set -eu
cd "$(dirname "$0")/.."
cache="${ROSETTA_CACHE:-$HOME/.cache/rosetta}/training"
mkdir -p "$cache"
jobs_log="$cache/other_gpu_jobs.log"

# Every 5 minutes, record any other Python process, for the manifest's concurrency note.
(while :; do
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $(pgrep -fl python | grep -v train_sae | tr '\n' ';')"
    sleep 300
done) >> "$jobs_log" 2>&1 &
monitor=$!
trap 'kill $monitor 2>/dev/null' EXIT

note="Mac M5 Pro; other Python processes logged every 5 minutes in other_gpu_jobs.log"
uv run --no-sync python scripts/train_sae.py pilot --concurrent "$note"
uv run --no-sync python scripts/train_sae.py sweep --lr-from-pilot --concurrent "$note"
cp "$jobs_log" results/training/sweep/other_gpu_jobs.log
echo "overnight run finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
