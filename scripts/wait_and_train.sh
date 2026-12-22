#!/bin/sh
# Wait until the GPU is free, then run scripts/overnight.sh; retry after out-of-memory.
#   nohup caffeinate -i scripts/wait_and_train.sh > /dev/null 2>&1 &
# "Free" means: no interpret.py (any worktree), no Ollama model runner (llama-server), and
# system-wide free memory at least MIN_FREE_PCT for 3 checks in a row, one minute apart.
# The Ollama app daemon (`ollama serve`) holds no model and is only logged.
# Logs, all under $ROSETTA_CACHE/training (default ~/.cache/rosetta/training):
#   watcher.log    what the watcher sees and does
#   overnight.log  training output, every attempt appended
#   STATUS.txt     current state, the training PID and the first log lines
set -u
cd "$(dirname "$0")/.."
cache="${ROSETTA_CACHE:-$HOME/.cache/rosetta}/training"
mkdir -p "$cache"
MIN_FREE_PCT="${MIN_FREE_PCT:-30}"
MAX_OOM_RETRIES=3
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$cache/watcher.log"; }
status() { { date -u +%Y-%m-%dT%H:%M:%SZ; printf '%s\n' "$@"; } > "$cache/STATUS.txt"; }

wait_for_gpu() {
    ok=0
    while [ "$ok" -lt 3 ]; do
        free=$(memory_pressure | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
        interp=$(pgrep -f "scripts/interpret.py" | tr '\n' ' ')
        runner=$(pgrep -f "llama-server" | tr '\n' ' ')
        daemon=$(pgrep -f "ollama serve" | tr '\n' ' ')
        if [ -z "$interp" ] && [ -z "$runner" ] && [ "${free:-0}" -ge "$MIN_FREE_PCT" ]; then
            ok=$((ok + 1))
        else
            ok=0
        fi
        log "free=${free}% interpret.py=[${interp}] llama-server=[${runner}]" \
            "ollama-serve=[${daemon}] consecutive_ok=${ok}/3"
        [ "$ok" -lt 3 ] && sleep 60
    done
}

attempt=0
while :; do
    status "WAITING for the GPU (attempt $attempt; see watcher.log)"
    wait_for_gpu
    log "GPU free; starting overnight.sh (attempt $attempt; resumes from any checkpoint)"
    touch "$cache/overnight.log"
    start_line=$(($(wc -l < "$cache/overnight.log") + 1))
    echo "=== attempt $attempt, $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" >> "$cache/overnight.log"
    caffeinate -i scripts/overnight.sh >> "$cache/overnight.log" 2>&1 &
    pid=$!
    log "overnight.sh PID $pid"

    # Record the PID and first log lines once training has logged, or after 15 minutes.
    i=0
    while kill -0 "$pid" 2>/dev/null && [ "$i" -lt 90 ]; do
        sleep 10
        i=$((i + 1))
        logs=$(ls -t "$cache"/pilot/train_log.jsonl "$cache"/sweep/train_log.jsonl 2>/dev/null)
        [ -n "$logs" ] && [ -s "$(echo "$logs" | head -1)" ] && break
    done
    trainer=$(pgrep -f "scripts/train_sae.py" | tail -1)
    newest=$(ls -t "$cache"/pilot/train_log.jsonl "$cache"/sweep/train_log.jsonl 2>/dev/null | head -1)
    status "RUNNING attempt $attempt: overnight.sh PID $pid, train_sae.py PID ${trainer:-none}" \
        "--- last lines of overnight.log ---" "$(tail -n 5 "$cache/overnight.log")" \
        "--- first lines of ${newest:-no training log yet} ---" \
        "$( [ -n "$newest" ] && head -n 4 "$newest" | cut -c1-300)"
    log "status written; waiting for PID $pid"

    wait "$pid"
    code=$?
    if [ "$code" -eq 0 ]; then
        log "overnight.sh finished successfully"
        status "DONE: overnight.sh finished successfully (attempt $attempt)"
        exit 0
    fi
    if tail -n +"$start_line" "$cache/overnight.log" | grep -q "OutOfMemoryError"; then
        if [ "$attempt" -ge "$MAX_OOM_RETRIES" ]; then
            log "out of memory again after $MAX_OOM_RETRIES retries; stopping"
            status "STOPPED: out of GPU memory on attempt $attempt, after $MAX_OOM_RETRIES" \
                "retries. Training resumes from the last checkpoint if overnight.sh is rerun."
            exit 1
        fi
        attempt=$((attempt + 1))
        log "out of memory (exit $code); will retry from the last checkpoint (retry $attempt)"
        continue
    fi
    log "overnight.sh failed with exit $code, not out of memory; stopping"
    status "STOPPED: overnight.sh failed (exit $code), not out of memory. See overnight.log."
    exit 1
done
