#!/usr/bin/env bash

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/model_bot_lib.sh"

requested="${1:-core}"
mapfile -t models < <(select_models "$requested")

echo "Stopping model bots: ${models[*]}"

for model in "${models[@]}"; do
  pid="$(pid_for_model "$model")"
  pidfile="$(pidfile_for "$model")"
  if [[ -z "$pid" ]]; then
    echo "[$model] not running"
    rm -f "$pidfile"
    continue
  fi

  echo "[$model] stopping PID $pid"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! is_pid_alive "$pid"; then
      break
    fi
    sleep 1
  done
  if is_pid_alive "$pid"; then
    echo "[$model] forcing stop"
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
done
