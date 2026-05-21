#!/usr/bin/env bash

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/model_bot_lib.sh"

requested="${1:-all}"
mapfile -t models < <(select_models "$requested")

printf '%-13s %-8s %-6s %-28s %-12s %s\n' "MODEL" "PID" "PORT" "PING" "MODEL_CLASS" "LOG"
for model in "${models[@]}"; do
  pid="$(pid_for_model "$model")"
  port="${MODEL_PORT[$model]}"
  ping="down"
  if [[ -n "$pid" ]]; then
    if curl -fsS "http://127.0.0.1:$port/api/v1/ping" >/dev/null 2>&1; then
      ping="pong"
    else
      ping="starting"
    fi
  else
    pid="-"
  fi
  printf '%-13s %-8s %-6s %-28s %-12s %s\n' \
    "$model" "$pid" "$port" "$ping" "${MODEL_CLASS[$model]}" "$(freqtrade_log_for "$model")"
done
