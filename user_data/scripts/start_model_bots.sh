#!/usr/bin/env bash

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/model_bot_lib.sh"

mkdir -p "$RUN_DIR" "$LOG_DIR"

requested="${1:-core}"
mapfile -t models < <(select_models "$requested")

echo "Starting model bots: ${models[*]}"
echo "Tip: 'core' = lgbm/xgboost/catboost. Use 'all' to include xgboostrf/mlp/transformer."

for model in "${models[@]}"; do
  existing_pid="$(pid_for_model "$model")"
  if [[ -n "$existing_pid" ]]; then
    echo "[$model] already running as PID $existing_pid"
    continue
  fi

  config="${MODEL_CONFIG[$model]}"
  freqaimodel="${MODEL_CLASS[$model]}"
  port="${MODEL_PORT[$model]}"
  pidfile="$(pidfile_for "$model")"
  stdout_log="$(stdout_log_for "$model")"
  freqtrade_log="$(freqtrade_log_for "$model")"
  db_url="$(db_url_for "$model")"

  echo "[$model] starting $freqaimodel on API port $port"
  : > "$stdout_log"
  setsid bash -c \
    "cd '$ROOT_DIR' && exec .venv/bin/freqtrade trade \
      --config user_data/config.json \
      --config '$config' \
      --userdir user_data \
      --freqaimodel '$freqaimodel' \
      --db-url '$db_url' \
      --logfile '$freqtrade_log'" \
    >> "$stdout_log" 2>&1 < /dev/null &
  pid="$!"
  echo "$pid" > "$pidfile"
  sleep 2

  if is_pid_alive "$pid"; then
    echo "[$model] started as PID $pid"
  else
    echo "[$model] failed to stay running. Check $stdout_log and $freqtrade_log" >&2
  fi
done

echo
"$ROOT_DIR/user_data/scripts/status_model_bots.sh" "$requested"
