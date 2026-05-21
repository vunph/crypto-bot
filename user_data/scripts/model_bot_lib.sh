#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$ROOT_DIR/user_data/run"
LOG_DIR="$ROOT_DIR/user_data/logs"

ALL_MODELS=(lgbm xgboost catboost xgboostrf mlp transformer)
CORE_MODELS=(lgbm xgboost catboost)

declare -A MODEL_CLASS=(
  [lgbm]="LightGBMRegressor"
  [xgboost]="XGBoostRegressor"
  [catboost]="NaomiCatBoostRegressor"
  [xgboostrf]="XGBoostRFRegressor"
  [mlp]="PyTorchMLPRegressor"
  [transformer]="PyTorchTransformerRegressor"
)

declare -A MODEL_CONFIG=(
  [lgbm]="user_data/config.freqai-lgbm.json"
  [xgboost]="user_data/config.freqai-xgboost.json"
  [catboost]="user_data/config.freqai-catboost.json"
  [xgboostrf]="user_data/config.freqai-xgboostrf.json"
  [mlp]="user_data/config.freqai-mlp.json"
  [transformer]="user_data/config.freqai-transformer.json"
)

declare -A MODEL_PORT=(
  [lgbm]="8081"
  [xgboost]="8082"
  [catboost]="8083"
  [xgboostrf]="8084"
  [mlp]="8085"
  [transformer]="8086"
)

select_models() {
  local requested="${1:-core}"
  case "$requested" in
    core)
      printf '%s\n' "${CORE_MODELS[@]}"
      ;;
    all)
      printf '%s\n' "${ALL_MODELS[@]}"
      ;;
    *)
      IFS=',' read -ra names <<< "$requested"
      local name
      for name in "${names[@]}"; do
        name="${name// /}"
        if [[ -z "${MODEL_CLASS[$name]:-}" ]]; then
          echo "Unknown model '$name'. Use core, all, or one of: ${ALL_MODELS[*]}" >&2
          return 1
        fi
        printf '%s\n' "$name"
      done
      ;;
  esac
}

pidfile_for() {
  echo "$RUN_DIR/freqtrade-$1.pid"
}

stdout_log_for() {
  echo "$LOG_DIR/freqtrade-$1.stdout.log"
}

freqtrade_log_for() {
  echo "$LOG_DIR/freqtrade-$1.log"
}

db_url_for() {
  echo "sqlite:///user_data/trades_$1.dryrun.sqlite"
}

is_pid_alive() {
  local pid="${1:-}"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

pid_for_model() {
  local model="$1"
  local pidfile
  pidfile="$(pidfile_for "$model")"
  if [[ -f "$pidfile" ]]; then
    local pid
    pid="$(cat "$pidfile")"
    if is_pid_alive "$pid"; then
      echo "$pid"
      return 0
    fi
  fi
  pgrep -f "freqtrade trade .*${MODEL_CONFIG[$model]}" | head -1 || true
}
