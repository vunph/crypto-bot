# Crypto Trend Model Benchmark

This folder contains a parallel benchmark runner for comparing crypto trend
prediction models on your local Freqtrade OHLCV data.

## What It Runs

`trend_model_benchmark.py` supports:

- `logistic_regression`
- `random_forest`
- `extra_trees`
- `lightgbm`
- `xgboost`
- `catboost` when the package is installed
- `mlp`
- `lstm`
- `gru`
- `tcn`
- `transformer`
- `patchtst`
- `itransformer`
- `ensemble`

The script uses chronological walk-forward folds. Each fold trains only on past
candles, predicts the next test window, then scores prediction metrics and
trading-style signal metrics.

## Full Run

```bash
.venv/bin/python user_data/ml/trend_model_benchmark.py \
  --models all \
  --jobs 4 \
  --n-splits 3 \
  --horizon 12 \
  --threshold 0.002 \
  --buy-threshold 0.55 \
  --torch-batch-size 64 \
  --torch-device cpu \
  --output-dir user_data/ml_benchmark_results
```

By default it reads:

- config: `user_data/config.json`
- data: `user_data/data/binance`
- pairs: `exchange.pair_whitelist`
- timeframe: `timeframe`

## Faster Checks

```bash
.venv/bin/python user_data/ml/trend_model_benchmark.py \
  --models lightgbm,xgboost,random_forest,ensemble \
  --pairs BTC/USDT ETH/USDT \
  --jobs 2 \
  --n-splits 2
```

```bash
.venv/bin/python user_data/ml/trend_model_benchmark.py \
  --models mlp,lstm,gru,tcn,transformer,ensemble \
  --pairs BTC/USDT \
  --jobs 1 \
  --n-splits 1 \
  --torch-epochs 3
```

`patchtst` is intentionally compact but still attention-heavy. For full-pair
runs, start with `--torch-batch-size 64` or benchmark it separately.

The default `--torch-device cpu` is deliberate: it is safer when several neural
models are running in parallel. Use `--torch-device cuda --jobs 1` for dedicated
GPU runs.

## Outputs

The output directory contains:

- `model_summary.csv`: ranking by model across all pairs/folds
- `model_pair_summary.csv`: per-model, per-pair breakdown
- `metrics_by_fold.csv`: raw fold-level metrics
- `run_status.csv`: completed/skipped/failed model jobs
- `run_config.json`: exact benchmark settings
- `predictions/*.csv`: per-candle probabilities and labels

Important columns:

- `f1`, `roc_auc`, `pr_auc`, `brier`: classifier quality
- `signals`, `exposure`, `signal_hit_rate`: signal behavior
- `avg_adjusted_signal_return`: future-return quality after estimated round-trip fees
- `strategy_total_return`, `strategy_sharpe`, `strategy_max_drawdown`: simple one-bar position simulation

Treat the trading metrics as a model-comparison diagnostic, not as a replacement
for a full Freqtrade backtest with entries, exits, slippage, protections, and
position sizing.
