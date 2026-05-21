# Running Multiple Model Bots

Telegram `/start` only starts/resumes the single Freqtrade process attached to
that Telegram bot token. To run several FreqAI models at once, start separate
Freqtrade processes.

The model bots are configured with unique API ports, databases, logs, bot names,
and FreqAI identifiers:

| Model | FreqAI model | API |
| --- | --- | --- |
| `lgbm` | `LightGBMRegressor` | `http://127.0.0.1:8081` |
| `xgboost` | `XGBoostRegressor` | `http://127.0.0.1:8082` |
| `catboost` | `NaomiCatBoostRegressor` | `http://127.0.0.1:8083` |
| `xgboostrf` | `XGBoostRFRegressor` | `http://127.0.0.1:8084` |
| `mlp` | `PyTorchMLPRegressor` | `http://127.0.0.1:8085` |
| `transformer` | `PyTorchTransformerRegressor` | `http://127.0.0.1:8086` |

Your existing Telegram-controlled `NaomiTrendGuard` remains on port `8080`.

## Start

Start the core model set:

```bash
user_data/scripts/start_model_bots.sh core
```

Start every configured model:

```bash
user_data/scripts/start_model_bots.sh all
```

Start selected models:

```bash
user_data/scripts/start_model_bots.sh lgbm,xgboost,catboost
```

## Status

```bash
user_data/scripts/status_model_bots.sh all
```

## Stop

```bash
user_data/scripts/stop_model_bots.sh all
```

## Logs

Each model writes separate logs:

```text
user_data/logs/freqtrade-lgbm.log
user_data/logs/freqtrade-xgboost.log
user_data/logs/freqtrade-catboost.log
user_data/logs/freqtrade-xgboostrf.log
user_data/logs/freqtrade-mlp.log
user_data/logs/freqtrade-transformer.log
```

## Telegram

The model bots have Telegram disabled on purpose. Freqtrade's Telegram control
uses long-polling, so multiple bot processes should not share one Telegram bot
token. Use FreqUI/API for multi-bot control, or create one BotFather token per
model bot.
