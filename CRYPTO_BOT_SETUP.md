# Crypto Bot Setup

This checkout includes a dry-run Freqtrade setup for the `NaomiBaseline` strategy.

## Local Config

Create a local config from the tracked example:

```bash
cp config_examples/naomi_dryrun.example.json user_data/config.json
```

`user_data/config.json` is intentionally ignored by git. Keep exchange keys, API passwords,
JWT secrets, SQLite databases, logs, downloaded candles, and backtest results out of GitHub.

## Validate

```bash
.venv/bin/freqtrade list-strategies --userdir user_data
.venv/bin/freqtrade show-config --config user_data/config.json
```

## Backtest

```bash
.venv/bin/freqtrade download-data --config user_data/config.json --timeframes 1h --days 180
.venv/bin/freqtrade backtesting --config user_data/config.json --strategy NaomiBaseline --timerange 20250101-
```

## Dry Run

```bash
.venv/bin/freqtrade trade --config user_data/config.json --strategy NaomiBaseline
```
