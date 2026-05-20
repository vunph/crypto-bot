# Crypto Bot Setup

This checkout includes dry-run Freqtrade setups for these Naomi strategies:

- `NaomiTrendGuard`: current rule-based dry-run strategy.
- `NaomiFreqAI`: experimental FreqAI strategy using `LightGBMRegressor`.
- `NaomiBaseline`: first simple baseline strategy kept for comparison.

## Local Config

Create a local config from the tracked example:

```bash
cp config_examples/naomi_dryrun.example.json user_data/config.json
```

`user_data/config.json` is intentionally ignored by git. Keep exchange keys, API passwords,
JWT secrets, SQLite databases, logs, downloaded candles, and backtest results out of GitHub.

For the AI bot, use `config_examples/naomi_freqai.example.json` or copy it into an ignored
local config before filling in API credentials.

## Validate

```bash
.venv/bin/freqtrade list-strategies --userdir user_data
.venv/bin/freqtrade show-config --config user_data/config.json
```

## Backtest

```bash
.venv/bin/freqtrade download-data --config user_data/config.json --timeframes 1h --days 180
.venv/bin/freqtrade backtesting --config user_data/config.json --strategy NaomiTrendGuard --timerange 20250101-
```

## Train And Backtest FreqAI

FreqAI backtests need an explicit end date in the timerange.

```bash
.venv/bin/freqtrade download-data --config config_examples/naomi_freqai.example.json --timeframes 1h --timerange 20250301-
.venv/bin/freqtrade backtesting --config config_examples/naomi_freqai.example.json --strategy NaomiFreqAI --freqaimodel LightGBMRegressor --timerange 20250520-20260521 --enable-protections
```

Latest local FreqAI backtest, run on 2026-05-20:

- 2025-05-20 to 2026-05-20: `+0.26%`, 28 trades, 67.9% win rate, 0.32% max drawdown.
- 2026-03-01 to 2026-05-20 holdout: `-0.49%`, 15 trades, 26.7% win rate, 0.55% max drawdown.

Treat `NaomiFreqAI` as experimental dry-run only until it proves itself forward in live dry-run.

## Dry Run

```bash
.venv/bin/freqtrade trade --config user_data/config.json --strategy NaomiTrendGuard
```

Run the AI bot:

```bash
.venv/bin/freqtrade trade --config config_examples/naomi_freqai.example.json --strategy NaomiFreqAI --freqaimodel LightGBMRegressor
```
