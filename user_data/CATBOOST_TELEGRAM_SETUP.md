# CatBoost And Telegram Setup

## CatBoost FreqAI

CatBoost is installed in `.venv` and custom FreqAI models are available in
`user_data/freqaimodels/NaomiCatBoostModels.py`.

Use the CatBoost regressor with the existing `NaomiFreqAI` strategy:

```bash
.venv/bin/freqtrade backtesting \
  -c user_data/config.json \
  -c user_data/config.freqai-catboost.json \
  --userdir user_data \
  --freqaimodel NaomiCatBoostRegressor
```

For dry/live trading:

```bash
.venv/bin/freqtrade trade \
  -c user_data/config.json \
  -c user_data/config.freqai-catboost.json \
  --userdir user_data \
  --freqaimodel NaomiCatBoostRegressor
```

`NaomiCatBoostClassifier` is also available for future strategies with discrete
FreqAI labels.

## Telegram

Telegram is configured in `user_data/config.json`, but left disabled until real
credentials are added.

1. Create a Telegram bot with `@BotFather`.
2. Paste the token into `telegram.token`.
3. Start a chat with the bot, then get your chat id.
   One direct method is:

```bash
curl "https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates"
```

4. Paste the id into `telegram.chat_id`.
5. Set `telegram.enabled` to `true`.
6. Restart the bot.

The keyboard includes `/start`, `/pause`, `/stop`, `/reload_config`, `/status table`,
`/profit`, `/balance`, `/daily`, `/performance`, `/count`, `/logs`, and `/help`.

For Telegram groups, add `authorized_users` so not everyone in the group can
control the bot.
