from datetime import datetime, timedelta

import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy


class NaomiFreqAI(IStrategy):
    INTERFACE_VERSION = 3

    timeframe = "1h"
    can_short = False
    process_only_new_candles = True
    startup_candle_count = 240

    minimal_roi = {
        "0": 0.035,
        "720": 0.018,
        "2160": 0.005,
        "4320": 0,
    }

    stoploss = -0.05

    trailing_stop = True
    trailing_stop_positive = 0.012
    trailing_stop_positive_offset = 0.026
    trailing_only_offset_is_reached = True

    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    buy_adx = IntParameter(18, 35, default=35, space="buy", optimize=True)
    buy_rsi_min = IntParameter(48, 58, default=49, space="buy", optimize=True)
    buy_rsi_max = IntParameter(62, 72, default=71, space="buy", optimize=True)
    buy_min_trend_distance = DecimalParameter(
        0.001, 0.02, default=0.012, decimals=3, space="buy", optimize=True
    )
    buy_ai_min = DecimalParameter(0.001, 0.02, default=0.004, decimals=3, space="buy")
    buy_ai_std = DecimalParameter(0.0, 1.5, default=0.25, decimals=2, space="buy")

    sell_rsi_weak = IntParameter(42, 52, default=44, space="sell", optimize=True)
    sell_adx_weak = IntParameter(14, 24, default=21, space="sell", optimize=True)
    sell_ai_max = DecimalParameter(-0.02, 0.005, default=-0.002, decimals=3, space="sell")
    sell_ai_std = DecimalParameter(0.0, 1.5, default=0.25, decimals=2, space="sell")

    protections = [
        {"method": "CooldownPeriod", "stop_duration_candles": 3},
        {
            "method": "LowProfitPairs",
            "lookback_period_candles": 72,
            "trade_limit": 3,
            "stop_duration_candles": 24,
            "required_profit": 0.0,
        },
        {
            "method": "StoplossGuard",
            "lookback_period_candles": 48,
            "trade_limit": 2,
            "stop_duration_candles": 12,
            "only_per_pair": False,
        },
        {
            "method": "MaxDrawdown",
            "lookback_period_candles": 168,
            "trade_limit": 12,
            "stop_duration_candles": 24,
            "max_allowed_drawdown": 0.08,
        },
    ]

    plot_config = {
        "main_plot": {
            "ema20": {},
            "ema50": {},
            "ema200": {},
        },
        "subplots": {
            "FreqAI": {
                "&-s_close": {"color": "blue"},
                "target_roi": {"color": "green"},
                "sell_roi": {"color": "red"},
            },
            "Predict": {
                "do_predict": {"color": "brown"},
            },
        },
    }

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-mfi-period"] = ta.MFI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-roc-period"] = ta.ROC(dataframe, timeperiod=period)
        dataframe["%-ema-period"] = ta.EMA(dataframe, timeperiod=period)
        dataframe["%-sma-period"] = ta.SMA(dataframe, timeperiod=period)

        ema = ta.EMA(dataframe, timeperiod=period)
        atr = ta.ATR(dataframe, timeperiod=period)
        dataframe["%-ema-distance-period"] = (dataframe["close"] / ema) - 1
        dataframe["%-atr-pct-period"] = atr / dataframe["close"]
        dataframe["%-relative-volume-period"] = (
            dataframe["volume"] / dataframe["volume"].rolling(period).mean()
        )

        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe["%-pct-change"] = dataframe["close"].pct_change()
        dataframe["%-raw-volume"] = dataframe["volume"]
        dataframe["%-raw-price"] = dataframe["close"]
        dataframe["%-candle-range"] = (dataframe["high"] - dataframe["low"]) / dataframe["close"]
        dataframe["%-candle-body"] = (dataframe["close"] - dataframe["open"]) / dataframe["open"]
        return dataframe

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        dataframe["%-day-of-week"] = (dataframe["date"].dt.dayofweek + 1) / 7
        dataframe["%-hour-of-day"] = (dataframe["date"].dt.hour + 1) / 24
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        label_period = self.freqai_info["feature_parameters"]["label_period_candles"]
        dataframe["&-s_close"] = (
            dataframe["close"].shift(-label_period).rolling(label_period).mean()
            / dataframe["close"]
            - 1
        )
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.freqai.start(dataframe, metadata, self)

        dataframe["ema20"] = ta.EMA(dataframe, timeperiod=20)
        dataframe["ema50"] = ta.EMA(dataframe, timeperiod=50)
        dataframe["ema200"] = ta.EMA(dataframe, timeperiod=200)
        dataframe["rsi"] = ta.RSI(dataframe, timeperiod=14)
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=14)
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=14)
        dataframe["volume_mean_24"] = dataframe["volume"].rolling(24).mean()
        dataframe["ema50_slope_6"] = dataframe["ema50"] - dataframe["ema50"].shift(6)
        dataframe["trend_distance"] = (dataframe["close"] / dataframe["ema200"]) - 1
        dataframe["atr_pct"] = dataframe["atr"] / dataframe["close"]

        dataframe["target_roi"] = (
            dataframe["&-s_close_mean"] + dataframe["&-s_close_std"] * self.buy_ai_std.value
        )
        dataframe["sell_roi"] = (
            dataframe["&-s_close_mean"] - dataframe["&-s_close_std"] * self.sell_ai_std.value
        )

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        trend_guard = (
            (dataframe["volume"] > dataframe["volume_mean_24"])
            & (dataframe["close"] > dataframe["ema20"])
            & (dataframe["ema20"] > dataframe["ema50"])
            & (dataframe["ema50"] > dataframe["ema200"])
            & (dataframe["ema50_slope_6"] > 0)
            & (dataframe["trend_distance"] > self.buy_min_trend_distance.value)
            & (dataframe["adx"] > self.buy_adx.value)
            & (dataframe["rsi"] > self.buy_rsi_min.value)
            & (dataframe["rsi"] < self.buy_rsi_max.value)
            & (dataframe["atr_pct"] > 0.003)
            & (dataframe["atr_pct"] < 0.08)
        )
        ai_guard = (
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close"] > self.buy_ai_min.value)
            & (dataframe["&-s_close"] > dataframe["target_roi"])
        )

        entry_condition = trend_guard & ai_guard

        dataframe.loc[entry_condition, "enter_long"] = 1
        dataframe.loc[entry_condition, "enter_tag"] = "freqai_guarded_trend"

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        failed_trend = (dataframe["close"] < dataframe["ema50"]) & (
            dataframe["rsi"] < self.sell_rsi_weak.value
        )
        weak_momentum = (dataframe["ema20"] < dataframe["ema50"]) & (
            dataframe["adx"] < self.sell_adx_weak.value
        )
        overheated_pullback = (dataframe["rsi"] > 76) & (dataframe["close"] < dataframe["ema20"])
        ai_turn = (
            (dataframe["do_predict"] == 1)
            & (dataframe["&-s_close"] < self.sell_ai_max.value)
            & (dataframe["&-s_close"] < dataframe["sell_roi"])
        )

        exit_condition = (dataframe["volume"] > 0) & (
            failed_trend | weak_momentum | overheated_pullback | ai_turn
        )

        dataframe.loc[exit_condition, "exit_long"] = 1
        dataframe.loc[exit_condition, "exit_tag"] = "freqai_guarded_exit"

        return dataframe

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> str | bool | None:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return None

        last_candle = dataframe.iloc[-1]
        trade_age = current_time - trade.open_date_utc

        if current_profit < -0.018 and trade_age > timedelta(hours=10) and last_candle["rsi"] < 50:
            return "loss_guard"

        if current_profit < 0.003 and trade_age > timedelta(hours=36) and last_candle["adx"] < 20:
            return "stale_no_trend"

        if (
            current_profit < 0.01
            and last_candle.get("do_predict", 0) == 1
            and last_candle.get("&-s_close", 0) < -0.005
        ):
            return "ai_negative_turn"

        if (
            current_profit > 0.018
            and last_candle["rsi"] > 74
            and last_candle["close"] < last_candle["ema20"]
        ):
            return "profit_pullback"

        return None

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: str | None,
        side: str,
        **kwargs,
    ) -> bool:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return False

        last_candle = dataframe.iloc[-1].squeeze()
        return rate <= last_candle["close"] * 1.0025
