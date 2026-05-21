#!/usr/bin/env python3
"""
Parallel trend-model benchmark for local Freqtrade OHLCV data.

The script trains several ML/deep-learning classifiers on the same walk-forward
folds and writes comparable prediction and performance reports.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


TABULAR_MODELS = {
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
    "catboost",
}
TORCH_MODELS = {"mlp", "lstm", "gru", "tcn", "transformer", "patchtst", "itransformer"}
DEFAULT_MODELS = [
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "xgboost",
    "mlp",
    "lstm",
    "gru",
    "tcn",
    "transformer",
    "patchtst",
    "itransformer",
    "catboost",
    "ensemble",
]


@dataclass
class BenchmarkArgs:
    config: str
    data_dir: str
    output_dir: str
    pairs: list[str]
    models: list[str]
    timeframe: str
    horizon: int
    threshold: float
    buy_threshold: float
    fee: float
    n_splits: int
    initial_train_fraction: float
    lookback: int
    jobs: int
    seed: int
    torch_device: str
    torch_epochs: int
    torch_batch_size: int
    torch_learning_rate: float
    min_train_rows: int


@dataclass
class TaskResult:
    model: str
    pair: str
    status: str
    metrics: list[dict[str, Any]]
    predictions: list[dict[str, Any]]
    error: str = ""


def parse_args() -> BenchmarkArgs:
    parser = argparse.ArgumentParser(
        description="Run crypto trend-prediction models in parallel and rank them."
    )
    parser.add_argument("--config", default="user_data/config.json")
    parser.add_argument("--data-dir", default="user_data/data/binance")
    parser.add_argument("--output-dir", default="user_data/ml_benchmark_results")
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Pairs to benchmark. Defaults to exchange.pair_whitelist in config.",
    )
    parser.add_argument(
        "--models",
        default="all",
        help="Comma list, or 'all'. Available: " + ", ".join(DEFAULT_MODELS),
    )
    parser.add_argument("--timeframe", default=None, help="Defaults to config timeframe.")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.002,
        help="Future return needed to label an uptrend. Example: 0.002 = 0.2%%.",
    )
    parser.add_argument(
        "--buy-threshold",
        type=float,
        default=0.55,
        help="Probability threshold used for trading-style signal metrics.",
    )
    parser.add_argument(
        "--fee",
        type=float,
        default=0.001,
        help="One-way fee/slippage estimate used for signal returns.",
    )
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--initial-train-fraction", type=float, default=0.6)
    parser.add_argument("--lookback", type=int, default=48)
    parser.add_argument("--jobs", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="CPU is safest for parallel model sweeps. Use cuda for single neural-model runs.",
    )
    parser.add_argument("--torch-epochs", type=int, default=12)
    parser.add_argument("--torch-batch-size", type=int, default=128)
    parser.add_argument("--torch-learning-rate", type=float, default=1e-3)
    parser.add_argument("--min-train-rows", type=int, default=500)

    raw = parser.parse_args()
    config = load_json(Path(raw.config))
    pairs = raw.pairs or config.get("exchange", {}).get("pair_whitelist", [])
    timeframe = raw.timeframe or config.get("timeframe", "1h")
    models = normalize_model_list(raw.models)

    return BenchmarkArgs(
        config=raw.config,
        data_dir=raw.data_dir,
        output_dir=raw.output_dir,
        pairs=pairs,
        models=models,
        timeframe=timeframe,
        horizon=raw.horizon,
        threshold=raw.threshold,
        buy_threshold=raw.buy_threshold,
        fee=raw.fee,
        n_splits=raw.n_splits,
        initial_train_fraction=raw.initial_train_fraction,
        lookback=raw.lookback,
        jobs=raw.jobs,
        seed=raw.seed,
        torch_device=raw.torch_device,
        torch_epochs=raw.torch_epochs,
        torch_batch_size=raw.torch_batch_size,
        torch_learning_rate=raw.torch_learning_rate,
        min_train_rows=raw.min_train_rows,
    )


def normalize_model_list(raw_models: str) -> list[str]:
    if raw_models.strip().lower() == "all":
        return DEFAULT_MODELS.copy()

    models = []
    for item in raw_models.split(","):
        model = item.strip().lower()
        if not model:
            continue
        if model not in set(DEFAULT_MODELS):
            raise SystemExit(f"Unknown model '{model}'. Available: {', '.join(DEFAULT_MODELS)}")
        models.append(model)
    return list(dict.fromkeys(models))


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pair_to_file_stem(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_")


def safe_pair_name(pair: str) -> str:
    return pair.replace("/", "_").replace(":", "_").replace("-", "_")


def load_pair_frame(data_dir: Path, pair: str, timeframe: str) -> pd.DataFrame:
    path = data_dir / f"{pair_to_file_stem(pair)}-{timeframe}.feather"
    if not path.exists():
        raise FileNotFoundError(f"Missing candle file: {path}")

    dataframe = pd.read_feather(path)
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    dataframe = dataframe.sort_values("date").reset_index(drop=True)
    return dataframe


def make_features(dataframe: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:
    df = dataframe.copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    volume = df["volume"].astype(float)

    df["return_1"] = close.pct_change()
    df["log_return_1"] = np.log(close / close.shift(1))
    df["future_return"] = close.shift(-horizon) / close - 1
    df["next_return"] = close.shift(-1) / close - 1
    df["target"] = (df["future_return"] > threshold).astype(int)

    for lag in (1, 2, 3, 6, 12, 24, 48, 72):
        df[f"ret_lag_{lag}"] = df["return_1"].shift(lag)
        df[f"volume_lag_{lag}"] = volume.pct_change().shift(lag)

    for window in (6, 12, 24, 48, 96, 168):
        rolling_ret = df["return_1"].rolling(window)
        ret_mean = rolling_ret.mean()
        ret_std = rolling_ret.std()
        df[f"ret_mean_{window}"] = ret_mean
        df[f"ret_std_{window}"] = ret_std
        df[f"ret_z_{window}"] = safe_div(df["return_1"] - ret_mean, ret_std)
        df[f"volatility_{window}"] = ret_std * math.sqrt(window)
        df[f"range_mean_{window}"] = safe_div(high - low, close).rolling(window).mean()
        df[f"rel_volume_{window}"] = safe_div(volume, volume.rolling(window).mean())
        df[f"volume_z_{window}"] = safe_div(
            volume - volume.rolling(window).mean(), volume.rolling(window).std()
        )

    for window in (10, 20, 50, 100, 200):
        ema = close.ewm(span=window, adjust=False).mean()
        df[f"ema_distance_{window}"] = close / ema - 1
        df[f"ema_slope_{window}"] = ema.pct_change(6)

    for window in (7, 14, 28):
        df[f"rsi_{window}"] = rsi(close, window)

    macd_fast = close.ewm(span=12, adjust=False).mean()
    macd_slow = close.ewm(span=26, adjust=False).mean()
    macd = macd_fast - macd_slow
    df["macd"] = safe_div(macd, close)
    df["macd_signal"] = safe_div(macd.ewm(span=9, adjust=False).mean(), close)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(14).mean()
    df["atr_pct"] = safe_div(atr, close)
    df["body_pct"] = safe_div(close - open_, open_)
    df["range_pct"] = safe_div(high - low, close)
    df["upper_wick_pct"] = safe_div(high - np.maximum(open_, close), close)
    df["lower_wick_pct"] = safe_div(np.minimum(open_, close) - low, close)

    hour = df["date"].dt.hour.astype(float)
    dow = df["date"].dt.dayofweek.astype(float)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["future_return", "target", "next_return"]).reset_index(drop=True)
    return df


def safe_div(left: pd.Series, right: pd.Series) -> pd.Series:
    return left / right.replace(0, np.nan)


def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def feature_columns(dataframe: pd.DataFrame) -> list[str]:
    excluded = {
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "future_return",
        "next_return",
        "target",
    }
    return [column for column in dataframe.columns if column not in excluded]


def walk_forward_slices(
    n_rows: int,
    n_splits: int,
    initial_train_fraction: float,
    min_train_rows: int,
) -> list[tuple[int, int, int]]:
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    train_end = max(int(n_rows * initial_train_fraction), min_train_rows)
    if train_end >= n_rows - 1:
        raise ValueError(
            f"Not enough rows for walk-forward split: rows={n_rows}, train_end={train_end}"
        )

    test_window = max((n_rows - train_end) // n_splits, 1)
    folds = []
    for fold in range(n_splits):
        start = train_end + fold * test_window
        end = train_end + (fold + 1) * test_window if fold < n_splits - 1 else n_rows
        if end - start < 20:
            continue
        folds.append((fold, start, end))
    return folds


def preprocess_for_fold(
    x_all: np.ndarray,
    train_end: int,
) -> tuple[np.ndarray, SimpleImputer, StandardScaler]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = imputer.fit_transform(x_all[:train_end])
    scaler.fit(x_train)
    x_scaled = scaler.transform(imputer.transform(x_all))
    return x_scaled.astype(np.float32), imputer, scaler


def run_model_pair(task: tuple[str, str, dict[str, Any]]) -> TaskResult:
    model, pair, raw_args = task
    args = BenchmarkArgs(**raw_args)
    set_reproducibility(args.seed)

    try:
        if model in TORCH_MODELS:
            install_torch_classes()

        df = load_pair_frame(Path(args.data_dir), pair, args.timeframe)
        df = make_features(df, args.horizon, args.threshold)
        features = feature_columns(df)
        folds = walk_forward_slices(
            len(df), args.n_splits, args.initial_train_fraction, args.min_train_rows
        )
        if not folds:
            raise ValueError("No valid walk-forward folds were created.")

        x_all = df[features].to_numpy(dtype=np.float32)
        y_all = df["target"].to_numpy(dtype=np.int64)
        metrics_rows = []
        prediction_rows = []

        for fold, test_start, test_end in folds:
            x_scaled, _, _ = preprocess_for_fold(x_all, test_start)
            positions = np.arange(test_start, test_end)

            if model in TORCH_MODELS and model != "mlp":
                proba, positions = predict_torch_sequence_model(
                    model=model,
                    x_scaled=x_scaled,
                    y_all=y_all,
                    train_end=test_start,
                    test_start=test_start,
                    test_end=test_end,
                    args=args,
                )
            elif model == "mlp":
                proba = predict_torch_mlp(
                    x_scaled=x_scaled,
                    y_all=y_all,
                    train_end=test_start,
                    test_start=test_start,
                    test_end=test_end,
                    args=args,
                )
            else:
                proba = predict_tabular_model(
                    model=model,
                    x_scaled=x_scaled,
                    y_all=y_all,
                    train_end=test_start,
                    test_start=test_start,
                    test_end=test_end,
                    seed=args.seed + fold,
                )

            y_true = y_all[positions]
            fold_frame = df.iloc[positions].copy()
            fold_predictions = make_prediction_rows(model, pair, fold, fold_frame, y_true, proba)
            prediction_rows.extend(fold_predictions)
            metrics_rows.append(
                score_predictions(
                    model=model,
                    pair=pair,
                    fold=fold,
                    y_true=y_true,
                    proba=proba,
                    fold_frame=fold_frame,
                    args=args,
                    skipped_reason="",
                )
            )

        return TaskResult(
            model=model,
            pair=pair,
            status="ok",
            metrics=metrics_rows,
            predictions=prediction_rows,
        )
    except ImportError as exc:
        return TaskResult(
            model=model, pair=pair, status="skipped", metrics=[], predictions=[], error=str(exc)
        )
    except Exception as exc:
        return TaskResult(
            model=model, pair=pair, status="failed", metrics=[], predictions=[], error=repr(exc)
        )


def predict_tabular_model(
    model: str,
    x_scaled: np.ndarray,
    y_all: np.ndarray,
    train_end: int,
    test_start: int,
    test_end: int,
    seed: int,
) -> np.ndarray:
    x_train = x_scaled[:train_end]
    y_train = y_all[:train_end]
    x_test = x_scaled[test_start:test_end]
    estimator = make_tabular_estimator(model, seed)
    estimator.fit(x_train, y_train)
    return estimator_predict_proba(estimator, x_test)


def make_tabular_estimator(model: str, seed: int) -> Any:
    if model == "logistic_regression":
        return LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=seed,
        )
    if model == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=8,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
    if model == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("lightgbm is not installed") from exc

        return LGBMClassifier(
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=25,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
            verbosity=-1,
        )
    if model == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is not installed") from exc

        return XGBClassifier(
            n_estimators=350,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
        )
    if model == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError("catboost is not installed. Install it to enable catboost.") from exc

        return CatBoostClassifier(
            iterations=350,
            learning_rate=0.03,
            depth=6,
            loss_function="Logloss",
            random_seed=seed,
            verbose=False,
            thread_count=1,
            auto_class_weights="Balanced",
        )
    raise ValueError(f"Unsupported tabular model: {model}")


def estimator_predict_proba(estimator: Any, x_test: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(x_test)
        if proba.shape[1] == 1:
            return np.full(len(x_test), float(estimator.classes_[0]))
        class_index = list(estimator.classes_).index(1)
        return proba[:, class_index].astype(float)

    decision = estimator.decision_function(x_test)
    return sigmoid(np.asarray(decision, dtype=float))


def predict_torch_mlp(
    x_scaled: np.ndarray,
    y_all: np.ndarray,
    train_end: int,
    test_start: int,
    test_end: int,
    args: BenchmarkArgs,
) -> np.ndarray:
    x_train = x_scaled[:train_end]
    y_train = y_all[:train_end].astype(np.float32)
    x_test = x_scaled[test_start:test_end]

    model = TorchMLP(input_dim=x_scaled.shape[1])
    train_torch_classifier(
        model=model,
        x_train=x_train,
        y_train=y_train,
        args=args,
    )
    return torch_predict(model, x_test)


def predict_torch_sequence_model(
    model: str,
    x_scaled: np.ndarray,
    y_all: np.ndarray,
    train_end: int,
    test_start: int,
    test_end: int,
    args: BenchmarkArgs,
) -> tuple[np.ndarray, np.ndarray]:
    if train_end <= args.lookback:
        raise ValueError(f"train_end={train_end} must be larger than lookback={args.lookback}")

    train_x, train_y, _ = make_sequences(
        x_scaled, y_all, args.lookback, args.lookback - 1, train_end
    )
    test_x, _, positions = make_sequences(x_scaled, y_all, args.lookback, test_start, test_end)

    network: Any
    if model == "lstm":
        network = TorchRecurrent(input_dim=x_scaled.shape[1], cell="lstm")
    elif model == "gru":
        network = TorchRecurrent(input_dim=x_scaled.shape[1], cell="gru")
    elif model == "tcn":
        network = TorchTCN(input_dim=x_scaled.shape[1])
    elif model == "transformer":
        network = TorchTransformer(input_dim=x_scaled.shape[1], lookback=args.lookback)
    elif model == "patchtst":
        network = TorchPatchTST(input_dim=x_scaled.shape[1], lookback=args.lookback)
    elif model == "itransformer":
        network = TorchITransformer(input_dim=x_scaled.shape[1], lookback=args.lookback)
    else:
        raise ValueError(f"Unsupported torch sequence model: {model}")

    train_torch_classifier(
        model=network,
        x_train=train_x,
        y_train=train_y.astype(np.float32),
        args=args,
    )
    proba = torch_predict(network, test_x)
    return proba, positions


def make_sequences(
    x_all: np.ndarray,
    y_all: np.ndarray,
    lookback: int,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.arange(max(start, lookback - 1), end)
    x_seq = np.stack([x_all[pos - lookback + 1 : pos + 1] for pos in positions]).astype(np.float32)
    y_seq = y_all[positions]
    return x_seq, y_seq, positions


def train_torch_classifier(
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    args: BenchmarkArgs,
) -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(1)
    if args.torch_device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.torch_device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)

    positives = float(y_train.sum())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor([max(negatives / max(positives, 1.0), 1.0)], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.torch_learning_rate, weight_decay=1e-4
    )

    dataset = TensorDataset(
        torch.as_tensor(x_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    batch_size = min(args.torch_batch_size, 64) if x_train.ndim == 3 else args.torch_batch_size
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    model.train()
    for _ in range(args.torch_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb).view(-1)
            loss = criterion(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


def torch_predict(model: Any, x: np.ndarray) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    model.eval()
    preds = []
    batch_size = 128 if x.ndim == 3 else 2048
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            logits = model(xb).view(-1)
            preds.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(preds).astype(float)


class _TorchPlaceholder:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


class TorchMLP(_TorchPlaceholder):  # placeholder replaced at runtime
    pass


class TorchRecurrent(_TorchPlaceholder):
    pass


class TorchTCN(_TorchPlaceholder):
    pass


class TorchTransformer(_TorchPlaceholder):
    pass


class TorchPatchTST(_TorchPlaceholder):
    pass


class TorchITransformer(_TorchPlaceholder):
    pass


def install_torch_classes() -> None:  # noqa: C901
    import torch
    from torch import nn

    class _TorchMLP(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x)

    class _TorchRecurrent(nn.Module):
        def __init__(
            self,
            input_dim: int,
            cell: str,
            hidden_dim: int = 96,
            layers: int = 2,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
            self.rnn = rnn_cls(
                input_dim,
                hidden_dim,
                num_layers=layers,
                dropout=dropout if layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x: Any) -> Any:
            output, _ = self.rnn(x)
            return self.head(output[:, -1, :])

    class _TemporalBlock(nn.Module):
        def __init__(
            self,
            channels: int,
            kernel_size: int,
            dilation: int,
            dropout: float,
        ) -> None:
            super().__init__()
            padding = (kernel_size - 1) * dilation
            self.net = nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
                nn.Chomp1d(padding) if hasattr(nn, "Chomp1d") else Chomp1d(padding),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    dilation=dilation,
                ),
                nn.Chomp1d(padding) if hasattr(nn, "Chomp1d") else Chomp1d(padding),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class Chomp1d(nn.Module):
        def __init__(self, chomp_size: int) -> None:
            super().__init__()
            self.chomp_size = chomp_size

        def forward(self, x: Any) -> Any:
            if self.chomp_size == 0:
                return x
            return x[:, :, : -self.chomp_size].contiguous()

    class _TorchTCN(nn.Module):
        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 96,
            levels: int = 4,
            kernel_size: int = 3,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.input_projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
            self.blocks = nn.Sequential(
                *[
                    _TemporalBlock(
                        hidden_dim,
                        kernel_size=kernel_size,
                        dilation=2**level,
                        dropout=dropout,
                    )
                    for level in range(levels)
                ]
            )
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x: Any) -> Any:
            x = x.transpose(1, 2)
            x = self.input_projection(x)
            x = self.blocks(x)
            return self.head(x[:, :, -1])

    class _TorchTransformer(nn.Module):
        def __init__(
            self,
            input_dim: int,
            lookback: int,
            hidden_dim: int = 96,
            layers: int = 2,
            heads: int = 4,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.input_projection = nn.Linear(input_dim, hidden_dim)
            self.position = nn.Parameter(torch.zeros(1, lookback, hidden_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x: Any) -> Any:
            x = self.input_projection(x)
            x = x + self.position[:, : x.shape[1], :]
            x = self.encoder(x)
            return self.head(x[:, -1, :])

    class _TorchPatchTST(nn.Module):
        def __init__(
            self,
            input_dim: int,
            lookback: int,
            hidden_dim: int = 48,
            layers: int = 1,
            heads: int = 4,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.patch_len = min(8, lookback)
            self.stride = max(self.patch_len // 2, 1)
            self.n_patches = max((lookback - self.patch_len) // self.stride + 1, 1)
            self.patch_projection = nn.Linear(self.patch_len, hidden_dim)
            self.variable_embedding = nn.Parameter(torch.zeros(1, input_dim, 1, hidden_dim))
            self.position_embedding = nn.Parameter(torch.zeros(1, 1, self.n_patches, hidden_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x: Any) -> Any:
            patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
            patches = patches.permute(0, 2, 1, 3)
            tokens = self.patch_projection(patches)
            tokens = (
                tokens
                + self.variable_embedding
                + self.position_embedding[:, :, : tokens.shape[2], :]
            )
            batch, variables, patches_count, hidden = tokens.shape
            tokens = tokens.reshape(batch * variables, patches_count, hidden)
            encoded = self.encoder(tokens)
            encoded = encoded.mean(dim=1).reshape(batch, variables, hidden)
            return self.head(encoded.mean(dim=1))

    class _TorchITransformer(nn.Module):
        def __init__(
            self,
            input_dim: int,
            lookback: int,
            hidden_dim: int = 64,
            layers: int = 1,
            heads: int = 4,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.time_projection = nn.Linear(lookback, hidden_dim)
            self.variable_embedding = nn.Parameter(torch.zeros(1, input_dim, hidden_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, x: Any) -> Any:
            tokens = x.transpose(1, 2)
            tokens = self.time_projection(tokens) + self.variable_embedding
            encoded = self.encoder(tokens)
            return self.head(encoded.mean(dim=1))

    globals()["TorchMLP"] = _TorchMLP
    globals()["TorchRecurrent"] = _TorchRecurrent
    globals()["TorchTCN"] = _TorchTCN
    globals()["TorchTransformer"] = _TorchTransformer
    globals()["TorchPatchTST"] = _TorchPatchTST
    globals()["TorchITransformer"] = _TorchITransformer


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def make_prediction_rows(
    model: str,
    pair: str,
    fold: int,
    fold_frame: pd.DataFrame,
    y_true: np.ndarray,
    proba: np.ndarray,
) -> list[dict[str, Any]]:
    predicted = (proba >= 0.5).astype(int)
    rows = []
    for idx, (_, row) in enumerate(fold_frame.iterrows()):
        rows.append(
            {
                "model": model,
                "pair": pair,
                "fold": fold,
                "date": row["date"].isoformat(),
                "close": float(row["close"]),
                "target": int(y_true[idx]),
                "future_return": float(row["future_return"]),
                "next_return": float(row["next_return"]),
                "proba_up": float(proba[idx]),
                "prediction": int(predicted[idx]),
            }
        )
    return rows


def score_predictions(
    model: str,
    pair: str,
    fold: int,
    y_true: np.ndarray,
    proba: np.ndarray,
    fold_frame: pd.DataFrame,
    args: BenchmarkArgs,
    skipped_reason: str,
) -> dict[str, Any]:
    predicted = (proba >= 0.5).astype(int)
    signal = proba >= args.buy_threshold

    classification = {
        "accuracy": metric_or_nan(accuracy_score, y_true, predicted),
        "balanced_accuracy": metric_or_nan(balanced_accuracy_score, y_true, predicted),
        "precision": metric_or_nan(precision_score, y_true, predicted, zero_division=0),
        "recall": metric_or_nan(recall_score, y_true, predicted, zero_division=0),
        "f1": metric_or_nan(f1_score, y_true, predicted, zero_division=0),
        "roc_auc": probability_metric_or_nan(roc_auc_score, y_true, proba),
        "pr_auc": probability_metric_or_nan(average_precision_score, y_true, proba),
        "brier": probability_metric_or_nan(brier_score_loss, y_true, proba),
    }

    strategy = score_signal_returns(
        proba=proba,
        signal=signal,
        fold_frame=fold_frame,
        y_true=y_true,
        fee=args.fee,
        timeframe=args.timeframe,
    )
    return {
        "model": model,
        "pair": pair,
        "fold": fold,
        "status": "ok",
        "skipped_reason": skipped_reason,
        "rows": len(y_true),
        "positive_rate": float(np.mean(y_true)),
        "avg_proba_up": float(np.mean(proba)),
        **classification,
        **strategy,
    }


def metric_or_nan(func: Any, y_true: np.ndarray, predicted: np.ndarray, **kwargs: Any) -> float:
    try:
        return float(func(y_true, predicted, **kwargs))
    except ValueError:
        return float("nan")


def probability_metric_or_nan(func: Any, y_true: np.ndarray, proba: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(func(y_true, proba))
    except ValueError:
        return float("nan")


def score_signal_returns(
    proba: np.ndarray,
    signal: np.ndarray,
    fold_frame: pd.DataFrame,
    y_true: np.ndarray,
    fee: float,
    timeframe: str,
) -> dict[str, float | int]:
    next_return = fold_frame["next_return"].to_numpy(dtype=float)
    future_return = fold_frame["future_return"].to_numpy(dtype=float)
    position = signal.astype(float)
    trade_change = np.abs(np.diff(np.r_[0.0, position]))
    strategy_return = position * next_return - fee * trade_change
    strategy_return = np.clip(strategy_return, -0.99, None)
    equity = np.cumprod(1 + strategy_return)
    total_return = float(equity[-1] - 1) if len(equity) else 0.0
    max_dd = max_drawdown(equity)
    sharpe = annualized_sharpe(strategy_return, timeframe)
    signal_returns = future_return[signal]
    adjusted_signal_returns = signal_returns - 2 * fee

    return {
        "signals": int(signal.sum()),
        "exposure": float(signal.mean()) if len(signal) else 0.0,
        "signal_hit_rate": float(np.mean(y_true[signal])) if signal.any() else float("nan"),
        "avg_future_return_all": float(np.mean(future_return))
        if len(future_return)
        else float("nan"),
        "avg_future_return_signal": float(np.mean(signal_returns))
        if signal.any()
        else float("nan"),
        "avg_adjusted_signal_return": float(np.mean(adjusted_signal_returns))
        if signal.any()
        else float("nan"),
        "strategy_total_return": total_return,
        "strategy_sharpe": sharpe,
        "strategy_max_drawdown": max_dd,
        "strategy_trades": int(np.sum((position == 1) & (np.r_[0.0, position[:-1]] == 0))),
    }


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1
    return float(drawdown.min())


def annualized_sharpe(returns: np.ndarray, timeframe: str) -> float:
    returns = returns[np.isfinite(returns)]
    if len(returns) < 2 or np.std(returns) == 0:
        return float("nan")
    return float(np.sqrt(periods_per_year(timeframe)) * np.mean(returns) / np.std(returns))


def periods_per_year(timeframe: str) -> float:
    unit = timeframe[-1]
    value = int(timeframe[:-1])
    minutes_by_unit = {"m": 1, "h": 60, "d": 1440, "w": 10080}
    minutes = value * minutes_by_unit.get(unit, 60)
    return 365 * 24 * 60 / minutes


def build_ensemble_results(
    successful_results: list[TaskResult],
    args: BenchmarkArgs,
) -> TaskResult:
    by_pair_fold: dict[tuple[str, int], list[pd.DataFrame]] = {}
    for result in successful_results:
        if result.model == "ensemble" or result.status != "ok":
            continue
        if not result.predictions:
            continue
        pred_df = pd.DataFrame(result.predictions)
        for (pair, fold), group in pred_df.groupby(["pair", "fold"]):
            by_pair_fold.setdefault((str(pair), int(fold)), []).append(group.copy())

    metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for (pair, fold), frames in by_pair_fold.items():
        if len(frames) < 2:
            continue
        merged = frames[0][["date", "close", "target", "future_return", "next_return"]].copy()
        proba_columns = []
        for idx, frame in enumerate(frames):
            column = f"proba_{idx}"
            aligned = frame[["date", "proba_up"]].rename(columns={"proba_up": column})
            merged = merged.merge(aligned, on="date", how="inner")
            proba_columns.append(column)
        if not proba_columns or merged.empty:
            continue
        merged["proba_up"] = merged[proba_columns].mean(axis=1)
        merged["prediction"] = (merged["proba_up"] >= 0.5).astype(int)
        merged["model"] = "ensemble"
        merged["pair"] = pair
        merged["fold"] = fold

        y_true = merged["target"].to_numpy(dtype=int)
        proba = merged["proba_up"].to_numpy(dtype=float)
        fold_frame = merged[["date", "close", "future_return", "next_return"]].copy()
        fold_frame["date"] = pd.to_datetime(fold_frame["date"], utc=True)

        metrics_rows.append(
            score_predictions(
                model="ensemble",
                pair=pair,
                fold=fold,
                y_true=y_true,
                proba=proba,
                fold_frame=fold_frame,
                args=args,
                skipped_reason=f"averaged_{len(frames)}_models",
            )
        )
        prediction_rows.extend(merged.to_dict("records"))

    return TaskResult(
        model="ensemble",
        pair="ALL",
        status="ok" if metrics_rows else "skipped",
        metrics=metrics_rows,
        predictions=prediction_rows,
        error="" if metrics_rows else "Need at least two successful base models per pair/fold.",
    )


def summarize_metrics(metrics_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if metrics_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    numeric_cols = [
        column
        for column in metrics_df.columns
        if column
        not in {
            "model",
            "pair",
            "fold",
            "status",
            "skipped_reason",
        }
        and pd.api.types.is_numeric_dtype(metrics_df[column])
    ]

    def weighted_summary(group: pd.DataFrame) -> dict[str, float]:
        weights = group["rows"].clip(lower=1)
        values: dict[str, float] = {
            "folds": float(len(group)),
            "pairs": float(group["pair"].nunique()),
            "rows": float(group["rows"].sum()),
        }
        for column in numeric_cols:
            if column in {"rows"}:
                continue
            series = group[column]
            if series.notna().any():
                values[column] = float(np.average(series.fillna(series.mean()), weights=weights))
            else:
                values[column] = float("nan")
        return values

    model_rows = []
    for model, group in metrics_df.groupby("model", dropna=False):
        model_rows.append({"model": model, **weighted_summary(group)})
    model_summary = pd.DataFrame(model_rows)

    model_pair_rows = []
    for (model, pair), group in metrics_df.groupby(["model", "pair"], dropna=False):
        model_pair_rows.append({"model": model, "pair": pair, **weighted_summary(group)})
    model_pair_summary = pd.DataFrame(model_pair_rows)

    sort_columns = [
        column for column in ["strategy_sharpe", "f1", "roc_auc"] if column in model_summary
    ]
    if sort_columns:
        model_summary = model_summary.sort_values(sort_columns, ascending=False, na_position="last")
        model_pair_summary = model_pair_summary.sort_values(
            ["model", "strategy_sharpe", "f1"],
            ascending=[True, False, False],
            na_position="last",
        )
    return model_summary, model_pair_summary


def write_reports(results: list[TaskResult], args: BenchmarkArgs) -> None:
    output_dir = Path(args.output_dir)
    predictions_dir = output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    status_rows = []
    for result in results:
        status_rows.append(
            {
                "model": result.model,
                "pair": result.pair,
                "status": result.status,
                "error": result.error,
            }
        )
        metrics_rows.extend(result.metrics)
        if result.predictions:
            pred_df = pd.DataFrame(result.predictions)
            if result.model == "ensemble":
                path = predictions_dir / "ensemble_predictions.csv"
                pred_df.to_csv(path, index=False)
            else:
                pair = safe_pair_name(result.pair)
                path = predictions_dir / f"{pair}_{result.model}_predictions.csv"
                pred_df.to_csv(path, index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    status_df = pd.DataFrame(status_rows)
    metrics_df.to_csv(output_dir / "metrics_by_fold.csv", index=False)
    status_df.to_csv(output_dir / "run_status.csv", index=False)

    model_summary, model_pair_summary = summarize_metrics(metrics_df)
    model_summary.to_csv(output_dir / "model_summary.csv", index=False)
    model_pair_summary.to_csv(output_dir / "model_pair_summary.csv", index=False)

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(args), handle, indent=2)

    if not model_summary.empty:
        printable = model_summary[
            [
                column
                for column in [
                    "model",
                    "pairs",
                    "rows",
                    "f1",
                    "roc_auc",
                    "avg_adjusted_signal_return",
                    "strategy_total_return",
                    "strategy_sharpe",
                    "strategy_max_drawdown",
                    "signals",
                ]
                if column in model_summary.columns
            ]
        ]
        print("\nModel summary:")
        print(printable.to_string(index=False, float_format=lambda value: f"{value:0.4f}"))

    print(f"\nReports written to: {output_dir}")


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_models = [model for model in args.models if model != "ensemble"]
    requested_ensemble = "ensemble" in args.models
    task_args = asdict(args)
    tasks = [(model, pair, task_args) for model in base_models for pair in args.pairs]

    started = time.time()
    print(
        f"Running {len(tasks)} model/pair jobs across {args.jobs} workers "
        f"({len(base_models)} models x {len(args.pairs)} pairs)."
    )

    results: list[TaskResult] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_model_pair, task): task for task in tasks}
        for future in as_completed(futures):
            model, pair, _ = futures[future]
            result = future.result()
            results.append(result)
            if result.status == "ok":
                print(f"[ok]      {model:20s} {pair:12s} folds={len(result.metrics)}")
            elif result.status == "skipped":
                print(f"[skipped] {model:20s} {pair:12s} {result.error}")
            else:
                print(f"[failed]  {model:20s} {pair:12s} {result.error}")

    if requested_ensemble:
        ensemble = build_ensemble_results(
            [result for result in results if result.status == "ok"], args
        )
        results.append(ensemble)
        print(f"[{ensemble.status}] {ensemble.model:20s} ALL          {ensemble.error}")

    write_reports(results, args)
    elapsed = time.time() - started
    print(f"Completed in {elapsed:0.1f}s.")


if __name__ == "__main__":
    main()
