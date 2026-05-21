import logging
from typing import Any

from catboost import CatBoostClassifier, CatBoostRegressor

from freqtrade.freqai.base_models.BaseClassifierModel import BaseClassifierModel
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen


logger = logging.getLogger(__name__)


def _normalize_catboost_params(raw_params: dict[str, Any], *, task: str, targets: int = 1) -> dict:
    """
    Accept CatBoost params and a few common LightGBM/XGBoost names used in this bot's configs.
    """
    aliases = {
        "n_estimators": "iterations",
        "random_state": "random_seed",
        "n_jobs": "thread_count",
        "colsample_bytree": "rsm",
        "min_child_samples": "min_data_in_leaf",
    }
    ignored = {
        "num_leaves",
        "importance_type",
        "verbosity",
    }
    params: dict[str, Any] = {
        "iterations": 300,
        "learning_rate": 0.03,
        "depth": 6,
        "random_seed": 42,
        "thread_count": 1,
        "verbose": False,
        "allow_writing_files": False,
    }

    for key, value in raw_params.items():
        if key in ignored:
            continue
        params[aliases.get(key, key)] = value

    if "subsample" in params and "bootstrap_type" not in params:
        params["bootstrap_type"] = "Bernoulli"

    if task == "classifier":
        params.setdefault("loss_function", "Logloss")
        params.setdefault("auto_class_weights", "Balanced")
    else:
        params.setdefault("loss_function", "MultiRMSE" if targets > 1 else "RMSE")

    return params


class NaomiCatBoostRegressor(BaseRegressionModel):
    """
    CatBoost regressor for the existing NaomiFreqAI continuous return target.

    Run with:
    freqtrade backtesting -c user_data/config.json -c user_data/config.freqai-catboost.json \
      --freqaimodel NaomiCatBoostRegressor
    """

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        x_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"]
        train_weights = data_dictionary["train_weights"]
        n_targets = y_train.shape[1] if len(y_train.shape) > 1 else 1

        params = _normalize_catboost_params(
            self.model_training_parameters,
            task="regressor",
            targets=n_targets,
        )
        model = CatBoostRegressor(**params)
        init_model = self.get_init_model(dk.pair)

        fit_kwargs: dict[str, Any] = {
            "X": x_train,
            "y": y_train if n_targets > 1 else y_train.to_numpy().ravel(),
            "sample_weight": train_weights,
        }
        if init_model is not None:
            fit_kwargs["init_model"] = init_model

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            x_test = data_dictionary["test_features"]
            y_test = data_dictionary["test_labels"]
            fit_kwargs["eval_set"] = (
                x_test,
                y_test if n_targets > 1 else y_test.to_numpy().ravel(),
            )
            fit_kwargs["use_best_model"] = False

        logger.info("Training NaomiCatBoostRegressor with params: %s", params)
        model.fit(**fit_kwargs)
        return model


class NaomiCatBoostClassifier(BaseClassifierModel):
    """
    CatBoost classifier for FreqAI strategies with discrete trend labels.
    """

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        x_train = data_dictionary["train_features"]
        y_train = data_dictionary["train_labels"].to_numpy()[:, 0]
        train_weights = data_dictionary["train_weights"]

        params = _normalize_catboost_params(self.model_training_parameters, task="classifier")
        model = CatBoostClassifier(**params)
        init_model = self.get_init_model(dk.pair)

        fit_kwargs: dict[str, Any] = {
            "X": x_train,
            "y": y_train,
            "sample_weight": train_weights,
        }
        if init_model is not None:
            fit_kwargs["init_model"] = init_model

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            fit_kwargs["eval_set"] = (
                data_dictionary["test_features"],
                data_dictionary["test_labels"].to_numpy()[:, 0],
            )
            fit_kwargs["use_best_model"] = False

        logger.info("Training NaomiCatBoostClassifier with params: %s", params)
        model.fit(**fit_kwargs)
        return model
