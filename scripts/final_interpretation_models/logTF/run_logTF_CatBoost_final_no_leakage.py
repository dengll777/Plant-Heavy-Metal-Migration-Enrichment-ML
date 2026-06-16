"""
Final no-leakage Optuna tuning for logTF CatBoostRegressor.
"""

from __future__ import annotations

from typing import Any

from run_logTF_final_common_no_leakage import (
    final_tune_and_evaluate,
    parse_common_args,
    require_module,
)


MODEL_NAME = "CatBoost"


def build_model(trial: Any, random_state: int) -> Any:
    catboost = require_module("catboost")
    return catboost.CatBoostRegressor(
        iterations=trial.suggest_int("iterations", 100, 1500),
        depth=trial.suggest_int("depth", 3, 10),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1e-3, 100.0, log=True),
        random_strength=trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 10.0),
        border_count=trial.suggest_categorical("border_count", [32, 64, 128, 254]),
        loss_function="RMSE",
        verbose=False,
        random_state=random_state,
        allow_writing_files=False,
    )


def main() -> None:
    args = parse_common_args("Final no-leakage logTF tuning for CatBoostRegressor.")
    final_tune_and_evaluate(MODEL_NAME, build_model, args)


if __name__ == "__main__":
    main()
