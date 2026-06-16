from __future__ import annotations

from logBCF_final_no_leakage_common import KNN_CHOICES, RANDOM_STATE, run_final_tuning


MODEL_NAME = "CatBoost"


def build_model(params: dict):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        loss_function="RMSE",
        verbose=False,
        random_state=RANDOM_STATE,
        allow_writing_files=False,
        **params,
    )


def suggest_params(trial) -> dict:
    return {
        "iterations": trial.suggest_int("iterations", 100, 1500),
        "depth": trial.suggest_int("depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 100.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 1e-3, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
        "border_count": trial.suggest_categorical("border_count", [32, 64, 128, 254]),
        "knn_n_neighbors": trial.suggest_categorical("knn_n_neighbors", KNN_CHOICES),
    }


if __name__ == "__main__":
    raise SystemExit(
        run_final_tuning(
            model_name=MODEL_NAME,
            required_model_package="catboost",
            model_builder=build_model,
            suggest_params=suggest_params,
        )
    )
