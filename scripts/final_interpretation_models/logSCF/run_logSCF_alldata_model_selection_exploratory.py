"""
Exploratory full-data model selection workflow for logSCF.

Important:
This full-data workflow is used only for exploratory interpretation after
no-leakage generalization evaluation. It is not used as an independent estimate
of generalization performance.

The script intentionally does not create an independent test split. All model
screening and tuning are based on 5-fold CV over all non-missing logSCF samples.
The final full-data fitting metrics are apparent fitting metrics only and must
not be interpreted as generalization performance.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import KNNImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    import optuna
except ImportError as exc:  # Optuna is required for the requested tuning stage.
    raise SystemExit(
        "Missing required package: optuna. Please install it before running this script."
    ) from exc


RANDOM_STATE = 42
TARGET = "logSCF"
DATA_FILE = "植物重金属数据填补.xlsx"

# Maintain this list for non-feature identifiers or metadata columns in the raw
# workbook. Target-like response columns are also excluded separately below.
EXCLUDE_COLS = [
    "No",
    "No.",
    "ID",
    "Id",
    "id",
    "Sample",
    "sample",
    "SampleID",
    "Sample_ID",
    "序号",
    "编号",
    "样本编号",
    "样品编号",
    "文献编号",
    "Reference",
    "reference",
    "References",
    "DOI",
    "doi",
]

TARGET_LIKE_COLS = ["logBCF", "logTF", "logSCF", "logRCF"]

NOTE_TEXT = (
    "This full-data workflow is used only for exploratory interpretation after "
    "no-leakage generalization evaluation. It is not used as an independent "
    "estimate of generalization performance."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-data exploratory 5-fold CV model selection for logSCF."
    )
    parser.add_argument("--data", default=DATA_FILE, help="Input raw Excel file.")
    parser.add_argument("--target", default=TARGET, help="Target column name.")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=100,
        help="Optuna trials per top candidate model. Default: 100.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV folds. Default: 5.",
    )
    parser.add_argument(
        "--exclude-cols",
        nargs="*",
        default=[],
        help="Additional non-feature columns to exclude.",
    )
    return parser.parse_args()


def import_optional_class(module_name: str, class_name: str) -> tuple[type | None, str | None]:
    try:
        module = importlib.import_module(module_name)
        return getattr(module, class_name), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def make_pipeline(model: Any, knn_neighbors: int = 5) -> Pipeline:
    # The complete preprocessing pipeline is fitted inside every CV fold and
    # again on all available data for the final exploratory interpretation model.
    return Pipeline(
        steps=[
            (
                "ordinal_encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=np.nan,
                ),
            ),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=knn_neighbors)),
            ("model", model),
        ]
    )


def evaluate_cv(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
) -> dict[str, float]:
    r2_values: list[float] = []
    rmse_values: list[float] = []
    mae_values: list[float] = []

    for train_idx, valid_idx in cv.split(X, y):
        fold_estimator = clone(estimator)
        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        fold_estimator.fit(X_train, y_train)
        y_pred = fold_estimator.predict(X_valid)

        r2_values.append(r2_score(y_valid, y_pred))
        rmse_values.append(rmse(y_valid, y_pred))
        mae_values.append(mean_absolute_error(y_valid, y_pred))

    return {
        "cv_R2_mean": float(np.mean(r2_values)),
        "cv_R2_std": float(np.std(r2_values, ddof=1)),
        "cv_RMSE_mean": float(np.mean(rmse_values)),
        "cv_RMSE_std": float(np.std(rmse_values, ddof=1)),
        "cv_MAE_mean": float(np.mean(mae_values)),
        "cv_MAE_std": float(np.std(mae_values, ddof=1)),
    }


def load_data(
    data_path: Path,
    target: str,
    extra_exclude_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
    try:
        df = pd.read_excel(data_path)
    except ImportError as exc:
        raise SystemExit(
            "Reading .xlsx requires openpyxl. Please install openpyxl and rerun."
        ) from exc

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in {data_path}.")

    original_n = len(df)
    df_model = df.loc[df[target].notna()].copy()
    if df_model.empty:
        raise ValueError(f"No non-missing samples found for target '{target}'.")

    excluded = set(EXCLUDE_COLS) | set(TARGET_LIKE_COLS) | set(extra_exclude_cols)
    feature_cols = [col for col in df_model.columns if col not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")

    X = df_model[feature_cols].copy()
    y = pd.to_numeric(df_model[target], errors="coerce")
    valid_y = y.notna()
    X = X.loc[valid_y].copy()
    y = y.loc[valid_y].copy()
    source_rows = df_model.loc[valid_y].copy()

    print(f"Loaded {data_path}")
    print(f"Original rows: {original_n}")
    print(f"Rows with non-missing {target}: {len(y)}")
    print(f"Feature count: {len(feature_cols)}")
    return X, y, feature_cols, source_rows


def initial_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=RANDOM_STATE),
        "Lasso": Lasso(random_state=RANDOM_STATE, max_iter=10000),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForestRegressor": RandomForestRegressor(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "AdaBoostRegressor": AdaBoostRegressor(random_state=RANDOM_STATE),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }

    xgb_class, xgb_error = import_optional_class("xgboost", "XGBRegressor")
    if xgb_class is None:
        models["XGBRegressor"] = {"skipped": xgb_error}
    else:
        models["XGBRegressor"] = xgb_class(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )

    lgbm_class, lgbm_error = import_optional_class("lightgbm", "LGBMRegressor")
    if lgbm_class is None:
        models["LGBMRegressor"] = {"skipped": lgbm_error}
    else:
        models["LGBMRegressor"] = lgbm_class(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )

    cat_class, cat_error = import_optional_class("catboost", "CatBoostRegressor")
    if cat_class is None:
        models["CatBoostRegressor"] = {"skipped": cat_error}
    else:
        models["CatBoostRegressor"] = cat_class(
            loss_function="RMSE",
            verbose=False,
            random_state=RANDOM_STATE,
        )

    return models


def run_initial_screening(
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, model in initial_models().items():
        row: dict[str, Any] = {"model": model_name, "status": "ok", "note": ""}
        if isinstance(model, dict) and "skipped" in model:
            row.update(
                {
                    "status": "skipped",
                    "note": model["skipped"],
                    "cv_R2_mean": np.nan,
                    "cv_R2_std": np.nan,
                    "cv_RMSE_mean": np.nan,
                    "cv_RMSE_std": np.nan,
                    "cv_MAE_mean": np.nan,
                    "cv_MAE_std": np.nan,
                }
            )
            rows.append(row)
            print(f"[initial] {model_name}: skipped ({model['skipped']})")
            continue

        try:
            metrics = evaluate_cv(make_pipeline(model, knn_neighbors=5), X, y, cv)
            row.update(metrics)
            print(
                f"[initial] {model_name}: "
                f"RMSE={metrics['cv_RMSE_mean']:.4f}, R2={metrics['cv_R2_mean']:.4f}"
            )
        except Exception as exc:
            row.update(
                {
                    "status": "failed",
                    "note": f"{type(exc).__name__}: {exc}",
                    "cv_R2_mean": np.nan,
                    "cv_R2_std": np.nan,
                    "cv_RMSE_mean": np.nan,
                    "cv_RMSE_std": np.nan,
                    "cv_MAE_mean": np.nan,
                    "cv_MAE_std": np.nan,
                }
            )
            print(f"[initial] {model_name}: failed ({exc})")
        rows.append(row)

    result = pd.DataFrame(rows)
    return result.sort_values(["status", "cv_RMSE_mean"], na_position="last")


def suggest_model_and_params(model_name: str, trial: optuna.Trial) -> tuple[Any, int, dict[str, Any]]:
    knn_neighbors = trial.suggest_categorical("knn_neighbors", [3, 5, 7, 9, 11])

    if model_name == "LinearRegression":
        params = {
            "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
        }
        return LinearRegression(**params), knn_neighbors, params

    if model_name == "Ridge":
        params = {
            "alpha": trial.suggest_float("alpha", 1e-6, 100.0, log=True),
            "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
            "random_state": RANDOM_STATE,
        }
        return Ridge(**params), knn_neighbors, params

    if model_name == "Lasso":
        params = {
            "alpha": trial.suggest_float("alpha", 1e-6, 10.0, log=True),
            "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
            "random_state": RANDOM_STATE,
            "max_iter": 20000,
        }
        return Lasso(**params), knn_neighbors, params

    if model_name == "DecisionTreeRegressor":
        params = {
            "max_depth": trial.suggest_categorical(
                "max_depth", [None] + list(range(2, 31))
            ),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2", 0.5, 0.7, 1.0]
            ),
            "random_state": RANDOM_STATE,
        }
        return DecisionTreeRegressor(**params), knn_neighbors, params

    if model_name == "AdaBoostRegressor":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 2.0, log=True),
            "loss": trial.suggest_categorical("loss", ["linear", "square", "exponential"]),
            "random_state": RANDOM_STATE,
        }
        return AdaBoostRegressor(**params), knn_neighbors, params

    if model_name == "XGBRegressor":
        xgb_class, error = import_optional_class("xgboost", "XGBRegressor")
        if xgb_class is None:
            raise ImportError(error)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 100.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 100.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 10.0),
            "objective": "reg:squarederror",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": 0,
        }
        return xgb_class(**params), knn_neighbors, params

    if model_name == "GradientBoostingRegressor":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "max_features": trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2"]
            ),
            "random_state": RANDOM_STATE,
        }
        return GradientBoostingRegressor(**params), knn_neighbors, params

    if model_name == "RandomForestRegressor":
        max_depth_choice = trial.suggest_categorical(
            "max_depth", [None] + list(range(3, 31))
        )
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1500),
            "max_depth": max_depth_choice,
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2", 0.5, 0.7, 1.0]
            ),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        return RandomForestRegressor(**params), knn_neighbors, params

    if model_name == "LGBMRegressor":
        lgbm_class, error = import_optional_class("lightgbm", "LGBMRegressor")
        if lgbm_class is None:
            raise ImportError(error)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.50, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 1.00),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 100.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 100.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }
        return lgbm_class(**params), knn_neighbors, params

    if model_name == "CatBoostRegressor":
        cat_class, error = import_optional_class("catboost", "CatBoostRegressor")
        if cat_class is None:
            raise ImportError(error)
        params = {
            "iterations": trial.suggest_int("iterations", 100, 1500),
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 100.0, log=True),
            "random_strength": trial.suggest_float(
                "random_strength", 1e-8, 10.0, log=True
            ),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
            "border_count": trial.suggest_categorical(
                "border_count", [32, 64, 128, 254]
            ),
            "loss_function": "RMSE",
            "verbose": False,
            "random_state": RANDOM_STATE,
        }
        return cat_class(**params), knn_neighbors, params

    raise ValueError(f"No tuning search space is defined for {model_name}.")


def choose_top3(initial_df: pd.DataFrame) -> list[str]:
    eligible = initial_df.loc[
        (initial_df["status"] == "ok") & initial_df["cv_RMSE_mean"].notna()
    ].sort_values("cv_RMSE_mean")
    selected = eligible["model"].head(3).tolist()

    if len(selected) < 3:
        for fallback in [
            "GradientBoostingRegressor",
            "RandomForestRegressor",
            "CatBoostRegressor",
        ]:
            if fallback not in selected:
                selected.append(fallback)
            if len(selected) == 3:
                break

    return selected[:3]


def tune_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    n_trials: int,
) -> dict[str, Any]:
    print(f"[tuning] {model_name}: {n_trials} trials")

    def objective(trial: optuna.Trial) -> float:
        model, knn_neighbors, _ = suggest_model_and_params(model_name, trial)
        metrics = evaluate_cv(make_pipeline(model, knn_neighbors), X, y, cv)
        trial.set_user_attr("cv_R2_mean", metrics["cv_R2_mean"])
        trial.set_user_attr("cv_RMSE_mean", metrics["cv_RMSE_mean"])
        trial.set_user_attr("cv_MAE_mean", metrics["cv_MAE_mean"])
        return metrics["cv_RMSE_mean"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_trial = study.best_trial
    _, _, model_params = suggest_model_and_params(model_name, best_trial)
    best_params = dict(best_trial.params)
    best_params["model_params"] = model_params

    return {
        "model": model_name,
        "status": "ok",
        "best_cv_R2": best_trial.user_attrs["cv_R2_mean"],
        "best_cv_RMSE": best_trial.user_attrs["cv_RMSE_mean"],
        "best_cv_MAE": best_trial.user_attrs["cv_MAE_mean"],
        "best_params": json.dumps(best_params, ensure_ascii=False),
        "note": "",
    }


def run_top3_tuning(
    model_names: list[str],
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    n_trials: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name in model_names:
        try:
            row = tune_model(model_name, X, y, cv, n_trials)
            print(
                f"[tuning] {model_name}: "
                f"best RMSE={row['best_cv_RMSE']:.4f}, R2={row['best_cv_R2']:.4f}"
            )
        except Exception as exc:
            row = {
                "model": model_name,
                "status": "skipped" if isinstance(exc, ImportError) else "failed",
                "best_cv_R2": np.nan,
                "best_cv_RMSE": np.nan,
                "best_cv_MAE": np.nan,
                "best_params": "{}",
                "note": f"{type(exc).__name__}: {exc}",
            }
            print(f"[tuning] {model_name}: {row['status']} ({exc})")
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["status", "best_cv_RMSE"], na_position="last")


def build_model_from_best(model_name: str, best_params_json: str) -> tuple[Any, int, dict[str, Any]]:
    params_all = json.loads(best_params_json)
    knn_neighbors = int(params_all["knn_neighbors"])
    model_params = params_all.get("model_params", {}).copy()

    if model_name == "XGBRegressor":
        xgb_class, error = import_optional_class("xgboost", "XGBRegressor")
        if xgb_class is None:
            raise ImportError(error)
        return xgb_class(**model_params), knn_neighbors, model_params
    if model_name == "LinearRegression":
        return LinearRegression(**model_params), knn_neighbors, model_params
    if model_name == "Ridge":
        return Ridge(**model_params), knn_neighbors, model_params
    if model_name == "Lasso":
        return Lasso(**model_params), knn_neighbors, model_params
    if model_name == "DecisionTreeRegressor":
        return DecisionTreeRegressor(**model_params), knn_neighbors, model_params
    if model_name == "AdaBoostRegressor":
        return AdaBoostRegressor(**model_params), knn_neighbors, model_params
    if model_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(**model_params), knn_neighbors, model_params
    if model_name == "RandomForestRegressor":
        return RandomForestRegressor(**model_params), knn_neighbors, model_params
    if model_name == "LGBMRegressor":
        lgbm_class, error = import_optional_class("lightgbm", "LGBMRegressor")
        if lgbm_class is None:
            raise ImportError(error)
        return lgbm_class(**model_params), knn_neighbors, model_params
    if model_name == "CatBoostRegressor":
        cat_class, error = import_optional_class("catboost", "CatBoostRegressor")
        if cat_class is None:
            raise ImportError(error)
        return cat_class(**model_params), knn_neighbors, model_params
    raise ValueError(f"Unsupported final model: {model_name}")


def fit_final_model(
    tuning_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    source_rows: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    eligible = tuning_df.loc[
        (tuning_df["status"] == "ok") & tuning_df["best_cv_RMSE"].notna()
    ].sort_values("best_cv_RMSE")
    if eligible.empty:
        raise RuntimeError("No successfully tuned model is available for final fitting.")

    best = eligible.iloc[0]
    model_name = str(best["model"])
    model, knn_neighbors, model_params = build_model_from_best(
        model_name, str(best["best_params"])
    )

    final_pipeline = make_pipeline(model, knn_neighbors)
    final_pipeline.fit(X, y)
    y_pred = final_pipeline.predict(X)

    metrics_df = pd.DataFrame(
        [
            {
                "best_model": model_name,
                "selection_metric": "lowest best_cv_RMSE from full-data 5-fold CV",
                "full_data_R2": r2_score(y, y_pred),
                "full_data_RMSE": rmse(y, y_pred),
                "full_data_MAE": mean_absolute_error(y, y_pred),
                "metric_type": "apparent/full-data fitting metrics; not generalization performance",
                "note": NOTE_TEXT,
            }
        ]
    )

    predictions_df = pd.DataFrame(
        {
            "source_index": source_rows.index,
            "y_true_logSCF": y.to_numpy(),
            "y_pred_logSCF": y_pred,
            "residual": y.to_numpy() - y_pred,
            "best_model": model_name,
        }
    )

    best_params_df = pd.DataFrame(
        [
            {
                "best_model": model_name,
                "knn_neighbors": knn_neighbors,
                "model_params": json.dumps(model_params, ensure_ascii=False),
                "raw_best_params": str(best["best_params"]),
            }
        ]
    )
    return final_pipeline, metrics_df, predictions_df, best_params_df


def notes_df(args: argparse.Namespace, n_samples: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"item": "purpose", "note": NOTE_TEXT},
            {
                "item": "test_set",
                "note": "No independent test set is created in this exploratory workflow.",
            },
            {
                "item": "cv",
                "note": f"Model screening and tuning use {args.n_splits}-fold CV over all non-missing {args.target} samples.",
            },
            {
                "item": "leakage_control",
                "note": "OrdinalEncoder, StandardScaler, and KNNImputer are fitted inside each CV fold as part of the Pipeline.",
            },
            {
                "item": "apparent_metrics",
                "note": "Final full-data metrics are apparent/full-data fitting metrics only.",
            },
            {"item": "n_non_missing_target_samples", "note": n_samples},
            {"item": "n_trials_per_candidate", "note": args.n_trials},
        ]
    )


def write_initial_workbook(path: Path, initial_df: pd.DataFrame, notes: pd.DataFrame) -> None:
    with pd.ExcelWriter(path) as writer:
        initial_df.to_excel(writer, sheet_name="initial_10models", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def write_tuning_workbook(path: Path, tuning_df: pd.DataFrame, notes: pd.DataFrame) -> None:
    with pd.ExcelWriter(path) as writer:
        tuning_df.to_excel(writer, sheet_name="top3_tuning", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def write_results_workbook(
    path: Path,
    initial_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    best_params_df: pd.DataFrame,
    feature_cols: list[str],
    notes: pd.DataFrame,
) -> None:
    features_df = pd.DataFrame(
        {"feature_index": range(1, len(feature_cols) + 1), "feature": feature_cols}
    )
    with pd.ExcelWriter(path) as writer:
        initial_df.to_excel(writer, sheet_name="initial_10models", index=False)
        tuning_df.to_excel(writer, sheet_name="top3_tuning", index=False)
        metrics_df.to_excel(writer, sheet_name="final_metrics", index=False)
        best_params_df.to_excel(writer, sheet_name="best_params", index=False)
        features_df.to_excel(writer, sheet_name="features", index=False)
        notes.to_excel(writer, sheet_name="notes", index=False)


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()

    data_path = Path(args.data)
    outputs_dir = Path("outputs")
    models_dir = Path("models")
    outputs_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    run_id = timestamp()
    X, y, feature_cols, source_rows = load_data(
        data_path, args.target, args.exclude_cols
    )
    cv = KFold(n_splits=args.n_splits, shuffle=True, random_state=RANDOM_STATE)
    notes = notes_df(args, len(y))

    initial_df = run_initial_screening(X, y, cv)
    initial_path = (
        outputs_dir
        / f"initial_10models_logSCF_alldata_5foldCV_exploratory_{run_id}.xlsx"
    )
    write_initial_workbook(initial_path, initial_df, notes)
    print(f"Saved initial screening: {initial_path}")

    top3 = choose_top3(initial_df)
    print(f"Top candidates for tuning: {', '.join(top3)}")
    tuning_df = run_top3_tuning(top3, X, y, cv, args.n_trials)
    tuning_path = (
        outputs_dir
        / f"top3_tuning_logSCF_alldata_5foldCV_exploratory_trials{args.n_trials}_{run_id}.xlsx"
    )
    write_tuning_workbook(tuning_path, tuning_df, notes)
    print(f"Saved tuning results: {tuning_path}")

    final_pipeline, metrics_df, predictions_df, best_params_df = fit_final_model(
        tuning_df, X, y, source_rows
    )

    results_path = (
        outputs_dir
        / f"results_logSCF_alldata_final_exploratory_trials{args.n_trials}_{run_id}.xlsx"
    )
    predictions_path = (
        outputs_dir
        / f"predictions_logSCF_alldata_final_exploratory_trials{args.n_trials}_{run_id}.xlsx"
    )
    model_path = (
        models_dir
        / f"logSCF_alldata_final_exploratory_pipeline_trials{args.n_trials}_{run_id}.joblib"
    )

    write_results_workbook(
        results_path,
        initial_df,
        tuning_df,
        metrics_df,
        best_params_df,
        feature_cols,
        notes,
    )
    predictions_df.to_excel(predictions_path, index=False)
    joblib.dump(final_pipeline, model_path)

    print(f"Saved final results: {results_path}")
    print(f"Saved final predictions: {predictions_path}")
    print(f"Saved final pipeline: {model_path}")
    print("Reminder: final full-data fitting metrics are apparent metrics only.")


if __name__ == "__main__":
    main()
