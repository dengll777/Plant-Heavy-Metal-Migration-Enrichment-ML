"""
Shared no-leakage final tuning workflow for logBCF models.

This module is used only by the final CatBoost, LightGBM, and RandomForest
scripts. It reads the original non-KNN-imputed Excel file and keeps
OrdinalEncoder, StandardScaler, KNNImputer, and the model inside one sklearn
Pipeline. train_test_split is called before any fit.
"""

from __future__ import annotations

from datetime import datetime
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


DATA_FILE = Path("\u690d\u7269\u91cd\u91d1\u5c5e\u6570\u636e\u586b\u8865.xlsx")
OUTPUT_DIR = Path("outputs")
TARGET_COL = "logBCF"
OTHER_TARGET_COLS = ["logTF", "logSCF", "logRCF"]
EXCLUDE_COLS = [
    "\u5e8f\u53f7",
    "\u7f16\u53f7",
    "ID",
    "id",
    "No.",
    "No",
    "\u6587\u732e",
    "\u53c2\u8003\u6587\u732e",
    "\u6765\u6e90",
    "\u5907\u6ce8",
    "\u6ce8\u91ca",
    "\u7ecf\u5ea6",
    "\u7eac\u5ea6",
    "Longitude",
    "Latitude",
    "longitude",
    "latitude",
]

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
KNN_CHOICES = [3, 5, 7, 9, 11]


def require_package(import_name: str, install_name: str | None = None) -> None:
    if importlib.util.find_spec(import_name) is None:
        pkg = install_name or import_name
        raise ImportError(
            f"Missing required package: {import_name}. "
            f"Install it with: python -m pip install {pkg}"
        )


def import_common_dependencies() -> dict:
    require_package("openpyxl")
    require_package("optuna")
    require_package("sklearn", "scikit-learn")

    import optuna
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import KNNImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    return {
        "ColumnTransformer": ColumnTransformer,
        "KFold": KFold,
        "KNNImputer": KNNImputer,
        "mean_absolute_error": mean_absolute_error,
        "mean_squared_error": mean_squared_error,
        "optuna": optuna,
        "OrdinalEncoder": OrdinalEncoder,
        "Pipeline": Pipeline,
        "r2_score": r2_score,
        "StandardScaler": StandardScaler,
        "train_test_split": train_test_split,
    }


def print_data_check(df: pd.DataFrame) -> None:
    print("\n========== Data check ==========")
    print(f"Data shape: {df.shape}")
    print("\nColumns:")
    for i, col in enumerate(df.columns, start=1):
        print(f"{i:03d}. {col}")
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print("================================\n")


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = set([TARGET_COL, *OTHER_TARGET_COLS, *EXCLUDE_COLS])
    feature_cols = [col for col in df.columns if col not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")
    return feature_cols


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_cols = X.select_dtypes(
        include=["object", "category", "bool", "datetime", "datetimetz"]
    ).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols


def split_params(params: dict) -> tuple[dict, int]:
    model_params = {key: value for key, value in params.items() if key != "knn_n_neighbors"}
    return model_params, int(params.get("knn_n_neighbors", 5))


def make_pipeline(
    model_builder: Callable[[dict], object],
    params: dict,
    numeric_cols: list[str],
    categorical_cols: list[str],
    deps: dict,
):
    model_params, knn_n_neighbors = split_params(params)

    transformers = []
    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                deps["OrdinalEncoder"](
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_cols,
            )
        )

    preprocessor = deps["ColumnTransformer"](transformers=transformers, remainder="drop")

    # Leakage control: this Pipeline is fitted only on X_train or each CV
    # training fold. The validation folds and X_test are only passed to predict,
    # so encoding, scaling, KNN imputation, and model fitting do not see them.
    return deps["Pipeline"](
        steps=[
            ("encode", preprocessor),
            ("scale", deps["StandardScaler"]()),
            ("impute", deps["KNNImputer"](n_neighbors=knn_n_neighbors)),
            ("model", model_builder(model_params)),
        ]
    )


def regression_metrics(y_true, y_pred, deps: dict) -> dict[str, float]:
    return {
        "R2": float(deps["r2_score"](y_true, y_pred)),
        "RMSE": float(np.sqrt(deps["mean_squared_error"](y_true, y_pred))),
        "MAE": float(deps["mean_absolute_error"](y_true, y_pred)),
    }


def cross_validate_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    model_builder: Callable[[dict], object],
    params: dict,
    numeric_cols: list[str],
    categorical_cols: list[str],
    deps: dict,
) -> tuple[dict[str, float], np.ndarray]:
    kf = deps["KFold"](n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.full(shape=len(y), fill_value=np.nan, dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(kf.split(X), start=1):
        pipe = make_pipeline(model_builder, params, numeric_cols, categorical_cols, deps)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof_pred[valid_idx] = pipe.predict(X.iloc[valid_idx])
        fold_metrics = regression_metrics(y.iloc[valid_idx], oof_pred[valid_idx], deps)
        print(
            f"Fold {fold}: R2={fold_metrics['R2']:.4f}, "
            f"RMSE={fold_metrics['RMSE']:.4f}, MAE={fold_metrics['MAE']:.4f}"
        )

    return regression_metrics(y, oof_pred, deps), oof_pred


def tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_builder: Callable[[dict], object],
    suggest_params: Callable[[object], dict],
    numeric_cols: list[str],
    categorical_cols: list[str],
    deps: dict,
    n_trials: int,
) -> tuple[dict, dict[str, float], np.ndarray]:
    optuna = deps["optuna"]

    def objective(trial):
        params = suggest_params(trial)
        cv_metrics, _ = cross_validate_pipeline(
            X_train,
            y_train,
            model_builder,
            params,
            numeric_cols,
            categorical_cols,
            deps,
        )
        return cv_metrics["RMSE"]

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    print(f"Best parameters: {best_params}")
    best_cv_metrics, cv_oof_pred = cross_validate_pipeline(
        X_train,
        y_train,
        model_builder,
        best_params,
        numeric_cols,
        categorical_cols,
        deps,
    )
    return best_params, best_cv_metrics, cv_oof_pred


def run_final_tuning(
    model_name: str,
    required_model_package: str,
    model_builder: Callable[[dict], object],
    suggest_params: Callable[[object], dict],
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=f"Final no-leakage tuning for {model_name}.")
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials. Default: 100.")
    args = parser.parse_args(argv)

    try:
        deps = import_common_dependencies()
        require_package(required_model_package)
    except ImportError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if not DATA_FILE.exists():
        print(f"ERROR: Data file not found: {DATA_FILE}", file=sys.stderr)
        return 1

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = OUTPUT_DIR / (
        f"results_logBCF_{model_name}_final_no_leakage_trials{args.n_trials}_{run_timestamp}.xlsx"
    )
    predictions_file = OUTPUT_DIR / (
        f"predictions_logBCF_{model_name}_final_no_leakage_trials{args.n_trials}_{run_timestamp}.xlsx"
    )

    df = pd.read_excel(DATA_FILE)
    print_data_check(df)

    if TARGET_COL not in df.columns:
        print(f"ERROR: target column '{TARGET_COL}' was not found.", file=sys.stderr)
        return 1

    before_rows = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    print(f"Dropped {before_rows - len(df)} rows with missing {TARGET_COL}.")
    print(f"Remaining rows: {len(df)}\n")

    feature_cols = select_feature_columns(df)
    present_excluded = [col for col in EXCLUDE_COLS if col in df.columns]
    print(f"Excluded non-feature columns present in data: {present_excluded}")
    print(f"Selected {len(feature_cols)} feature columns.\n")

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()
    numeric_cols, categorical_cols = split_feature_types(X)
    print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}\n")

    X_train, X_test, y_train, y_test = deps["train_test_split"](
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}\n")

    best_params, cv_metrics, cv_oof_pred = tune_model(
        X_train,
        y_train,
        model_builder,
        suggest_params,
        numeric_cols,
        categorical_cols,
        deps,
        args.n_trials,
    )

    final_pipe = make_pipeline(model_builder, best_params, numeric_cols, categorical_cols, deps)
    final_pipe.fit(X_train, y_train)
    train_pred = final_pipe.predict(X_train)
    test_pred = final_pipe.predict(X_test)

    train_metrics = regression_metrics(y_train, train_pred, deps)
    test_metrics = regression_metrics(y_test, test_pred, deps)

    metrics_df = pd.DataFrame(
        [
            {"dataset": "train", **train_metrics},
            {"dataset": "5-fold CV", **cv_metrics},
            {"dataset": "test", **test_metrics},
        ]
    )
    params_df = pd.DataFrame(
        [{"parameter": key, "value": value} for key, value in best_params.items()]
    )
    feature_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "feature_type": [
                "categorical" if col in categorical_cols else "numeric" for col in feature_cols
            ],
        }
    )
    metadata_df = pd.DataFrame(
        [
            {"item": "model", "value": model_name},
            {"item": "target", "value": TARGET_COL},
            {"item": "n_trials", "value": args.n_trials},
            {"item": "test_size", "value": TEST_SIZE},
            {"item": "random_state", "value": RANDOM_STATE},
            {"item": "cv_splits", "value": N_SPLITS},
            {"item": "best_params_json", "value": json.dumps(best_params, ensure_ascii=False)},
            {"item": "selection_metric", "value": "5-fold CV RMSE on X_train"},
            {"item": "pipeline", "value": "OrdinalEncoder -> StandardScaler -> KNNImputer -> model"},
        ]
    )

    train_predictions_df = pd.DataFrame(
        {
            "split": "train",
            "row_index": X_train.index,
            "y_true": y_train.to_numpy(),
            "y_pred": train_pred,
        }
    )
    cv_predictions_df = pd.DataFrame(
        {
            "split": "cv_oof_train",
            "row_index": X_train.index,
            "y_true": y_train.to_numpy(),
            "y_pred": cv_oof_pred,
        }
    )
    test_predictions_df = pd.DataFrame(
        {
            "split": "test",
            "row_index": X_test.index,
            "y_true": y_test.to_numpy(),
            "y_pred": test_pred,
        }
    )
    predictions_df = pd.concat(
        [train_predictions_df, cv_predictions_df, test_predictions_df],
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(results_file, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="metrics", index=False)
        params_df.to_excel(writer, sheet_name="best_params", index=False)
        feature_df.to_excel(writer, sheet_name="features", index=False)
        metadata_df.to_excel(writer, sheet_name="metadata", index=False)

    with pd.ExcelWriter(predictions_file, engine="openpyxl") as writer:
        predictions_df.to_excel(writer, sheet_name="predictions", index=False)

    print("\n========== Final metrics ==========")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved results to: {results_file.resolve()}")
    print(f"Saved predictions to: {predictions_file.resolve()}")
    return 0
