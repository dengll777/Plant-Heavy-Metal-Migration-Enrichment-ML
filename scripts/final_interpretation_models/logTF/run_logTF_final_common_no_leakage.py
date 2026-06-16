"""
Shared no-leakage final tuning workflow for logTF models.

The entry scripts define one model-specific Optuna search space. This module
keeps train/test splitting, preprocessing, cross-validation, metrics, and file
output identical across the final CatBoost, GradientBoosting, and XGB runs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


DATA_FILE = Path("植物重金属数据填补.xlsx")
OUTPUT_DIR = Path("outputs")
TARGET_COL = "logTF"
RANDOM_STATE = 42
KNN_NEIGHBOR_CHOICES = [3, 5, 7, 9, 11]

# Non-feature columns. Missing names are ignored, which lets the script run
# across closely related versions of the raw workbook.
EXCLUDE_COLS = [
    "编号",
    "序号",
    "样本编号",
    "样品编号",
    "ID",
    "id",
    "No",
    "No.",
    "Index",
    "index",
    "植物名",
    "植物名称",
    "植物",
    "拉丁名",
    "物种",
    "品种",
    "部位",
    "采样点",
    "采样地点",
    "地区",
    "地点",
    "经度",
    "纬度",
    "文献",
    "来源",
    "备注",
    "处理",
    "group",
    "Group",
]

LEAKAGE_TARGETS = ["logBCF", "logTF", "logSCF", "logRCF"]


ModelFactory = Callable[[Any, int], Any]


def parse_common_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="Input raw .xlsx file.")
    parser.add_argument("--target", default=TARGET_COL, help="Target column name.")
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Hold-out test ratio.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


def optional_import(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def require_module(module_name: str, install_name: Optional[str] = None) -> Any:
    module = optional_import(module_name)
    if module is None:
        package = install_name or module_name
        raise ImportError(f"Missing dependency '{module_name}'. Install it with: pip install {package}")
    return module


def load_data(path: Path, target: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input data file not found: {path}")
    try:
        df = pd.read_excel(path)
    except ImportError as exc:
        raise ImportError("Reading .xlsx requires openpyxl. Install it with: pip install openpyxl") from exc
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in {path}.")
    return df


def choose_features(df: pd.DataFrame, target: str) -> List[str]:
    exclude = set(EXCLUDE_COLS) | set(LEAKAGE_TARGETS) | {target}
    feature_cols = [col for col in df.columns if col not in exclude]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")
    return feature_cols


def make_preprocess_pipeline(X: pd.DataFrame, knn_neighbors: int) -> Pipeline:
    categorical_cols = [
        col
        for col in X.columns
        if pd.api.types.is_object_dtype(X[col]) or pd.api.types.is_categorical_dtype(X[col])
    ]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    # Leakage control:
    # train_test_split happens before this pipeline is fitted anywhere.
    # In Optuna, cross_validate clones and fits the complete pipeline inside
    # each training fold. OrdinalEncoder, StandardScaler, and KNNImputer learn
    # only from that fold's training rows, never from validation or X_test.
    encoder = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_cols,
            ),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    return Pipeline(
        steps=[
            ("ordinal_encoder", encoder),
            ("standard_scaler", StandardScaler()),
            ("knn_imputer", KNNImputer(n_neighbors=knn_neighbors)),
        ]
    )


def make_pipeline(model: Any, X: pd.DataFrame, knn_neighbors: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocess_pipeline(X, knn_neighbors)),
            ("model", model),
        ]
    )


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def metrics_from_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(rmse(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def cv_metrics(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> Dict[str, float]:
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "R2": "r2",
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
        },
        n_jobs=1,
        error_score="raise",
    )
    return {
        "cv_R2": float(np.mean(scores["test_R2"])),
        "cv_RMSE": float(-np.mean(scores["test_RMSE"])),
        "cv_MAE": float(-np.mean(scores["test_MAE"])),
    }


def final_tune_and_evaluate(
    model_name: str,
    model_factory: ModelFactory,
    args: argparse.Namespace,
) -> None:
    optuna = require_module("optuna")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(args.data, args.target)
    df = raw_df.dropna(subset=[args.target]).copy()
    feature_cols = choose_features(df, args.target)

    X = df[feature_cols].copy()
    y = pd.to_numeric(df[args.target], errors="coerce")
    valid_target_mask = y.notna()
    X = X.loc[valid_target_mask].reset_index(drop=True)
    y = y.loc[valid_target_mask].reset_index(drop=True)

    if len(y) < 10:
        raise ValueError("Too few non-missing logTF rows for 5-fold CV plus hold-out testing.")

    # The split is the first operation that separates model development from
    # independent testing. No encoder, scaler, imputer, or model is fitted
    # before this line.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    def objective(trial: Any) -> float:
        knn_neighbors = trial.suggest_categorical("knn_n_neighbors", KNN_NEIGHBOR_CHOICES)
        model = model_factory(trial, args.random_state)
        pipeline = make_pipeline(model, X_train, knn_neighbors)
        scores = cv_metrics(pipeline, X_train, y_train, args.random_state)
        return scores["cv_RMSE"]

    sampler = optuna.samplers.TPESampler(seed=args.random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    print(f"=== Final tuning {model_name}: {args.n_trials} Optuna trials, 5-fold CV on X_train ===")
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_knn_neighbors = int(best_params["knn_n_neighbors"])
    best_model = model_factory(study.best_trial, args.random_state)
    best_pipeline = make_pipeline(best_model, X_train, best_knn_neighbors)

    best_cv = cv_metrics(best_pipeline, X_train, y_train, args.random_state)
    best_pipeline.fit(X_train, y_train)

    train_pred = best_pipeline.predict(X_train)
    test_pred = best_pipeline.predict(X_test)
    train_scores = metrics_from_predictions(y_train, train_pred)
    test_scores = metrics_from_predictions(y_test, test_pred)

    result_df = pd.DataFrame(
        [
            {
                "model": model_name,
                "train_R2": train_scores["R2"],
                "train_RMSE": train_scores["RMSE"],
                "train_MAE": train_scores["MAE"],
                "cv_R2": best_cv["cv_R2"],
                "cv_RMSE": best_cv["cv_RMSE"],
                "cv_MAE": best_cv["cv_MAE"],
                "test_R2": test_scores["R2"],
                "test_RMSE": test_scores["RMSE"],
                "test_MAE": test_scores["MAE"],
                "best_params": json.dumps(best_params, ensure_ascii=False),
            }
        ]
    )

    train_predictions = pd.DataFrame(
        {
            "split": "train",
            "row_id_after_target_drop": X_train.index,
            "y_true": y_train.to_numpy(),
            "y_pred": train_pred,
        }
    )
    test_predictions = pd.DataFrame(
        {
            "split": "test",
            "row_id_after_target_drop": X_test.index,
            "y_true": y_test.to_numpy(),
            "y_pred": test_pred,
        }
    )
    prediction_df = pd.concat([train_predictions, test_predictions], ignore_index=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = (
        OUTPUT_DIR
        / f"results_logTF_{model_name}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )
    prediction_file = (
        OUTPUT_DIR
        / f"predictions_logTF_{model_name}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )

    with pd.ExcelWriter(result_file, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="metrics", index=False)
        pd.DataFrame(
            {
                "param": list(best_params.keys()),
                "value": list(best_params.values()),
            }
        ).to_excel(writer, sheet_name="best_params", index=False)
        pd.DataFrame(
            {
                "item": [
                    "data_file",
                    "target",
                    "n_rows_raw",
                    "n_rows_after_drop_target",
                    "n_features",
                    "n_train",
                    "n_test",
                    "test_size",
                    "random_state",
                    "n_trials",
                    "cv",
                    "excluded_targets",
                    "exclude_cols",
                ],
                "value": [
                    str(args.data),
                    args.target,
                    len(raw_df),
                    len(df),
                    len(feature_cols),
                    len(X_train),
                    len(X_test),
                    args.test_size,
                    args.random_state,
                    args.n_trials,
                    "KFold(n_splits=5, shuffle=True)",
                    ", ".join(LEAKAGE_TARGETS),
                    ", ".join(EXCLUDE_COLS),
                ],
            }
        ).to_excel(writer, sheet_name="run_info", index=False)
        pd.DataFrame({"feature": feature_cols}).to_excel(writer, sheet_name="features", index=False)

    with pd.ExcelWriter(prediction_file, engine="openpyxl") as writer:
        prediction_df.to_excel(writer, sheet_name="predictions", index=False)

    print("\nDone.")
    print(f"Best CV RMSE: {best_cv['cv_RMSE']:.6f}")
    print(f"Test RMSE: {test_scores['RMSE']:.6f}")
    print(f"Saved results to: {result_file}")
    print(f"Saved predictions to: {prediction_file}")
