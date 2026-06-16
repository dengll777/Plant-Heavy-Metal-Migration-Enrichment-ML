"""Final no-leakage Optuna tuning for logRCF with GradientBoostingRegressor."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


MODEL_LABEL = "GradientBoosting"
TARGET = "logRCF"
DATA_FILE = "\u690d\u7269\u91cd\u91d1\u5c5e\u6570\u636e\u586b\u8865.xlsx"
RELATED_TARGETS = ["logBCF", "logTF", "logSCF", "logRCF"]
EXCLUDE_COLS = [
    "\u5e8f\u53f7",
    "\u7f16\u53f7",
    "\u6837\u54c1\u7f16\u53f7",
    "\u6837\u672c\u7f16\u53f7",
    "SampleID",
    "Sample_ID",
    "ID",
    "id",
    "No",
    "No.",
    "\u690d\u7269\u540d\u79f0",
    "\u690d\u7269\u540d",
    "Plant",
    "Species",
    "\u4e2d\u6587\u540d",
    "\u62c9\u4e01\u540d",
    "\u6587\u732e",
    "Reference",
    "DOI",
]
KNN_NEIGHBORS = [3, 5, 7, 9, 11]
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Final no-leakage Optuna tuning for logRCF with "
            "GradientBoostingRegressor."
        )
    )
    parser.add_argument("--data-file", default=DATA_FILE)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def require_module(module_name: str, install_hint: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise SystemExit(
            f"Missing required dependency: {module_name}. "
            f"Install it first, for example: {install_hint}"
        )


def rmse(y_true: Any, y_pred: Any) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def metric_dict(y_true: Any, y_pred: Any, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}_R2": r2_score(y_true, y_pred),
        f"{prefix}_RMSE": rmse(y_true, y_pred),
        f"{prefix}_MAE": mean_absolute_error(y_true, y_pred),
    }


def make_preprocessor(X: pd.DataFrame, knn_neighbors: int) -> Pipeline:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    transformers = []
    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_cols,
            )
        )
    if not transformers:
        raise ValueError("No usable feature columns were found.")

    # Leakage control:
    # train_test_split happens before any fit. In Optuna, cross_validate clones
    # and fits this full Pipeline inside each training fold. Therefore
    # OrdinalEncoder, StandardScaler, and KNNImputer learn only from the fold's
    # training rows; there is no full-data encoding, scaling, or imputation.
    return Pipeline(
        steps=[
            ("encoder", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=knn_neighbors)),
        ]
    )


def make_pipeline(X: pd.DataFrame, model: Any, knn_neighbors: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X, knn_neighbors)),
            ("model", model),
        ]
    )


def load_data(data_file: Path) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    df = pd.read_excel(data_file)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found in {data_file}.")

    original_rows = len(df)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    dropped_rows = original_rows - len(df)

    exclude = set(RELATED_TARGETS) | set(EXCLUDE_COLS)
    feature_cols = [col for col in df.columns if col not in exclude]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")

    return df[feature_cols].copy(), df[TARGET].astype(float).copy(), [
        f"Dropped {dropped_rows} rows with missing/non-numeric {TARGET}."
    ]


def suggest_model_params(trial: Any) -> Dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.30, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.50, 1.00),
        "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
    }


def main() -> None:
    args = parse_args()
    require_module("openpyxl", "python -m pip install openpyxl")
    require_module("optuna", "python -m pip install optuna")

    import optuna

    warnings.filterwarnings("ignore", category=UserWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y, notes = load_data(Path(args.data_file))

    # The independent test set is created before any encoder/scaler/imputer/model
    # is fit. It is not touched by Optuna or 5-fold CV.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=args.random_state)
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
    }

    def objective(trial: Any) -> float:
        knn_neighbors = trial.suggest_categorical("knn_n_neighbors", KNN_NEIGHBORS)
        model_params = suggest_model_params(trial)
        model = GradientBoostingRegressor(
            random_state=args.random_state,
            **model_params,
        )
        pipeline = make_pipeline(X_train, model, knn_neighbors)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            scoring=scoring,
            cv=cv,
            n_jobs=args.n_jobs,
            error_score="raise",
        )
        trial.set_user_attr("cv_R2", float(np.mean(scores["test_r2"])))
        trial.set_user_attr("cv_RMSE", float(-np.mean(scores["test_neg_rmse"])))
        trial.set_user_attr("cv_MAE", float(-np.mean(scores["test_neg_mae"])))
        return float(-np.mean(scores["test_neg_rmse"]))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.random_state),
    )
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_knn = best_params.pop("knn_n_neighbors")
    best_model = GradientBoostingRegressor(
        random_state=args.random_state,
        **best_params,
    )
    best_pipeline = make_pipeline(X_train, best_model, best_knn)

    # Final fit is only after CV model selection. X_test remains a held-out
    # independent evaluation set and is never used by the objective.
    best_pipeline.fit(X_train, y_train)
    train_pred = best_pipeline.predict(X_train)
    test_pred = best_pipeline.predict(X_test)

    all_best_params = {
        "knn_n_neighbors": best_knn,
        "random_state": args.random_state,
        **best_params,
    }
    results = pd.DataFrame(
        [
            {
                "model": "GradientBoostingRegressor",
                "target": TARGET,
                "n_trials": args.n_trials,
                "best_cv_R2": best_trial.user_attrs["cv_R2"],
                "best_cv_RMSE": best_trial.user_attrs["cv_RMSE"],
                "best_cv_MAE": best_trial.user_attrs["cv_MAE"],
                **metric_dict(y_train, train_pred, "train"),
                **metric_dict(y_test, test_pred, "test"),
                "best_params": json.dumps(all_best_params, ensure_ascii=False, sort_keys=True),
            }
        ]
    )
    metadata = pd.DataFrame(
        {
            "item": [
                "data_file",
                "target",
                "n_samples_after_dropna_target",
                "n_features",
                "test_size",
                "random_state",
                "cv",
                "notes",
            ],
            "value": [
                args.data_file,
                TARGET,
                len(y),
                X.shape[1],
                args.test_size,
                args.random_state,
                "5-fold KFold(shuffle=True)",
                " | ".join(notes),
            ],
        }
    )
    train_predictions = pd.DataFrame(
        {"split": "train", "row_index": y_train.index, "y_true": y_train.values, "y_pred": train_pred}
    )
    test_predictions = pd.DataFrame(
        {"split": "test", "row_index": y_test.index, "y_true": y_test.values, "y_pred": test_pred}
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = output_dir / (
        f"results_logRCF_{MODEL_LABEL}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )
    predictions_file = output_dir / (
        f"predictions_logRCF_{MODEL_LABEL}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )

    with pd.ExcelWriter(results_file, engine="openpyxl") as writer:
        results.to_excel(writer, index=False, sheet_name="metrics")
        pd.DataFrame([all_best_params]).to_excel(writer, index=False, sheet_name="best_params")
        metadata.to_excel(writer, index=False, sheet_name="metadata")

    with pd.ExcelWriter(predictions_file, engine="openpyxl") as writer:
        train_predictions.to_excel(writer, index=False, sheet_name="train_predictions")
        test_predictions.to_excel(writer, index=False, sheet_name="test_predictions")

    print(f"Saved results to: {results_file}")
    print(f"Saved predictions to: {predictions_file}")


if __name__ == "__main__":
    main()
