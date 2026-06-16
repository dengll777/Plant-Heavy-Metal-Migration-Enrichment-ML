"""
Final no-leakage Optuna tuning for logSCF with RandomForestRegressor.

The raw Excel file is split before any fit. Encoding, scaling, and KNN
imputation are fitted only inside the sklearn Pipeline during CV/final fitting.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

try:
    import optuna
except ImportError as exc:
    raise SystemExit("Missing required dependency: optuna.") from exc


DATA_FILE = Path("植物重金属数据填补.xlsx")
OUTPUT_DIR = Path("outputs")
TARGET_COL = "logSCF"
LEAKAGE_TARGET_COLS = ["logBCF", "logTF", "logSCF", "logRCF"]
EXCLUDE_COLS: List[str] = []
MODEL_NAME = "RF"
RANDOM_STATE = 42
KNN_NEIGHBORS_CHOICES = [3, 5, 7, 9, 11]


def require_excel_engine() -> None:
    if importlib.util.find_spec("openpyxl") is None:
        raise SystemExit("Missing required dependency: openpyxl.")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def metrics_dict(prefix: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        f"{prefix}_R2": float(r2_score(y_true, y_pred)),
        f"{prefix}_RMSE": rmse(y_true, y_pred),
        f"{prefix}_MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def build_encoder(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    transformers: List[Tuple[str, Any, List[str]]] = []

    if categorical_cols:
        transformers.append(
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=np.nan,
                ),
                categorical_cols,
            )
        )
    if numeric_cols:
        transformers.append(("numeric", "passthrough", numeric_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(X: pd.DataFrame, params: Dict[str, Any], knn_neighbors: int) -> Pipeline:
    # No-leakage design:
    # train_test_split is called before this Pipeline is ever fitted. In Optuna,
    # cross_validate clones the full Pipeline for each training fold, so the
    # OrdinalEncoder, StandardScaler, and KNNImputer learn only from that fold's
    # training rows. No full-data encoding, StandardScaler().fit_transform(X_all),
    # or KNNImputer().fit_transform(X_all) is performed.
    return Pipeline(
        steps=[
            ("encoder", build_encoder(X)),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=knn_neighbors)),
            ("model", RandomForestRegressor(**params)),
        ]
    )


def suggest_params(trial: optuna.trial.Trial) -> Dict[str, Any]:
    max_depth_choice = trial.suggest_categorical(
        "max_depth", [None] + list(range(3, 31))
    )
    return {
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


def load_data() -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    df = pd.read_excel(DATA_FILE)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column not found: {TARGET_COL}")
    before = len(df)
    df = df.dropna(subset=[TARGET_COL]).copy()
    print(f"Dropped {before - len(df)} rows with missing {TARGET_COL}. Remaining rows: {len(df)}")

    exclude = set(LEAKAGE_TARGET_COLS) | set(EXCLUDE_COLS)
    feature_cols = [col for col in df.columns if col not in exclude]
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    y = df[TARGET_COL].astype(float)
    return X, y, feature_cols


def tune_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_trials: int,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial: optuna.trial.Trial) -> float:
        knn_neighbors = trial.suggest_categorical("knn_n_neighbors", KNN_NEIGHBORS_CHOICES)
        pipe = make_pipeline(X_train, suggest_params(trial), knn_neighbors)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            },
            n_jobs=1,
            error_score="raise",
        )
        trial.set_user_attr("cv_R2", float(np.mean(scores["test_r2"])))
        trial.set_user_attr("cv_RMSE", float(-np.mean(scores["test_rmse"])))
        trial.set_user_attr("cv_MAE", float(-np.mean(scores["test_mae"])))
        return trial.user_attrs["cv_RMSE"]

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = dict(study.best_trial.params)
    knn_neighbors = int(best_params.pop("knn_n_neighbors"))
    model_params = suggest_params(optuna.trial.FixedTrial(best_params))
    final_pipe = make_pipeline(X_train, model_params, knn_neighbors)
    final_pipe.fit(X_train, y_train)

    train_pred = final_pipe.predict(X_train)
    test_pred = final_pipe.predict(X_test)
    all_best_params = {"knn_n_neighbors": knn_neighbors, **model_params}

    result = {
        "model": MODEL_NAME,
        "n_trials": n_trials,
        "best_cv_R2": study.best_trial.user_attrs["cv_R2"],
        "best_cv_RMSE": study.best_trial.user_attrs["cv_RMSE"],
        "best_cv_MAE": study.best_trial.user_attrs["cv_MAE"],
        **metrics_dict("train", y_train.to_numpy(), train_pred),
        **metrics_dict("test", y_test.to_numpy(), test_pred),
        "best_params": json.dumps(all_best_params, ensure_ascii=False),
    }

    train_predictions = pd.DataFrame(
        {"set": "train", "index": X_train.index, "y_true": y_train.to_numpy(), "y_pred": train_pred}
    )
    test_predictions = pd.DataFrame(
        {"set": "test", "index": X_test.index, "y_true": y_test.to_numpy(), "y_pred": test_pred}
    )
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    return result, train_predictions, test_predictions, trials


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Final no-leakage tuning for {MODEL_NAME}.")
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test fraction.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="Split seed.")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    require_excel_engine()
    args = parse_args()
    X, y, feature_cols = load_data()
    print(f"Feature columns ({len(feature_cols)}): {feature_cols}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    result, train_predictions, test_predictions, trials = tune_and_evaluate(
        X_train, y_train, X_test, y_test, args.n_trials
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / (
        f"results_logSCF_{MODEL_NAME}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )
    predictions_path = OUTPUT_DIR / (
        f"predictions_logSCF_{MODEL_NAME}_final_no_leakage_trials{args.n_trials}_{timestamp}.xlsx"
    )

    with pd.ExcelWriter(results_path, engine="openpyxl") as writer:
        pd.DataFrame([result]).to_excel(writer, index=False, sheet_name="metrics")
        pd.DataFrame({"feature_cols": feature_cols}).to_excel(
            writer, index=False, sheet_name="features_used"
        )
        trials.to_excel(writer, index=False, sheet_name="optuna_trials")

    with pd.ExcelWriter(predictions_path, engine="openpyxl") as writer:
        train_predictions.to_excel(writer, index=False, sheet_name="train_predictions")
        test_predictions.to_excel(writer, index=False, sheet_name="test_predictions")

    print(f"Saved results to: {results_path}")
    print(f"Saved predictions to: {predictions_path}")


if __name__ == "__main__":
    main()
