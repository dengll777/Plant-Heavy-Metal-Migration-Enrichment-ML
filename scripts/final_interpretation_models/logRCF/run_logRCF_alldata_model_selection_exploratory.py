"""
Exploratory full-data model selection workflow for logRCF.

Important scientific positioning:
This full-data workflow is used only for exploratory interpretation after
no-leakage generalization evaluation. It is not used as an independent estimate
of generalization performance.

The final full-data model and its apparent/full-data fitting metrics are meant
for downstream SHAP, PDP, and mechanism exploration. Generalization performance
should still be judged from the previous no-leakage 5-fold CV and independent
test results.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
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


DATA_FILE = "植物重金属数据填补.xlsx"
TARGET_COL = "logRCF"
RANDOM_STATE = 42

# Edit this list only if project-specific metadata columns need to be excluded.
# Missing names are ignored. Target/leakage columns are excluded separately below.
EXCLUDE_COLS = [
    "No.",
    "No",
    "ID",
    "SampleID",
    "Sample_ID",
    "序号",
    "编号",
    "样本编号",
    "文献",
    "Reference",
    "reference",
    "Author",
    "作者",
    "Year",
    "年份",
    "DOI",
    "备注",
    "Note",
    "notes",
]

LEAKAGE_TARGET_COLS = ["logBCF", "logTF", "logSCF", "logRCF"]
NOTE_TEXT = (
    "This full-data workflow is used only for exploratory interpretation after "
    "no-leakage generalization evaluation. It is not used as an independent "
    "estimate of generalization performance."
)
FINAL_NOTE_TEXT = (
    "This full-data model is trained only for SHAP/PDP exploratory "
    "interpretation. It is not used to evaluate generalization performance. "
    "Generalization should be evaluated using the previous no-leakage 5-fold "
    "CV and independent test results."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-data exploratory model selection and final fitting for logRCF."
    )
    parser.add_argument("--data", default=DATA_FILE, help="Raw Excel data file.")
    parser.add_argument("--target", default=TARGET_COL, help="Target column.")
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Optuna trials per candidate model. Default: 50.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of CV folds. Default: 5.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed. Default: 42.",
    )
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def check_excel_dependencies() -> None:
    missing = []
    for package in ("openpyxl",):
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    if missing:
        raise ImportError(
            "Missing Excel dependency: "
            + ", ".join(missing)
            + ". Please install it, for example: pip install openpyxl"
        )


def import_optional(module_name: str) -> Optional[Any]:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def load_data(path: Path, target: str) -> Tuple[pd.DataFrame, pd.Series, List[str], pd.DataFrame]:
    check_excel_dependencies()
    df = pd.read_excel(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in {path}.")

    before_n = len(df)
    df_model = df.loc[df[target].notna()].copy()
    after_n = len(df_model)
    if after_n < 2:
        raise ValueError(f"Need at least 2 non-missing '{target}' samples, found {after_n}.")

    excluded = set(EXCLUDE_COLS) | set(LEAKAGE_TARGET_COLS)
    feature_cols = [col for col in df_model.columns if col not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns remain after exclusions.")

    y = pd.to_numeric(df_model[target], errors="coerce")
    valid_y = y.notna()
    df_model = df_model.loc[valid_y].copy()
    y = y.loc[valid_y].astype(float)
    X = df_model[feature_cols].copy()

    info = pd.DataFrame(
        [
            {"item": "input_file", "value": str(path)},
            {"item": "target", "value": target},
            {"item": "raw_rows", "value": before_n},
            {"item": "rows_after_target_dropna", "value": len(df_model)},
            {"item": "n_features", "value": len(feature_cols)},
            {"item": "excluded_columns_present", "value": json.dumps(
                [c for c in df.columns if c in excluded], ensure_ascii=False
            )},
        ]
    )
    return X, y, feature_cols, info


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = [
        col
        for col in X.columns
        if pd.api.types.is_object_dtype(X[col])
        or pd.api.types.is_categorical_dtype(X[col])
        or pd.api.types.is_bool_dtype(X[col])
    ]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    transformers = []
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_cols,
            )
        )
    if numeric_cols:
        transformers.append(("numeric", "passthrough", numeric_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_pipeline(model: Any, X: pd.DataFrame, knn_neighbors: int) -> Pipeline:
    # The encoder, scaler, and KNN imputer are deliberately inside the Pipeline.
    # During CV, every fold refits the full Pipeline, so there is no preprocessing
    # fitted on all rows before validation-fold prediction.
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(X)),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=knn_neighbors)),
            ("model", model),
        ]
    )


def rmse(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def metric_dict(y_true: Iterable[float], y_pred: Iterable[float]) -> Dict[str, float]:
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def cv_evaluate(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    knn_neighbors: int,
) -> Dict[str, float]:
    fold_metrics: List[Dict[str, float]] = []
    for train_idx, valid_idx in cv.split(X, y):
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        pipe = make_pipeline(clone(model), X_train, knn_neighbors)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_valid)
        fold_metrics.append(metric_dict(y_valid, pred))

    out: Dict[str, float] = {}
    for name in ("R2", "RMSE", "MAE"):
        values = np.array([m[name] for m in fold_metrics], dtype=float)
        out[f"cv_{name}_mean"] = float(np.mean(values))
        out[f"cv_{name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return out


def available_initial_models(random_state: int) -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = [
        {"model_name": "LinearRegression", "estimator": LinearRegression()},
        {"model_name": "Ridge", "estimator": Ridge(random_state=random_state)},
        {
            "model_name": "Lasso",
            "estimator": Lasso(random_state=random_state, max_iter=20000),
        },
        {
            "model_name": "DecisionTreeRegressor",
            "estimator": DecisionTreeRegressor(random_state=random_state),
        },
        {
            "model_name": "RandomForestRegressor",
            "estimator": RandomForestRegressor(
                n_estimators=500, random_state=random_state, n_jobs=-1
            ),
        },
        {
            "model_name": "AdaBoostRegressor",
            "estimator": AdaBoostRegressor(random_state=random_state),
        },
        {
            "model_name": "GradientBoostingRegressor",
            "estimator": GradientBoostingRegressor(random_state=random_state),
        },
    ]

    xgb = import_optional("xgboost")
    if xgb is not None:
        models.append(
            {
                "model_name": "XGBRegressor",
                "estimator": xgb.XGBRegressor(
                    objective="reg:squarederror",
                    random_state=random_state,
                    n_jobs=-1,
                    verbosity=0,
                ),
            }
        )
    else:
        models.append({"model_name": "XGBRegressor", "estimator": None, "skip_reason": "xgboost is not installed"})

    lgb = import_optional("lightgbm")
    if lgb is not None:
        models.append(
            {
                "model_name": "LGBMRegressor",
                "estimator": lgb.LGBMRegressor(
                    objective="regression",
                    random_state=random_state,
                    n_jobs=-1,
                    verbosity=-1,
                ),
            }
        )
    else:
        models.append({"model_name": "LGBMRegressor", "estimator": None, "skip_reason": "lightgbm is not installed"})

    catboost = import_optional("catboost")
    if catboost is not None:
        models.append(
            {
                "model_name": "CatBoostRegressor",
                "estimator": catboost.CatBoostRegressor(
                    loss_function="RMSE",
                    random_seed=random_state,
                    verbose=False,
                ),
            }
        )
    else:
        models.append({"model_name": "CatBoostRegressor", "estimator": None, "skip_reason": "catboost is not installed"})

    return models


def run_initial_screen(
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    random_state: int,
) -> pd.DataFrame:
    rows = []
    for item in available_initial_models(random_state):
        model_name = item["model_name"]
        estimator = item.get("estimator")
        row = {"model_name": model_name, "stage": "initial_10models_5foldCV"}
        if estimator is None:
            row.update({"status": "skipped", "note": item.get("skip_reason", "not available")})
        else:
            try:
                metrics = cv_evaluate(estimator, X, y, cv, knn_neighbors=5)
                row.update(metrics)
                row.update({"status": "ok", "note": ""})
            except Exception as exc:
                row.update({"status": "failed", "note": repr(exc)})
        rows.append(row)
    return pd.DataFrame(rows)


def select_candidates(initial_df: pd.DataFrame) -> List[str]:
    valid = initial_df.loc[initial_df["status"].eq("ok")].copy()
    candidates = (
        valid.sort_values("cv_RMSE_mean", ascending=True)["model_name"].head(3).tolist()
        if not valid.empty and "cv_RMSE_mean" in valid.columns
        else []
    )
    fallback = ["XGBRegressor", "GradientBoostingRegressor", "RandomForestRegressor"]
    if len(candidates) < 3:
        for name in fallback:
            if name not in candidates:
                candidates.append(name)
            if len(candidates) >= 3:
                break
    return candidates[:3]


def optuna_objective_factory(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    random_state: int,
) -> Callable[[Any], float]:
    def objective(trial: Any) -> float:
        knn_neighbors = trial.suggest_categorical("knn__n_neighbors", [3, 5, 7, 9, 11])
        model = suggest_model(model_name, trial, random_state)
        metrics = cv_evaluate(model, X, y, cv, knn_neighbors=knn_neighbors)
        trial.set_user_attr("cv_R2", metrics["cv_R2_mean"])
        trial.set_user_attr("cv_RMSE", metrics["cv_RMSE_mean"])
        trial.set_user_attr("cv_MAE", metrics["cv_MAE_mean"])
        return metrics["cv_RMSE_mean"]

    return objective


def suggest_model(model_name: str, trial: Any, random_state: int) -> Any:
    if model_name == "LinearRegression":
        return LinearRegression()

    if model_name == "Ridge":
        return Ridge(
            alpha=trial.suggest_float("model__alpha", 1e-4, 100.0, log=True),
            random_state=random_state,
        )

    if model_name == "Lasso":
        return Lasso(
            alpha=trial.suggest_float("model__alpha", 1e-5, 10.0, log=True),
            random_state=random_state,
            max_iter=20000,
        )

    if model_name == "DecisionTreeRegressor":
        max_depth_choice = trial.suggest_categorical(
            "model__max_depth_choice", ["none", "int"]
        )
        max_depth = None
        if max_depth_choice == "int":
            max_depth = trial.suggest_int("model__max_depth", 2, 30)
        return DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=trial.suggest_int("model__min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("model__min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "model__max_features", [None, "sqrt", "log2", 0.5, 0.7, 1.0]
            ),
            random_state=random_state,
        )

    if model_name == "AdaBoostRegressor":
        return AdaBoostRegressor(
            n_estimators=trial.suggest_int("model__n_estimators", 50, 1000),
            learning_rate=trial.suggest_float("model__learning_rate", 0.005, 1.0, log=True),
            loss=trial.suggest_categorical("model__loss", ["linear", "square", "exponential"]),
            random_state=random_state,
        )

    if model_name == "XGBRegressor":
        xgb = import_optional("xgboost")
        if xgb is None:
            raise ImportError("xgboost is not installed")
        return xgb.XGBRegressor(
            n_estimators=trial.suggest_int("model__n_estimators", 100, 1500),
            max_depth=trial.suggest_int("model__max_depth", 2, 10),
            learning_rate=trial.suggest_float("model__learning_rate", 0.005, 0.30, log=True),
            subsample=trial.suggest_float("model__subsample", 0.50, 1.00),
            colsample_bytree=trial.suggest_float("model__colsample_bytree", 0.50, 1.00),
            min_child_weight=trial.suggest_float("model__min_child_weight", 0.5, 20.0),
            reg_alpha=trial.suggest_float("model__reg_alpha", 1e-8, 100.0, log=True),
            reg_lambda=trial.suggest_float("model__reg_lambda", 1e-8, 100.0, log=True),
            gamma=trial.suggest_float("model__gamma", 0.0, 10.0),
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )

    if model_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(
            n_estimators=trial.suggest_int("model__n_estimators", 100, 1500),
            learning_rate=trial.suggest_float("model__learning_rate", 0.005, 0.30, log=True),
            max_depth=trial.suggest_int("model__max_depth", 2, 8),
            min_samples_split=trial.suggest_int("model__min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("model__min_samples_leaf", 1, 10),
            subsample=trial.suggest_float("model__subsample", 0.50, 1.00),
            max_features=trial.suggest_categorical("model__max_features", [None, "sqrt", "log2"]),
            random_state=random_state,
        )

    if model_name == "RandomForestRegressor":
        max_depth_choice = trial.suggest_categorical(
            "model__max_depth_choice", ["none", "int"]
        )
        max_depth = None
        if max_depth_choice == "int":
            max_depth = trial.suggest_int("model__max_depth", 3, 30)
        return RandomForestRegressor(
            n_estimators=trial.suggest_int("model__n_estimators", 200, 1500),
            max_depth=max_depth,
            min_samples_split=trial.suggest_int("model__min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("model__min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "model__max_features", ["sqrt", "log2", 0.5, 0.7, 1.0]
            ),
            bootstrap=trial.suggest_categorical("model__bootstrap", [True, False]),
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "LGBMRegressor":
        lgb = import_optional("lightgbm")
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        return lgb.LGBMRegressor(
            n_estimators=trial.suggest_int("model__n_estimators", 100, 1500),
            learning_rate=trial.suggest_float("model__learning_rate", 0.005, 0.30, log=True),
            max_depth=trial.suggest_int("model__max_depth", -1, 16),
            num_leaves=trial.suggest_int("model__num_leaves", 8, 128),
            min_child_samples=trial.suggest_int("model__min_child_samples", 5, 50),
            subsample=trial.suggest_float("model__subsample", 0.50, 1.00),
            colsample_bytree=trial.suggest_float("model__colsample_bytree", 0.50, 1.00),
            reg_alpha=trial.suggest_float("model__reg_alpha", 1e-8, 100.0, log=True),
            reg_lambda=trial.suggest_float("model__reg_lambda", 1e-8, 100.0, log=True),
            objective="regression",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )

    if model_name == "CatBoostRegressor":
        catboost = import_optional("catboost")
        if catboost is None:
            raise ImportError("catboost is not installed")
        return catboost.CatBoostRegressor(
            iterations=trial.suggest_int("model__iterations", 100, 1500),
            depth=trial.suggest_int("model__depth", 2, 10),
            learning_rate=trial.suggest_float("model__learning_rate", 0.005, 0.30, log=True),
            l2_leaf_reg=trial.suggest_float("model__l2_leaf_reg", 1e-3, 100.0, log=True),
            bagging_temperature=trial.suggest_float("model__bagging_temperature", 0.0, 10.0),
            random_strength=trial.suggest_float("model__random_strength", 0.0, 10.0),
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
        )

    raise ValueError(f"No tuning search space is defined for {model_name}.")


def params_to_final_model(model_name: str, params: Dict[str, Any], random_state: int) -> Tuple[Any, int]:
    knn_neighbors = int(params.get("knn__n_neighbors", 5))
    model_params = {
        key.replace("model__", ""): value
        for key, value in params.items()
        if key.startswith("model__")
    }

    if model_name == "LinearRegression":
        return LinearRegression(), knn_neighbors

    if model_name == "Ridge":
        model_params.update({"random_state": random_state})
        return Ridge(**model_params), knn_neighbors

    if model_name == "Lasso":
        model_params.update({"random_state": random_state, "max_iter": 20000})
        return Lasso(**model_params), knn_neighbors

    if model_name == "DecisionTreeRegressor":
        choice = model_params.pop("max_depth_choice", None)
        if choice == "none":
            model_params["max_depth"] = None
        model_params.update({"random_state": random_state})
        return DecisionTreeRegressor(**model_params), knn_neighbors

    if model_name == "AdaBoostRegressor":
        model_params.update({"random_state": random_state})
        return AdaBoostRegressor(**model_params), knn_neighbors

    if model_name == "RandomForestRegressor":
        choice = model_params.pop("max_depth_choice", None)
        if choice == "none":
            model_params["max_depth"] = None
        model_params.update({"random_state": random_state, "n_jobs": -1})
        return RandomForestRegressor(**model_params), knn_neighbors

    if model_name == "GradientBoostingRegressor":
        model_params.update({"random_state": random_state})
        return GradientBoostingRegressor(**model_params), knn_neighbors

    if model_name == "XGBRegressor":
        xgb = import_optional("xgboost")
        if xgb is None:
            raise ImportError("xgboost is not installed")
        model_params.update(
            {
                "objective": "reg:squarederror",
                "random_state": random_state,
                "n_jobs": -1,
                "verbosity": 0,
            }
        )
        return xgb.XGBRegressor(**model_params), knn_neighbors

    if model_name == "LGBMRegressor":
        lgb = import_optional("lightgbm")
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        model_params.update(
            {
                "objective": "regression",
                "random_state": random_state,
                "n_jobs": -1,
                "verbosity": -1,
            }
        )
        return lgb.LGBMRegressor(**model_params), knn_neighbors

    if model_name == "CatBoostRegressor":
        catboost = import_optional("catboost")
        if catboost is None:
            raise ImportError("catboost is not installed")
        model_params.update(
            {"loss_function": "RMSE", "random_seed": random_state, "verbose": False}
        )
        return catboost.CatBoostRegressor(**model_params), knn_neighbors

    raise ValueError(f"Cannot build final model for {model_name}.")


def run_candidate_tuning(
    candidate_names: List[str],
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
    n_trials: int,
    random_state: int,
) -> pd.DataFrame:
    optuna = import_optional("optuna")
    if optuna is None:
        raise ImportError("Optuna is required for candidate tuning. Please install it: pip install optuna")

    rows = []
    for model_name in candidate_names:
        row = {"model_name": model_name, "stage": "candidate_5foldCV_optuna", "n_trials": n_trials}
        try:
            sampler = optuna.samplers.TPESampler(seed=random_state)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            study.optimize(
                optuna_objective_factory(model_name, X, y, cv, random_state),
                n_trials=n_trials,
                show_progress_bar=False,
            )
            best = study.best_trial
            row.update(
                {
                    "status": "ok",
                    "best_cv_R2": best.user_attrs.get("cv_R2"),
                    "best_cv_RMSE": best.user_attrs.get("cv_RMSE"),
                    "best_cv_MAE": best.user_attrs.get("cv_MAE"),
                    "best_params": json.dumps(best.params, ensure_ascii=False),
                    "note": "",
                }
            )
        except Exception as exc:
            row.update({"status": "failed", "note": repr(exc)})
        rows.append(row)
    return pd.DataFrame(rows)


def fit_final_model(
    tuning_df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
) -> Tuple[str, Dict[str, Any], Pipeline, pd.DataFrame, pd.DataFrame]:
    valid = tuning_df.loc[tuning_df["status"].eq("ok")].copy()
    if valid.empty:
        raise RuntimeError("No tuned candidate model succeeded; cannot fit final model.")
    best_row = valid.sort_values("best_cv_RMSE", ascending=True).iloc[0]
    best_model_name = str(best_row["model_name"])
    best_params = json.loads(best_row["best_params"])
    model, knn_neighbors = params_to_final_model(best_model_name, best_params, random_state)

    # Full-data fitting below is intentional for the final interpretation model.
    # These apparent metrics are not generalization estimates.
    final_pipe = make_pipeline(model, X, knn_neighbors=knn_neighbors)
    final_pipe.fit(X, y)
    pred = final_pipe.predict(X)
    metrics = metric_dict(y, pred)

    metrics_df = pd.DataFrame(
        [
            {
                "model_name": best_model_name,
                "metric_type": "apparent/full-data fitting metrics; not generalization performance",
                "full_data_R2": metrics["R2"],
                "full_data_RMSE": metrics["RMSE"],
                "full_data_MAE": metrics["MAE"],
                "n_samples": len(y),
                "n_features": X.shape[1],
            }
        ]
    )
    predictions_df = pd.DataFrame(
        {
            "row_index": X.index,
            "y_true_logRCF": y.values,
            "y_pred_logRCF_full_data_fit": pred,
            "residual": y.values - pred,
            "metric_context": "apparent/full-data fitting prediction; not generalization performance",
        }
    )
    return best_model_name, best_params, final_pipe, metrics_df, predictions_df


def write_excel(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            safe_name = name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)


def notes_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"note": NOTE_TEXT},
            {"note": FINAL_NOTE_TEXT},
            {
                "note": (
                    "All CV scores in this script are from full-data exploratory "
                    "5-fold CV after the independent no-leakage evaluation has "
                    "already been completed."
                )
            },
            {
                "note": (
                    "The final full-data fitting metrics are apparent metrics "
                    "only and must not be reported as independent test performance."
                )
            },
            {
                "note": (
                    "No precomputed feature-KNN-imputed Excel file is read. "
                    "KNNImputer is fitted inside the Pipeline."
                )
            },
        ]
    )


def main() -> None:
    args = parse_args()
    base_dir = Path.cwd()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = base_dir / data_path

    outputs_dir = base_dir / "outputs"
    models_dir = base_dir / "models"
    outputs_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    run_time = timestamp()
    X, y, feature_cols, data_info = load_data(data_path, args.target)
    cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)

    initial_df = run_initial_screen(X, y, cv, args.random_state)
    features_df = pd.DataFrame({"feature": feature_cols})

    initial_path = outputs_dir / f"initial_10models_logRCF_alldata_5foldCV_exploratory_{run_time}.xlsx"
    write_excel(
        initial_path,
        {
            "initial_10models": initial_df,
            "features": features_df,
            "data_info": data_info,
            "notes": notes_df(),
        },
    )

    candidates = select_candidates(initial_df)
    tuning_df = run_candidate_tuning(candidates, X, y, cv, args.n_trials, args.random_state)
    tuning_path = outputs_dir / (
        f"candidate_tuning_logRCF_alldata_5foldCV_exploratory_trials{args.n_trials}_{run_time}.xlsx"
    )
    write_excel(
        tuning_path,
        {
            "candidate_tuning": tuning_df,
            "initial_10models": initial_df,
            "features": features_df,
            "notes": notes_df(),
        },
    )

    best_model_name, best_params, final_pipe, final_metrics_df, predictions_df = fit_final_model(
        tuning_df, X, y, args.random_state
    )
    best_params_df = pd.DataFrame(
        [{"model_name": best_model_name, "best_params": json.dumps(best_params, ensure_ascii=False)}]
    )

    results_path = outputs_dir / (
        f"results_logRCF_alldata_final_exploratory_trials{args.n_trials}_{run_time}.xlsx"
    )
    predictions_path = outputs_dir / (
        f"predictions_logRCF_alldata_final_exploratory_trials{args.n_trials}_{run_time}.xlsx"
    )
    model_path = models_dir / (
        f"logRCF_alldata_final_exploratory_pipeline_trials{args.n_trials}_{run_time}.joblib"
    )

    write_excel(
        results_path,
        {
            "initial_10models": initial_df,
            "candidate_tuning": tuning_df,
            "final_metrics": final_metrics_df,
            "best_params": best_params_df,
            "features": features_df,
            "data_info": data_info,
            "notes": notes_df(),
        },
    )
    write_excel(predictions_path, {"predictions": predictions_df, "notes": notes_df()})
    joblib.dump(final_pipe, model_path)

    print("Done.")
    print(f"Initial screen: {initial_path}")
    print(f"Candidate tuning: {tuning_path}")
    print(f"Final results: {results_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Final model pipeline: {model_path}")
    print(NOTE_TEXT)


if __name__ == "__main__":
    main()
