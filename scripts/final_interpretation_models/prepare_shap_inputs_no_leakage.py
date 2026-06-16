# -*- coding: utf-8 -*-
"""
Prepare saved SHAP inputs for Figure 4.

This script does not run Optuna or change the selected final models. It reads
the saved best parameters, refits the final model configuration once, computes
SHAP values, and saves all inputs needed by the plotting script.
"""

from __future__ import annotations

import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
DATA_FILE = REPO_DIR / "data" / "full_dataset.xlsx"
OUTPUT_DIR = REPO_DIR / "shap_inputs_no_leakage"
RANDOM_STATE = 42
TEST_SIZE = 0.2

RESULT_FILES = {
    "logBCF": REPO_DIR
    / "results"
    / "final_interpretation_models"
    / "logBCF"
    / "results_logBCF_CatBoost_final_no_leakage_trials100_20260524_042737.xlsx",
    "logTF": REPO_DIR
    / "results"
    / "final_interpretation_models"
    / "logTF"
    / "results_logTF_CatBoost_final_no_leakage_trials100_20260524_154958.xlsx",
    "logSCF": REPO_DIR
    / "results"
    / "final_interpretation_models"
    / "logSCF"
    / "results_logSCF_alldata_final_exploratory_trials100_20260524_200840.xlsx",
    "logRCF": REPO_DIR
    / "results"
    / "final_interpretation_models"
    / "logRCF"
    / "results_logRCF_alldata_final_exploratory_trials50_20260524_190636.xlsx",
}

TARGET_DATA_FILES = {
    "logBCF": DATA_FILE,
    "logTF": DATA_FILE,
    "logSCF": DATA_FILE,
    "logRCF": DATA_FILE,
}


@dataclass
class PreparedTarget:
    target: str
    model_label: str
    data_type: str
    n_for_shap: int
    n_features: int
    pipeline_file: Path
    x_shap_file: Path
    feature_names_file: Path
    shap_values_file: Path
    shap_importance_file: Path
    notes: str


class CatBoostNativeCategoricalPipeline:
    """Saved final workflow for CatBoost with native categorical features."""

    def __init__(
        self,
        model_params: Dict[str, Any],
        numeric_cols: Sequence[str],
        categorical_cols: Sequence[str],
        knn_n_neighbors: int,
    ) -> None:
        self.model_params = dict(model_params)
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.feature_names_ = self.numeric_cols + self.categorical_cols
        self.knn_n_neighbors = int(knn_n_neighbors)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CatBoostNativeCategoricalPipeline":
        from catboost import CatBoostRegressor
        from sklearn.impute import KNNImputer, SimpleImputer
        from sklearn.preprocessing import StandardScaler

        self.scaler_ = StandardScaler()
        self.numeric_imputer_ = KNNImputer(n_neighbors=self.knn_n_neighbors, keep_empty_features=True)
        self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value="__MISSING__")

        if self.numeric_cols:
            numeric_scaled = self.scaler_.fit_transform(X[self.numeric_cols])
            numeric_ready = self.numeric_imputer_.fit_transform(numeric_scaled)
            numeric_df = pd.DataFrame(numeric_ready, columns=self.numeric_cols, index=X.index)
        else:
            numeric_df = pd.DataFrame(index=X.index)

        if self.categorical_cols:
            categorical_ready = self.categorical_imputer_.fit_transform(X[self.categorical_cols])
            categorical_df = pd.DataFrame(categorical_ready, columns=self.categorical_cols, index=X.index)
            for col in self.categorical_cols:
                categorical_df[col] = categorical_df[col].astype(str)
        else:
            categorical_df = pd.DataFrame(index=X.index)

        x_ready = pd.concat([numeric_df, categorical_df], axis=1)
        params = dict(self.model_params)
        params.update({"loss_function": "RMSE", "verbose": False, "random_state": RANDOM_STATE})
        self.model_ = CatBoostRegressor(**params)
        self.model_.fit(x_ready, y, cat_features=self.categorical_cols)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.numeric_cols:
            numeric_scaled = self.scaler_.transform(X[self.numeric_cols])
            numeric_ready = self.numeric_imputer_.transform(numeric_scaled)
            numeric_df = pd.DataFrame(numeric_ready, columns=self.numeric_cols, index=X.index)
        else:
            numeric_df = pd.DataFrame(index=X.index)

        if self.categorical_cols:
            categorical_ready = self.categorical_imputer_.transform(X[self.categorical_cols])
            categorical_df = pd.DataFrame(categorical_ready, columns=self.categorical_cols, index=X.index)
            for col in self.categorical_cols:
                categorical_df[col] = categorical_df[col].astype(str)
        else:
            categorical_df = pd.DataFrame(index=X.index)

        return pd.concat([numeric_df, categorical_df], axis=1)


sys.modules.setdefault("prepare_shap_inputs_no_leakage", sys.modules[__name__])
CatBoostNativeCategoricalPipeline.__module__ = "prepare_shap_inputs_no_leakage"


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def read_feature_names(result_file: Path) -> List[str]:
    require_file(result_file, "results file")
    features = pd.read_excel(result_file, sheet_name="features")
    for column in ("feature", "Feature", "Feature_original"):
        if column in features.columns:
            values = features[column].dropna().astype(str).tolist()
            if values:
                return values
    raise ValueError(f"No feature column found in sheet 'features': {result_file}")


def read_key_value_params(result_file: Path) -> Dict[str, Any]:
    params_df = pd.read_excel(result_file, sheet_name="best_params")
    name_col = "parameter" if "parameter" in params_df.columns else "param"
    if name_col not in params_df.columns or "value" not in params_df.columns:
        raise ValueError(f"Unsupported best_params format in {result_file}")
    params = {}
    for _, row in params_df.iterrows():
        key = str(row[name_col])
        value = row["value"]
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        params[key] = value
    return params


def read_json_params(result_file: Path, sheet: str = "best_params") -> Dict[str, Any]:
    params_df = pd.read_excel(result_file, sheet_name=sheet)
    if "model_params" in params_df.columns:
        return json.loads(str(params_df.loc[0, "model_params"]))
    if "best_params" in params_df.columns:
        return json.loads(str(params_df.loc[0, "best_params"]))
    raise ValueError(f"No JSON params column found in sheet '{sheet}': {result_file}")


def resolve_data_file(target: str) -> Path:
    if DATA_FILE.exists():
        return DATA_FILE
    fallback = TARGET_DATA_FILES[target]
    require_file(fallback, f"{target} target-directory raw data file")
    return fallback


def load_xy(target: str, feature_cols: Sequence[str]) -> Tuple[pd.DataFrame, pd.Series, Path]:
    data_file = resolve_data_file(target)
    df = pd.read_excel(data_file)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {data_file}")
    missing_features = [col for col in feature_cols if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing feature columns for {target}: {missing_features}")
    df = df.loc[df[target].notna()].copy()
    y = pd.to_numeric(df[target], errors="coerce")
    valid_y = y.notna()
    df = df.loc[valid_y].copy()
    y = y.loc[valid_y].astype(float)
    X = df[list(feature_cols)].copy()
    return X, y, data_file


def split_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    categorical_cols = [
        col
        for col in X.columns
        if pd.api.types.is_object_dtype(X[col])
        or pd.api.types.is_categorical_dtype(X[col])
        or pd.api.types.is_bool_dtype(X[col])
    ]
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols


def make_logtf_pipeline(model_params: Dict[str, Any], X_train: pd.DataFrame):
    from catboost import CatBoostRegressor
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import KNNImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    numeric_cols, categorical_cols = split_feature_types(X_train)
    knn_n_neighbors = int(model_params.pop("knn_n_neighbors"))
    encoder = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    model_params.update({"loss_function": "RMSE", "verbose": False, "random_state": RANDOM_STATE})
    model = CatBoostRegressor(**model_params)
    pipeline = Pipeline(
        steps=[
            ("preprocess", Pipeline([("ordinal_encoder", encoder), ("standard_scaler", StandardScaler()), ("knn_imputer", KNNImputer(n_neighbors=knn_n_neighbors))])),
            ("model", model),
        ]
    )
    transformed_names = categorical_cols + numeric_cols
    return pipeline, transformed_names


def make_scf_pipeline(model_params: Dict[str, Any], knn_n_neighbors: int):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import KNNImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    model = RandomForestRegressor(**model_params)
    return Pipeline(
        steps=[
            ("ordinal_encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=np.nan)),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=int(knn_n_neighbors))),
            ("model", model),
        ]
    )


def make_rcf_pipeline(raw_params: Dict[str, Any], X: pd.DataFrame):
    from lightgbm import LGBMRegressor
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import KNNImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    numeric_cols, categorical_cols = split_feature_types(X)
    knn_n_neighbors = int(raw_params["knn__n_neighbors"])
    model_params = {
        key.replace("model__", ""): value
        for key, value in raw_params.items()
        if key.startswith("model__")
    }
    model_params.update({"random_state": RANDOM_STATE, "n_jobs": -1, "verbosity": -1})
    preprocess = ColumnTransformer(
        transformers=[
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical_cols),
            ("numeric", "passthrough", numeric_cols),
        ],
        remainder="drop",
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=knn_n_neighbors)),
            ("model", LGBMRegressor(**model_params)),
        ]
    )
    transformed_names = categorical_cols + numeric_cols
    return pipeline, transformed_names


def normalize_shap_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        values = values[0]
    if hasattr(values, "values"):
        values = values.values
    arr = np.asarray(values)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr


def compute_tree_shap(model: Any, X_ready: pd.DataFrame, cat_features: Sequence[str] | None = None) -> np.ndarray:
    import shap

    explainer = shap.TreeExplainer(model)
    if cat_features:
        from catboost import Pool

        values = explainer.shap_values(Pool(X_ready, cat_features=list(cat_features)))
    else:
        values = explainer.shap_values(X_ready)
    return normalize_shap_values(values)


def shap_importance_df(feature_names: Sequence[str], shap_values: np.ndarray) -> pd.DataFrame:
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total = float(mean_abs.sum())
    percent = np.zeros_like(mean_abs) if total == 0 else mean_abs / total * 100
    out = pd.DataFrame(
        {
            "Feature_original": list(feature_names),
            "Mean_abs_SHAP": mean_abs,
            "Percent": percent,
        }
    )
    out = out.sort_values("Mean_abs_SHAP", ascending=False).reset_index(drop=True)
    out.insert(3, "Rank", np.arange(1, len(out) + 1))
    return out


def save_pickle(obj: Any, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(obj, f)


def save_target_outputs(
    target: str,
    model_label: str,
    data_type: str,
    pipeline: Any,
    X_ready: pd.DataFrame,
    feature_names: Sequence[str],
    shap_values: np.ndarray,
    notes: str,
) -> PreparedTarget:
    pipeline_file = OUTPUT_DIR / f"{target}_final_pipeline_for_shap.joblib"
    x_file = OUTPUT_DIR / f"{target}_X_shap_for_shap.pkl"
    feature_file = OUTPUT_DIR / f"{target}_feature_names_for_shap.pkl"
    shap_file = OUTPUT_DIR / f"{target}_shap_values.pkl"
    importance_file = OUTPUT_DIR / f"{target}_shap_importance.xlsx"

    joblib.dump(pipeline, pipeline_file)
    save_pickle(X_ready, x_file)
    save_pickle(list(feature_names), feature_file)
    save_pickle(shap_values, shap_file)
    shap_importance_df(feature_names, shap_values).to_excel(importance_file, index=False)

    return PreparedTarget(
        target=target,
        model_label=model_label,
        data_type=data_type,
        n_for_shap=len(X_ready),
        n_features=len(feature_names),
        pipeline_file=pipeline_file,
        x_shap_file=x_file,
        feature_names_file=feature_file,
        shap_values_file=shap_file,
        shap_importance_file=importance_file,
        notes=notes,
    )


def prepare_logbcf() -> PreparedTarget:
    target = "logBCF"
    result_file = RESULT_FILES[target]
    params = read_key_value_params(result_file)
    knn_n_neighbors = int(params.pop("knn_n_neighbors"))
    feature_cols = read_feature_names(result_file)
    X, y, data_file = load_xy(target, feature_cols)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    numeric_cols, categorical_cols = split_feature_types(X_train)
    pipeline = CatBoostNativeCategoricalPipeline(
        model_params=params,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        knn_n_neighbors=knn_n_neighbors,
    )
    pipeline.fit(X_train, y_train)
    X_ready = pipeline.transform(X_test)
    shap_values = compute_tree_shap(pipeline.model_, X_ready, cat_features=categorical_cols)
    return save_target_outputs(
        target,
        "CatBoost native categorical",
        "no_leakage_train_test_X_test_for_SHAP",
        pipeline,
        X_ready,
        X_ready.columns.tolist(),
        shap_values,
        f"Refit on train split only; SHAP uses X_test. best_params source: {result_file}; data source: {data_file}",
    )


def prepare_logtf() -> PreparedTarget:
    target = "logTF"
    result_file = RESULT_FILES[target]
    params = read_key_value_params(result_file)
    feature_cols = read_feature_names(result_file)
    X, y, data_file = load_xy(target, feature_cols)

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    pipeline, feature_names = make_logtf_pipeline(dict(params), X_train)
    pipeline.fit(X_train, y_train)
    X_ready = pd.DataFrame(
        pipeline.named_steps["preprocess"].transform(X_test),
        columns=feature_names,
        index=X_test.index,
    )
    shap_values = compute_tree_shap(pipeline.named_steps["model"], X_ready)
    return save_target_outputs(
        target,
        "CatBoost",
        "no_leakage_train_test_X_test_for_SHAP",
        pipeline,
        X_ready,
        feature_names,
        shap_values,
        f"Refit on train split only; SHAP uses X_test. best_params source: {result_file}; data source: {data_file}",
    )


def prepare_logscf() -> PreparedTarget:
    target = "logSCF"
    result_file = RESULT_FILES[target]
    params_df = pd.read_excel(result_file, sheet_name="best_params")
    if "model_params" not in params_df.columns or "knn_neighbors" not in params_df.columns:
        raise ValueError(f"Missing model_params or knn_neighbors in {result_file}")
    model_params = json.loads(str(params_df.loc[0, "model_params"]))
    knn_n_neighbors = int(params_df.loc[0, "knn_neighbors"])
    feature_cols = read_feature_names(result_file)
    X, y, data_file = load_xy(target, feature_cols)
    pipeline = make_scf_pipeline(model_params, knn_n_neighbors)
    pipeline.fit(X, y)
    X_ready = pd.DataFrame(
        pipeline[:-1].transform(X),
        columns=feature_cols,
        index=X.index,
    )
    shap_values = compute_tree_shap(pipeline.named_steps["model"], X_ready)
    return save_target_outputs(
        target,
        "RandomForest",
        "exploratory_full_data_X_full_for_SHAP",
        pipeline,
        X_ready,
        feature_cols,
        shap_values,
        f"exploratory_full_data_model=True; refit on full data. best_params source: {result_file}; data source: {data_file}",
    )


def prepare_logrcf() -> PreparedTarget:
    target = "logRCF"
    result_file = RESULT_FILES[target]
    raw_params = read_json_params(result_file)
    feature_cols = read_feature_names(result_file)
    X, y, data_file = load_xy(target, feature_cols)
    pipeline, feature_names = make_rcf_pipeline(raw_params, X)
    pipeline.fit(X, y)
    X_ready = pd.DataFrame(
        pipeline[:-1].transform(X),
        columns=feature_names,
        index=X.index,
    )
    shap_values = compute_tree_shap(pipeline.named_steps["model"], X_ready)
    return save_target_outputs(
        target,
        "LightGBM",
        "exploratory_full_data_X_full_for_SHAP",
        pipeline,
        X_ready,
        feature_names,
        shap_values,
        f"exploratory_full_data_model=True; refit on full data. best_params source: {result_file}; data source: {data_file}",
    )


def write_summary(prepared: Sequence[PreparedTarget]) -> Path:
    rows = []
    for item in prepared:
        rows.append(
            {
                "Target": item.target,
                "Model": item.model_label,
                "Data_type": item.data_type,
                "N_for_SHAP": item.n_for_shap,
                "n_features": item.n_features,
                "pipeline_file": str(item.pipeline_file),
                "X_shap_file": str(item.x_shap_file),
                "feature_names_file": str(item.feature_names_file),
                "shap_values_file": str(item.shap_values_file),
                "shap_importance_file": str(item.shap_importance_file),
                "notes": item.notes,
            }
        )
    summary_path = OUTPUT_DIR / "shap_inputs_summary.xlsx"
    pd.DataFrame(rows).to_excel(summary_path, index=False)
    return summary_path


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for target, path in RESULT_FILES.items():
        require_file(path, f"{target} best-parameter results file")

    try:
        prepared = [
            prepare_logbcf(),
            prepare_logtf(),
            prepare_logscf(),
            prepare_logrcf(),
        ]
        summary_path = write_summary(prepared)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\nPrepared SHAP inputs:")
    for item in prepared:
        print(f"\n{item.target} - {item.model_label}")
        print(f"  pipeline: {item.pipeline_file}")
        print(f"  X_shap: {item.x_shap_file}")
        print(f"  feature_names: {item.feature_names_file}")
        print(f"  shap_values: {item.shap_values_file}")
        print(f"  shap_importance: {item.shap_importance_file}")
        print(f"  N_for_SHAP: {item.n_for_shap}, n_features: {item.n_features}")
    print(f"\nsummary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
