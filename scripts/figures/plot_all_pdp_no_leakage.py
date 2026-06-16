# -*- coding: utf-8 -*-
"""
Batch PDP figures for final no-leakage models.

This script reuses the tuned single-figure PDP style from:
4PDP/logBCF/plot_pdp_logBCF_SOC_InitialConc.py

It only reads prepared final models/X data from shap_inputs_no_leakage. It does
not train, refit, or tune any model.

The public GitHub release does not include sample-level prepared inputs or
model objects (.pkl/.joblib). If these files are missing, obtain the complete
dataset and run scripts/final_interpretation_models/prepare_shap_inputs_no_leakage.py,
or request the prepared inputs from the corresponding author.
"""

from __future__ import annotations

import itertools
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import partial_dependence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
INPUT_DIR = REPO_DIR / "shap_inputs_no_leakage"
GRID_RESOLUTION = 12
DPI = 600

FEATURE_ORDER = [
    "IE",
    "SIE",
    "Hydra_radius",
    "Pollution_time",
    "Initial_concentration_in_media",
    "pH",
    "SOC",
    "Protein_content",
    "Lipid_content",
    "Plant_type",
]

DISPLAY_NAMES = {
    "IE": "First Ionization Energy",
    "SIE": "Second Ionization Energy",
    "Hydra_radius": "Hydrated Radius",
    "Plant_type": "Plant Type",
    "Pollution_time": "Pollution Time",
    "Initial_concentration_in_media": "Initial Concentration in Media",
    "pH": "pH",
    "SOC": "SOC",
    "Protein_content": "Protein Content",
    "Lipid_content": "Lipid Content",
}

TARGET_CONFIGS = {
    "logBCF": {
        "model_label": "CatBoost native categorical",
        "data_type": "X_test",
        "output_dir": REPO_DIR / "figures" / "generated" / "figure5_pdp" / "logBCF",
    },
    "logTF": {
        "model_label": "CatBoost",
        "data_type": "X_test",
        "output_dir": REPO_DIR / "figures" / "generated" / "figure5_pdp" / "logTF",
    },
    "logSCF": {
        "model_label": "RandomForest full-data exploratory",
        "data_type": "X_full",
        "output_dir": REPO_DIR / "figures" / "generated" / "figure5_pdp" / "logSCF",
    },
    "logRCF": {
        "model_label": "LightGBM full-data exploratory",
        "data_type": "X_full",
        "output_dir": REPO_DIR / "figures" / "generated" / "figure5_pdp" / "logRCF",
    },
}


@dataclass
class TargetInputs:
    target: str
    model_label: str
    data_type: str
    estimator: Any
    X: pd.DataFrame
    feature_names: List[str]
    model_file: Path
    x_file: Path
    feature_names_file: Path
    output_dir: Path


class PrefitModelPredictor(BaseEstimator, RegressorMixin):
    """Small sklearn-compatible wrapper around a fitted tree model."""

    def __init__(self, model: Any):
        self.model = model
        self.is_fitted_ = True

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PrefitModelPredictor":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float)

    def __sklearn_is_fitted__(self) -> bool:
        return True


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def prepared_paths(target: str) -> Dict[str, Path]:
    return {
        "model": INPUT_DIR / f"{target}_final_pipeline_for_shap.joblib",
        "X": INPUT_DIR / f"{target}_X_shap_for_shap.pkl",
        "feature_names": INPUT_DIR / f"{target}_feature_names_for_shap.pkl",
    }


def extract_model(target: str, pipeline: Any) -> Any:
    if hasattr(pipeline, "model_"):
        return pipeline.model_
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        return pipeline.named_steps["model"]
    raise AttributeError(f"{target}: prepared pipeline does not expose model_ or named_steps['model'].")


def load_target_inputs(target: str) -> TargetInputs:
    sys.path.insert(0, str(REPO_DIR / "scripts" / "final_interpretation_models"))
    import prepare_shap_inputs_no_leakage  # noqa: F401

    config = TARGET_CONFIGS[target]
    paths = prepared_paths(target)
    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"{target}: missing prepared input files:\n{missing_text}\n"
            "The public release does not include sample-level .pkl/.joblib "
            "prepared inputs. Regenerate them with the complete dataset using "
            "scripts/final_interpretation_models/prepare_shap_inputs_no_leakage.py, "
            "or request the prepared inputs from the corresponding author."
        )

    pipeline = joblib.load(paths["model"])
    X = load_pickle(paths["X"])
    feature_names = list(load_pickle(paths["feature_names"]))
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=feature_names)

    missing_features = [feature for feature in FEATURE_ORDER if feature not in X.columns]
    if missing_features:
        raise KeyError(f"{target}: missing required feature columns in prepared X: {missing_features}")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    return TargetInputs(
        target=target,
        model_label=str(config["model_label"]),
        data_type=str(config["data_type"]),
        estimator=PrefitModelPredictor(extract_model(target, pipeline)),
        X=X,
        feature_names=feature_names,
        model_file=paths["model"],
        x_file=paths["X"],
        feature_names_file=paths["feature_names"],
        output_dir=output_dir,
    )


def display_name(feature: str) -> str:
    return DISPLAY_NAMES.get(feature, feature.replace("_", " "))


def filename_token(display: str) -> str:
    token = display.replace("(|", "").replace("|)", "")
    token = re.sub(r"[^A-Za-z0-9]+", "_", token).strip("_")
    return token


def output_stem(target: str, feature1: str, feature2: str) -> str:
    return (
        f"PDP_{target}_"
        f"{filename_token(display_name(feature1))}_and_{filename_token(display_name(feature2))}"
    )


def compute_pdp(estimator: Any, X: pd.DataFrame, feature1: str, feature2: str) -> Dict[str, Any]:
    idx1 = X.columns.get_loc(feature1)
    idx2 = X.columns.get_loc(feature2)
    result = partial_dependence(
        estimator,
        X,
        features=[(idx1, idx2)],
        grid_resolution=GRID_RESOLUTION,
        kind="average",
    )
    grid_values = result["grid_values"] if "grid_values" in result else result["values"]
    average = np.asarray(result["average"])[0]
    XX, YY = np.meshgrid(grid_values[0], grid_values[1])
    Z = average.T
    return {
        "grid_values": grid_values,
        "average": average,
        "XX": XX,
        "YY": YY,
        "Z": Z,
    }


def setup_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
        }
    )
    return plt


def custom_blue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "custom",
        ["#F2F9FF", "#CCE4FF", "#B3D9FF", "#99CCFF", "#66B3FF", "#00A0FF", "#0061FF"],
        N=256,
    )


def sparsify_rug(values: np.ndarray, data_range: float, max_count: int = 80) -> np.ndarray:
    if len(values) == 0:
        return values
    values_sorted = np.sort(values[np.isfinite(values)])
    if len(values_sorted) == 0:
        return values_sorted
    min_gap = 0.01 * data_range
    selected = [values_sorted[0]]
    for value in values_sorted[1:]:
        if value - selected[-1] >= min_gap:
            selected.append(value)
    selected = np.asarray(selected)
    if len(selected) > max_count:
        idx = np.linspace(0, len(selected) - 1, max_count).round().astype(int)
        selected = selected[idx]
    return selected


def add_outer_rug(
    ax,
    x_samples: pd.Series,
    y_samples: pd.Series,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Dict[str, Any]:
    x_samples = pd.to_numeric(x_samples, errors="coerce")
    y_samples = pd.to_numeric(y_samples, errors="coerce")
    valid = x_samples.notna() & y_samples.notna()
    x_samples = x_samples.loc[valid]
    y_samples = y_samples.loc[valid]
    mask = (
        (x_samples >= x_min)
        & (x_samples <= x_max)
        & (y_samples >= y_min)
        & (y_samples <= y_max)
    )
    x_samples_in = x_samples.loc[mask].to_numpy(dtype=float)
    y_samples_in = y_samples.loc[mask].to_numpy(dtype=float)
    x_range = x_max - x_min
    y_range = y_max - y_min
    x_samples_show = sparsify_rug(x_samples_in, x_range)
    y_samples_show = sparsify_rug(y_samples_in, y_range)

    rug_top_start = y_max + 0.01 * y_range
    rug_top_end = y_max + 0.07 * y_range
    rug_right_start = x_max + 0.01 * x_range
    rug_right_end = x_max + 0.05 * x_range
    ax.vlines(
        x_samples_show,
        ymin=rug_top_start,
        ymax=rug_top_end,
        color="navy",
        alpha=0.90,
        linewidth=2.0,
        zorder=7,
        clip_on=False,
    )
    ax.hlines(
        y_samples_show,
        xmin=rug_right_start,
        xmax=rug_right_end,
        color="navy",
        alpha=0.90,
        linewidth=1.8,
        zorder=7,
        clip_on=False,
    )
    return {
        "raw_count": int(valid.sum()),
        "filtered_count": int(mask.sum()),
        "x_samples_in": x_samples_in,
        "y_samples_in": y_samples_in,
        "x_samples_show": x_samples_show,
        "y_samples_show": y_samples_show,
        "x_rug_raw_count": int(len(x_samples_in)),
        "x_rug_show_count": int(len(x_samples_show)),
        "y_rug_raw_count": int(len(y_samples_in)),
        "y_rug_show_count": int(len(y_samples_show)),
    }


def draw_single_pdp_figure(
    target_inputs: TargetInputs,
    feature1: str,
    feature2: str,
    pdp: Dict[str, Any],
    png_path: Path,
) -> Dict[str, Any]:
    plt = setup_matplotlib()
    cmap = custom_blue_cmap()
    XX, YY, Z = pdp["XX"], pdp["YY"], pdp["Z"]

    fig = plt.figure(figsize=(18, 8))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.plot_surface(
        XX,
        YY,
        Z,
        rstride=1,
        cstride=1,
        cmap=cmap,
        edgecolor="k",
        linewidth=0.45,
        antialiased=True,
    )
    ax1.view_init(elev=22, azim=122)
    ax1.set_xlabel(display_name(feature1), fontsize=18, labelpad=10)
    ax1.set_ylabel(display_name(feature2), fontsize=18, labelpad=12)
    ax1.set_zlabel("Partial Dependence Value", fontsize=16, labelpad=8)
    ax1.tick_params(axis="both", which="major", labelsize=15)
    ax1.zaxis.set_tick_params(labelsize=15)

    grid_values = pdp["grid_values"]
    x_min, x_max = float(np.min(grid_values[0])), float(np.max(grid_values[0]))
    y_min, y_max = float(np.min(grid_values[1])), float(np.max(grid_values[1]))
    heat = ax2.imshow(
        Z[::-1],
        cmap=cmap,
        extent=[x_min, x_max, y_min, y_max],
        aspect="auto",
        interpolation="nearest",
    )
    ax2.set_xlim(x_min, x_max)
    ax2.set_ylim(y_min, y_max)
    ax2.set_xlabel(display_name(feature1), fontsize=18)
    ax2.set_ylabel(display_name(feature2), fontsize=18)
    ax2.tick_params(axis="both", which="major", labelsize=15)
    rug_info = add_outer_rug(
        ax2,
        target_inputs.X[feature1],
        target_inputs.X[feature2],
        x_min,
        x_max,
        y_min,
        y_max,
    )

    fig.subplots_adjust(wspace=0.22, left=0.05, right=0.90, top=0.78, bottom=0.12)
    pos = ax2.get_position()
    cbar_ax = fig.add_axes([pos.x1 + 0.025, pos.y0, 0.018, pos.height])
    cbar = fig.colorbar(heat, cax=cbar_ax)
    cbar.set_label("Partial Dependence Value", fontsize=22, labelpad=15)
    cbar.ax.tick_params(labelsize=14)

    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)

    return {
        **rug_info,
        "x_grid_range": (x_min, x_max),
        "y_grid_range": (y_min, y_max),
        "colorbar_position": tuple(float(v) for v in cbar_ax.get_position().bounds),
    }


def save_plot_data_excel(
    target_inputs: TargetInputs,
    feature1: str,
    feature2: str,
    pdp: Dict[str, Any],
    rug_info: Dict[str, Any],
    png_path: Path,
    xlsx_path: Path,
) -> None:
    grid1 = pd.Series(pdp["grid_values"][0], name="feature1_grid")
    grid2 = pd.Series(pdp["grid_values"][1], name="feature2_grid")
    max_grid_len = max(len(grid1), len(grid2))
    grid_df = pd.DataFrame(
        {
            "feature1_grid": grid1.reindex(range(max_grid_len)),
            "feature2_grid": grid2.reindex(range(max_grid_len)),
        }
    )
    surface_df = pd.DataFrame(
        pdp["Z"],
        index=[f"{feature2}={v:.8g}" for v in pdp["grid_values"][1]],
        columns=[f"{feature1}={v:.8g}" for v in pdp["grid_values"][0]],
    )

    max_sample_len = max(
        len(rug_info["x_samples_in"]),
        len(rug_info["y_samples_in"]),
        len(rug_info["x_samples_show"]),
        len(rug_info["y_samples_show"]),
    )
    sample_df = pd.DataFrame(
        {
            "feature1_samples_in_grid": pd.Series(rug_info["x_samples_in"]).reindex(range(max_sample_len)),
            "feature2_samples_in_grid": pd.Series(rug_info["y_samples_in"]).reindex(range(max_sample_len)),
            "feature1_rug_shown": pd.Series(rug_info["x_samples_show"]).reindex(range(max_sample_len)),
            "feature2_rug_shown": pd.Series(rug_info["y_samples_show"]).reindex(range(max_sample_len)),
        }
    )
    run_info = pd.DataFrame(
        [
            {"item": "target", "value": target_inputs.target},
            {"item": "model label", "value": target_inputs.model_label},
            {"item": "data type", "value": target_inputs.data_type},
            {"item": "model file", "value": str(target_inputs.model_file)},
            {"item": "X file", "value": str(target_inputs.x_file)},
            {"item": "feature names file", "value": str(target_inputs.feature_names_file)},
            {"item": "feature1", "value": feature1},
            {"item": "feature2", "value": feature2},
            {"item": "display feature1", "value": display_name(feature1)},
            {"item": "display feature2", "value": display_name(feature2)},
            {"item": "grid_resolution", "value": GRID_RESOLUTION},
            {"item": "x grid range", "value": str(rug_info["x_grid_range"])},
            {"item": "y grid range", "value": str(rug_info["y_grid_range"])},
            {"item": "x rug raw/show count", "value": f"{rug_info['x_rug_raw_count']} / {rug_info['x_rug_show_count']}"},
            {"item": "y rug raw/show count", "value": f"{rug_info['y_rug_raw_count']} / {rug_info['y_rug_show_count']}"},
            {"item": "colorbar position", "value": str(rug_info["colorbar_position"])},
            {"item": "output png path", "value": str(png_path)},
            {"item": "output xlsx path", "value": str(xlsx_path)},
        ]
    )
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        grid_df.to_excel(writer, sheet_name="grid_values", index=False)
        surface_df.to_excel(writer, sheet_name="pd_surface")
        sample_df.to_excel(writer, sheet_name="sample_distribution", index=False)
        run_info.to_excel(writer, sheet_name="run_info", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column_cells in sheet.columns:
                max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
                sheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_len + 2, 12), 90)


def run_one(
    index: int,
    total: int,
    target_inputs: TargetInputs,
    feature1: str,
    feature2: str,
) -> Tuple[Path, Path]:
    stem = output_stem(target_inputs.target, feature1, feature2)
    png_path = target_inputs.output_dir / f"{stem}.png"
    xlsx_path = target_inputs.output_dir / f"{stem}_plot_data.xlsx"
    print(
        f"[{index}/{total}] {target_inputs.target} | "
        f"{display_name(feature1)} x {display_name(feature2)}"
    )
    pdp = compute_pdp(target_inputs.estimator, target_inputs.X, feature1, feature2)
    rug_info = draw_single_pdp_figure(target_inputs, feature1, feature2, pdp, png_path)
    save_plot_data_excel(target_inputs, feature1, feature2, pdp, rug_info, png_path, xlsx_path)
    print(f"  target: {target_inputs.target}")
    print(f"  feature pair: {feature1} x {feature2}")
    print(f"  png: {png_path}")
    print(f"  xlsx: {xlsx_path}")
    return png_path, xlsx_path


def main() -> int:
    total = len(TARGET_CONFIGS) * len(list(itertools.combinations(FEATURE_ORDER, 2)))
    successes: List[Tuple[str, str, str]] = []
    failures: List[Dict[str, str]] = []
    per_target_counts = {target: 0 for target in TARGET_CONFIGS}
    index = 0

    for target in TARGET_CONFIGS:
        try:
            target_inputs = load_target_inputs(target)
        except Exception as exc:
            msg = f"Failed to load target inputs: {exc}"
            print(f"ERROR: {target} | {msg}", file=sys.stderr)
            for feature1, feature2 in itertools.combinations(FEATURE_ORDER, 2):
                index += 1
                failures.append(
                    {
                        "target": target,
                        "feature1": feature1,
                        "feature2": feature2,
                        "error": msg,
                    }
                )
            continue

        for feature1, feature2 in itertools.combinations(FEATURE_ORDER, 2):
            index += 1
            try:
                run_one(index, total, target_inputs, feature1, feature2)
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                print(
                    f"ERROR [{index}/{total}] {target} | {feature1} x {feature2}: {error_text}",
                    file=sys.stderr,
                )
                failures.append(
                    {
                        "target": target,
                        "feature1": feature1,
                        "feature2": feature2,
                        "error": error_text,
                    }
                )
                continue
            successes.append((target, feature1, feature2))
            per_target_counts[target] += 1

    print("\nPDP batch summary")
    for target in TARGET_CONFIGS:
        print(f"  {target}: {per_target_counts[target]} figures generated")
    print(f"  total requested: {total}")
    print(f"  success: {len(successes)}")
    print(f"  failed: {len(failures)}")
    if failures:
        print("  failure list:")
        for failure in failures:
            print(
                "    "
                f"{failure['target']} | {failure['feature1']} x {failure['feature2']}: "
                f"{failure['error']}"
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
