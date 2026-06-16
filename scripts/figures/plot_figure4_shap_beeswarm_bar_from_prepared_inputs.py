# -*- coding: utf-8 -*-
"""
Plot Figure 4 SHAP beeswarm and bar figures from prepared SHAP inputs.

This script only reads prepared files in shap_inputs_no_leakage. It does not
train models, tune parameters, or recompute SHAP values.

The public GitHub release does not include sample-level prepared inputs or
model objects (.pkl/.joblib). If these files are missing, obtain the complete
dataset and run scripts/final_interpretation_models/prepare_shap_inputs_no_leakage.py,
or request the prepared inputs from the corresponding author.
"""

from __future__ import annotations

import pickle
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
INPUT_DIR = REPO_DIR / "shap_inputs_no_leakage"
OUTPUT_DIR = REPO_DIR / "figures" / "generated" / "figure4_shap"
SUMMARY_FILE = INPUT_DIR / "shap_inputs_summary.xlsx"
COMPILED_EXCEL = OUTPUT_DIR / "figure4_shap_importance_compiled_no_leakage.xlsx"

PANEL_CONFIGS = [
    {
        "target": "logBCF",
        "panel": "a)",
        "model": "CatBoost",
        "title": "logBCF - CatBoost",
        "file_model": "CatBoost",
    },
    {
        "target": "logTF",
        "panel": "b)",
        "model": "CatBoost",
        "title": "logTF - CatBoost",
        "file_model": "CatBoost",
    },
    {
        "target": "logSCF",
        "panel": "c)",
        "model": "RandomForest",
        "title": "logSCF - RandomForest",
        "file_model": "RandomForest",
    },
    {
        "target": "logRCF",
        "panel": "d)",
        "model": "LightGBM",
        "title": "logRCF - LightGBM",
        "file_model": "LightGBM",
    },
]

DISPLAY_NAME_MAP = {
    "IE": "First Ionization Energy",
    "First_ionization_energy": "First Ionization Energy",
    "First Ionization Energy": "First Ionization Energy",
    "SIE": "Second Ionization Energy",
    "Second_ionization_energy": "Second Ionization Energy",
    "Second Ionization Energy": "Second Ionization Energy",
    "Hydra_radius": "Hydrated Radius",
    "Hydrated_radius": "Hydrated Radius",
    "Hydrated Radius": "Hydrated Radius",
    "Plant_type": "Plant Type",
    "Pollution_time": "Pollution Time",
    "Initial_concentration_in_media": "Initial Concentration in Media",
    "Initial_concentration": "Initial Concentration in Media",
    "Initial Concentration": "Initial Concentration in Media",
    "pH": "pH",
    "SOC": "SOC",
    "Protein_content": "Protein Content",
    "Protein": "Protein Content",
    "Lipid_content": "Lipid Content",
    "Lipid": "Lipid Content",
}

OUTPUT_EXTENSIONS = (".png", ".tiff", ".svg", ".pdf")


@dataclass
class LoadedTarget:
    target: str
    panel: str
    model: str
    title: str
    pipeline_file: Path
    x_shap_file: Path
    feature_names_file: Path
    shap_values_file: Path
    shap_importance_file: Path
    pipeline: Any
    x_shap: pd.DataFrame
    feature_names: List[str]
    shap_values: np.ndarray
    shap_importance: pd.DataFrame


def setup_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
        }
    )
    return plt


def display_name(name: str) -> str:
    return DISPLAY_NAME_MAP.get(str(name), str(name).replace("_", " "))


def require_files(paths: Sequence[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        print("ERROR: Missing required prepared SHAP input files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print(
            "The public release does not include sample-level .pkl/.joblib "
            "prepared inputs. Regenerate them with the complete dataset using "
            "scripts/final_interpretation_models/prepare_shap_inputs_no_leakage.py, "
            "or request the prepared inputs from the corresponding author.",
            file=sys.stderr,
        )
        raise FileNotFoundError("Missing required prepared SHAP input files.")


def load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def normalize_shap_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        values = values[0]
    if hasattr(values, "values"):
        values = values.values
    arr = np.asarray(values)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr


def prepared_paths(target: str) -> Dict[str, Path]:
    return {
        "pipeline": INPUT_DIR / f"{target}_final_pipeline_for_shap.joblib",
        "x_shap": INPUT_DIR / f"{target}_X_shap_for_shap.pkl",
        "feature_names": INPUT_DIR / f"{target}_feature_names_for_shap.pkl",
        "shap_values": INPUT_DIR / f"{target}_shap_values.pkl",
        "shap_importance": INPUT_DIR / f"{target}_shap_importance.xlsx",
    }


def load_target(config: Dict[str, str]) -> LoadedTarget:
    # Enables joblib to load the custom logBCF native CatBoost wrapper without
    # refitting or recalculating anything.
    try:
        import prepare_shap_inputs_no_leakage  # noqa: F401
    except Exception:
        pass

    target = config["target"]
    paths = prepared_paths(target)
    require_files(list(paths.values()))

    pipeline = joblib.load(paths["pipeline"])
    x_shap = load_pickle(paths["x_shap"])
    feature_names = list(load_pickle(paths["feature_names"]))
    shap_values = normalize_shap_values(load_pickle(paths["shap_values"]))
    shap_importance = pd.read_excel(paths["shap_importance"])

    if not isinstance(x_shap, pd.DataFrame):
        x_shap = pd.DataFrame(x_shap, columns=feature_names)
    if shap_values.shape[0] != len(x_shap) or shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"{target}: SHAP shape {shap_values.shape} does not match "
            f"X {x_shap.shape} and feature_names {len(feature_names)}."
        )

    return LoadedTarget(
        target=target,
        panel=config["panel"],
        model=config["model"],
        title=config["title"],
        pipeline_file=paths["pipeline"],
        x_shap_file=paths["x_shap"],
        feature_names_file=paths["feature_names"],
        shap_values_file=paths["shap_values"],
        shap_importance_file=paths["shap_importance"],
        pipeline=pipeline,
        x_shap=x_shap,
        feature_names=feature_names,
        shap_values=shap_values,
        shap_importance=shap_importance,
    )


def save_current_figure(fig, output_stem: str) -> List[Path]:
    paths = []
    for ext in OUTPUT_EXTENSIONS:
        path = OUTPUT_DIR / f"{output_stem}{ext}"
        if ext in (".png", ".tiff"):
            fig.savefig(path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    return paths


def normalized_importance(item: LoadedTarget) -> pd.DataFrame:
    df = item.shap_importance.copy()
    required = {"Feature_original", "Mean_abs_SHAP", "Percent"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{item.target}: shap importance missing columns: {sorted(missing)}")
    df["Feature_display"] = df["Feature_original"].map(display_name)
    df = df.sort_values("Mean_abs_SHAP", ascending=False).reset_index(drop=True)
    df["Rank"] = np.arange(1, len(df) + 1)
    return df


def top_feature_data(item: LoadedTarget) -> Dict[str, Any]:
    importance = normalized_importance(item).head(10).copy()
    name_to_index = {name: i for i, name in enumerate(item.feature_names)}
    missing = [name for name in importance["Feature_original"] if name not in name_to_index]
    if missing:
        raise ValueError(f"{item.target}: top SHAP features missing from feature_names: {missing}")

    indices = [name_to_index[name] for name in importance["Feature_original"]]
    X_sorted = item.x_shap.iloc[:, indices].copy()
    X_sorted.columns = importance["Feature_display"].tolist()
    shap_sorted = item.shap_values[:, indices]
    return {
        "importance": importance,
        "X_sorted": X_sorted,
        "shap_sorted": shap_sorted,
        "display_names": importance["Feature_display"].tolist(),
        "mean_abs": importance["Mean_abs_SHAP"].to_numpy(dtype=float),
        "percent": importance["Percent"].to_numpy(dtype=float),
    }


def normalized_feature_values(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        values = pd.Categorical(series.astype(str)).codes.astype(float)
        values[values < 0] = np.nan
    else:
        values = numeric.to_numpy(dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return np.full(len(series), 0.5)
    lo, hi = np.nanpercentile(values[valid], [5, 95])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanmin(values[valid]), np.nanmax(values[valid])
    if hi <= lo:
        out = np.full(len(series), 0.5)
    else:
        out = (values - lo) / (hi - lo)
        out = np.clip(out, 0, 1)
    out[~np.isfinite(out)] = 0.5
    return out


def beeswarm_offsets(x: np.ndarray, max_width: float = 0.30) -> np.ndarray:
    if len(x) == 0:
        return np.array([])
    finite = np.isfinite(x)
    if finite.sum() < 2 or np.nanmax(x[finite]) == np.nanmin(x[finite]):
        ranks = np.arange(len(x))
        return ((ranks % 7) - 3) / 3 * max_width * 0.55
    bins = np.linspace(np.nanmin(x[finite]), np.nanmax(x[finite]), 24)
    bin_ids = np.digitize(x, bins)
    offsets = np.zeros(len(x), dtype=float)
    for bin_id in np.unique(bin_ids):
        idx = np.where(bin_ids == bin_id)[0]
        order = idx[np.argsort(x[idx])]
        if len(order) == 1:
            offsets[order] = 0
            continue
        spread = np.linspace(-max_width, max_width, len(order))
        offsets[order] = spread
    return offsets


def draw_overlay_axes(item: LoadedTarget, ax_sw, panel_label: str | None = None) -> None:
    import shap

    data = top_feature_data(item)
    X_sorted = data["X_sorted"]
    shap_sorted = data["shap_sorted"]
    display_names = data["display_names"]
    mean_abs = data["mean_abs"]
    percent = data["percent"]
    fig = ax_sw.figure

    plt = setup_matplotlib()
    plt.sca(ax_sw)
    before_summary_axes = set(fig.axes)
    shap.summary_plot(
        shap_sorted,
        X_sorted,
        feature_names=display_names,
        show=False,
        plot_type="dot",
        max_display=10,
        sort=False,
        color_bar=True,
        plot_size=None,
    )

    plt.sca(ax_sw)
    ax_sw.set_zorder(1)
    ax_sw.patch.set_alpha(0)
    ax_sw.set_xlabel("SHAP value (impact on model output)", fontsize=12, fontweight="normal")
    ax_sw.set_title(item.title, fontsize=13, fontweight="bold", pad=12)
    if item.target == "logRCF":
        ax_sw.set_xlim(-1.2, 0.3)
        ax_sw.set_xticks([-1.2,-1.0,-0.8,-0.6, -0.4, -0.2, 0.0, 0.2])
    else:
        ax_sw.set_xlim(-1.2, 0.7)
        ax_sw.set_xticks([-1.2,-1.0,-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    ax_sw.tick_params(axis="x", labelsize=11, width=1.6, length=5)
    ax_sw.tick_params(axis="y", labelsize=13, pad=-10)
    for label in ax_sw.get_yticklabels():
        label.set_fontsize(13)
        label.set_fontfamily("Times New Roman")
        label.set_fontweight("normal")
    for label in ax_sw.get_xticklabels() + ax_sw.get_yticklabels():
        label.set_fontweight("normal")
    for spine in ax_sw.spines.values():
        spine.set_linewidth(1.2)
    ax_sw.spines["bottom"].set_linewidth(2.0)
    ax_sw.spines["bottom"].set_color("black")

    colorbar_axes = [
        extra_ax for extra_ax in fig.axes
        if extra_ax not in before_summary_axes and extra_ax is not ax_sw
    ]
    for extra_ax in colorbar_axes:
        extra_ax.tick_params(axis="both", labelsize=9)
        extra_ax.set_ylabel(extra_ax.get_ylabel(), fontsize=10, fontweight="normal")

    mean_by_name = dict(zip(display_names, mean_abs))
    percent_by_name = dict(zip(display_names, percent))
    tick_positions = ax_sw.get_yticks()
    tick_labels = [label.get_text() for label in ax_sw.get_yticklabels()]
    bar_widths = np.array([mean_by_name.get(label, 0.0) for label in tick_labels], dtype=float)
    bar_percents = np.array([percent_by_name.get(label, 0.0) for label in tick_labels], dtype=float)

    ax_bar = ax_sw.twiny()
    ax_bar.set_zorder(0)
    ax_bar.patch.set_alpha(0)
    xlim_bar = float(bar_widths.max()) * 1.12 if len(bar_widths) and bar_widths.max() > 0 else 1.0
    ax_bar.barh(
        y=tick_positions,
        width=bar_widths,
        height=0.60,
        color="lightblue",
        alpha=0.28,
        edgecolor="dodgerblue",
        linewidth=0.8,
        zorder=0,
    )
    ax_bar.set_ylim(ax_sw.get_ylim())
    ax_bar.set_xlim(0, xlim_bar)
    ax_bar.set_xlabel("Mean (|SHAP| value)", fontsize=12, fontweight="normal")
    ax_bar.tick_params(axis="x", labelsize=11, width=1.4, length=5)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.xaxis.set_label_position("top")
    ax_bar.xaxis.tick_top()
    for y, v, p in zip(tick_positions, bar_widths, bar_percents):
        ax_bar.text(
            0.01 * xlim_bar,
            y,
            f"{v:.3f} ({p:.1f}%)",
            fontsize=10,
            color="black",
            ha="left",
            va="center",
            zorder=1,
        )

    if panel_label:
        ax_sw.text(
            -0.14,
            1.10,
            panel_label,
            transform=ax_sw.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
            ha="left",
        )


def plot_overlay_single(item: LoadedTarget) -> List[Path]:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    draw_overlay_axes(item, ax)
    fig.tight_layout()
    paths = save_current_figure(
        fig,
        f"figure4{item.panel[0]}_shap_overlay_{item.target}_{item.model}_v3",
    )
    plt.close(fig)
    return paths


def plot_overlay_combined(items: Sequence[LoadedTarget]) -> List[Path]:
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for ax, item in zip(axes.ravel(), items):
        draw_overlay_axes(item, ax, panel_label=item.panel)
    fig.subplots_adjust(
        left=0.18,
        right=0.96,
        bottom=0.07,
        top=0.93,
        wspace=0.50,
        hspace=0.42,
    )
    paths = save_current_figure(fig, "figure4_shap_overlay_beeswarm_bar_combined_no_leakage_v3")
    plt.close(fig)
    return paths


def write_compiled_excel(items: Sequence[LoadedTarget]) -> None:
    selected_rows = []
    run_info = [
        {"item": "script path", "value": str(Path(__file__).resolve())},
        {"item": "input directory", "value": str(INPUT_DIR)},
        {"item": "output directory", "value": str(OUTPUT_DIR)},
        {"item": "figure generation time", "value": datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
    ]
    with pd.ExcelWriter(COMPILED_EXCEL, engine="openpyxl") as writer:
        for item in items:
            df = normalized_importance(item)
            df.to_excel(writer, sheet_name=f"{item.target}_shap_importance", index=False)
            selected_rows.append(
                {
                    "Target": item.target,
                    "Model": item.model,
                    "X_shap_file": str(item.x_shap_file),
                    "feature_names_file": str(item.feature_names_file),
                    "shap_values_file": str(item.shap_values_file),
                    "shap_importance_file": str(item.shap_importance_file),
                    "n_samples": item.shap_values.shape[0],
                    "n_features": item.shap_values.shape[1],
                }
            )
        pd.DataFrame(selected_rows).to_excel(writer, sheet_name="selected_files", index=False)
        pd.DataFrame(run_info).to_excel(writer, sheet_name="run_info", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column_cells in sheet.columns:
                max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
                sheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_len + 2, 12), 90)


def print_loaded(item: LoadedTarget) -> None:
    print(f"\n{item.target} - {item.model}")
    print(f"  pipeline: {item.pipeline_file}")
    print(f"  X_shap: {item.x_shap_file}")
    print(f"  feature_names: {item.feature_names_file}")
    print(f"  shap_values: {item.shap_values_file}")
    print(f"  shap_importance: {item.shap_importance_file}")
    print(f"  SHAP shape: {item.shap_values.shape}")
    print("  Top 10 features:")
    for _, row in normalized_importance(item).head(10).iterrows():
        print(
            f"    {row['Feature_display']}: "
            f"Mean(|SHAP|)={float(row['Mean_abs_SHAP']):.6f}, "
            f"Percent={float(row['Percent']):.1f}%"
        )


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    require_files([SUMMARY_FILE])

    try:
        items = [load_target(config) for config in PANEL_CONFIGS]
        single_output_paths: List[Path] = []
        for item in items:
            print_loaded(item)
            single_output_paths.extend(plot_overlay_single(item))
        combined_output_paths = plot_overlay_combined(items)
        write_compiled_excel(items)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\nSingle overlay output paths:")
    for path in single_output_paths:
        print(f"  {path}")
    print("\nCombined overlay output paths:")
    for path in combined_output_paths:
        print(f"  {path}")
    print("\nBeeswarm API: shap.summary_plot(plot_type=\"dot\", show=False, plot_size=None)")
    print(f"\nCompiled Excel: {COMPILED_EXCEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
