#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Draw a compact combined heatmap from the existing initial model comparison file.

Run:
    python plot_heatmap_from_existing_initial_model_comparison.py
"""

from __future__ import annotations

import math
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Sequence
from xml.etree import ElementTree as ET

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
INPUT_FILE = (
    REPO_DIR
    / "figures"
    / "plot_data"
    / "figure1_heatmap"
    / "initial_model_comparison_no_leakage_20260524_031631.xlsx"
)
SHEET_NAME = "metrics"

OUTPUT_DIR = REPO_DIR / "figures" / "generated" / "figure1_heatmap"
OUTPUT_STEM = "figure1_train_test_R2_heatmap_no_leakage_from_existing_result_sorted_asc_v2"
PLOT_DATA_NAME = "figure1_heatmap_plot_data_no_leakage_from_existing_result_sorted_asc_v2.xlsx"

TARGET_ORDER = ["logBCF", "logTF", "logSCF", "logRCF"]
MODEL_MAP = {
    "LinearRegression": "LinearRegression",
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "AdaBoostRegressor": "AdaBoost",
    "GradientBoostingRegressor": "GradientBoosting",
    "DecisionTreeRegressor": "DecisionTree",
    "CatBoostRegressor": "CatBoost",
    "RandomForestRegressor": "Random Forest",
    "LGBMRegressor": "LightGBM",
    "XGBRegressor": "XGBoost",
}
VALID_MODELS = [
    "Lasso",
    "Ridge",
    "LinearRegression",
    "AdaBoost",
    "GradientBoosting",
    "DecisionTree",
    "CatBoost",
    "Random Forest",
    "LightGBM",
    "XGBoost",
]
CBAR_TICKS = [0.2, 0.4, 0.6, 0.8]
EXPECTED_COMBINATIONS = 40


def read_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    return ["".join(t.text or "" for t in si.findall(".//x:t", ns)) for si in root.findall("x:si", ns)]


def sheet_paths(zf: zipfile.ZipFile) -> Dict[str, str]:
    ns_main = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ns_rel = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))

    rel_map = {}
    for rel in rels.findall("r:Relationship", ns_rel):
        target = rel.attrib["Target"].lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        rel_map[rel.attrib["Id"]] = target

    paths = {}
    for sheet in wb.findall("x:sheets/x:sheet", ns_main):
        name = sheet.attrib["name"]
        rel_id = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        if rel_id in rel_map:
            paths[name] = rel_map[rel_id]
    return paths


def column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref.upper() if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + ord(ch) - ord("A") + 1
    return idx - 1


def cell_value(cell: ET.Element, shared_strings: Sequence[str], ns: Dict[str, str]) -> object:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(t.text or "" for t in cell.findall(".//x:t", ns))

    value_node = cell.find("x:v", ns)
    if value_node is None:
        return ""
    raw = value_node.text or ""

    if cell_type == "s":
        try:
            return shared_strings[int(raw)]
        except (ValueError, IndexError):
            return raw
    if cell_type == "b":
        return raw == "1"
    try:
        number = float(raw)
        return int(number) if number.is_integer() else number
    except ValueError:
        return raw


def sheet_xml_to_dataframe(xml_bytes: bytes, shared_strings: Sequence[str]) -> pd.DataFrame:
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    root = ET.fromstring(xml_bytes)
    rows = []
    for row in root.findall(".//x:sheetData/x:row", ns):
        values = []
        for cell in row.findall("x:c", ns):
            ref = cell.attrib.get("r", "")
            col_idx = column_index(ref) if ref else len(values)
            while len(values) <= col_idx:
                values.append("")
            values[col_idx] = cell_value(cell, shared_strings, ns)
        rows.append(values)

    if not rows:
        return pd.DataFrame()

    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = [str(v).strip() if str(v).strip() else f"Unnamed_{i}" for i, v in enumerate(rows[0])]
    return pd.DataFrame(rows[1:], columns=header)


def read_metrics_sheet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=SHEET_NAME)
    except ImportError as exc:
        if "openpyxl" not in str(exc).lower():
            raise
        print("WARNING: openpyxl is not installed; reading xlsx with built-in fallback reader.")
        with zipfile.ZipFile(path) as zf:
            paths = sheet_paths(zf)
            if SHEET_NAME not in paths:
                raise ValueError(f"Sheet '{SHEET_NAME}' was not found. Available sheets: {list(paths)}")
            shared_strings = read_shared_strings(zf)
            return sheet_xml_to_dataframe(zf.read(paths[SHEET_NAME]), shared_strings)


def clean_table(raw: pd.DataFrame) -> pd.DataFrame:
    required = ["target", "model", "train_R2", "test_R2"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}. Available columns: {list(raw.columns)}")

    clean = raw[required].copy()
    clean["target"] = clean["target"].astype(str).str.strip()
    clean["model_raw"] = clean["model"].astype(str).str.strip()
    clean["model"] = clean["model_raw"].map(MODEL_MAP)
    clean["train_r2"] = pd.to_numeric(clean["train_R2"], errors="coerce")
    clean["test_r2"] = pd.to_numeric(clean["test_R2"], errors="coerce")

    unknown_models = sorted(clean.loc[clean["model"].isna(), "model_raw"].dropna().unique())
    if unknown_models:
        raise ValueError(f"Unrecognized model name(s): {unknown_models}")

    clean = clean[["target", "model", "model_raw", "train_r2", "test_r2"]].copy()
    clean = clean[clean["target"].isin(TARGET_ORDER) & clean["model"].isin(VALID_MODELS)].copy()
    return clean


def combination_count(clean: pd.DataFrame) -> int:
    return len(set(zip(clean["model"].astype(str), clean["target"].astype(str))))


def build_model_order(clean: pd.DataFrame) -> pd.DataFrame:
    order = (
        clean.groupby("model", as_index=False)["train_r2"]
        .mean()
        .rename(columns={"train_r2": "mean_train_R2"})
        .sort_values(["mean_train_R2", "model"], ascending=[True, True])
        .reset_index(drop=True)
    )
    order.insert(0, "rank", range(1, len(order) + 1))
    return order


def sort_clean_table(clean: pd.DataFrame, model_order: List[str]) -> pd.DataFrame:
    clean = clean.copy()
    clean["target"] = pd.Categorical(clean["target"], categories=TARGET_ORDER, ordered=True)
    clean["model"] = pd.Categorical(clean["model"], categories=model_order, ordered=True)
    return clean.sort_values(["model", "target"]).reset_index(drop=True)


def make_pivot(clean: pd.DataFrame, value_col: str, model_order: List[str]) -> pd.DataFrame:
    pivot = clean.pivot_table(
        index="model",
        columns="target",
        values=value_col,
        aggfunc="mean",
        observed=False,
    )
    return pivot.reindex(index=model_order, columns=TARGET_ORDER)


def dataframe_to_sheet_xml(df: pd.DataFrame) -> str:
    def esc(value: object) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return (
            str(value)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    def col_letters(n: int) -> str:
        out = ""
        while n:
            n, rem = divmod(n - 1, 26)
            out = chr(65 + rem) + out
        return out

    values = [list(df.columns)] + df.astype(object).where(pd.notna(df), "").values.tolist()
    rows = []
    for r_idx, row in enumerate(values, start=1):
        cells = []
        for c_idx, value in enumerate(row, start=1):
            ref = f"{col_letters(c_idx)}{r_idx}"
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value != "":
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{esc(value)}</t></is></c>')
        rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows)}</sheetData></worksheet>'
    )


def write_xlsx_stdlib(sheets: Dict[str, pd.DataFrame], path: Path) -> None:
    sheet_names = list(sheets)
    content_types = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    for i in range(1, len(sheet_names) + 1):
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")

    workbook_sheets = "".join(
        f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(sheet_names, start=1)
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{workbook_sheets}</sheets></workbook>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for i in range(1, len(sheet_names) + 1):
        workbook_rels.append(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
    workbook_rels.append("</Relationships>")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(workbook_rels))
        for i, name in enumerate(sheet_names, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", dataframe_to_sheet_xml(sheets[name]))


def export_plot_data(
    clean: pd.DataFrame,
    model_order_df: pd.DataFrame,
    train_original: pd.DataFrame,
    test_original: pd.DataFrame,
    train_plot: pd.DataFrame,
    test_plot: pd.DataFrame,
    output_path: Path,
) -> None:
    sheets = {
        "clean_long_table": clean,
        "model_order_trainR2_asc": model_order_df,
        "train_r2_pivot_original": train_original.reset_index().rename(columns={"model": "Model"}),
        "test_r2_pivot_original": test_original.reset_index().rename(columns={"model": "Model"}),
        "train_r2_pivot_for_plot": train_plot.reset_index().rename(columns={"model": "Model"}),
        "test_r2_pivot_for_plot": test_plot.reset_index().rename(columns={"model": "Model"}),
    }
    try:
        with pd.ExcelWriter(output_path) as writer:
            for sheet_name, df in sheets.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
    except ImportError:
        print("WARNING: No Excel writer engine is installed; writing xlsx with built-in fallback writer.")
        write_xlsx_stdlib(sheets, output_path)
    print(f"Saved plot data: {output_path}")


def configure_plot_fonts() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    if "Times New Roman" not in available_fonts:
        print("WARNING: Times New Roman font was not found on this system; continuing with matplotlib fallback.")
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.weight"] = "normal"
    plt.rcParams["axes.titleweight"] = "normal"
    plt.rcParams["axes.labelweight"] = "normal"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False



def add_panel_label(ax, panel: str) -> None:
    """
    Add panel label with the same style as Figure 2-1:
    Times New Roman, bold, fontsize 18, placed at the left top of each subplot.
    """
    ax.text(
        0.00, 1.01, panel,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        clip_on=False,
    )


def draw_heatmap(train_plot: pd.DataFrame, test_plot: pd.DataFrame, output_dir: Path) -> List[Path]:
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ModuleNotFoundError as exc:
        missing = exc.name or "matplotlib/seaborn"
        raise ModuleNotFoundError(
            f"Missing plotting dependency: {missing}. Please install matplotlib and seaborn, then rerun this script."
        ) from exc

    sns.set_theme(style="white")
    configure_plot_fonts()

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    panels = [
        (axes[0], train_plot, "Blues", r"$\mathrm{R}_{\mathrm{train}}^2$", "a)"),
        (axes[1], test_plot, "Reds", r"$\mathrm{R}_{\mathrm{test}}^2$", "b)"),
    ]

    for ax, data, cmap, title, panel_label in panels:
        hm = sns.heatmap(
            data,
            ax=ax,
            cmap=cmap,
            annot=False,
            linewidths=0.5,
            linecolor="white",
            cbar_kws={"shrink": 0.82, "fraction": 0.035, "pad": 0.025, "ticks": CBAR_TICKS},
            vmin=0,
            vmax=1,
        )
        ax.set_title(title, fontsize=9, fontweight="normal", pad=5)
        add_panel_label(ax, panel_label)
        ax.set_xlabel("Target", fontsize=8, fontweight="normal", labelpad=3)
        ax.set_ylabel("Model", fontsize=8, fontweight="normal", labelpad=3)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7, pad=1)
        ax.tick_params(axis="y", labelrotation=0, labelsize=7, pad=1)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_fontweight("normal")
        for label in ax.get_yticklabels():
            label.set_fontweight("normal")
        colorbar = hm.collections[0].colorbar
        if colorbar is not None:
            colorbar.set_ticks(CBAR_TICKS)
            colorbar.ax.tick_params(labelsize=7, length=2, pad=1)
            for label in colorbar.ax.get_yticklabels():
                label.set_fontweight("normal")

    plt.subplots_adjust(wspace=0.75)
    saved_paths = []
    for ext in [".png", ".tiff", ".svg", ".pdf"]:
        output_path = output_dir / f"{OUTPUT_STEM}{ext}"
        if ext in [".png", ".tiff"]:
            fig.savefig(output_path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(output_path, bbox_inches="tight")
        saved_paths.append(output_path)
    plt.close(fig)
    return saved_paths


def main() -> None:
    print(f"Input file: {INPUT_FILE}")
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file does not exist: {INPUT_FILE}")

    raw = read_metrics_sheet(INPUT_FILE)
    clean_unsorted = clean_table(raw)
    n_combinations = combination_count(clean_unsorted)
    targets = [target for target in TARGET_ORDER if target in set(clean_unsorted["target"].astype(str))]

    if n_combinations != EXPECTED_COMBINATIONS:
        raise ValueError(
            f"Combination count is {n_combinations}, expected {EXPECTED_COMBINATIONS}. Stop without plotting."
        )

    model_order_df = build_model_order(clean_unsorted)
    sorted_models = model_order_df["model"].tolist()
    clean = sort_clean_table(clean_unsorted, sorted_models)

    print("Sorted model order by mean train_R2 ascending:")
    for _, row in model_order_df.iterrows():
        print(f"  {int(row['rank'])}. {row['model']}  mean_train_R2={row['mean_train_R2']:.6f}")
    print("Detected targets: " + ", ".join(targets))
    print(f"Detected unique target-model combinations: {n_combinations}")

    train_original = make_pivot(clean, "train_r2", sorted_models)
    test_original = make_pivot(clean, "test_r2", sorted_models)
    train_plot = train_original.clip(lower=0, upper=1)
    test_plot = test_original.clip(lower=0, upper=1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_plot_data(
        clean,
        model_order_df,
        train_original,
        test_original,
        train_plot,
        test_plot,
        OUTPUT_DIR / PLOT_DATA_NAME,
    )
    figure_paths = draw_heatmap(train_plot, test_plot, OUTPUT_DIR)

    print("Output figure paths:")
    for path in figure_paths:
        print(f"  {path}")
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
