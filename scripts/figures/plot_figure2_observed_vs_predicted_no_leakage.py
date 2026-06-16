#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Draw Figure 2: observed vs. predicted values for four final no-leakage models.

Run:
    python plot_figure2_observed_vs_predicted_no_leakage.py
"""

from __future__ import annotations

import math
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
RESULTS_DIR = REPO_DIR / "results"
OUTPUT_DIR = REPO_DIR / "figures" / "generated" / "figure2_scatter"
OUTPUT_STEM = "figure2_observed_vs_predicted_final_models_no_leakage_v11"
PLOT_DATA_NAME = "figure2_observed_vs_predicted_plot_data_no_leakage_v11.xlsx"

PANELS = [
    {
        "target": "logBCF",
        "model": "CatBoost",
        "title": "logBCF - CatBoost",
        "panel": "a)",
        "data_type": "train_test",
        "path": RESULTS_DIR
        / "final_interpretation_models"
        / "logBCF"
        / "predictions_logBCF_CatBoost_final_no_leakage_trials100_20260524_042737.xlsx",
    },
    {
        "target": "logTF",
        "model": "CatBoost",
        "title": "logTF - CatBoost",
        "panel": "b)",
        "data_type": "train_test",
        "path": RESULTS_DIR
        / "final_interpretation_models"
        / "logTF"
        / "predictions_logTF_CatBoost_final_no_leakage_trials100_20260524_154958.xlsx",
    },
    {
        "target": "logSCF",
        "model": "RandomForest",
        "title": "logSCF - RandomForest",
        "panel": "c)",
        "data_type": "full",
        "path": RESULTS_DIR
        / "final_interpretation_models"
        / "logSCF"
        / "predictions_logSCF_alldata_final_exploratory_trials100_20260524_200840.xlsx",
    },
    {
        "target": "logRCF",
        "model": "LightGBM",
        "title": "logRCF - LightGBM",
        "panel": "d)",
        "data_type": "full",
        "path": RESULTS_DIR
        / "final_interpretation_models"
        / "logRCF"
        / "predictions_logRCF_alldata_final_exploratory_trials50_20260524_190636.xlsx",
    },
]

TRUE_ALIASES = [
    "y_true",
    "true",
    "Observed",
    "observed",
    "Actual",
    "actual",
    "Measured",
    "measured",
    "obs",
    "y_train_true",
    "y_test_true",
    "y_full_true",
]
PRED_ALIASES = [
    "y_pred",
    "pred",
    "Prediction",
    "prediction",
    "Predicted",
    "predicted",
    "Calculated",
    "calculated",
    "calc",
    "y_train_pred",
    "y_test_pred",
    "y_full_pred",
]
SPLIT_ALIASES = ["split", "dataset", "set", "subset", "data_split"]

WIDE_PAIRS = [
    ("train", "y_train_true", "y_train_pred"),
    ("test", "y_test_true", "y_test_pred"),
    ("full", "y_full_true", "y_full_pred"),
]


@dataclass
class SelectedData:
    target: str
    model: str
    data_type: str
    path: Path
    sheet_name: str
    data: pd.DataFrame
    metrics: Dict[str, object]


def normalize_col(name: object) -> str:
    return re.sub(r"[\s_\-]+", "", str(name).strip().lower())


def normalize_split(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"train", "training"}:
        return "train"
    if text in {"test", "testing"}:
        return "test"
    if text in {"full", "all", "alldata", "full data", "fulldata"}:
        return "full"
    return text


def find_column(columns: Sequence[object], aliases: Sequence[str]) -> Optional[str]:
    lookup = {normalize_col(alias) for alias in aliases}
    for col in columns:
        normalized = normalize_col(col)
        if normalized in lookup:
            return str(col)
        if any(normalized.startswith(prefix) for prefix in ["ytrue", "observed", "actual", "measured"]):
            if any(alias_norm in lookup for alias_norm in ["ytrue", "observed", "actual", "measured"]):
                return str(col)
        if any(normalized.startswith(prefix) for prefix in ["ypred", "prediction", "predicted", "calculated"]):
            if any(alias_norm in lookup for alias_norm in ["ypred", "prediction", "predicted", "calculated"]):
                return str(col)
    return None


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


def read_excel_all_sheets(path: Path) -> Dict[str, pd.DataFrame]:
    try:
        return pd.read_excel(path, sheet_name=None)
    except ImportError as exc:
        if "openpyxl" not in str(exc).lower():
            raise
        print(f"WARNING: openpyxl is not installed; reading xlsx with built-in fallback reader: {path}")
        with zipfile.ZipFile(path) as zf:
            shared_strings = read_shared_strings(zf)
            return {
                sheet_name: sheet_xml_to_dataframe(zf.read(sheet_path), shared_strings)
                for sheet_name, sheet_path in sheet_paths(zf).items()
            }


def print_unrecognized_and_stop(path: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    print("ERROR: Could not identify observed/predicted columns in prediction file.")
    print(f"File path: {path}")
    print("All sheet names:")
    for sheet_name in sheets:
        print(f"  {sheet_name}")
    print("Columns by sheet:")
    for sheet_name, df in sheets.items():
        print(f"  [{sheet_name}] {list(df.columns)}")
    raise ValueError(f"Could not identify prediction data in {path}")


def clean_long_candidate(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    true_col = find_column(df.columns, TRUE_ALIASES)
    pred_col = find_column(df.columns, PRED_ALIASES)
    if true_col is None or pred_col is None:
        return None
    split_col = find_column(df.columns, SPLIT_ALIASES)

    out = pd.DataFrame(
        {
            "observed": pd.to_numeric(df[true_col], errors="coerce"),
            "predicted": pd.to_numeric(df[pred_col], errors="coerce"),
        }
    )
    if split_col is None:
        out["split"] = "full"
    else:
        out["split"] = df[split_col].map(normalize_split)
    out = out.dropna(subset=["observed", "predicted"]).copy()
    out = out[out["split"].isin(["train", "test", "full"])].copy()
    return out if not out.empty else None


def clean_wide_candidate(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    normalized_to_col = {normalize_col(col): str(col) for col in df.columns}
    frames = []
    for split, true_name, pred_name in WIDE_PAIRS:
        true_col = normalized_to_col.get(normalize_col(true_name))
        pred_col = normalized_to_col.get(normalize_col(pred_name))
        if true_col is None or pred_col is None:
            continue
        part = pd.DataFrame(
            {
                "split": split,
                "observed": pd.to_numeric(df[true_col], errors="coerce"),
                "predicted": pd.to_numeric(df[pred_col], errors="coerce"),
            }
        )
        frames.append(part)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["observed", "predicted"]).copy()
    return out if not out.empty else None


def choose_prediction_sheet(path: Path) -> Tuple[str, pd.DataFrame, Dict[str, pd.DataFrame]]:
    sheets = read_excel_all_sheets(path)
    best_sheet = None
    best_data = None
    best_score = -1
    for sheet_name, df in sheets.items():
        if df.empty:
            continue
        candidates = [clean_long_candidate(df), clean_wide_candidate(df)]
        for candidate in candidates:
            if candidate is None or candidate.empty:
                continue
            split_bonus = 10 * candidate["split"].nunique()
            score = len(candidate) + split_bonus
            if score > best_score:
                best_score = score
                best_sheet = sheet_name
                best_data = candidate
    if best_sheet is None or best_data is None:
        print_unrecognized_and_stop(path, sheets)
    return str(best_sheet), best_data.reset_index(drop=True), sheets


def r2_score(observed: pd.Series, predicted: pd.Series) -> float:
    y_true = pd.to_numeric(observed, errors="coerce")
    y_pred = pd.to_numeric(predicted, errors="coerce")
    mask = y_true.notna() & y_pred.notna()
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0:
        return float("nan")
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot == 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def compute_metrics(target: str, model: str, data_type: str, data: pd.DataFrame) -> Dict[str, object]:
    metrics: Dict[str, object] = {
        "Target": target,
        "Model": model,
        "Data_type": data_type,
        "N_train": 0,
        "N_test": 0,
        "N_full": 0,
        "R2_train": float("nan"),
        "R2_test": float("nan"),
        "R2_full": float("nan"),
    }
    for split, n_key, r2_key in [
        ("train", "N_train", "R2_train"),
        ("test", "N_test", "R2_test"),
        ("full", "N_full", "R2_full"),
    ]:
        sub = data[data["split"] == split]
        metrics[n_key] = int(len(sub))
        if len(sub) > 0:
            metrics[r2_key] = r2_score(sub["observed"], sub["predicted"])
    return metrics


def load_selected_data() -> List[SelectedData]:
    selected = []
    for panel in PANELS:
        path = Path(panel["path"])
        if not path.exists():
            raise FileNotFoundError(f"Prediction file does not exist: {path}")
        sheet_name, data, _ = choose_prediction_sheet(path)
        if panel["data_type"] == "full":
            data = data.copy()
            if "full" not in set(data["split"]):
                data["split"] = "full"
            data = data[data["split"] == "full"].copy()
        else:
            data = data[data["split"].isin(["train", "test"])].copy()
        data.insert(0, "target", panel["target"])
        data.insert(1, "model", panel["model"])
        metrics = compute_metrics(panel["target"], panel["model"], panel["data_type"], data)
        selected.append(
            SelectedData(
                target=panel["target"],
                model=panel["model"],
                data_type=panel["data_type"],
                path=path,
                sheet_name=sheet_name,
                data=data,
                metrics=metrics,
            )
        )
    return selected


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


def export_plot_data(selected: List[SelectedData], output_path: Path) -> None:
    selected_files = pd.DataFrame(
        [
            {
                "Target": item.target,
                "Model": item.model,
                "File_path": str(item.path),
                "Sheet_name": item.sheet_name,
            }
            for item in selected
        ]
    )
    summary_metrics = pd.DataFrame([item.metrics for item in selected])
    sheets = {
        "logBCF_plot_data": selected[0].data,
        "logTF_plot_data": selected[1].data,
        "logSCF_plot_data": selected[2].data,
        "logRCF_plot_data": selected[3].data,
        "summary_metrics": summary_metrics,
        "selected_files": selected_files,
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
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["font.weight"] = "normal"
    plt.rcParams["axes.titleweight"] = "normal"
    plt.rcParams["axes.labelweight"] = "normal"
    plt.rcParams["axes.unicode_minus"] = False


def fmt_r2(value: object) -> str:
    try:
        if pd.isna(value):
            return "NA"
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "NA"


def annotation_legend_handles(item: SelectedData, line_cls) -> List[object]:
    m = item.metrics
    if item.data_type == "full":
        return [
            line_cls([0], [0], color="none", label=rf"$\mathrm{{R}}^{{2}}_{{\mathrm{{full}}}}$ = {fmt_r2(m['R2_full'])}"),
            line_cls([0], [0], color="none", label=rf"$\mathrm{{N}}_{{\mathrm{{full}}}}$ = {int(m['N_full'])}"),
        ]
    return [
        line_cls([0], [0], color="none", label=rf"$\mathrm{{R}}^{{2}}_{{\mathrm{{train}}}}$ = {fmt_r2(m['R2_train'])}"),
        line_cls([0], [0], color="none", label=rf"$\mathrm{{R}}^{{2}}_{{\mathrm{{test}}}}$ = {fmt_r2(m['R2_test'])}"),
        line_cls([0], [0], color="none", label=rf"$\mathrm{{N}}_{{\mathrm{{train}}}}$ = {int(m['N_train'])}"),
        line_cls([0], [0], color="none", label=rf"$\mathrm{{N}}_{{\mathrm{{test}}}}$ = {int(m['N_test'])}"),
    ]


def draw_figure(selected: List[SelectedData], output_dir: Path) -> List[Path]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ModuleNotFoundError as exc:
        missing = exc.name or "matplotlib"
        raise ModuleNotFoundError(
            f"Missing plotting dependency: {missing}. Please install matplotlib, then rerun this script."
        ) from exc

    configure_plot_fonts()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
    axes_flat = axes.ravel()
    lim = (-3.6, 3.2)
    ticks = [-3, -2, -1, 0, 1, 2, 3]

    for idx, (ax, panel, item) in enumerate(zip(axes_flat, PANELS, selected)):
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.plot(lim, lim, color="black", linewidth=1.1, alpha=0.7, zorder=1)
        ax.plot(lim, [lim[0] + 1, lim[1] + 1], color="black", linestyle=(0, (8, 4, 2, 4)), linewidth=1.0, alpha=0.75, zorder=1)
        ax.plot(lim, [lim[0] - 1, lim[1] - 1], color="black", linestyle=(0, (8, 4, 2, 4)), linewidth=1.0, alpha=0.75, zorder=1)

        if item.data_type == "full":
            sub = item.data[item.data["split"] == "full"]
            ax.scatter(
                sub["observed"],
                sub["predicted"],
                s=35,
                facecolors="lightblue",
                edgecolors="dodgerblue",
                linewidth=0.45,
                alpha=0.85,
                zorder=3,
            )
        else:
            train = item.data[item.data["split"] == "train"]
            test = item.data[item.data["split"] == "test"]
            ax.scatter(
                train["observed"],
                train["predicted"],
                s=35,
                facecolors="lightblue",
                edgecolors="dodgerblue",
                linewidth=0.45,
                alpha=0.85,
                zorder=3,
            )
            ax.scatter(
                test["observed"],
                test["predicted"],
                s=35,
                facecolors="coral",
                edgecolors="red",
                linewidth=0.45,
                alpha=0.80,
                zorder=4,
            )

        ax.set_title(panel["title"], fontsize=11, fontweight="normal", pad=5)
        ax.set_xlabel("Observed values", fontsize=11, fontweight="normal", labelpad=4)
        ax.set_ylabel("Calculated values", fontsize=11, fontweight="normal", labelpad=5)
        ax.tick_params(axis="both", which="major", labelsize=10, width=1.0, length=3.5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("normal")

        pure_text_legend = annotation_legend_handles(item, Line2D)
        text_legend = ax.legend(
            handles=pure_text_legend,
            loc="upper left",
            bbox_to_anchor=(0.03, 0.92),
            frameon=False,
            fontsize=10,
            handlelength=0,
            handletextpad=0,
            borderaxespad=0,
            labelspacing=0.70,
        )
        ax.add_artist(text_legend)
        ax.text(
            -0.20,
            1.07,
            panel["panel"],
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=13,
            fontweight="bold",
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor="lightblue",
            markeredgecolor="dodgerblue",
            markeredgewidth=0.45,
            alpha=0.85,
            label="Training",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor="coral",
            markeredgecolor="red",
            markeredgewidth=0.45,
            alpha=0.80,
            label="Testing",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        labels=["Training", "Testing"],
        loc="upper right",
        bbox_to_anchor=(0.94, 1.045),
        ncol=2,
        frameon=False,
        fontsize=11,
        handletextpad=0.6,
        columnspacing=1.6,
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.965,
        bottom=0.075,
        top=0.925,
        wspace=0.10,
        hspace=0.28,
    )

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


def print_run_summary(selected: List[SelectedData], figure_paths: Optional[List[Path]] = None) -> None:
    print("Selected prediction files and sheets:")
    for item in selected:
        print(f"  {item.target}: {item.path}")
        print(f"    sheet: {item.sheet_name}")
    print("Sample sizes and recalculated R2:")
    for item in selected:
        m = item.metrics
        print(
            f"  {item.target}: "
            f"N_train={m['N_train']}, N_test={m['N_test']}, N_full={m['N_full']}; "
            f"R2_train={fmt_r2(m['R2_train'])}, R2_test={fmt_r2(m['R2_test'])}, R2_full={fmt_r2(m['R2_full'])}"
        )
    if figure_paths:
        print("Output figure paths:")
        for path in figure_paths:
            print(f"  {path}")


def main() -> None:
    selected = load_selected_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_plot_data(selected, OUTPUT_DIR / PLOT_DATA_NAME)
    figure_paths = draw_figure(selected, OUTPUT_DIR)
    print_run_summary(selected, figure_paths)
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
