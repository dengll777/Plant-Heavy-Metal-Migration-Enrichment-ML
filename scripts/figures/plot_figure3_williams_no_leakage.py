#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Draw Figure 3: Williams plots for four final no-leakage models.

Run from this directory or the repository root:
    python plot_figure3_williams_no_leakage.py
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

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent.parent
RESULTS_DIR = REPO_DIR / "results"
OUTPUT_DIR = REPO_DIR / "figures" / "generated" / "figure3_williams"
OUTPUT_STEM = "figure3_williams_final_models_no_leakage_v4"
PLOT_DATA_NAME = "figure3_williams_plot_data_no_leakage_v4.xlsx"

PANELS = [
    {
        "target": "logBCF",
        "model": "CatBoost",
        "title": "logBCF - CatBoost",
        "panel": "a)",
        "data_type": "train_test",
        "xlim": (-0.02, 0.30),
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
        "xlim": (-0.02, 0.30),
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
        "xlim": (-0.02, 0.80),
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
        "xlim": (-0.02, 0.80),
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
EXCLUDE_FEATURE_ALIASES = [
    "target",
    "model",
    "split",
    "dataset",
    "set",
    "subset",
    "data_split",
    "y_true",
    "true",
    "observed",
    "actual",
    "measured",
    "obs",
    "y_pred",
    "pred",
    "prediction",
    "predicted",
    "calculated",
    "calc",
    "residual",
    "error",
    "absolute_error",
    "squared_error",
    "index",
    "idx",
    "id",
    "sample_id",
    "sampleid",
    "source_index",
    "sourceindex",
    "row_index",
    "rowindex",
    "row_id",
    "rowid",
    "row_id_after_target_drop",
    "rowidaftertargetdrop",
    "metric_context",
    "metriccontext",
    "best_model",
    "logBCF",
    "logTF",
    "logSCF",
    "logRCF",
]


@dataclass
class WilliamsResult:
    target: str
    model: str
    data_type: str
    path: Path
    sheet_name: str
    feature_columns: List[str]
    data: pd.DataFrame
    summary: Dict[str, object]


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


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for encoding in ("utf-8-sig", "utf-8", "gbk"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path)
    if suffix == ".xlsx":
        sheets = read_excel_all_sheets(path)
        if not sheets:
            return pd.DataFrame()
        return next(iter(sheets.values()))
    raise ValueError(f"Unsupported table file: {path}")


def print_sheets_and_stop(path: Path, sheets: Dict[str, pd.DataFrame], reason: str) -> None:
    print(f"ERROR: {reason}")
    print(f"File path: {path}")
    print("All sheet names:")
    for sheet_name in sheets:
        print(f"  {sheet_name}")
    print("Columns by sheet:")
    for sheet_name, df in sheets.items():
        print(f"  [{sheet_name}] {list(df.columns)}")
    print("Missing X feature matrix for Williams leverage calculation.")
    raise ValueError(reason)


def choose_prediction_sheet(path: Path) -> Tuple[str, pd.DataFrame, Dict[str, pd.DataFrame]]:
    sheets = read_excel_all_sheets(path)
    best_sheet = None
    best_df = None
    best_score = -1
    for sheet_name, df in sheets.items():
        if df.empty:
            continue
        true_col = find_column(df.columns, TRUE_ALIASES)
        pred_col = find_column(df.columns, PRED_ALIASES)
        if true_col is None or pred_col is None:
            continue
        score = len(df)
        split_col = find_column(df.columns, SPLIT_ALIASES)
        if split_col is not None:
            score += 100
        if score > best_score:
            best_score = score
            best_sheet = sheet_name
            best_df = df.copy()
    if best_sheet is None or best_df is None:
        print_sheets_and_stop(path, sheets, "Could not identify observed/predicted columns in prediction file.")
    return str(best_sheet), best_df, sheets


def is_excluded_feature_column(col: object) -> bool:
    norm = normalize_col(col)
    excluded = {normalize_col(x) for x in EXCLUDE_FEATURE_ALIASES}
    if norm in excluded:
        return True
    prefixes = [
        "ytrue",
        "ypred",
        "observed",
        "actual",
        "measured",
        "prediction",
        "predicted",
        "calculated",
        "residual",
        "absoluteerror",
        "squarederror",
        "error",
        "sampleid",
        "sourceindex",
        "rowindex",
        "rowid",
        "rowidaftertargetdrop",
        "unnamed",
    ]
    if any(norm.startswith(prefix) for prefix in prefixes):
        return True
    return False


def usable_feature_columns(df: pd.DataFrame, true_col: str, pred_col: str, split_col: Optional[str]) -> List[str]:
    protected = {true_col, pred_col}
    if split_col is not None:
        protected.add(split_col)
    cols = []
    for col in df.columns:
        if col in protected or is_excluded_feature_column(col):
            continue
        non_missing = df[col].dropna()
        if len(non_missing) == 0:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() > 0 or df[col].astype(str).nunique(dropna=True) > 1:
            cols.append(str(col))
    return cols


def clean_prediction_data(panel: Dict[str, object], df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    true_col = find_column(df.columns, TRUE_ALIASES)
    pred_col = find_column(df.columns, PRED_ALIASES)
    split_col = find_column(df.columns, SPLIT_ALIASES)
    if true_col is None or pred_col is None:
        raise ValueError("Prediction sheet does not contain observed/predicted columns.")

    data = pd.DataFrame(
        {
            "observed": pd.to_numeric(df[true_col], errors="coerce"),
            "predicted": pd.to_numeric(df[pred_col], errors="coerce"),
        }
    )
    if split_col is None:
        data["split"] = "full"
    else:
        data["split"] = df[split_col].map(normalize_split)
    data = data.dropna(subset=["observed", "predicted"]).copy()
    data = data[data["split"].isin(["train", "test", "full"])].copy()

    if panel["data_type"] == "full":
        data["split"] = "full"
    else:
        data = data[data["split"].isin(["train", "test"])].copy()

    feature_cols = usable_feature_columns(df.loc[data.index], true_col, pred_col, split_col)
    data["__source_row"] = data.index
    return data.reset_index(drop=True), feature_cols


def external_feature_candidates(prediction_path: Path, split: str) -> List[Path]:
    directory = prediction_path.parent
    patterns = [
        f"*X_{split}*.xlsx",
        f"*x_{split}*.xlsx",
        f"*features_{split}*.xlsx",
        f"*{split}_features*.xlsx",
        f"*X_{split}*.csv",
        f"*x_{split}*.csv",
        f"*features_{split}*.csv",
        f"*{split}_features*.csv",
    ]
    if split == "full":
        patterns.extend(["*X_full*.xlsx", "*x_full*.xlsx", "*features*.xlsx", "*X.xlsx", "*X_full*.csv", "*x_full*.csv", "*features*.csv", "*X.csv"])
    out = []
    for pattern in patterns:
        out.extend(directory.glob(pattern))
    return sorted(set(out), key=lambda p: p.stat().st_mtime, reverse=True)


def load_external_features(prediction_path: Path, data: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    pieces = []
    used_files = []
    for split in ["train", "test", "full"]:
        n_rows = int((data["split"] == split).sum())
        if n_rows == 0:
            continue
        for candidate in external_feature_candidates(prediction_path, split):
            try:
                x_df = read_table(candidate)
            except Exception:
                continue
            if len(x_df) == n_rows:
                pieces.append(x_df.reset_index(drop=True))
                used_files.append(str(candidate))
                break
    if not pieces:
        return None, [], []
    if sum(len(piece) for piece in pieces) != len(data):
        return None, [], used_files
    x_all = pd.concat(pieces, ignore_index=True)
    cols = [str(c) for c in x_all.columns if not is_excluded_feature_column(c)]
    x_all = x_all[cols].copy()
    return x_all, cols, used_files


def source_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = []
    for col in df.columns:
        if is_excluded_feature_column(col):
            continue
        non_missing = df[col].dropna()
        if len(non_missing) == 0:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() > 0 or df[col].astype(str).nunique(dropna=True) > 1:
            cols.append(str(col))
    return cols


def source_data_candidates(prediction_path: Path) -> List[Path]:
    model_dir = prediction_path.parent.parent
    candidates = []
    for suffix in ("*.xlsx", "*.csv"):
        candidates.extend(model_dir.glob(suffix))
    candidates = [
        p
        for p in candidates
        if not p.name.startswith("~$")
        and not p.name.lower().startswith(("prediction", "result", "candidate", "initial", "top3"))
    ]
    return sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)


def load_source_index_features(
    prediction_path: Path,
    raw_df: pd.DataFrame,
    data: pd.DataFrame,
    target: str,
) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    source_col = None
    for col in raw_df.columns:
        if normalize_col(col) in {"sourceindex", "rowindex", "rowidaftertargetdrop", "index", "idx"}:
            source_col = str(col)
            break
    if source_col is None:
        return None, [], []

    raw_rows = raw_df.loc[data["__source_row"]].reset_index(drop=True)
    source_index = pd.to_numeric(raw_rows[source_col], errors="coerce")
    if source_index.isna().any():
        return None, [], []
    source_index = source_index.astype(int).to_numpy()

    used_files = []
    for candidate in source_data_candidates(prediction_path):
        try:
            source_df = read_table(candidate)
        except Exception:
            continue
        if normalize_col(source_col) == "rowidaftertargetdrop" and target in source_df.columns:
            source_df = source_df[source_df[target].notna()].reset_index(drop=True)
        if len(source_df) == 0 or source_index.max(initial=-1) >= len(source_df) or source_index.min(initial=0) < 0:
            continue
        cols = source_feature_columns(source_df)
        if not cols:
            continue
        x_df = source_df.iloc[source_index][cols].reset_index(drop=True)
        used_files.append(str(candidate))
        return x_df, cols, used_files
    return None, [], used_files


def preprocess_x_matrix(x_df: pd.DataFrame) -> np.ndarray:
    processed = []
    for col in x_df.columns:
        numeric = pd.to_numeric(x_df[col], errors="coerce")
        if numeric.notna().sum() >= max(1, int(0.8 * len(x_df))):
            processed.append(numeric.astype(float).to_numpy())
        else:
            values = x_df[col].astype("object").where(pd.notna(x_df[col]), "__MISSING__").astype(str)
            categories = {value: idx for idx, value in enumerate(sorted(values.unique()))}
            processed.append(values.map(categories).astype(float).to_numpy())
    if not processed:
        raise ValueError("No usable feature columns were available after preprocessing.")
    x = np.column_stack(processed).astype(float)
    for j in range(x.shape[1]):
        col = x[:, j]
        valid = ~np.isnan(col)
        median = float(np.median(col[valid])) if valid.any() else 0.0
        col[~valid] = median
        x[:, j] = col
    means = x.mean(axis=0)
    stds = x.std(axis=0)
    stds[stds == 0] = 1.0
    return (x - means) / stds


def compute_leverage(x_df: pd.DataFrame) -> Tuple[np.ndarray, float, int]:
    x_scaled = preprocess_x_matrix(x_df)
    n = x_scaled.shape[0]
    p = x_scaled.shape[1]
    x_with_intercept = np.column_stack([np.ones(n), x_scaled])
    xtx_inv = np.linalg.pinv(x_with_intercept.T @ x_with_intercept)
    h = np.sum((x_with_intercept @ xtx_inv) * x_with_intercept, axis=1)
    h_star = 3.0 * (p + 1) / n
    return h, h_star, p


def compute_williams(panel: Dict[str, object]) -> WilliamsResult:
    path = Path(panel["path"])
    if not path.exists():
        raise FileNotFoundError(f"Prediction file does not exist: {path}")
    sheet_name, raw_df, sheets = choose_prediction_sheet(path)
    data, feature_cols = clean_prediction_data(panel, raw_df)

    if feature_cols:
        x_df = raw_df.loc[data["__source_row"], feature_cols].reset_index(drop=True)
    else:
        x_df, feature_cols, _ = load_external_features(path, data)
        if x_df is None or not feature_cols:
            x_df, feature_cols, _ = load_source_index_features(path, raw_df, data, str(panel["target"]))
        if x_df is None or not feature_cols:
            print_sheets_and_stop(path, sheets, "Could not identify feature columns in prediction file or same-directory X matrix files.")

    if len(x_df) != len(data):
        raise ValueError(f"Feature matrix row count ({len(x_df)}) does not match prediction rows ({len(data)}) for {panel['target']}.")
    data = data.drop(columns=["__source_row"])

    residual = data["observed"] - data["predicted"]
    mse = float(np.mean((data["observed"] - data["predicted"]) ** 2))
    if mse <= 0:
        standardized_residual = pd.Series(np.nan, index=data.index)
    else:
        standardized_residual = residual / math.sqrt(mse)
    leverage, h_star, n_features = compute_leverage(x_df)

    out = data.copy()
    out.insert(0, "target", panel["target"])
    out.insert(1, "model", panel["model"])
    out["residual"] = residual
    out["standardized_residual"] = standardized_residual
    out["leverage"] = leverage
    out["h_star"] = h_star
    out["is_outlier_abs_std_residual_gt_3"] = out["standardized_residual"].abs() > 3
    out["is_high_leverage"] = out["leverage"] > h_star
    out["is_dangerous"] = out["is_outlier_abs_std_residual_gt_3"] & out["is_high_leverage"]

    summary = {
        "Target": panel["target"],
        "Model": panel["model"],
        "Data_type": panel["data_type"],
        "N_total": int(len(out)),
        "N_train": int((out["split"] == "train").sum()),
        "N_test": int((out["split"] == "test").sum()),
        "N_full": int((out["split"] == "full").sum()),
        "n_features": int(n_features),
        "h_star": float(h_star),
        "Outliers_abs_SR_gt_3": int(out["is_outlier_abs_std_residual_gt_3"].sum()),
        "High_leverage": int(out["is_high_leverage"].sum()),
        "Dangerous_points": int(out["is_dangerous"].sum()),
    }
    return WilliamsResult(
        target=str(panel["target"]),
        model=str(panel["model"]),
        data_type=str(panel["data_type"]),
        path=path,
        sheet_name=sheet_name,
        feature_columns=feature_cols,
        data=out,
        summary=summary,
    )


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
            if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and value != "":
                cells.append(f'<c r="{ref}"><v>{float(value)}</v></c>')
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
        '<Types xmlns="http://schemas.openxmlformats-package.org/package/2006/content-types">',
    ]
    content_types[1] = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    content_types.extend(
        [
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
            '<Default Extension="xml" ContentType="application/xml"/>',
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        ]
    )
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


def export_plot_data(results: List[WilliamsResult], output_path: Path) -> None:
    sheets = {
        "logBCF_williams_data": results[0].data,
        "logTF_williams_data": results[1].data,
        "logSCF_williams_data": results[2].data,
        "logRCF_williams_data": results[3].data,
        "summary": pd.DataFrame([result.summary for result in results]),
        "selected_files": pd.DataFrame(
            [
                {
                    "Target": result.target,
                    "Model": result.model,
                    "prediction_file": str(result.path),
                    "sheet_name": result.sheet_name,
                    "feature_columns_used": ", ".join(result.feature_columns),
                    "n_feature_columns": len(result.feature_columns),
                }
                for result in results
            ]
        ),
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


def draw_figure(results: List[WilliamsResult], output_dir: Path) -> List[Path]:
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
    y_lim = (-5.5, 6.5)
    y_ticks = [-4, -2, 0, 2, 4, 6]

    for ax, panel, result in zip(axes_flat, PANELS, results):
        data = result.data
        x_lim = panel["xlim"]
        ax.set_xlim(x_lim)
        ax.set_ylim(y_lim)
        ax.set_yticks(y_ticks)
        ax.axhline(3, color="black", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
        ax.axhline(-3, color="black", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
        ax.axvline(result.summary["h_star"], color="black", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)

        if result.data_type == "full":
            sub = data[data["split"] == "full"]
            ax.scatter(
                sub["leverage"],
                sub["standardized_residual"],
                s=35,
                facecolors="lightblue",
                edgecolors="dodgerblue",
                linewidth=0.45,
                alpha=0.85,
                zorder=3,
            )
        else:
            train = data[data["split"] == "train"]
            test = data[data["split"] == "test"]
            ax.scatter(
                train["leverage"],
                train["standardized_residual"],
                s=35,
                facecolors="lightblue",
                edgecolors="dodgerblue",
                linewidth=0.45,
                alpha=0.85,
                zorder=3,
            )
            ax.scatter(
                test["leverage"],
                test["standardized_residual"],
                s=35,
                facecolors="coral",
                edgecolors="red",
                linewidth=0.45,
                alpha=0.80,
                zorder=4,
            )

        xmin, xmax = x_lim
        h_star = result.summary["h_star"]
        ax.text(
            h_star + 0.01 * (xmax - xmin),
            5.2,
            rf"$h^* = {h_star:.3f}$",
            fontsize=10,
            ha="left",
            va="top",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=0.5),
        )

        ax.set_title(panel["title"], fontsize=11, fontweight="normal", pad=5)
        ax.set_xlabel(r"Leverage ($h_i$)", fontsize=11, fontweight="normal", labelpad=4)
        ax.set_ylabel(r"Standardized Residuals ($\delta$)", fontsize=11, fontweight="normal", labelpad=5)
        ax.tick_params(axis="both", which="major", labelsize=10, width=1.0, length=3.5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("normal")
        ax.text(
            -0.14,
            1.06,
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
        wspace=0.22,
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


def print_summary(results: List[WilliamsResult], figure_paths: List[Path]) -> None:
    for result in results:
        summary = result.summary
        print(f"{result.target}:")
        print(f"  file: {result.path}")
        print(f"  sheet: {result.sheet_name}")
        print(f"  n_features: {summary['n_features']}")
        print(f"  h*: {summary['h_star']:.6f}")
        print(f"  |SR| > 3: {summary['Outliers_abs_SR_gt_3']}")
        print(f"  high leverage: {summary['High_leverage']}")
        print(f"  dangerous points: {summary['Dangerous_points']}")
    print("Output figure paths:")
    for path in figure_paths:
        print(f"  {path}")


def main() -> None:
    results = [compute_williams(panel) for panel in PANELS]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_plot_data(results, OUTPUT_DIR / PLOT_DATA_NAME)
    figure_paths = draw_figure(results, OUTPUT_DIR)
    print_summary(results, figure_paths)
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
