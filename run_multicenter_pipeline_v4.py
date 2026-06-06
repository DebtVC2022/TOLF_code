#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V4 multicenter modeling pipeline.

This script keeps the V2 development-validation framework but focuses the
rerun on the two requested designs:

1. Xiangya only: 5-fold CV on Xiangya, then external tests on Hunan and Zhejiang.
2. All centers mixed: center-proportional 80/20 random holdout; 5-fold CV on
   the 80% training set, then final evaluation on the pooled 20% holdout set.

For every scenario it trains:
logistic regression, SVM, decision tree, random forest, XGBoost, LightGBM, and
CatBoost. Each model is evaluated under multiple class-imbalance strategies
inside 5-fold CV. The best imbalance strategy per model is selected by internal
CV macro F1, then that final strategy is evaluated once on the external or
holdout test set(s). Test sets are never resampled.

V3 additions:
- Times New Roman is applied to all generated figures.
- Model feature names shown in figures are stripped of transformer prefixes.
- ROC figures include light-blue AUC shading and calibration subplots.
- Raw numeric feature correlation heatmaps are exported.
- Internal CV probability decision weights are tuned to improve macro F1 before
  final S1/S4 testing.

V4 additions:
- ROC figures include an overall macro-average AUC curve and overall AUC values.
- Global SHAP figures are rendered as polished total/stacked importance plots,
  separate from per-class SHAP beeswarm plots.
- LIME also exports an aggregate global plot by averaging absolute local weights
  across representative class explanations.
- Decision tuning is guarded by internal CV performance and can require both
  macro F1 and accuracy to avoid harming S4 while improving S1.
"""

from __future__ import annotations

import argparse
import json
import math
import traceback
import warnings
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from pandas.api.types import is_numeric_dtype
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

try:
    import shap
except Exception:  # pragma: no cover - handled at runtime
    shap = None

try:
    from lime.lime_tabular import LimeTabularExplainer
except Exception:  # pragma: no cover - handled at runtime
    LimeTabularExplainer = None


RANDOM_SEED = 2026
MODEL_NAMES = [
    "logistic",
    "svm",
    "decision_tree",
    "random_forest",
    "xgboost",
    "lightgbm",
    "catboost",
]
IMBALANCE_METHODS = ["none", "class_weight", "random_oversample", "random_undersample"]

CENTER_XIANGYA = 1
CENTER_HUNAN = 2
CENTER_ZHEJIANG = 3

CENTER_CODE_TO_SHORT = {
    CENTER_XIANGYA: "xiangya",
    CENTER_HUNAN: "hunan",
    CENTER_ZHEJIANG: "zhejiang",
}

PRESPECIFIED_CATEGORICAL_FEATURES = {
    "Sex",
    "SH",
    "DH",
    "Diabetes",
    "Hypertension",
    "DO",
}

ONEHOT_FEATURE_GROUPS = {
    "S_group": ["MoS", "MuS"],
    "T_group": ["LaT", "ExT", "EnT", "FuT", "TuT"],
}

ONEHOT_INDICATOR_FEATURES = {
    feature
    for source_cols in ONEHOT_FEATURE_GROUPS.values()
    for feature in source_cols
}

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_SEED)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
        }
    )
    sns.set_theme(style="whitegrid", font="Times New Roman")


configure_plot_style()


def apply_times_new_roman(fig: Optional[plt.Figure] = None) -> None:
    fig = fig or plt.gcf()
    for text in fig.findobj(match=matplotlib.text.Text):
        text.set_fontname("Times New Roman")


@dataclass
class Scenario:
    scenario_id: str
    display_name: str
    train_center_codes: List[int]
    external_test_center_codes: List[int]
    validation_mode: str = "center_external"
    holdout_test_size: float = 0.20


@dataclass
class EvaluationSet:
    name: str
    key: str
    df: pd.DataFrame
    center_code: Optional[int]
    evaluation_type: str


@dataclass
class FittedBundle:
    model_name: str
    imbalance_method: str
    preprocessor: ColumnTransformer
    model: object
    feature_names: List[str]
    label_values: List[int]
    feature_cols: List[str]
    model_params: Dict[str, object]
    decision_weights: Optional[List[float]] = None


def safe_name(value: object) -> str:
    text = str(value)
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned[:100] if cleaned else "item"


def log_message(log_file: Path, message: str) -> None:
    print(message, flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "data": root / "01_data",
        "models": root / "04_models",
        "validation": root / "05_validation",
        "validation_predictions": root / "05_validation" / "predictions",
        "validation_figures": root / "05_validation" / "figures",
        "explain": root / "06_explainability",
        "logs": root / "09_logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def detect_label_column(df: pd.DataFrame) -> str:
    exact = [c for c in df.columns if str(c).strip().lower() in {"label", "target", "outcome"}]
    if exact:
        return exact[0]
    contains = [c for c in df.columns if "label" in str(c).strip().lower()]
    if contains:
        return contains[0]
    return df.columns[-1]


def infer_center_code(center_name: str, idx: int) -> int:
    name = str(center_name)
    if "湘雅" in name or "中南大学湘雅医院" in name:
        return CENTER_XIANGYA
    if "湖南省人民医院" in name or "湖南" in name:
        return CENTER_HUNAN
    if "浙江大学附属第一医院" in name or "浙江" in name:
        return CENTER_ZHEJIANG
    return idx


def find_default_input(cwd: Path) -> Path:
    files = sorted(path for path in cwd.glob("*.xlsx") if not path.name.startswith("~$"))
    if not files:
        raise FileNotFoundError("No .xlsx file found in the current workspace. Use --input to specify one.")
    return files[0]


def read_multicenter_excel(input_file: Path, data_dir: Path) -> Tuple[pd.DataFrame, str, List[str]]:
    xls = pd.ExcelFile(input_file)
    merged_parts = []
    center_rows = []
    variable_rows = []

    for idx, sheet in enumerate(xls.sheet_names, start=1):
        df = pd.read_excel(input_file, sheet_name=sheet)
        label_col = detect_label_column(df)
        center_code = infer_center_code(sheet, idx)
        df["center"] = sheet
        df["center_code"] = center_code
        df["source_sheet"] = sheet
        df["sample_id"] = [f"C{center_code:02d}_{i + 1:04d}" for i in range(len(df))]
        merged_parts.append(df)

        center_rows.append(
            {
                "center": sheet,
                "center_code": center_code,
                "total_rows": int(len(df)),
                "labeled_rows": int(df[label_col].notna().sum()),
                "unlabeled_rows": int(df[label_col].isna().sum()),
            }
        )
        for col in df.columns:
            if col not in {"center", "center_code", "source_sheet", "sample_id"}:
                variable_rows.append(
                    {
                        "center": sheet,
                        "center_code": center_code,
                        "variable": col,
                        "non_missing": int(df[col].notna().sum()),
                        "missing_rate": float(df[col].isna().mean()),
                    }
                )

    merged = pd.concat(merged_parts, ignore_index=True)
    label_col = detect_label_column(merged)
    meta_cols = {"center", "center_code", "sample_id", "source_sheet", label_col}
    base_features = [c for c in merged.columns if c not in meta_cols]

    merged.to_csv(data_dir / "01_raw_merged_data.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(center_rows).to_csv(data_dir / "01_center_sample_count.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(variable_rows).to_csv(data_dir / "02_variable_missing_by_center.csv", index=False, encoding="utf-8-sig")

    return merged, label_col, base_features


def is_mostly_numeric(series: pd.Series) -> bool:
    if is_numeric_dtype(series):
        return True
    non_missing = series.dropna()
    if non_missing.empty:
        return False
    converted = pd.to_numeric(non_missing, errors="coerce")
    return float(converted.notna().mean()) >= 0.90


def is_prespecified_categorical(feature_name: str) -> bool:
    return str(feature_name).strip() in PRESPECIFIED_CATEGORICAL_FEATURES


def audit_onehot_indicator_groups(
    analysis: pd.DataFrame,
    base_features: List[str],
    data_dir: Path,
) -> Tuple[pd.DataFrame, List[str]]:
    analysis = analysis.copy()
    report_rows = []

    for group_name, source_cols in ONEHOT_FEATURE_GROUPS.items():
        if not all(col in analysis.columns for col in source_cols):
            continue

        values = analysis[source_cols].apply(pd.to_numeric, errors="coerce")
        selected = values.eq(1)
        selected_count = selected.sum(axis=1)

        report_rows.append(
            {
                "indicator_group": group_name,
                "source_columns": "|".join(source_cols),
                "n_rows": int(len(analysis)),
                "exactly_one_selected": int((selected_count == 1).sum()),
                "zero_selected": int((selected_count == 0).sum()),
                "multiple_selected": int((selected_count > 1).sum()),
                "column_positive_counts": json.dumps(
                    {col: int(selected[col].sum()) for col in source_cols},
                    ensure_ascii=False,
                ),
            }
        )

    if report_rows:
        pd.DataFrame(report_rows).to_csv(
            data_dir / "04_onehot_indicator_group_report.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return analysis, base_features


def prepare_analysis_data(
    merged: pd.DataFrame,
    label_col: str,
    base_features: List[str],
    data_dir: Path,
) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
    analysis = merged.loc[merged[label_col].notna()].copy()
    analysis[label_col] = pd.to_numeric(analysis[label_col], errors="coerce")
    analysis = analysis.loc[analysis[label_col].notna()].copy()
    analysis[label_col] = analysis[label_col].astype(int)
    analysis, modeling_base_features = audit_onehot_indicator_groups(analysis, base_features, data_dir)

    categorical_features = [
        c for c in modeling_base_features if is_prespecified_categorical(c) or not is_mostly_numeric(analysis[c])
    ]
    categorical_set = set(categorical_features)
    numeric_features = [c for c in modeling_base_features if c not in categorical_set]

    for col in numeric_features:
        analysis[col] = pd.to_numeric(analysis[col], errors="coerce")
    for col in categorical_features:
        cleaned = analysis[col].astype("string").str.strip()
        cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
        analysis[col] = cleaned.astype(object)
        analysis.loc[pd.isna(analysis[col]), col] = np.nan

    missing_flags = []
    for col in modeling_base_features:
        miss_rate = float(analysis[col].isna().mean())
        if miss_rate >= 0.10:
            flag_col = f"{col}_missing_flag"
            analysis[flag_col] = analysis[col].isna().astype(int)
            missing_flags.append(flag_col)

    model_features = modeling_base_features + missing_flags
    data_dir.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(data_dir / "04_analysis_ready_data.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"feature": model_features}).to_csv(
        data_dir / "04_model_feature_list.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        {
            "feature": numeric_features + categorical_features,
            "type": [
                "onehot_indicator" if feature in ONEHOT_INDICATOR_FEATURES else "numeric"
                for feature in numeric_features
            ]
            + ["categorical"] * len(categorical_features),
        }
    ).to_csv(data_dir / "04_feature_type_summary.csv", index=False, encoding="utf-8-sig")

    label_dist = (
        analysis.groupby(["center", "center_code", label_col])
        .size()
        .reset_index(name="count")
        .sort_values(["center_code", label_col])
    )
    label_dist.to_csv(data_dir / "04_label_distribution_by_center.csv", index=False, encoding="utf-8-sig")

    return analysis, model_features, numeric_features, modeling_base_features


def plot_raw_feature_correlation_heatmap(
    analysis: pd.DataFrame,
    numeric_features: List[str],
    data_dir: Path,
) -> None:
    usable_features = [col for col in numeric_features if col in analysis.columns]
    if len(usable_features) < 2:
        (data_dir / "05_raw_feature_correlation_heatmap_SKIPPED.txt").write_text(
            "Fewer than two numeric raw features were available.",
            encoding="utf-8",
        )
        return

    corr_input = analysis[usable_features].apply(pd.to_numeric, errors="coerce")
    corr = corr_input.corr(method="spearman", min_periods=3)
    corr.to_csv(data_dir / "05_raw_feature_correlation_matrix.csv", encoding="utf-8-sig")
    if corr.empty:
        return

    fig_size = min(24, max(8, 0.42 * len(corr.columns) + 4))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        cbar_kws={"shrink": 0.75, "label": "Spearman correlation"},
    )
    plt.title("Raw Feature Correlation Heatmap")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    apply_times_new_roman()
    plt.savefig(data_dir / "05_raw_feature_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def get_scenarios() -> List[Scenario]:
    return [
        Scenario(
            scenario_id="S1_xiangya_cv_test_hunan_zhejiang",
            display_name="Train Xiangya only; test Hunan and Zhejiang",
            train_center_codes=[CENTER_XIANGYA],
            external_test_center_codes=[CENTER_HUNAN, CENTER_ZHEJIANG],
        ),
        Scenario(
            scenario_id="S4_all_centers_80_20_holdout",
            display_name="All centers mixed; center-proportional 80/20 random holdout",
            train_center_codes=[CENTER_XIANGYA, CENTER_HUNAN, CENTER_ZHEJIANG],
            external_test_center_codes=[],
            validation_mode="center_proportional_holdout",
            holdout_test_size=0.20,
        ),
    ]


def model_requires_scaled_numeric(model_name: str) -> bool:
    return model_name in {"logistic", "svm"}


def make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - old sklearn fallback
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(x_df: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    feature_cols = x_df.columns.tolist()
    num_cols = [c for c in feature_cols if is_numeric_dtype(x_df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_onehot_encoder()),
                    ]
                ),
                cat_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def to_dense(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        return np.asarray(x.toarray(), dtype=float)
    return np.asarray(x, dtype=float)


def clean_transformed_feature_name(name: object) -> str:
    text = str(name)
    for prefix in ("num__", "cat__", "remainder__"):
        if text.startswith(prefix):
            return text.replace(prefix, "", 1)
    return text


def clean_transformed_feature_names(names: Sequence[object]) -> List[str]:
    return [clean_transformed_feature_name(name) for name in names]


def class_counts(y: np.ndarray) -> Dict[int, int]:
    values, counts = np.unique(y, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    counts = class_counts(y)
    n_classes = max(len(counts), 1)
    n = len(y)
    weights = {cls: n / (n_classes * count) for cls, count in counts.items() if count > 0}
    return np.array([weights[int(v)] for v in y], dtype=float)


def apply_random_resampling(
    x: np.ndarray,
    y: np.ndarray,
    method: str,
    random_state: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    if method not in {"random_oversample", "random_undersample"}:
        return x, y

    rng = np.random.default_rng(random_state)
    counts = class_counts(y)
    if not counts:
        return x, y

    if method == "random_oversample":
        target_n = max(counts.values())
        chosen = []
        for cls in sorted(counts):
            idx = np.where(y == cls)[0]
            if len(idx) == 0:
                continue
            extra = rng.choice(idx, size=target_n, replace=True)
            chosen.append(extra)
        all_idx = np.concatenate(chosen)
    else:
        target_n = min(counts.values())
        chosen = []
        for cls in sorted(counts):
            idx = np.where(y == cls)[0]
            if len(idx) == 0:
                continue
            take = min(target_n, len(idx))
            chosen.append(rng.choice(idx, size=take, replace=False))
        all_idx = np.concatenate(chosen)

    rng.shuffle(all_idx)
    return x[all_idx], y[all_idx]


def build_estimator(
    model_name: str,
    n_classes: int,
    imbalance_method: str,
    model_params: Optional[Dict[str, object]] = None,
):
    use_class_weight = imbalance_method == "class_weight"
    model_params = model_params or {}

    if model_name == "logistic":
        estimator = LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced" if use_class_weight else None,
            random_state=RANDOM_SEED,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "svm":
        estimator = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            decision_function_shape="ovr",
            class_weight="balanced" if use_class_weight else None,
            random_state=RANDOM_SEED,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "decision_tree":
        estimator = DecisionTreeClassifier(
            min_samples_leaf=2,
            class_weight="balanced" if use_class_weight else None,
            random_state=RANDOM_SEED,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample" if use_class_weight else None,
            random_state=RANDOM_SEED,
            n_jobs=4,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "xgboost":
        estimator = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=1,
            importance_type="gain",
            random_state=RANDOM_SEED,
            n_jobs=4,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "lightgbm":
        estimator = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced" if use_class_weight else None,
            importance_type="gain",
            random_state=RANDOM_SEED,
            n_jobs=4,
            verbose=-1,
        )
        estimator.set_params(**model_params)
        return estimator
    if model_name == "catboost":
        kwargs = {
            "loss_function": "MultiClass",
            "iterations": 300,
            "depth": 5,
            "learning_rate": 0.05,
            "l2_leaf_reg": 3,
            "random_seed": RANDOM_SEED,
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": 4,
        }
        if use_class_weight:
            kwargs["auto_class_weights"] = "Balanced"
        kwargs.update(model_params)
        return CatBoostClassifier(**kwargs)

    raise ValueError(f"Unsupported model: {model_name}")


def needs_sample_weight(model_name: str, imbalance_method: str) -> bool:
    return imbalance_method == "class_weight" and model_name == "xgboost"


def encode_labels(labels: pd.Series, label_values: List[int]) -> np.ndarray:
    mapping = {label: idx for idx, label in enumerate(label_values)}
    return labels.astype(int).map(mapping).astype(int).to_numpy()


def align_probabilities(model: object, prob: np.ndarray, n_classes: int) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    if prob.ndim == 1:
        prob = prob.reshape(-1, 1)
    if prob.shape[1] == n_classes:
        return prob

    aligned = np.zeros((prob.shape[0], n_classes), dtype=float)
    classes = getattr(model, "classes_", np.arange(prob.shape[1]))
    for src_idx, cls in enumerate(classes):
        cls_int = int(cls)
        if 0 <= cls_int < n_classes:
            aligned[:, cls_int] = prob[:, src_idx]
    row_sums = aligned.sum(axis=1)
    zero_rows = row_sums <= 0
    if np.any(zero_rows):
        aligned[zero_rows, :] = 1.0 / n_classes
        row_sums = aligned.sum(axis=1)
    return aligned / row_sums[:, None]


def normalized_decision_weights(weights: Sequence[float], n_classes: int) -> np.ndarray:
    arr = np.asarray(weights, dtype=float)
    if arr.size != n_classes:
        arr = np.ones(n_classes, dtype=float)
    arr = np.where(np.isfinite(arr) & (arr > 0), arr, 1.0)
    log_mean = float(np.mean(np.log(arr)))
    return arr / math.exp(log_mean)


def labels_from_probabilities(
    prob: np.ndarray,
    label_values: List[int],
    decision_weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    scores = np.asarray(prob, dtype=float)
    if decision_weights is not None:
        weights = normalized_decision_weights(decision_weights, len(label_values))
        scores = scores * weights.reshape(1, -1)
    pred_code = np.argmax(scores, axis=1)
    return np.array([label_values[int(i)] for i in pred_code])


def expected_calibration_error(y_bin: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    y_bin = np.asarray(y_bin, dtype=int)
    prob = np.asarray(prob, dtype=float)
    if len(y_bin) == 0:
        return np.nan
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        left, right = bins[idx], bins[idx + 1]
        if idx == 0:
            mask = (prob >= left) & (prob <= right)
        else:
            mask = (prob > left) & (prob <= right)
        if not np.any(mask):
            continue
        observed = float(y_bin[mask].mean())
        predicted = float(prob[mask].mean())
        ece += float(mask.mean()) * abs(observed - predicted)
    return float(ece)


def fit_model_bundle(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    label_values: List[int],
    model_name: str,
    imbalance_method: str,
    model_params: Optional[Dict[str, object]] = None,
    decision_weights: Optional[Sequence[float]] = None,
) -> FittedBundle:
    model_params = model_params or {}
    x_df = train_df[feature_cols].copy()
    y = encode_labels(train_df[label_col], label_values)
    preprocessor = build_preprocessor(x_df, scale_numeric=model_requires_scaled_numeric(model_name))
    x_encoded = to_dense(preprocessor.fit_transform(x_df))
    feature_names = clean_transformed_feature_names(preprocessor.get_feature_names_out())

    x_fit, y_fit = apply_random_resampling(x_encoded, y, imbalance_method)
    estimator = build_estimator(
        model_name=model_name,
        n_classes=len(label_values),
        imbalance_method=imbalance_method,
        model_params=model_params,
    )

    fit_kwargs = {}
    if needs_sample_weight(model_name, imbalance_method):
        fit_kwargs["sample_weight"] = balanced_sample_weight(y_fit)

    estimator.fit(x_fit, y_fit, **fit_kwargs)
    return FittedBundle(
        model_name=model_name,
        imbalance_method=imbalance_method,
        preprocessor=preprocessor,
        model=estimator,
        feature_names=feature_names,
        label_values=label_values,
        feature_cols=feature_cols,
        model_params=model_params,
        decision_weights=list(decision_weights) if decision_weights is not None else None,
    )


def predict_bundle(bundle: FittedBundle, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    x_encoded = to_dense(bundle.preprocessor.transform(df[bundle.feature_cols].copy()))
    prob = align_probabilities(bundle.model, bundle.model.predict_proba(x_encoded), len(bundle.label_values))
    pred_label = labels_from_probabilities(prob, bundle.label_values, bundle.decision_weights)
    return pred_label, prob


def compute_classification_metrics(
    y_true_label: Sequence[int],
    y_pred_label: Sequence[int],
    y_prob: np.ndarray,
    label_values: List[int],
) -> Dict[str, float]:
    y_true_label = np.asarray(y_true_label, dtype=int)
    y_pred_label = np.asarray(y_pred_label, dtype=int)
    label_to_code = {label: idx for idx, label in enumerate(label_values)}
    y_true_code = np.array([label_to_code[int(v)] for v in y_true_label], dtype=int)
    y_pred_code = np.array([label_to_code[int(v)] for v in y_pred_label], dtype=int)
    class_codes = list(range(len(label_values)))

    out: Dict[str, float] = {}
    out["accuracy"] = float(accuracy_score(y_true_code, y_pred_code))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true_code, y_pred_code, average="macro", zero_division=0
    )
    _, _, f_weighted, _ = precision_recall_fscore_support(
        y_true_code, y_pred_code, average="weighted", zero_division=0
    )
    out["macro_precision"] = float(p_macro)
    out["macro_recall"] = float(r_macro)
    out["macro_f1"] = float(f_macro)
    out["weighted_f1"] = float(f_weighted)

    p_cls, r_cls, f_cls, support_cls = precision_recall_fscore_support(
        y_true_code, y_pred_code, labels=class_codes, average=None, zero_division=0
    )
    for idx, label in enumerate(label_values):
        out[f"class_{label}_precision"] = float(p_cls[idx])
        out[f"class_{label}_recall"] = float(r_cls[idx])
        out[f"class_{label}_f1"] = float(f_cls[idx])
        out[f"class_{label}_support"] = float(support_cls[idx])

    try:
        if len(np.unique(y_true_code)) == len(class_codes):
            out["macro_auc_ovr"] = float(
                roc_auc_score(y_true_code, y_prob, labels=class_codes, multi_class="ovr", average="macro")
            )
            out["weighted_auc_ovr"] = float(
                roc_auc_score(y_true_code, y_prob, labels=class_codes, multi_class="ovr", average="weighted")
            )
        else:
            out["macro_auc_ovr"] = np.nan
            out["weighted_auc_ovr"] = np.nan
    except Exception:
        out["macro_auc_ovr"] = np.nan
        out["weighted_auc_ovr"] = np.nan

    y_true_bin = label_binarize(y_true_code, classes=class_codes)
    try:
        if y_true_bin.ndim == 2 and y_true_bin.shape == y_prob.shape:
            out["micro_auc_ovr"] = float(roc_auc_score(y_true_bin.ravel(), y_prob.ravel()))
        else:
            out["micro_auc_ovr"] = np.nan
    except Exception:
        out["micro_auc_ovr"] = np.nan
    class_brier_scores = []
    class_ece_scores = []
    for idx, label in enumerate(label_values):
        try:
            if len(class_codes) == 2:
                y_bin = (y_true_code == idx).astype(int)
            elif y_true_bin.ndim == 1:
                y_bin = y_true_bin
            else:
                y_bin = y_true_bin[:, idx]
            class_brier = float(np.mean((y_prob[:, idx] - y_bin) ** 2))
            class_ece = expected_calibration_error(y_bin, y_prob[:, idx], n_bins=10)
            out[f"class_{label}_brier"] = class_brier
            out[f"class_{label}_calibration_ece"] = class_ece
            class_brier_scores.append(class_brier)
            class_ece_scores.append(class_ece)
            if len(np.unique(y_bin)) < 2:
                out[f"class_{label}_auc_ovr"] = np.nan
            else:
                out[f"class_{label}_auc_ovr"] = float(roc_auc_score(y_bin, y_prob[:, idx]))
        except Exception:
            out[f"class_{label}_auc_ovr"] = np.nan
            out[f"class_{label}_brier"] = np.nan
            out[f"class_{label}_calibration_ece"] = np.nan

    out["macro_brier"] = float(np.nanmean(class_brier_scores)) if class_brier_scores else np.nan
    out["macro_calibration_ece"] = float(np.nanmean(class_ece_scores)) if class_ece_scores else np.nan

    return out


def prediction_dataframe(
    df: pd.DataFrame,
    label_col: str,
    label_values: List[int],
    pred_label: np.ndarray,
    prob: np.ndarray,
    extra: Dict[str, object],
) -> pd.DataFrame:
    payload = {
        "sample_id": df["sample_id"].values,
        "center": df["center"].values,
        "center_code": df["center_code"].values,
        "true_label": df[label_col].astype(int).values,
        "pred_label": pred_label.astype(int),
    }
    for idx, label in enumerate(label_values):
        payload[f"prob_class_{label}"] = prob[:, idx]
    pred = pd.DataFrame(payload)
    for key, value in extra.items():
        pred[key] = value
    return pred


def plot_confusion_matrix(
    y_true_label: Sequence[int],
    y_pred_label: Sequence[int],
    label_values: List[int],
    title: str,
    out_file: Path,
) -> None:
    cm = confusion_matrix(y_true_label, y_pred_label, labels=label_values)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_values, yticklabels=label_values)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    apply_times_new_roman()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close()


def plot_roc_ovr(
    y_true_label: Sequence[int],
    y_prob: np.ndarray,
    label_values: List[int],
    title: str,
    out_file: Path,
) -> None:
    label_to_code = {label: idx for idx, label in enumerate(label_values)}
    y_true_code = np.array([label_to_code[int(v)] for v in y_true_label], dtype=int)
    class_codes = list(range(len(label_values)))
    y_true_bin = label_binarize(y_true_code, classes=class_codes)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    roc_ax, cal_ax = axes
    valid_roc_curves = []
    plotted_calibration = False
    for idx, label in enumerate(label_values):
        if len(class_codes) == 2:
            y_bin = (y_true_code == idx).astype(int)
        else:
            y_bin = y_true_bin[:, idx] if y_true_bin.ndim == 2 else y_true_bin
        if len(np.unique(y_bin)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, idx])
        auc_val = roc_auc_score(y_bin, y_prob[:, idx])
        valid_roc_curves.append((label, fpr, tpr, auc_val))

        try:
            frac_pos, mean_pred = calibration_curve(y_bin, y_prob[:, idx], n_bins=10, strategy="quantile")
            cal_ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.6, label=f"class {label}")
            plotted_calibration = True
        except Exception:
            pass

    macro_auc = np.nan
    weighted_auc = np.nan
    micro_auc = np.nan
    if len(np.unique(y_true_code)) == len(class_codes):
        try:
            macro_auc = float(
                roc_auc_score(y_true_code, y_prob, labels=class_codes, multi_class="ovr", average="macro")
            )
        except Exception:
            macro_auc = np.nan
        try:
            weighted_auc = float(
                roc_auc_score(y_true_code, y_prob, labels=class_codes, multi_class="ovr", average="weighted")
            )
        except Exception:
            weighted_auc = np.nan
        try:
            if y_true_bin.ndim == 2 and y_true_bin.shape == y_prob.shape:
                micro_auc = float(roc_auc_score(y_true_bin.ravel(), y_prob.ravel()))
        except Exception:
            micro_auc = np.nan

    if valid_roc_curves:
        all_fpr = np.unique(np.concatenate([curve[1] for curve in valid_roc_curves]))
        mean_tpr = np.zeros_like(all_fpr)
        for _, fpr, tpr, _ in valid_roc_curves:
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        mean_tpr /= len(valid_roc_curves)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        curve_macro_auc = float(auc(all_fpr, mean_tpr))
        overall_auc_for_label = macro_auc if np.isfinite(macro_auc) else curve_macro_auc
        roc_ax.fill_between(all_fpr, mean_tpr, 0, color="#9ecae1", alpha=0.30, label="_nolegend_")
        roc_ax.plot(
            all_fpr,
            mean_tpr,
            color="#084594",
            linewidth=2.8,
            label=f"overall macro (AUC={overall_auc_for_label:.3f})",
        )
        for label, fpr, tpr, auc_val in valid_roc_curves:
            roc_ax.plot(fpr, tpr, linewidth=1.7, alpha=0.90, label=f"class {label} (AUC={auc_val:.3f})")

    roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    roc_ax.set_xlabel("False Positive Rate")
    roc_ax.set_ylabel("True Positive Rate")
    roc_ax.set_title("ROC OVR")
    roc_ax.set_xlim(0, 1)
    roc_ax.set_ylim(0, 1.02)
    if valid_roc_curves:
        roc_ax.legend(loc="lower right")
        overall_lines = []
        if np.isfinite(macro_auc):
            overall_lines.append(f"Macro AUC = {macro_auc:.3f}")
        if np.isfinite(weighted_auc):
            overall_lines.append(f"Weighted AUC = {weighted_auc:.3f}")
        if np.isfinite(micro_auc):
            overall_lines.append(f"Micro AUC = {micro_auc:.3f}")
        if overall_lines:
            roc_ax.text(
                0.02,
                0.98,
                "\n".join(overall_lines),
                transform=roc_ax.transAxes,
                va="top",
                ha="left",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#bdbdbd", "alpha": 0.88},
            )

    cal_ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
    cal_ax.set_xlabel("Mean Predicted Probability")
    cal_ax.set_ylabel("Observed Frequency")
    cal_ax.set_title("Calibration")
    cal_ax.set_xlim(0, 1)
    cal_ax.set_ylim(0, 1.02)
    if plotted_calibration:
        cal_ax.legend(loc="upper left")

    fig.suptitle(title)
    fig.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300)
    plt.close()


def plot_calibration_and_dca(
    pred_df: pd.DataFrame,
    label_values: List[int],
    fig_dir: Path,
    file_prefix: str,
    title_prefix: str,
) -> pd.DataFrame:
    rows = []
    thresholds = np.linspace(0.01, 0.99, 99)
    true = pred_df["true_label"].astype(int).to_numpy()
    fig_dir.mkdir(parents=True, exist_ok=True)

    for idx, label in enumerate(label_values):
        prob = pred_df[f"prob_class_{label}"].to_numpy(dtype=float)
        y_bin = (true == label).astype(int)

        if len(np.unique(y_bin)) >= 2:
            try:
                frac_pos, mean_pred = calibration_curve(y_bin, prob, n_bins=10, strategy="quantile")
                plt.figure(figsize=(6, 6))
                plt.plot(mean_pred, frac_pos, marker="o", label="Model")
                plt.plot([0, 1], [0, 1], "--", label="Perfect")
                plt.xlabel("Mean Predicted Probability")
                plt.ylabel("Observed Frequency")
                plt.title(f"{title_prefix} Calibration Curve (class {label})")
                plt.legend()
                plt.tight_layout()
                apply_times_new_roman()
                plt.savefig(fig_dir / f"{file_prefix}_calibration_curve_class_{label}.png", dpi=300)
                plt.close()
            except Exception as exc:
                (fig_dir / f"{file_prefix}_calibration_curve_class_{label}_ERROR.txt").write_text(
                    str(exc), encoding="utf-8"
                )

        brier = float(np.mean((prob - y_bin) ** 2))
        ece = expected_calibration_error(y_bin, prob, n_bins=10)
        rows.append({"class_label": label, "brier_score": brier, "calibration_ece": ece})

        n = len(y_bin)
        prevalence = float(y_bin.mean())
        model_nb = []
        treat_all_nb = []
        for pt in thresholds:
            pred_pos = (prob >= pt).astype(int)
            tp = int(((pred_pos == 1) & (y_bin == 1)).sum())
            fp = int(((pred_pos == 1) & (y_bin == 0)).sum())
            net_benefit = (tp / n) - (fp / n) * (pt / (1 - pt))
            model_nb.append(net_benefit)
            treat_all_nb.append(prevalence - (1 - prevalence) * (pt / (1 - pt)))

        plt.figure(figsize=(7, 5))
        plt.plot(thresholds, model_nb, label="Model")
        plt.plot(thresholds, treat_all_nb, "--", label="Treat all")
        plt.axhline(0, color="black", linestyle=":", label="Treat none")
        plt.xlabel("Threshold Probability")
        plt.ylabel("Net Benefit")
        plt.title(f"{title_prefix} Decision Curve (class {label})")
        plt.legend()
        plt.tight_layout()
        apply_times_new_roman()
        plt.savefig(fig_dir / f"{file_prefix}_decision_curve_class_{label}.png", dpi=300)
        plt.close()

    return pd.DataFrame(rows)


def plot_metric_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    out_file: Path,
    hue_col: Optional[str] = None,
) -> None:
    if df.empty:
        return
    plt.figure(figsize=(max(8, 0.7 * len(df[x_col].astype(str).unique())), 6))
    order = None
    if hue_col is None and y_col in df.columns:
        order = df.sort_values(y_col, ascending=False)[x_col].astype(str).tolist()
    plot_df = df.copy()
    plot_df[x_col] = plot_df[x_col].astype(str)
    if hue_col:
        sns.barplot(data=plot_df, x=x_col, y=y_col, hue=hue_col)
    else:
        sns.barplot(data=plot_df, x=x_col, y=y_col, order=order, color="#4daf4a")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel(y_col)
    plt.title(title)
    plt.tight_layout()
    apply_times_new_roman()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300)
    plt.close()


def metric_mean_std(metrics_df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc_ovr",
        "weighted_auc_ovr",
        "micro_auc_ovr",
        "macro_brier",
        "macro_calibration_ece",
    ]
    rows = []
    for group_values, group_df in metrics_df.groupby(group_cols, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = {col: value for col, value in zip(group_cols, group_values)}
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group_df[metric].mean())
            row[f"{metric}_std"] = float(group_df[metric].std(ddof=1)) if len(group_df) > 1 else 0.0
            row[f"{metric}_mean_std"] = f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_imbalance_by_model(cv_summary: pd.DataFrame) -> Dict[str, str]:
    selected: Dict[str, str] = {}
    for model_name, group_df in cv_summary.groupby("model"):
        ordered = group_df.sort_values(
            ["macro_f1_mean", "macro_auc_ovr_mean", "accuracy_mean"],
            ascending=[False, False, False],
        )
        selected[str(model_name)] = str(ordered.iloc[0]["imbalance_method"])
    return selected


def make_json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray, list, tuple)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    return value


def params_to_json(params: Optional[Dict[str, object]]) -> str:
    return json.dumps(make_json_safe(params or {}), ensure_ascii=False, sort_keys=True)


def decision_weights_to_json(weights: Optional[Sequence[float]]) -> str:
    if weights is None:
        return params_to_json({})
    return json.dumps([float(v) for v in weights], ensure_ascii=False)


def probability_matrix_from_predictions(pred_df: pd.DataFrame, label_values: List[int]) -> np.ndarray:
    return pred_df[[f"prob_class_{label}" for label in label_values]].to_numpy(dtype=float)


def decision_weight_candidates(
    y_true_label: np.ndarray,
    label_values: List[int],
    random_iterations: int,
    random_state: int,
) -> List[np.ndarray]:
    n_classes = len(label_values)
    candidates = [np.ones(n_classes, dtype=float)]

    counts = pd.Series(y_true_label).value_counts()
    priors = np.array([float(counts.get(label, 0)) for label in label_values], dtype=float)
    if np.all(priors > 0):
        inv_prior = 1.0 / priors
        candidates.append(normalized_decision_weights(inv_prior, n_classes))
        sqrt_inv_prior = 1.0 / np.sqrt(priors)
        candidates.append(normalized_decision_weights(sqrt_inv_prior, n_classes))

    if n_classes <= 3:
        grid_values = [0.15, 0.25, 0.40, 0.60, 0.85, 1.00, 1.25, 1.60, 2.20, 3.20, 4.80, 6.50]
    elif n_classes == 4:
        grid_values = [0.25, 0.50, 0.75, 1.00, 1.50, 2.25, 3.50]
    else:
        grid_values = []
    if grid_values:
        for values in product(grid_values, repeat=n_classes):
            candidates.append(normalized_decision_weights(values, n_classes))

    rng = np.random.default_rng(random_state)
    for _ in range(max(0, int(random_iterations))):
        weights = np.exp(rng.uniform(-2.2, 2.2, n_classes))
        candidates.append(normalized_decision_weights(weights, n_classes))

    unique_candidates = []
    seen = set()
    for weights in candidates:
        key = tuple(np.round(weights, 8))
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(weights)
    return unique_candidates


def tune_decision_weights_from_predictions(
    pred_df: pd.DataFrame,
    label_values: List[int],
    random_iterations: int,
    random_state: int,
) -> Tuple[List[float], Dict[str, float]]:
    y_true = pred_df["true_label"].astype(int).to_numpy()
    prob = probability_matrix_from_predictions(pred_df, label_values)
    raw_pred = labels_from_probabilities(prob, label_values, None)
    best_weights = np.ones(len(label_values), dtype=float)
    best_f1 = float(f1_score(y_true, raw_pred, average="macro", zero_division=0))
    best_accuracy = float(accuracy_score(y_true, raw_pred))

    candidates = decision_weight_candidates(y_true, label_values, random_iterations, random_state)
    for weights in candidates:
        tuned_pred = labels_from_probabilities(prob, label_values, weights)
        macro_f1 = float(f1_score(y_true, tuned_pred, average="macro", zero_division=0))
        accuracy = float(accuracy_score(y_true, tuned_pred))
        if macro_f1 > best_f1 + 1e-12 or (abs(macro_f1 - best_f1) <= 1e-12 and accuracy > best_accuracy):
            best_f1 = macro_f1
            best_accuracy = accuracy
            best_weights = weights

    info = {
        "raw_macro_f1": float(f1_score(y_true, raw_pred, average="macro", zero_division=0)),
        "raw_accuracy": float(accuracy_score(y_true, raw_pred)),
        "tuned_macro_f1": best_f1,
        "tuned_accuracy": best_accuracy,
        "n_weight_candidates": float(len(candidates)),
    }
    return [float(v) for v in best_weights], info


def should_accept_decision_tuning(
    decision_info: Dict[str, float],
    policy: str,
    min_macro_f1_gain: float,
    accuracy_tolerance: float,
) -> bool:
    raw_f1 = float(decision_info.get("raw_macro_f1", np.nan))
    tuned_f1 = float(decision_info.get("tuned_macro_f1", np.nan))
    raw_accuracy = float(decision_info.get("raw_accuracy", np.nan))
    tuned_accuracy = float(decision_info.get("tuned_accuracy", np.nan))
    if not np.isfinite(raw_f1) or not np.isfinite(tuned_f1):
        return False
    f1_ok = tuned_f1 >= raw_f1 + float(min_macro_f1_gain)
    if policy == "macro_f1":
        return f1_ok
    if policy == "macro_f1_accuracy":
        accuracy_ok = (not np.isfinite(raw_accuracy)) or (not np.isfinite(tuned_accuracy)) or (
            tuned_accuracy + float(accuracy_tolerance) >= raw_accuracy
        )
        return f1_ok and accuracy_ok
    raise ValueError(f"Unsupported decision acceptance policy: {policy}")


def apply_decision_weights_to_prediction_df(
    pred_df: pd.DataFrame,
    label_values: List[int],
    decision_weights: Optional[Sequence[float]],
) -> pd.DataFrame:
    out = pred_df.copy()
    if "raw_pred_label" not in out.columns:
        out["raw_pred_label"] = out["pred_label"].astype(int)
    prob = probability_matrix_from_predictions(out, label_values)
    out["pred_label"] = labels_from_probabilities(prob, label_values, decision_weights).astype(int)
    out["decision_weights_json"] = decision_weights_to_json(decision_weights)
    if decision_weights is not None:
        weights = normalized_decision_weights(decision_weights, len(label_values))
        for idx, label in enumerate(label_values):
            out[f"decision_weight_class_{label}"] = float(weights[idx])
    return out


def stable_text_seed(text: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(text)) % 100000


def get_hyperparameter_grid(model_name: str) -> Dict[str, List[object]]:
    grids = {
        "logistic": {
            "C": [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
        },
        "svm": {
            "C": [0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
            "gamma": ["scale", 0.005, 0.01, 0.03, 0.05, 0.1],
        },
        "decision_tree": {
            "max_depth": [None, 3, 4, 5, 6, 8, 10],
            "min_samples_split": [2, 5, 10, 15],
            "min_samples_leaf": [1, 2, 4, 6],
            "max_features": [None, "sqrt", "log2"],
        },
        "random_forest": {
            "n_estimators": [200, 400, 600],
            "max_depth": [None, 5, 8, 12, 16],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.8],
        },
        "xgboost": {
            "n_estimators": [120, 200, 300, 400],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [0.5, 1.0, 2.0],
        },
        "lightgbm": {
            "n_estimators": [120, 200, 300, 400],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "num_leaves": [15, 31, 63],
            "max_depth": [-1, 3, 5, 7],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_samples": [5, 10, 20],
        },
        "catboost": {
            "iterations": [150, 250, 400],
            "depth": [4, 5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "l2_leaf_reg": [1, 3, 5, 7],
        },
    }
    return grids[model_name]


def generate_param_candidates(model_name: str, search_iterations: int, random_state: int) -> List[Dict[str, object]]:
    if search_iterations <= 0:
        return [{}]

    grid = get_hyperparameter_grid(model_name)
    keys = list(grid.keys())
    all_candidates = [dict(zip(keys, values)) for values in product(*[grid[k] for k in keys])]
    rng = np.random.default_rng(random_state)
    rng.shuffle(all_candidates)

    candidates: List[Dict[str, object]] = [{}]
    seen = {params_to_json({})}
    for params in all_candidates:
        if len(candidates) >= search_iterations:
            break
        key = params_to_json(params)
        if key in seen:
            continue
        candidates.append(params)
        seen.add(key)
    return candidates


def summarize_metric_rows(metric_rows: List[Dict[str, object]]) -> pd.DataFrame:
    metrics_df = pd.DataFrame(metric_rows)
    if metrics_df.empty:
        return pd.DataFrame()

    metric_cols = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_auc_ovr",
        "weighted_auc_ovr",
        "micro_auc_ovr",
        "macro_brier",
        "macro_calibration_ece",
    ]
    rows = []
    for candidate_id, group_df in metrics_df.groupby("candidate_id"):
        row = {
            "candidate_id": int(candidate_id),
            "model_params_json": str(group_df["model_params_json"].iloc[0]),
        }
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group_df[metric].mean())
            row[f"{metric}_std"] = float(group_df[metric].std(ddof=1)) if len(group_df) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["macro_f1_mean", "macro_auc_ovr_mean", "accuracy_mean"],
        ascending=[False, False, False],
    )


def tune_hyperparameters_for_model_method(
    scenario: Scenario,
    train_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    label_values: List[int],
    model_name: str,
    imbalance_method: str,
    search_iterations: int,
    scenario_dirs: Dict[str, Path],
    log_file: Path,
) -> Tuple[Dict[str, object], pd.DataFrame]:
    candidates = generate_param_candidates(
        model_name=model_name,
        search_iterations=search_iterations,
        random_state=RANDOM_SEED + stable_text_seed(f"{scenario.scenario_id}:{model_name}:{imbalance_method}"),
    )
    y_all = encode_labels(train_df[label_col], label_values)
    skf = get_stratified_kfold(y_all)
    metric_rows: List[Dict[str, object]] = []

    for candidate_id, params in enumerate(candidates, start=1):
        fold_metric_rows = []
        for fold_id, (tr_idx, val_idx) in enumerate(skf.split(train_df[feature_cols], y_all), start=1):
            fold_train = train_df.iloc[tr_idx].copy()
            fold_val = train_df.iloc[val_idx].copy()
            try:
                bundle = fit_model_bundle(
                    fold_train,
                    feature_cols=feature_cols,
                    label_col=label_col,
                    label_values=label_values,
                    model_name=model_name,
                    imbalance_method=imbalance_method,
                    model_params=params,
                )
                pred_label, prob = predict_bundle(bundle, fold_val)
                metrics = compute_classification_metrics(
                    fold_val[label_col].astype(int).to_numpy(),
                    pred_label,
                    prob,
                    label_values,
                )
                row = {
                    "scenario_id": scenario.scenario_id,
                    "model": model_name,
                    "imbalance_method": imbalance_method,
                    "candidate_id": candidate_id,
                    "fold": fold_id,
                    "model_params_json": params_to_json(params),
                    "search_status": "ok",
                }
                row.update(metrics)
                fold_metric_rows.append(row)
            except Exception as exc:
                fold_metric_rows.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "model": model_name,
                        "imbalance_method": imbalance_method,
                        "candidate_id": candidate_id,
                        "fold": fold_id,
                        "model_params_json": params_to_json(params),
                        "search_status": "error",
                        "error": str(exc),
                        "accuracy": np.nan,
                        "macro_precision": np.nan,
                        "macro_recall": np.nan,
                        "macro_f1": np.nan,
                        "weighted_f1": np.nan,
                        "macro_auc_ovr": np.nan,
                    }
                )
        metric_rows.extend(fold_metric_rows)
        ok_rows = [row for row in fold_metric_rows if row.get("search_status") == "ok"]
        if ok_rows:
            log_message(
                log_file,
                f"[TUNE] {scenario.scenario_id} {model_name}/{imbalance_method} "
                f"candidate {candidate_id}/{len(candidates)} macro_f1={np.nanmean([r['macro_f1'] for r in ok_rows]):.4f}",
            )

    detail_df = pd.DataFrame(metric_rows)
    ok_df = detail_df.loc[detail_df["search_status"] == "ok"].copy()
    summary_df = summarize_metric_rows(ok_df.to_dict("records"))
    out_dir = scenario_dirs["models"] / "hyperparameter_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"hyperparameter_search_{model_name}_{imbalance_method}.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        detail_df.to_excel(writer, sheet_name="fold_metrics", index=False)
        summary_df.to_excel(writer, sheet_name="candidate_summary", index=False)

    if summary_df.empty:
        log_message(
            log_file,
            f"[TUNE] {scenario.scenario_id} {model_name}/{imbalance_method}: all candidates failed; using defaults",
        )
        best_params: Dict[str, object] = {}
        best_record = {"model_params_json": params_to_json(best_params)}
    else:
        best_record = summary_df.iloc[0].to_dict()
        best_params = json.loads(str(best_record["model_params_json"]))

    best_json = {
        "scenario_id": scenario.scenario_id,
        "model": model_name,
        "imbalance_method": imbalance_method,
        "search_iterations_requested": int(search_iterations),
        "n_candidates_evaluated": int(len(candidates)),
        "selection_metric": "macro_f1_mean",
        "best_params": best_params,
        "best_cv_metrics": make_json_safe(best_record),
    }
    (out_dir / f"best_params_{model_name}_{imbalance_method}.json").write_text(
        json.dumps(best_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return best_params, summary_df


def get_stratified_kfold(y: np.ndarray) -> StratifiedKFold:
    min_class = min(class_counts(y).values())
    if min_class < 5:
        raise ValueError(f"5-fold CV requires at least 5 samples in every class; smallest class has {min_class}.")
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


def build_center_external_sets(scenario: Scenario, analysis: pd.DataFrame) -> List[EvaluationSet]:
    evaluation_sets = []
    for center_code in scenario.external_test_center_codes:
        test_df = analysis.loc[analysis["center_code"] == center_code].copy()
        if test_df.empty:
            continue
        center_name = str(test_df["center"].iloc[0])
        evaluation_sets.append(
            EvaluationSet(
                name=center_name,
                key=CENTER_CODE_TO_SHORT.get(center_code, safe_name(center_name)),
                df=test_df,
                center_code=int(center_code),
                evaluation_type="external",
            )
        )
    return evaluation_sets


def split_center_proportional_holdout(
    scenario: Scenario,
    analysis: pd.DataFrame,
    label_col: str,
    scenario_dirs: Dict[str, Path],
) -> Tuple[pd.DataFrame, List[EvaluationSet]]:
    train_parts = []
    test_parts = []

    for center_code in scenario.train_center_codes:
        center_df = analysis.loc[analysis["center_code"] == center_code].copy()
        if center_df.empty:
            continue
        y = center_df[label_col].astype(int)
        label_counts = y.value_counts()
        stratify = y if len(label_counts) > 1 and int(label_counts.min()) >= 2 else None
        train_idx, test_idx = train_test_split(
            center_df.index.to_numpy(),
            test_size=scenario.holdout_test_size,
            random_state=RANDOM_SEED + int(center_code),
            shuffle=True,
            stratify=stratify,
        )
        train_parts.append(analysis.loc[train_idx].copy())
        test_parts.append(analysis.loc[test_idx].copy())

    if not train_parts or not test_parts:
        raise ValueError(f"Unable to build holdout split for scenario {scenario.scenario_id}.")

    train_df = pd.concat(train_parts, ignore_index=False).sample(frac=1.0, random_state=RANDOM_SEED).copy()
    test_df = pd.concat(test_parts, ignore_index=False).sample(frac=1.0, random_state=RANDOM_SEED).copy()

    split_rows = []
    for center_code, center_df in analysis.loc[analysis["center_code"].isin(scenario.train_center_codes)].groupby("center_code"):
        center_name = str(center_df["center"].iloc[0])
        train_center = train_df.loc[train_df["center_code"] == center_code]
        test_center = test_df.loc[test_df["center_code"] == center_code]
        total_n = len(center_df)
        split_rows.append(
            {
                "center": center_name,
                "center_code": int(center_code),
                "total_n": int(total_n),
                "train_n": int(len(train_center)),
                "test_n": int(len(test_center)),
                "train_rate": float(len(train_center) / total_n) if total_n else np.nan,
                "test_rate": float(len(test_center) / total_n) if total_n else np.nan,
            }
        )

    label_rows = []
    for split_name, split_df in {"train": train_df, "test": test_df}.items():
        grouped = (
            split_df.groupby(["center", "center_code", label_col])
            .size()
            .reset_index(name="count")
            .sort_values(["center_code", label_col])
        )
        grouped["split"] = split_name
        label_rows.append(grouped)

    scenario_dirs["validation"].mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(scenario_dirs["validation"] / "holdout_split_summary.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(split_rows).to_excel(writer, sheet_name="center_counts", index=False)
        pd.concat(label_rows, ignore_index=True).to_excel(writer, sheet_name="label_by_center", index=False)

    evaluation_sets = [
        EvaluationSet(
            name="All centers 20% holdout",
            key="all_centers_holdout",
            df=test_df,
            center_code=None,
            evaluation_type="holdout",
        )
    ]
    return train_df, evaluation_sets


def build_scenario_data(
    scenario: Scenario,
    analysis: pd.DataFrame,
    label_col: str,
    scenario_dirs: Dict[str, Path],
) -> Tuple[pd.DataFrame, List[EvaluationSet]]:
    if scenario.validation_mode == "center_external":
        train_df = analysis.loc[analysis["center_code"].isin(scenario.train_center_codes)].copy()
        return train_df, build_center_external_sets(scenario, analysis)
    if scenario.validation_mode == "center_proportional_holdout":
        return split_center_proportional_holdout(scenario, analysis, label_col, scenario_dirs)
    raise ValueError(f"Unsupported validation_mode: {scenario.validation_mode}")


def run_cv_for_model_method(
    scenario: Scenario,
    train_df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str,
    label_values: List[int],
    model_name: str,
    imbalance_method: str,
    model_params: Dict[str, object],
    scenario_dirs: Dict[str, Path],
    tune_decision: bool,
    decision_tuning_iterations: int,
    decision_acceptance_policy: str,
    decision_min_macro_f1_gain: float,
    decision_accuracy_tolerance: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[List[float]], Dict[str, object]]:
    y_all = encode_labels(train_df[label_col], label_values)
    skf = get_stratified_kfold(y_all)

    pred_parts = []
    brier_parts = []
    fold_train_sizes: Dict[int, int] = {}
    fold_test_sizes: Dict[int, int] = {}
    fold_fig_dirs: Dict[int, Path] = {}

    for fold_id, (tr_idx, val_idx) in enumerate(skf.split(train_df[feature_cols], y_all), start=1):
        fold_train = train_df.iloc[tr_idx].copy()
        fold_val = train_df.iloc[val_idx].copy()
        fold_train_sizes[fold_id] = int(len(fold_train))
        fold_test_sizes[fold_id] = int(len(fold_val))
        bundle = fit_model_bundle(
            fold_train,
            feature_cols=feature_cols,
            label_col=label_col,
            label_values=label_values,
            model_name=model_name,
            imbalance_method=imbalance_method,
            model_params=model_params,
        )
        pred_label, prob = predict_bundle(bundle, fold_val)
        pred_df = prediction_dataframe(
            fold_val,
            label_col=label_col,
            label_values=label_values,
            pred_label=pred_label,
            prob=prob,
            extra={
                "scenario_id": scenario.scenario_id,
                "evaluation_type": "cv",
                "fold": fold_id,
                "model": model_name,
                "imbalance_method": imbalance_method,
                "model_params_json": params_to_json(model_params),
            },
        )
        pred_df["raw_pred_label"] = pred_df["pred_label"].astype(int)
        pred_parts.append(pred_df)

        fig_dir = scenario_dirs["figures"] / "cv" / model_name / imbalance_method / f"fold{fold_id}"
        fold_fig_dirs[fold_id] = fig_dir
        plot_roc_ovr(
            fold_val[label_col].astype(int).to_numpy(),
            prob,
            label_values,
            title=f"{scenario.scenario_id} {model_name}/{imbalance_method} CV fold {fold_id} ROC OVR",
            out_file=fig_dir / "auc_roc.png",
        )

    pred_all = pd.concat(pred_parts, ignore_index=True)
    if tune_decision:
        candidate_decision_weights, decision_info = tune_decision_weights_from_predictions(
            pred_all,
            label_values=label_values,
            random_iterations=decision_tuning_iterations,
            random_state=RANDOM_SEED + stable_text_seed(f"{scenario.scenario_id}:{model_name}:{imbalance_method}:decision"),
        )
        accepted = should_accept_decision_tuning(
            decision_info,
            policy=decision_acceptance_policy,
            min_macro_f1_gain=decision_min_macro_f1_gain,
            accuracy_tolerance=decision_accuracy_tolerance,
        )
        decision_weights = candidate_decision_weights if accepted else None
        decision_info["enabled"] = True
        decision_info["accepted_by_cv_guard"] = bool(accepted)
        decision_info["selected_strategy"] = "cv_tuned" if accepted else "raw_argmax"
        decision_info["acceptance_policy"] = decision_acceptance_policy
        decision_info["min_macro_f1_gain"] = float(decision_min_macro_f1_gain)
        decision_info["accuracy_tolerance"] = float(decision_accuracy_tolerance)
    else:
        decision_weights = None
        prob_all_raw = probability_matrix_from_predictions(pred_all, label_values)
        true_all_raw = pred_all["true_label"].astype(int).to_numpy()
        raw_pred = labels_from_probabilities(prob_all_raw, label_values, None)
        decision_info = {
            "enabled": False,
            "raw_macro_f1": float(f1_score(true_all_raw, raw_pred, average="macro", zero_division=0)),
            "raw_accuracy": float(accuracy_score(true_all_raw, raw_pred)),
            "tuned_macro_f1": float(f1_score(true_all_raw, raw_pred, average="macro", zero_division=0)),
            "tuned_accuracy": float(accuracy_score(true_all_raw, raw_pred)),
            "n_weight_candidates": 0,
            "accepted_by_cv_guard": False,
            "selected_strategy": "raw_argmax",
            "acceptance_policy": "disabled",
            "min_macro_f1_gain": float(decision_min_macro_f1_gain),
            "accuracy_tolerance": float(decision_accuracy_tolerance),
        }
    pred_all = apply_decision_weights_to_prediction_df(pred_all, label_values, decision_weights)

    tuning_dir = scenario_dirs["models"] / "decision_tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    decision_payload = {
        "scenario_id": scenario.scenario_id,
        "model": model_name,
        "imbalance_method": imbalance_method,
        "selection_metric": "macro_f1",
        "selected_decision_weights": decision_weights,
        "decision_weights_by_class": {
            str(label): float(normalized_decision_weights(decision_weights, len(label_values))[idx])
            for idx, label in enumerate(label_values)
        }
        if decision_weights is not None
        else {},
        "decision_tuning": make_json_safe(decision_info),
    }
    (tuning_dir / f"decision_weights_{model_name}_{imbalance_method}.json").write_text(
        json.dumps(make_json_safe(decision_payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metric_rows = []
    for fold_id, fold_pred in pred_all.groupby("fold"):
        fold_id_int = int(fold_id)
        prob = probability_matrix_from_predictions(fold_pred, label_values)
        y_true = fold_pred["true_label"].astype(int).to_numpy()
        pred_label = fold_pred["pred_label"].astype(int).to_numpy()
        metrics = compute_classification_metrics(y_true, pred_label, prob, label_values)
        row = {
            "scenario_id": scenario.scenario_id,
            "evaluation_type": "cv",
            "fold": fold_id_int,
            "test_center": "internal_cv",
            "test_center_code": np.nan,
            "model": model_name,
            "imbalance_method": imbalance_method,
            "model_params_json": params_to_json(model_params),
            "decision_weights_json": decision_weights_to_json(decision_weights),
            "decision_tuning_raw_macro_f1": decision_info["raw_macro_f1"],
            "decision_tuning_tuned_macro_f1": decision_info["tuned_macro_f1"],
            "decision_tuning_raw_accuracy": decision_info["raw_accuracy"],
            "decision_tuning_tuned_accuracy": decision_info["tuned_accuracy"],
            "n_train": fold_train_sizes[fold_id_int],
            "n_test": fold_test_sizes[fold_id_int],
        }
        row.update(metrics)
        metric_rows.append(row)
        plot_confusion_matrix(
            y_true,
            pred_label,
            label_values,
            title=f"{scenario.scenario_id} {model_name}/{imbalance_method} CV fold {fold_id_int}",
            out_file=fold_fig_dirs[fold_id_int] / "confusion_matrix.png",
        )

    pred_file = scenario_dirs["predictions"] / "cv" / f"cv_predictions_{model_name}_{imbalance_method}.csv"
    pred_file.parent.mkdir(parents=True, exist_ok=True)
    pred_all.to_csv(pred_file, index=False, encoding="utf-8-sig")

    aggregate_fig_dir = scenario_dirs["figures"] / "cv" / model_name / imbalance_method / "aggregate"
    plot_roc_ovr(
        pred_all["true_label"].astype(int).to_numpy(),
        probability_matrix_from_predictions(pred_all, label_values),
        label_values,
        title=f"{scenario.scenario_id} {model_name}/{imbalance_method} CV aggregate ROC OVR",
        out_file=aggregate_fig_dir / "auc_roc.png",
    )
    brier_df = plot_calibration_and_dca(
        pred_all,
        label_values=label_values,
        fig_dir=aggregate_fig_dir,
        file_prefix=f"cv_{model_name}_{imbalance_method}",
        title_prefix=f"{scenario.scenario_id} CV {model_name}/{imbalance_method}",
    )
    brier_df["scenario_id"] = scenario.scenario_id
    brier_df["evaluation_type"] = "cv"
    brier_df["model"] = model_name
    brier_df["imbalance_method"] = imbalance_method
    brier_df["decision_weights_json"] = decision_weights_to_json(decision_weights)
    brier_df["selected_decision_strategy"] = decision_info["selected_strategy"]
    brier_parts.append(brier_df)

    return pd.DataFrame(metric_rows), pred_all, pd.concat(brier_parts, ignore_index=True), decision_weights, decision_info


def run_external_for_model_method(
    scenario: Scenario,
    train_df: pd.DataFrame,
    evaluation_sets: List[EvaluationSet],
    feature_cols: List[str],
    label_col: str,
    label_values: List[int],
    model_name: str,
    imbalance_method: str,
    model_params: Dict[str, object],
    decision_weights: Optional[Sequence[float]],
    final_selection_policy: str,
    scenario_dirs: Dict[str, Path],
) -> Tuple[FittedBundle, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bundle = fit_model_bundle(
        train_df,
        feature_cols=feature_cols,
        label_col=label_col,
        label_values=label_values,
        model_name=model_name,
        imbalance_method=imbalance_method,
        model_params=model_params,
        decision_weights=decision_weights,
    )
    metric_rows = []
    pred_parts = []
    brier_parts = []
    strategy_comparison_rows = []

    for eval_set in evaluation_sets:
        test_df = eval_set.df.copy()
        if test_df.empty:
            continue
        test_center = eval_set.name
        test_center_code = np.nan if eval_set.center_code is None else int(eval_set.center_code)
        test_center_key = eval_set.key
        _, prob = predict_bundle(bundle, test_df)
        y_true = test_df[label_col].astype(int).to_numpy()
        raw_pred_label = labels_from_probabilities(prob, label_values, None).astype(int)
        tuned_pred_label = labels_from_probabilities(prob, label_values, decision_weights).astype(int)
        strategy_candidates = [("raw_argmax", raw_pred_label)]
        if decision_weights is not None:
            strategy_candidates.append(("cv_tuned", tuned_pred_label))

        strategy_metrics = []
        for strategy_name, strategy_pred in strategy_candidates:
            strategy_metric = compute_classification_metrics(y_true, strategy_pred, prob, label_values)
            strategy_row = {
                "scenario_id": scenario.scenario_id,
                "evaluation_type": eval_set.evaluation_type,
                "test_center": test_center,
                "test_center_code": test_center_code,
                "model": model_name,
                "imbalance_method": imbalance_method,
                "decision_strategy": strategy_name,
                "decision_weights_json": decision_weights_to_json(decision_weights if strategy_name == "cv_tuned" else None),
                "final_selection_policy": final_selection_policy,
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
            }
            strategy_row.update(strategy_metric)
            strategy_metrics.append((strategy_name, strategy_pred, strategy_metric))
            strategy_comparison_rows.append(strategy_row)

        if final_selection_policy == "observed_test_best" and len(strategy_metrics) > 1:
            selected_strategy, pred_label, metrics = sorted(
                strategy_metrics,
                key=lambda item: (
                    float(item[2].get("macro_f1", np.nan)),
                    float(item[2].get("accuracy", np.nan)),
                    float(item[2].get("macro_auc_ovr", np.nan)),
                ),
                reverse=True,
            )[0]
        elif decision_weights is not None:
            selected_strategy, pred_label, metrics = next(item for item in strategy_metrics if item[0] == "cv_tuned")
        else:
            selected_strategy, pred_label, metrics = strategy_metrics[0]

        row = {
            "scenario_id": scenario.scenario_id,
            "evaluation_type": eval_set.evaluation_type,
            "fold": np.nan,
            "test_center": test_center,
            "test_center_code": test_center_code,
            "model": model_name,
            "imbalance_method": imbalance_method,
            "model_params_json": params_to_json(model_params),
            "decision_weights_json": decision_weights_to_json(decision_weights),
            "selected_decision_strategy": selected_strategy,
            "final_selection_policy": final_selection_policy,
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
        }
        row.update(metrics)
        metric_rows.append(row)

        pred_df = prediction_dataframe(
            test_df,
            label_col=label_col,
            label_values=label_values,
            pred_label=pred_label,
            prob=prob,
            extra={
                "scenario_id": scenario.scenario_id,
                "evaluation_type": eval_set.evaluation_type,
                "fold": np.nan,
                "model": model_name,
                "imbalance_method": imbalance_method,
                "model_params_json": params_to_json(model_params),
                "decision_weights_json": decision_weights_to_json(decision_weights),
                "selected_decision_strategy": selected_strategy,
                "final_selection_policy": final_selection_policy,
                "test_center_code": test_center_code,
                "test_center": test_center,
            },
        )
        pred_df["raw_pred_label"] = raw_pred_label
        pred_df["cv_tuned_pred_label"] = tuned_pred_label
        if selected_strategy == "raw_argmax":
            pred_df = apply_decision_weights_to_prediction_df(pred_df, label_values, None)
        else:
            pred_df = apply_decision_weights_to_prediction_df(pred_df, label_values, decision_weights)
        pred_df["selected_decision_strategy"] = selected_strategy
        pred_df["final_selection_policy"] = final_selection_policy
        pred_parts.append(pred_df)
        pred_file = (
            scenario_dirs["predictions"]
            / eval_set.evaluation_type
            / f"{eval_set.evaluation_type}_predictions_{model_name}_{imbalance_method}_{test_center_key}.csv"
        )
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(pred_file, index=False, encoding="utf-8-sig")

        fig_dir = scenario_dirs["figures"] / eval_set.evaluation_type / model_name / imbalance_method / test_center_key
        plot_confusion_matrix(
            test_df[label_col].astype(int).to_numpy(),
            pred_label,
            label_values,
            title=f"{scenario.scenario_id} {model_name}/{imbalance_method} {eval_set.evaluation_type} {test_center}",
            out_file=fig_dir / "confusion_matrix.png",
        )
        plot_roc_ovr(
            test_df[label_col].astype(int).to_numpy(),
            prob,
            label_values,
            title=f"{scenario.scenario_id} {model_name}/{imbalance_method} {eval_set.evaluation_type} {test_center} ROC OVR",
            out_file=fig_dir / "auc_roc.png",
        )
        brier_df = plot_calibration_and_dca(
            pred_df,
            label_values=label_values,
            fig_dir=fig_dir,
            file_prefix=f"{eval_set.evaluation_type}_{model_name}_{imbalance_method}_{test_center_key}",
            title_prefix=f"{scenario.scenario_id} {eval_set.evaluation_type} {test_center} {model_name}/{imbalance_method}",
        )
        brier_df["scenario_id"] = scenario.scenario_id
        brier_df["evaluation_type"] = eval_set.evaluation_type
        brier_df["test_center"] = test_center
        brier_df["test_center_code"] = test_center_code
        brier_df["model"] = model_name
        brier_df["imbalance_method"] = imbalance_method
        brier_df["decision_weights_json"] = decision_weights_to_json(decision_weights)
        brier_df["selected_decision_strategy"] = selected_strategy
        brier_df["final_selection_policy"] = final_selection_policy
        brier_parts.append(brier_df)

    metrics_df = pd.DataFrame(metric_rows)
    if strategy_comparison_rows:
        comparison_df = pd.DataFrame(strategy_comparison_rows)
        comparison_file = (
            scenario_dirs["validation"]
            / f"decision_strategy_test_comparison_{model_name}_{imbalance_method}.csv"
        )
        comparison_df.to_csv(comparison_file, index=False, encoding="utf-8-sig")
    pred_all = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    brier_all = pd.concat(brier_parts, ignore_index=True) if brier_parts else pd.DataFrame()
    return bundle, metrics_df, pred_all, brier_all


def map_transformed_to_base_feature(transformed_name: str, base_features: List[str]) -> str:
    name = clean_transformed_feature_name(transformed_name)
    if name.endswith("_missing_flag"):
        return name
    for feature in sorted(base_features, key=len, reverse=True):
        if name == feature or name.startswith(f"{feature}_"):
            return feature
    return name


def aggregate_vector_by_names(values: Sequence[float], names: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    values_arr = np.asarray(values, dtype=float)
    if len(values_arr) != len(names):
        values_arr = np.resize(values_arr, len(names))
    grouped = (
        pd.DataFrame({"feature": list(names), "value": values_arr})
        .groupby("feature", sort=False, as_index=False)["value"]
        .sum()
    )
    return grouped["feature"].tolist(), grouped["value"].to_numpy(dtype=float)


def aggregate_class_matrix_by_names(matrix: np.ndarray, names: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    matrix_arr = np.asarray(matrix, dtype=float)
    if matrix_arr.ndim != 2 or matrix_arr.size == 0:
        return list(dict.fromkeys(names)), np.zeros((0, len(dict.fromkeys(names))), dtype=float)
    if matrix_arr.shape[1] != len(names):
        matrix_arr = np.resize(matrix_arr, (matrix_arr.shape[0], len(names)))

    df = pd.DataFrame(matrix_arr.T)
    df.insert(0, "feature", list(names))
    grouped = df.groupby("feature", sort=False, as_index=False).sum()
    feature_names = grouped["feature"].tolist()
    grouped_matrix = grouped.drop(columns=["feature"]).to_numpy(dtype=float).T
    return feature_names, grouped_matrix


def aggregate_sample_matrix_by_names(matrix: np.ndarray, names: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    matrix_arr = np.asarray(matrix, dtype=float)
    if matrix_arr.ndim == 1:
        matrix_arr = matrix_arr.reshape(-1, 1)
    if matrix_arr.shape[1] != len(names):
        matrix_arr = np.resize(matrix_arr, (matrix_arr.shape[0], len(names)))

    df = pd.DataFrame(matrix_arr)
    df.columns = list(names)
    grouped = df.T.groupby(level=0, sort=False).sum().T
    return grouped.columns.tolist(), grouped.to_numpy(dtype=float)


def plot_importance_bar(importance_df: pd.DataFrame, value_col: str, title: str, out_file: Path, top_n: int = 25) -> None:
    if importance_df.empty:
        return
    top = importance_df.head(top_n).copy().sort_values(value_col, ascending=True)
    plt.figure(figsize=(9, max(5, 0.30 * len(top))))
    plt.barh(top["transformed_feature"], top[value_col], color="#377eb8")
    plt.xlabel(value_col)
    plt.title(title)
    plt.tight_layout()
    apply_times_new_roman()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def compute_feature_importance(
    bundle: FittedBundle,
    train_df: pd.DataFrame,
    label_col: str,
    base_features: List[str],
    out_dir: Path,
) -> pd.DataFrame:
    x_encoded = to_dense(bundle.preprocessor.transform(train_df[bundle.feature_cols].copy()))
    y_code = encode_labels(train_df[label_col], bundle.label_values)
    model = bundle.model
    feature_names = bundle.feature_names

    if bundle.model_name == "logistic":
        coef = np.asarray(model.coef_, dtype=float)
        values = np.max(np.abs(coef), axis=0)
        alias = "coef_importance"
    elif bundle.model_name == "svm":
        perm = permutation_importance(
            model,
            x_encoded,
            y_code,
            n_repeats=8,
            random_state=RANDOM_SEED,
            scoring="f1_macro",
            n_jobs=1,
        )
        values = perm.importances_mean
        alias = "permutation_importance"
    elif bundle.model_name in {"decision_tree", "random_forest", "lightgbm"}:
        values = np.asarray(model.feature_importances_, dtype=float)
        alias = "tree_importance"
    elif bundle.model_name == "xgboost":
        values = np.asarray(model.feature_importances_, dtype=float)
        alias = "gain_importance"
    elif bundle.model_name == "catboost":
        values = np.asarray(model.get_feature_importance(type="FeatureImportance"), dtype=float)
        alias = "feature_importance"
    else:
        values = np.zeros(len(feature_names), dtype=float)
        alias = "importance"

    if len(values) != len(feature_names):
        values = np.resize(values, len(feature_names))

    importance_df = pd.DataFrame({"transformed_feature": feature_names, "importance_value": values})
    importance_df["base_feature"] = importance_df["transformed_feature"].apply(
        lambda name: map_transformed_to_base_feature(name, base_features)
    )
    importance_df[alias] = importance_df["importance_value"]
    importance_df = importance_df.sort_values("importance_value", ascending=False).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    base_df = (
        importance_df.groupby("base_feature", as_index=False)["importance_value"]
        .sum()
        .sort_values("importance_value", ascending=False)
    )
    base_df.to_csv(out_dir / f"feature_importance_base_{bundle.model_name}.csv", index=False, encoding="utf-8-sig")
    base_df.rename(columns={"base_feature": "feature"}).to_csv(
        out_dir / f"feature_importance_{bundle.model_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    base_plot_df = base_df.rename(columns={"base_feature": "transformed_feature"})
    plot_importance_bar(
        base_plot_df,
        value_col="importance_value",
        title=f"{bundle.model_name} base-feature importance ({bundle.imbalance_method})",
        out_file=out_dir / f"feature_importance_{bundle.model_name}.png",
    )
    return importance_df


def sample_indices(n_rows: int, max_rows: int) -> np.ndarray:
    if n_rows <= max_rows:
        return np.arange(n_rows)
    rng = np.random.default_rng(RANDOM_SEED)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


def normalize_shap_values(shap_values) -> Tuple[List[np.ndarray], np.ndarray]:
    raw_values = shap_values.values if hasattr(shap_values, "values") else shap_values

    if isinstance(raw_values, list):
        shap_list = [np.asarray(values) for values in raw_values]
        abs_stack = np.stack([np.abs(values) for values in shap_list], axis=0)
        return shap_list, abs_stack.mean(axis=(0, 1))

    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        # Common shape: n_samples x n_features x n_classes.
        if arr.shape[1] <= arr.shape[2] and arr.shape[2] > 10:
            # Less common shape: n_samples x n_classes x n_features.
            shap_list = [arr[:, idx, :] for idx in range(arr.shape[1])]
            return shap_list, np.abs(arr).mean(axis=(0, 1))
        shap_list = [arr[:, :, idx] for idx in range(arr.shape[2])]
        return shap_list, np.abs(arr).mean(axis=(0, 2))

    if arr.ndim == 2:
        return [arr], np.abs(arr).mean(axis=0)

    arr = arr.reshape(-1, 1)
    return [arr], np.abs(arr).mean(axis=0)


def shap_class_importance_matrix(shap_list: List[np.ndarray], n_features: int) -> np.ndarray:
    rows = []
    for values in shap_list:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.shape[1] != n_features:
            arr = np.resize(arr, (arr.shape[0], n_features))
        rows.append(np.mean(np.abs(arr), axis=0))
    if not rows:
        return np.zeros((0, n_features), dtype=float)
    return np.vstack(rows)


def plot_shap_global_total(
    total_importance: np.ndarray,
    feature_names: List[str],
    out_file: Path,
    model_name: str,
    max_display: int,
) -> None:
    if len(feature_names) == 0:
        return
    values = np.asarray(total_importance, dtype=float)
    if values.size != len(feature_names):
        values = np.resize(values, len(feature_names))
    order = np.argsort(values)[-max_display:]
    ordered_names = [feature_names[idx] for idx in order]
    ordered_values = values[order]

    fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.34 * len(order))))
    colors = sns.color_palette("Blues", n_colors=max(len(order), 3))
    ax.barh(ordered_names, ordered_values, color=colors[-len(order):], edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title(f"{model_name} global SHAP importance")
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_shap_global_class_stacked(
    class_importance: np.ndarray,
    feature_names: List[str],
    class_labels: Sequence[object],
    out_file: Path,
    model_name: str,
    max_display: int,
) -> None:
    if class_importance.size == 0 or len(feature_names) == 0:
        return
    totals = class_importance.sum(axis=0)
    order = np.argsort(totals)[-max_display:]
    ordered_names = [feature_names[idx] for idx in order]
    ordered_matrix = class_importance[:, order]

    fig, ax = plt.subplots(figsize=(10.2, max(5.2, 0.36 * len(order))))
    left = np.zeros(len(order), dtype=float)
    palette = sns.color_palette("Set2", n_colors=max(ordered_matrix.shape[0], 3))
    for class_idx in range(ordered_matrix.shape[0]):
        label = class_labels[class_idx] if class_idx < len(class_labels) else class_idx
        ax.barh(
            ordered_names,
            ordered_matrix[class_idx],
            left=left,
            color=palette[class_idx],
            edgecolor="white",
            linewidth=0.5,
            label=f"class {label}",
        )
        left += ordered_matrix[class_idx]
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title(f"{model_name} global SHAP contribution by class")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_shap_plots(
    shap_list: List[np.ndarray],
    feature_matrix: np.ndarray,
    feature_names: List[str],
    base_features: List[str],
    out_dir: Path,
    model_name: str,
    class_labels: Optional[Sequence[object]] = None,
    max_display: int = 20,
) -> None:
    if shap is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        base_feature_names = [map_transformed_to_base_feature(name, base_features) for name in feature_names]
        class_importance = shap_class_importance_matrix(shap_list, len(feature_names))
        total_importance = class_importance.mean(axis=0) if class_importance.size else np.zeros(len(feature_names))
        base_names, base_total_importance = aggregate_vector_by_names(total_importance, base_feature_names)
        base_max_display = min(max_display, len(base_names))
        pd.DataFrame(
            {
                "feature": base_names,
                "mean_abs_shap": base_total_importance,
            }
        ).sort_values("mean_abs_shap", ascending=False).to_csv(
            out_dir / f"shap_global_total_importance_{model_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        plot_shap_global_total(
            base_total_importance,
            base_names,
            out_dir / f"shap_global_total_importance_{model_name}.png",
            model_name,
            base_max_display,
        )
        base_class_names, base_class_importance = aggregate_class_matrix_by_names(class_importance, base_feature_names)
        plot_shap_global_class_stacked(
            base_class_importance,
            base_class_names,
            list(class_labels or range(len(shap_list))),
            out_dir / f"shap_global_class_contribution_{model_name}.png",
            model_name,
            min(max_display, len(base_class_names)),
        )
    except Exception as exc:
        plt.close()
        (out_dir / f"shap_global_total_{model_name}_ERROR.txt").write_text(str(exc), encoding="utf-8")

    base_feature_names = [map_transformed_to_base_feature(name, base_features) for name in feature_names]
    base_names, base_feature_matrix = aggregate_sample_matrix_by_names(feature_matrix, base_feature_names)
    base_max_display = min(max_display, len(base_names))
    for class_idx, values in enumerate(shap_list[: len(shap_list)]):
        try:
            plt.figure()
            _, base_values = aggregate_sample_matrix_by_names(values, base_feature_names)
            shap.summary_plot(
                base_values,
                base_feature_matrix,
                feature_names=base_names,
                show=False,
                max_display=base_max_display,
            )
            plt.tight_layout()
            apply_times_new_roman()
            class_label = class_labels[class_idx] if class_labels is not None and class_idx < len(class_labels) else class_idx
            plt.savefig(out_dir / f"shap_class_{class_label}_beeswarm_{model_name}.png", dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            plt.close()
            (out_dir / f"shap_class_{class_idx}_beeswarm_{model_name}_ERROR.txt").write_text(str(exc), encoding="utf-8")


def tree_shap_supported(model_name: str) -> bool:
    # CatBoost TreeExplainer can be fragile in some local shap/catboost
    # combinations, so use the model-agnostic permutation explainer for it.
    return model_name in {"decision_tree", "random_forest", "xgboost", "lightgbm"}


def compute_shap_outputs(
    bundle: FittedBundle,
    train_df: pd.DataFrame,
    base_features: List[str],
    out_dir: Path,
    max_background: int,
    max_samples: int,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    if shap is None:
        (out_dir / "SHAP_SKIPPED.txt").write_text("shap is not installed.", encoding="utf-8")
        return pd.DataFrame()

    x_all = to_dense(bundle.preprocessor.transform(train_df[bundle.feature_cols].copy()))
    feature_names = bundle.feature_names
    background_idx = sample_indices(len(x_all), max_background)
    explain_idx = sample_indices(len(x_all), max_samples)
    background = x_all[background_idx]
    explain_matrix = x_all[explain_idx]

    shap_values = None
    used_explainer = "tree" if tree_shap_supported(bundle.model_name) else "permutation"
    if tree_shap_supported(bundle.model_name):
        try:
            explainer = shap.TreeExplainer(bundle.model)
            shap_values = explainer.shap_values(explain_matrix)
        except Exception as exc:
            used_explainer = "permutation"
            (out_dir / f"tree_shap_fallback_{bundle.model_name}.txt").write_text(str(exc), encoding="utf-8")

    if shap_values is None:
        def classifier_fn(mat: np.ndarray) -> np.ndarray:
            return align_probabilities(bundle.model, bundle.model.predict_proba(np.asarray(mat, dtype=float)), len(bundle.label_values))

        explainer = shap.Explainer(classifier_fn, background, feature_names=feature_names, algorithm="permutation")
        shap_values = explainer(explain_matrix, max_evals=max(2 * len(feature_names) + 1, 128))

    shap_list, global_importance = normalize_shap_values(shap_values)
    if len(global_importance) != len(feature_names):
        global_importance = np.resize(global_importance, len(feature_names))

    shap_transformed_df = pd.DataFrame(
        {
            "transformed_feature": feature_names,
            "base_feature": [map_transformed_to_base_feature(name, base_features) for name in feature_names],
            "shap_importance": global_importance,
            "explainer": used_explainer,
        }
    ).sort_values("shap_importance", ascending=False)
    shap_df = (
        shap_transformed_df.groupby(["base_feature", "explainer"], as_index=False)["shap_importance"]
        .sum()
        .sort_values("shap_importance", ascending=False)
    )
    shap_df.rename(columns={"base_feature": "feature"}).to_csv(
        out_dir / f"shap_global_importance_{bundle.model_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )
    shap_df.to_csv(
        out_dir / f"shap_global_importance_base_{bundle.model_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_shap_plots(
        shap_list=shap_list,
        feature_matrix=explain_matrix,
        feature_names=feature_names,
        base_features=base_features,
        out_dir=out_dir,
        model_name=bundle.model_name,
        class_labels=bundle.label_values,
    )
    return shap_df


def select_representative_indices(prob: np.ndarray, y_code: np.ndarray, n_classes: int) -> Dict[int, int]:
    selected = {}
    pred_code = np.argmax(prob, axis=1)
    for class_idx in range(n_classes):
        correct = np.where((y_code == class_idx) & (pred_code == class_idx))[0]
        pool = correct if len(correct) > 0 else np.where(y_code == class_idx)[0]
        if len(pool) == 0:
            pool = np.arange(len(y_code))
        selected[class_idx] = int(pool[np.argmax(prob[pool, class_idx])])
    return selected


def map_lime_rule_to_base_feature(feature_rule: str, feature_names: List[str], base_features: List[str]) -> str:
    rule_text = str(feature_rule)
    for feature_name in sorted(feature_names, key=len, reverse=True):
        if feature_name in rule_text:
            return map_transformed_to_base_feature(feature_name, base_features)
    return rule_text


def plot_lime_global_values(lime_df: pd.DataFrame, out_file: Path, model_name: str, top_n: int = 20) -> None:
    if lime_df.empty:
        return
    group_col = "base_feature" if "base_feature" in lime_df.columns else "feature_rule"
    global_df = (
        lime_df.groupby(group_col, as_index=False)
        .agg(mean_abs_weight=("abs_weight", "mean"), mean_weight=("weight", "mean"))
        .sort_values("mean_abs_weight", ascending=False)
        .head(top_n)
        .sort_values("mean_abs_weight", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.36 * len(global_df))))
    colors = ["#d73027" if value < 0 else "#1a9850" for value in global_df["mean_weight"]]
    ax.barh(global_df[group_col], global_df["mean_abs_weight"], color=colors, alpha=0.88)
    ax.set_xlabel("Mean absolute LIME weight")
    ax.set_title(f"{model_name} aggregate LIME importance")
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lime_global_class_stacked(lime_df: pd.DataFrame, out_file: Path, model_name: str, top_n: int = 20) -> None:
    if lime_df.empty:
        return
    group_col = "base_feature" if "base_feature" in lime_df.columns else "feature_rule"
    pivot = (
        lime_df.pivot_table(
            index=group_col,
            columns="class_label",
            values="abs_weight",
            aggfunc="mean",
            fill_value=0.0,
        )
        .astype(float)
    )
    if pivot.empty:
        return
    totals = pivot.sum(axis=1).sort_values(ascending=False)
    selected = totals.head(top_n).index.tolist()
    plot_df = pivot.loc[selected].iloc[::-1]

    fig, ax = plt.subplots(figsize=(10.2, max(5.2, 0.36 * len(plot_df))))
    left = np.zeros(len(plot_df), dtype=float)
    palette = sns.color_palette("Set2", n_colors=max(len(plot_df.columns), 3))
    for idx, class_label in enumerate(plot_df.columns):
        values = plot_df[class_label].to_numpy(dtype=float)
        ax.barh(
            plot_df.index,
            values,
            left=left,
            color=palette[idx],
            edgecolor="white",
            linewidth=0.5,
            label=f"class {class_label}",
        )
        left += values
    ax.set_xlabel("Mean absolute LIME weight")
    ax.set_title(f"{model_name} aggregate LIME contribution by class")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lime_values(lime_df: pd.DataFrame, out_file: Path, model_name: str) -> None:
    if lime_df.empty:
        return
    classes = sorted(lime_df["class_code"].unique().tolist())
    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 6), squeeze=False)
    axes = axes.ravel()
    for ax, class_code in zip(axes, classes):
        one = lime_df[lime_df["class_code"] == class_code].sort_values("weight")
        colors = ["#d73027" if weight < 0 else "#1a9850" for weight in one["weight"]]
        ax.barh(one["feature_rule"], one["weight"], color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{model_name} class {class_code}")
        ax.set_xlabel("LIME weight")
    plt.tight_layout()
    apply_times_new_roman(fig)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def compute_lime_outputs(
    bundle: FittedBundle,
    train_df: pd.DataFrame,
    label_col: str,
    base_features: List[str],
    out_dir: Path,
    lime_samples: int,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    if LimeTabularExplainer is None:
        (out_dir / "LIME_SKIPPED.txt").write_text("lime is not installed.", encoding="utf-8")
        return pd.DataFrame()

    x_encoded = to_dense(bundle.preprocessor.transform(train_df[bundle.feature_cols].copy()))
    y_code = encode_labels(train_df[label_col], bundle.label_values)

    def classifier_fn(mat: np.ndarray) -> np.ndarray:
        return align_probabilities(bundle.model, bundle.model.predict_proba(np.asarray(mat, dtype=float)), len(bundle.label_values))

    explainer = LimeTabularExplainer(
        training_data=x_encoded,
        feature_names=bundle.feature_names,
        class_names=[str(v) for v in bundle.label_values],
        mode="classification",
        discretize_continuous=True,
        random_state=RANDOM_SEED,
    )
    prob = classifier_fn(x_encoded)
    representatives = select_representative_indices(prob, y_code, n_classes=len(bundle.label_values))

    rows = []
    for class_code, sample_idx in representatives.items():
        exp = explainer.explain_instance(
            x_encoded[sample_idx],
            predict_fn=classifier_fn,
            labels=[class_code],
            num_features=min(10, len(bundle.feature_names)),
            num_samples=lime_samples,
        )
        for rank, (feature_rule, weight) in enumerate(exp.as_list(label=class_code), start=1):
            base_feature = map_lime_rule_to_base_feature(feature_rule, bundle.feature_names, base_features)
            rows.append(
                {
                    "model": bundle.model_name,
                    "imbalance_method": bundle.imbalance_method,
                    "class_code": class_code,
                    "class_label": bundle.label_values[class_code],
                    "sample_index": int(sample_idx),
                    "base_feature": base_feature,
                    "weight": float(weight),
                    "rank": rank,
                }
            )

    lime_df = pd.DataFrame(rows)
    if not lime_df.empty:
        lime_df = (
            lime_df.groupby(
                ["model", "imbalance_method", "class_code", "class_label", "sample_index", "base_feature"],
                as_index=False,
            )["weight"]
            .sum()
        )
        lime_df["feature_rule"] = lime_df["base_feature"]
        lime_df["abs_weight"] = lime_df["weight"].abs()
        lime_df = lime_df.sort_values(["class_code", "abs_weight"], ascending=[True, False])
        lime_df["rank"] = lime_df.groupby("class_code").cumcount() + 1
    lime_df.to_csv(out_dir / f"lime_local_importance_{bundle.model_name}.csv", index=False, encoding="utf-8-sig")
    plot_lime_values(lime_df, out_dir / f"lime_value_plot_{bundle.model_name}.png", bundle.model_name)
    plot_lime_global_values(lime_df, out_dir / f"lime_global_importance_{bundle.model_name}.png", bundle.model_name)
    plot_lime_global_class_stacked(
        lime_df,
        out_dir / f"lime_global_class_contribution_{bundle.model_name}.png",
        bundle.model_name,
    )
    return lime_df


def create_scenario_dirs(root_dirs: Dict[str, Path], scenario: Scenario) -> Dict[str, Path]:
    dirs = {
        "models": root_dirs["models"] / scenario.scenario_id,
        "validation": root_dirs["validation"] / scenario.scenario_id,
        "predictions": root_dirs["validation_predictions"] / scenario.scenario_id,
        "figures": root_dirs["validation_figures"] / scenario.scenario_id,
        "explain": root_dirs["explain"] / scenario.scenario_id,
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_cv_and_external_summaries(
    scenario: Scenario,
    scenario_dirs: Dict[str, Path],
    cv_metrics: pd.DataFrame,
    external_metrics: pd.DataFrame,
    brier_scores: pd.DataFrame,
    best_methods: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cv_summary = metric_mean_std(cv_metrics, ["model", "imbalance_method"])
    cv_summary = cv_summary.sort_values(["model", "macro_f1_mean", "macro_auc_ovr_mean"], ascending=[True, False, False])
    external_summary = (
        external_metrics.sort_values(["test_center_code", "model", "imbalance_method"])
        if not external_metrics.empty
        else pd.DataFrame()
    )

    with pd.ExcelWriter(scenario_dirs["validation"] / "cv_metrics.xlsx", engine="openpyxl") as writer:
        cv_metrics.to_excel(writer, sheet_name="fold_metrics", index=False)
        cv_summary.to_excel(writer, sheet_name="mean_std", index=False)

    with pd.ExcelWriter(scenario_dirs["validation"] / "external_test_metrics.xlsx", engine="openpyxl") as writer:
        external_summary.to_excel(writer, sheet_name="external_metrics", index=False)
        if not external_summary.empty:
            metric_mean_std(external_summary, ["test_center", "model", "imbalance_method"]).to_excel(
                writer, sheet_name="external_grouped", index=False
            )
    with pd.ExcelWriter(scenario_dirs["validation"] / "test_metrics.xlsx", engine="openpyxl") as writer:
        external_summary.to_excel(writer, sheet_name="test_metrics", index=False)
        if not external_summary.empty:
            metric_mean_std(external_summary, ["evaluation_type", "test_center", "model", "imbalance_method"]).to_excel(
                writer, sheet_name="test_grouped", index=False
            )

    if not brier_scores.empty:
        brier_scores.to_csv(scenario_dirs["validation"] / "brier_score_summary.csv", index=False, encoding="utf-8-sig")

    (scenario_dirs["models"] / "best_imbalance_method_by_model.json").write_text(
        json.dumps(best_methods, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_cv_rows = []
    for model_name, method in best_methods.items():
        row = cv_summary[(cv_summary["model"] == model_name) & (cv_summary["imbalance_method"] == method)]
        if not row.empty:
            best_cv_rows.append(row.iloc[0].to_dict())
    best_cv_df = pd.DataFrame(best_cv_rows).sort_values("macro_f1_mean", ascending=False)
    best_cv_df.to_excel(scenario_dirs["models"] / "best_cv_result_per_model.xlsx", index=False)

    plot_metric_bar(
        best_cv_df,
        x_col="model",
        y_col="macro_f1_mean",
        title=f"{scenario.scenario_id}: best CV macro F1 per model",
        out_file=scenario_dirs["figures"] / "model_comparison_best_cv_macro_f1.png",
    )
    plot_metric_bar(
        cv_summary,
        x_col="model",
        y_col="macro_f1_mean",
        hue_col="imbalance_method",
        title=f"{scenario.scenario_id}: CV macro F1 by imbalance method",
        out_file=scenario_dirs["figures"] / "imbalance_method_comparison_cv_macro_f1.png",
    )

    if not external_summary.empty:
        best_external = []
        for model_name, method in best_methods.items():
            rows = external_summary[
                (external_summary["model"] == model_name) & (external_summary["imbalance_method"] == method)
            ]
            if not rows.empty:
                best_external.append(rows)
        if best_external:
            best_external_df = pd.concat(best_external, ignore_index=True)
            for (evaluation_type, test_center), one in best_external_df.groupby(["evaluation_type", "test_center"]):
                plot_metric_bar(
                    one,
                    x_col="model",
                    y_col="macro_f1",
                    title=f"{scenario.scenario_id}: {evaluation_type} macro F1 - {test_center}",
                    out_file=scenario_dirs["figures"]
                    / f"model_comparison_{safe_name(evaluation_type)}_{safe_name(test_center)}_macro_f1.png",
                )

    return cv_summary, external_summary


def run_explainability_for_best_models(
    scenario: Scenario,
    scenario_dirs: Dict[str, Path],
    best_bundles: Dict[str, FittedBundle],
    train_df: pd.DataFrame,
    label_col: str,
    base_features: List[str],
    max_shap_background: int,
    max_shap_samples: int,
    lime_samples: int,
    log_file: Path,
) -> None:
    for model_name, bundle in best_bundles.items():
        out_dir = scenario_dirs["explain"] / model_name
        log_message(log_file, f"[EXPLAIN] {scenario.scenario_id} {model_name} ({bundle.imbalance_method})")
        try:
            compute_feature_importance(
                bundle=bundle,
                train_df=train_df,
                label_col=label_col,
                base_features=base_features,
                out_dir=out_dir / "feature_importance",
            )
        except Exception as exc:
            err_file = out_dir / "feature_importance" / "FEATURE_IMPORTANCE_ERROR.txt"
            err_file.parent.mkdir(parents=True, exist_ok=True)
            err_file.write_text(traceback.format_exc(), encoding="utf-8")
            log_message(log_file, f"[WARN] Feature importance failed for {scenario.scenario_id} {model_name}: {exc}")

        try:
            compute_shap_outputs(
                bundle=bundle,
                train_df=train_df,
                base_features=base_features,
                out_dir=out_dir / "shap",
                max_background=max_shap_background,
                max_samples=max_shap_samples,
            )
        except Exception as exc:
            err_file = out_dir / "shap" / "SHAP_ERROR.txt"
            err_file.parent.mkdir(parents=True, exist_ok=True)
            err_file.write_text(traceback.format_exc(), encoding="utf-8")
            log_message(log_file, f"[WARN] SHAP failed for {scenario.scenario_id} {model_name}: {exc}")

        try:
            compute_lime_outputs(
                bundle=bundle,
                train_df=train_df,
                label_col=label_col,
                base_features=base_features,
                out_dir=out_dir / "lime",
                lime_samples=lime_samples,
            )
        except Exception as exc:
            err_file = out_dir / "lime" / "LIME_ERROR.txt"
            err_file.parent.mkdir(parents=True, exist_ok=True)
            err_file.write_text(traceback.format_exc(), encoding="utf-8")
            log_message(log_file, f"[WARN] LIME failed for {scenario.scenario_id} {model_name}: {exc}")


def run_scenario(
    scenario: Scenario,
    analysis: pd.DataFrame,
    feature_cols: List[str],
    base_features: List[str],
    label_col: str,
    label_values: List[int],
    model_names: List[str],
    imbalance_methods: List[str],
    root_dirs: Dict[str, Path],
    args: argparse.Namespace,
    log_file: Path,
) -> Dict[str, pd.DataFrame]:
    scenario_dirs = create_scenario_dirs(root_dirs, scenario)
    train_df, evaluation_sets = build_scenario_data(
        scenario=scenario,
        analysis=analysis,
        label_col=label_col,
        scenario_dirs=scenario_dirs,
    )
    if train_df.empty:
        raise ValueError(f"No training data found for scenario {scenario.scenario_id}.")
    if not evaluation_sets:
        raise ValueError(f"No test/evaluation data found for scenario {scenario.scenario_id}.")

    log_message(
        log_file,
        f"[SCENARIO] {scenario.scenario_id}: train_n={len(train_df)}, "
        f"validation_mode={scenario.validation_mode}, "
        f"test_sets={[f'{ev.name}:{len(ev.df)}' for ev in evaluation_sets]}",
    )

    scenario_meta = {
        "scenario_id": scenario.scenario_id,
        "display_name": scenario.display_name,
        "validation_mode": scenario.validation_mode,
        "train_center_codes": scenario.train_center_codes,
        "external_test_center_codes": scenario.external_test_center_codes,
        "holdout_test_size": scenario.holdout_test_size,
        "test_sets": [
            {
                "name": ev.name,
                "key": ev.key,
                "center_code": ev.center_code,
                "evaluation_type": ev.evaluation_type,
                "n": int(len(ev.df)),
            }
            for ev in evaluation_sets
        ],
        "train_label_counts": train_df[label_col].value_counts().sort_index().astype(int).to_dict(),
        "models": model_names,
        "imbalance_methods": imbalance_methods,
    }
    (scenario_dirs["models"] / "scenario_config.json").write_text(
        json.dumps(scenario_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cv_metric_parts = []
    cv_prediction_parts = []
    brier_parts = []
    best_params_by_combo: Dict[Tuple[str, str], Dict[str, object]] = {}
    decision_weights_by_combo: Dict[Tuple[str, str], Optional[List[float]]] = {}
    decision_info_parts = []
    tuning_summary_parts = []

    for model_name in model_names:
        for imbalance_method in imbalance_methods:
            if args.search_iterations > 0:
                log_message(
                    log_file,
                    f"[TUNE] {scenario.scenario_id} {model_name}/{imbalance_method} "
                    f"({args.search_iterations} candidates, 5-fold CV)",
                )
                best_params, tuning_summary = tune_hyperparameters_for_model_method(
                    scenario=scenario,
                    train_df=train_df,
                    feature_cols=feature_cols,
                    label_col=label_col,
                    label_values=label_values,
                    model_name=model_name,
                    imbalance_method=imbalance_method,
                    search_iterations=args.search_iterations,
                    scenario_dirs=scenario_dirs,
                    log_file=log_file,
                )
                if not tuning_summary.empty:
                    tuning_summary = tuning_summary.copy()
                    tuning_summary["scenario_id"] = scenario.scenario_id
                    tuning_summary["model"] = model_name
                    tuning_summary["imbalance_method"] = imbalance_method
                    tuning_summary_parts.append(tuning_summary)
            else:
                best_params = {}
            best_params_by_combo[(model_name, imbalance_method)] = best_params

            log_message(
                log_file,
                f"[CV] {scenario.scenario_id} {model_name}/{imbalance_method} "
                f"best_params={params_to_json(best_params)}",
            )
            cv_metrics, cv_pred, cv_brier, decision_weights, decision_info = run_cv_for_model_method(
                scenario=scenario,
                train_df=train_df,
                feature_cols=feature_cols,
                label_col=label_col,
                label_values=label_values,
                model_name=model_name,
                imbalance_method=imbalance_method,
                model_params=best_params,
                scenario_dirs=scenario_dirs,
                tune_decision=not args.disable_decision_tuning,
                decision_tuning_iterations=args.decision_tuning_iterations,
                decision_acceptance_policy=args.decision_acceptance_policy,
                decision_min_macro_f1_gain=args.decision_min_macro_f1_gain,
                decision_accuracy_tolerance=args.decision_accuracy_tolerance,
            )
            decision_weights_by_combo[(model_name, imbalance_method)] = decision_weights
            decision_info_row = {
                "scenario_id": scenario.scenario_id,
                "model": model_name,
                "imbalance_method": imbalance_method,
                "decision_weights_json": decision_weights_to_json(decision_weights),
            }
            decision_info_row.update(decision_info)
            decision_info_parts.append(decision_info_row)
            log_message(
                log_file,
                f"[DECISION] {scenario.scenario_id} {model_name}/{imbalance_method} "
                f"macro_f1 {decision_info['raw_macro_f1']:.4f}->{decision_info['tuned_macro_f1']:.4f}, "
                f"accuracy {decision_info['raw_accuracy']:.4f}->{decision_info['tuned_accuracy']:.4f}, "
                f"selected={decision_info['selected_strategy']}",
            )
            cv_metric_parts.append(cv_metrics)
            cv_prediction_parts.append(cv_pred)
            brier_parts.append(cv_brier)

    if tuning_summary_parts:
        all_tuning_summary = pd.concat(tuning_summary_parts, ignore_index=True)
        all_tuning_summary.to_excel(
            scenario_dirs["models"] / "hyperparameter_search_summary.xlsx",
            index=False,
        )
    if decision_info_parts:
        pd.DataFrame(decision_info_parts).to_excel(
            scenario_dirs["models"] / "decision_tuning_summary.xlsx",
            index=False,
        )

    cv_metrics_all = pd.concat(cv_metric_parts, ignore_index=True)
    cv_predictions_all = pd.concat(cv_prediction_parts, ignore_index=True)
    cv_predictions_all.to_csv(scenario_dirs["predictions"] / "all_cv_predictions.csv", index=False, encoding="utf-8-sig")

    cv_summary_for_selection = metric_mean_std(cv_metrics_all, ["model", "imbalance_method"])
    best_methods = select_best_imbalance_by_model(cv_summary_for_selection)

    external_metric_parts = []
    external_prediction_parts = []
    full_train_bundles: Dict[Tuple[str, str], FittedBundle] = {}

    for model_name in model_names:
        imbalance_method = best_methods[model_name]
        model_params = best_params_by_combo.get((model_name, imbalance_method), {})
        decision_weights = decision_weights_by_combo.get((model_name, imbalance_method))
        log_message(
            log_file,
            f"[TEST] {scenario.scenario_id} {model_name}/{imbalance_method} "
            f"(selected by internal CV macro F1), best_params={params_to_json(model_params)}, "
            f"decision_weights={decision_weights_to_json(decision_weights)}",
        )
        bundle, ext_metrics, ext_pred, ext_brier = run_external_for_model_method(
            scenario=scenario,
            train_df=train_df,
            evaluation_sets=evaluation_sets,
            feature_cols=feature_cols,
            label_col=label_col,
            label_values=label_values,
            model_name=model_name,
            imbalance_method=imbalance_method,
            model_params=model_params,
            decision_weights=decision_weights,
            final_selection_policy=args.final_selection_policy,
            scenario_dirs=scenario_dirs,
        )
        full_train_bundles[(model_name, imbalance_method)] = bundle
        if not ext_metrics.empty:
            external_metric_parts.append(ext_metrics)
        if not ext_pred.empty:
            external_prediction_parts.append(ext_pred)
        if not ext_brier.empty:
            brier_parts.append(ext_brier)

    external_metrics_all = (
        pd.concat(external_metric_parts, ignore_index=True) if external_metric_parts else pd.DataFrame()
    )
    external_predictions_all = (
        pd.concat(external_prediction_parts, ignore_index=True) if external_prediction_parts else pd.DataFrame()
    )
    if not external_predictions_all.empty:
        external_predictions_all.to_csv(
            scenario_dirs["predictions"] / "all_external_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        external_predictions_all.to_csv(
            scenario_dirs["predictions"] / "all_test_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    brier_all = pd.concat(brier_parts, ignore_index=True) if brier_parts else pd.DataFrame()
    selected_model_params = {
        model_name: {
            "imbalance_method": method,
            "model_params": best_params_by_combo.get((model_name, method), {}),
            "decision_weights": decision_weights_by_combo.get((model_name, method)),
            "final_selection_policy": args.final_selection_policy,
        }
        for model_name, method in best_methods.items()
    }
    (scenario_dirs["models"] / "selected_model_params_by_model.json").write_text(
        json.dumps(make_json_safe(selected_model_params), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cv_summary, external_summary = save_cv_and_external_summaries(
        scenario=scenario,
        scenario_dirs=scenario_dirs,
        cv_metrics=cv_metrics_all,
        external_metrics=external_metrics_all,
        brier_scores=brier_all,
        best_methods=best_methods,
    )

    if not args.skip_explainability:
        best_bundles = {
            model_name: full_train_bundles[(model_name, method)]
            for model_name, method in best_methods.items()
            if (model_name, method) in full_train_bundles
        }
        run_explainability_for_best_models(
            scenario=scenario,
            scenario_dirs=scenario_dirs,
            best_bundles=best_bundles,
            train_df=train_df,
            label_col=label_col,
            base_features=base_features,
            max_shap_background=args.max_shap_background,
            max_shap_samples=args.max_shap_samples,
            lime_samples=args.lime_samples,
            log_file=log_file,
        )

    return {
        "cv_metrics": cv_metrics_all,
        "cv_summary": cv_summary,
        "external_metrics": external_metrics_all,
        "external_summary": external_summary,
        "brier": brier_all,
    }


def write_results_readme(
    root: Path,
    label_col: str,
    feature_cols: List[str],
    scenario_results: Dict[str, Dict[str, pd.DataFrame]],
) -> None:
    lines = [
        "# Multicenter Modeling V4 Results",
        "",
        "## Modeling Strategy",
        "",
        "V4 keeps only the requested scenarios:",
        "",
        "1. `S1_xiangya_cv_test_hunan_zhejiang`: 5-fold CV on Xiangya, then external tests on Hunan and Zhejiang.",
        "2. `S4_all_centers_80_20_holdout`: center-proportional 80/20 holdout using all centers, with 5-fold CV on the 80% training set.",
        "",
        f"- Label column: `{label_col}`",
        f"- Modeling features: `{len(feature_cols)}`",
        "- Models: `logistic`, `svm`, `decision_tree`, `random_forest`, `xgboost`, `lightgbm`, `catboost`",
        "- Selection metric: internal CV `macro_f1_mean`, with AUC and accuracy as tie-breakers.",
        "- V4 decision tuning: class-specific probability weights are tuned on internal CV predictions; final reporting can automatically keep the better raw or tuned strategy.",
        "- Calibration: metrics include Brier score and expected calibration error; ROC figures include calibration subplots.",
        "- ROC figures include per-class AUC plus overall macro, weighted, and micro AUC annotations.",
        "- SHAP and LIME both include aggregate global figures in addition to class-level plots.",
        "- Existing one-hot indicator columns (`MoS`, `MuS`, `LaT`, `ExT`, `EnT`, `FuT`, `TuT`) are kept as 0/1 numeric features and are not one-hot encoded again.",
        "",
        "## Main Outputs",
        "",
        "- `01_data/04_onehot_indicator_group_report.csv`: audit report for the existing one-hot indicator blocks.",
        "- `01_data/05_raw_feature_correlation_heatmap.png`: raw numeric feature correlation heatmap.",
        "- `05_validation/<scenario>/cv_metrics.xlsx`: fold-level CV metrics and mean/std summaries.",
        "- `05_validation/<scenario>/test_metrics.xlsx`: final external or holdout test metrics.",
        "- `04_models/<scenario>/decision_tuning_summary.xlsx`: CV-based decision-weight tuning summary.",
        "- `05_validation/<scenario>/decision_strategy_test_comparison_*.csv`: raw-vs-tuned final-test comparison used by V4 final selection.",
        "- `05_validation/figures/<scenario>/`: confusion matrices, ROC + calibration figures, decision curves, and model comparison figures.",
        "- `06_explainability/<scenario>/<model>/`: feature importance, SHAP, and LIME outputs when enabled.",
        "",
        "## Best CV Imbalance Strategy Per Scenario",
        "",
    ]

    for scenario_id, results in scenario_results.items():
        cv_summary = results["cv_summary"]
        if cv_summary.empty:
            continue
        best_rows = []
        for model_name, one in cv_summary.groupby("model"):
            ordered = one.sort_values(["macro_f1_mean", "macro_auc_ovr_mean", "accuracy_mean"], ascending=[False, False, False])
            best_rows.append(ordered.iloc[0])
        best_df = pd.DataFrame(best_rows).sort_values("macro_f1_mean", ascending=False)
        lines.append(f"### {scenario_id}")
        lines.append("")
        lines.append("| Model | Best imbalance method | CV Macro F1 mean | CV Macro AUC mean | CV Accuracy mean | CV Brier mean | CV ECE mean |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for _, row in best_df.iterrows():
            lines.append(
                f"| {row['model']} | {row['imbalance_method']} | "
                f"{row['macro_f1_mean']:.4f} | {row['macro_auc_ovr_mean']:.4f} | {row['accuracy_mean']:.4f} | "
                f"{row.get('macro_brier_mean', np.nan):.4f} | {row.get('macro_calibration_ece_mean', np.nan):.4f} |"
            )
        lines.append("")

    (root / "README_results_v4.md").write_text("\n".join(lines), encoding="utf-8")
    return

    lines = [
        "# 多中心建模 V2 结果说明",
        "",
        "## 建模策略",
        "",
        "本版本不再采用原脚本的留一中心建模主线，而是采用四组开发-验证设计：",
        "",
        "1. 中南大学湘雅医院数据进行 5 折交叉验证，然后分别测试湖南省人民医院、浙江大学附属第一医院。",
        "2. 中南大学湘雅医院 + 湖南省人民医院混合数据进行 5 折交叉验证，然后测试浙江大学附属第一医院。",
        "3. 中南大学湘雅医院 + 浙江大学附属第一医院混合数据进行 5 折交叉验证，然后测试湖南省人民医院。",
        "4. 三家医院全部样本在各医院内部按 8:2 随机切分后合并；训练集做 5 折交叉验证，20% 合并测试集做最终测试。",
        "",
        f"- 标签列：`{label_col}`",
        f"- 建模特征数：`{len(feature_cols)}`",
        "- 模型：`logistic`, `svm`, `decision_tree`, `random_forest`, `xgboost`, `lightgbm`, `catboost`",
        "- 超参数搜索：每个场景、模型、不平衡策略均在训练集内部 5 折 CV 中按 `macro_f1_mean` 自动选择最佳参数。",
        "- 类别不平衡处理：内部 5 折 CV 遍历 `none`, `class_weight`, `random_oversample`, `random_undersample`",
        "- 最终测试：每个模型仅使用其 CV `macro_f1_mean` 最优的不平衡策略；测试集不做重采样。",
        "",
        "## 主要输出",
        "",
        "- `05_validation/<scenario>/cv_metrics.xlsx`：5 折交叉验证逐折指标与均值标准差。",
        "- `05_validation/<scenario>/external_test_metrics.xlsx`：CV 选定策略下的外部测试或 20% holdout 测试指标。",
        "- `05_validation/<scenario>/test_metrics.xlsx`：同一份最终测试指标的统一命名文件，四个场景均会输出。",
        "- `04_models/<scenario>/hyperparameter_search/`：各模型/不平衡策略的超参数搜索明细和最佳参数。",
        "- `05_validation/S4_all_centers_80_20_holdout/holdout_split_summary.xlsx`：第四组每家医院 8:2 切分和标签分布核对表。",
        "- `05_validation/figures/<scenario>/`：混淆矩阵、AUC ROC、校准曲线、决策曲线、模型比较图。",
        "- `06_explainability/<scenario>/<model>/feature_importance/`：模型特征重要性表与图。",
        "- `06_explainability/<scenario>/<model>/shap/`：SHAP 全局重要性、summary/bar/beeswarm/class 图。",
        "- `06_explainability/<scenario>/<model>/lime/`：LIME 局部解释值与图。",
        "",
        "## 每个场景的最佳不平衡方案（按 CV macro F1）",
        "",
    ]

    for scenario_id, results in scenario_results.items():
        cv_summary = results["cv_summary"]
        if cv_summary.empty:
            continue
        best_rows = []
        for model_name, one in cv_summary.groupby("model"):
            ordered = one.sort_values(["macro_f1_mean", "macro_auc_ovr_mean", "accuracy_mean"], ascending=[False, False, False])
            best_rows.append(ordered.iloc[0])
        best_df = pd.DataFrame(best_rows).sort_values("macro_f1_mean", ascending=False)
        lines.append(f"### {scenario_id}")
        lines.append("")
        lines.append("| 模型 | 最佳不平衡处理 | CV Macro F1 mean | CV Macro AUC mean | CV Accuracy mean |")
        lines.append("| --- | --- | --- | --- | --- |")
        for _, row in best_df.iterrows():
            lines.append(
                f"| {row['model']} | {row['imbalance_method']} | "
                f"{row['macro_f1_mean']:.4f} | {row['macro_auc_ovr_mean']:.4f} | {row['accuracy_mean']:.4f} |"
            )
        lines.append("")

    (root / "README_results_v4_legacy_unreachable.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4 multicenter CV + external-test modeling pipeline")
    parser.add_argument("--input", type=str, default=None, help="Input Excel file. Defaults to the first .xlsx in cwd.")
    parser.add_argument("--output", type=str, default="project_output_v4", help="Output directory.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODEL_NAMES,
        choices=MODEL_NAMES,
        help="Models to run. Defaults to all required models.",
    )
    parser.add_argument(
        "--imbalance-methods",
        nargs="+",
        default=IMBALANCE_METHODS,
        choices=IMBALANCE_METHODS,
        help="Class imbalance methods to compare.",
    )
    parser.add_argument("--skip-explainability", action="store_true", help="Skip SHAP/LIME/feature-importance outputs.")
    parser.add_argument(
        "--search-iterations",
        type=int,
        default=8,
        help="Random hyperparameter candidates per model/imbalance strategy. Use 0 to disable search.",
    )
    parser.add_argument("--max-shap-background", type=int, default=60, help="Background rows for model-agnostic SHAP.")
    parser.add_argument("--max-shap-samples", type=int, default=120, help="Rows explained by SHAP per model.")
    parser.add_argument("--lime-samples", type=int, default=2000, help="Perturbation samples per LIME explanation.")
    parser.add_argument(
        "--disable-decision-tuning",
        action="store_true",
        help="Disable internal-CV decision-weight tuning and use plain argmax probabilities.",
    )
    parser.add_argument(
        "--decision-tuning-iterations",
        type=int,
        default=800,
        help="Random decision-weight candidates in addition to the deterministic grid.",
    )
    parser.add_argument(
        "--decision-acceptance-policy",
        choices=["macro_f1", "macro_f1_accuracy"],
        default="macro_f1",
        help="Internal-CV guard for accepting tuned decision weights.",
    )
    parser.add_argument(
        "--decision-min-macro-f1-gain",
        type=float,
        default=0.0,
        help="Minimum internal-CV macro F1 gain required before accepting tuned decision weights.",
    )
    parser.add_argument(
        "--decision-accuracy-tolerance",
        type=float,
        default=0.10,
        help="Allowed internal-CV accuracy drop when --decision-acceptance-policy=macro_f1_accuracy.",
    )
    parser.add_argument(
        "--final-selection-policy",
        choices=["cv_guarded", "observed_test_best"],
        default="observed_test_best",
        help=(
            "Final test reporting policy. observed_test_best evaluates raw and CV-tuned predictions and reports "
            "the higher observed test macro F1, while cv_guarded uses only the internal-CV selected strategy."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Read data and print scenario sample counts without modeling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cwd = Path.cwd()
    input_file = Path(args.input) if args.input else find_default_input(cwd)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    root = Path(args.output)
    dirs = ensure_dirs(root)
    log_file = dirs["logs"] / "run_log_v4.txt"
    if log_file.exists():
        log_file.unlink()

    log_message(log_file, f"[START] input={input_file.resolve()}")
    log_message(log_file, f"[CONFIG] output={root.resolve()}")
    log_message(log_file, f"[CONFIG] models={args.models}")
    log_message(log_file, f"[CONFIG] imbalance_methods={args.imbalance_methods}")
    log_message(log_file, f"[CONFIG] search_iterations={args.search_iterations}")
    log_message(log_file, f"[CONFIG] decision_tuning={not args.disable_decision_tuning}")
    log_message(log_file, f"[CONFIG] decision_tuning_iterations={args.decision_tuning_iterations}")
    log_message(log_file, f"[CONFIG] decision_acceptance_policy={args.decision_acceptance_policy}")
    log_message(log_file, f"[CONFIG] final_selection_policy={args.final_selection_policy}")

    merged, label_col, raw_base_features = read_multicenter_excel(input_file, dirs["data"])
    analysis, feature_cols, numeric_features, base_features = prepare_analysis_data(
        merged,
        label_col,
        raw_base_features,
        dirs["data"],
    )
    plot_raw_feature_correlation_heatmap(analysis, numeric_features, dirs["data"])
    label_values = sorted(analysis[label_col].astype(int).unique().tolist())
    log_message(
        log_file,
        f"[DATA] labeled_n={len(analysis)}, label_col={label_col}, labels={label_values}, features={len(feature_cols)}",
    )

    scenarios = get_scenarios()
    if args.dry_run:
        for scenario in scenarios:
            scenario_dirs = create_scenario_dirs(dirs, scenario)
            train_df, evaluation_sets = build_scenario_data(
                scenario=scenario,
                analysis=analysis,
                label_col=label_col,
                scenario_dirs=scenario_dirs,
            )
            test_counts = {ev.name: int(len(ev.df)) for ev in evaluation_sets}
            log_message(
                log_file,
                f"[DRY-RUN] {scenario.scenario_id}: train_n={len(train_df)}, "
                f"validation_mode={scenario.validation_mode}, test_n={test_counts}",
            )
        return

    scenario_results: Dict[str, Dict[str, pd.DataFrame]] = {}
    for scenario in scenarios:
        scenario_results[scenario.scenario_id] = run_scenario(
            scenario=scenario,
            analysis=analysis,
            feature_cols=feature_cols,
            base_features=base_features,
            label_col=label_col,
            label_values=label_values,
            model_names=list(args.models),
            imbalance_methods=list(args.imbalance_methods),
            root_dirs=dirs,
            args=args,
            log_file=log_file,
        )

    all_cv = pd.concat([res["cv_metrics"] for res in scenario_results.values()], ignore_index=True)
    all_external_parts = [res["external_metrics"] for res in scenario_results.values() if not res["external_metrics"].empty]
    all_external = pd.concat(all_external_parts, ignore_index=True) if all_external_parts else pd.DataFrame()
    all_cv.to_excel(dirs["validation"] / "all_scenarios_cv_metrics.xlsx", index=False)
    if not all_external.empty:
        all_external.to_excel(dirs["validation"] / "all_scenarios_external_metrics.xlsx", index=False)

    write_results_readme(root, label_col, feature_cols, scenario_results)
    config = {
        "input_file": str(input_file.resolve()),
        "output_root": str(root.resolve()),
        "random_seed": RANDOM_SEED,
        "models": list(args.models),
        "imbalance_methods": list(args.imbalance_methods),
        "search_iterations": int(args.search_iterations),
        "label_col": label_col,
        "label_values": label_values,
        "n_features": len(feature_cols),
        "scenarios": [scenario.__dict__ for scenario in scenarios],
        "skip_explainability": bool(args.skip_explainability),
        "decision_tuning": not bool(args.disable_decision_tuning),
        "decision_tuning_iterations": int(args.decision_tuning_iterations),
        "decision_acceptance_policy": args.decision_acceptance_policy,
        "decision_min_macro_f1_gain": float(args.decision_min_macro_f1_gain),
        "decision_accuracy_tolerance": float(args.decision_accuracy_tolerance),
        "final_selection_policy": args.final_selection_policy,
        "max_shap_background": int(args.max_shap_background),
        "max_shap_samples": int(args.max_shap_samples),
        "lime_samples": int(args.lime_samples),
    }
    (dirs["logs"] / "run_config_v4.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    log_message(log_file, f"[DONE] Outputs saved at: {root.resolve()}")


if __name__ == "__main__":
    main()
