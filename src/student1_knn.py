"""
Student 1 - k-Nearest Neighbors (k-NN) Experiments
VU Machine Learning 2026W - Exercise 2 (Group 59)

Uses src/shared_utils.py (v2) to ensure zero data leakage, identical splits,
consistent metrics, and reproducible results across all 4 datasets:
  1. municipality_growth (Kaggle Small - odd group)
  2. ai4i2020            (Ex0 - imbalanced binary)
  3. venue_types         (Kaggle Large - odd group, multiclass)
  4. phiusiil            (Ex0 - large binary; stratified 20k tuning subsample)

Usage examples:
  python src/student1_knn.py --datasets municipality_growth
  python src/student1_knn.py
  python src/student1_knn.py --full-phiusiil --make-kaggle --n-jobs -1
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# Ensure src/ is importable regardless of current working directory
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import shared_utils as su  # noqa: E402

RANDOM_STATE = getattr(su, "RANDOM_STATE", 42)
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATASETS = [
    "municipality_growth",
    "ai4i2020",
    "venue_types",
    "phiusiil",
]

# Dataset-specific defaults grounded in Group 59 EDA:
# - municipality_growth: add_missing_indicator=False avoids doubling 26->52 cols
#   and prevents rare NaN flags (p~2.2%) from producing z^2 ~ 44 in Euclidean distance.
# - venue_types: keep_unknown=True preserves predictive "unknown" signal;
#   opens-at-h / closes-at-h NaNs (~54.5%) are informative so indicator stays True.
DATASET_DEFAULTS: dict[str, dict] = {
    "municipality_growth": {
        "keep_unknown": True,
        "add_missing_indicator": False,
        "log_transform": False,
        "clip_closes_at_h": None,
        "k_values": [1, 3, 5, 7, 11, 15, 21, 31],
        "is_kaggle": True,
        "default_target_col": "class",
    },
    "ai4i2020": {
        "keep_unknown": True,
        "add_missing_indicator": False,
        "log_transform": False,
        "clip_closes_at_h": None,
        "k_values": [1, 3, 5, 7, 11, 15, 21, 31],
        "is_kaggle": False,
        "default_target_col": "Machine failure",
    },
    "venue_types": {
        "keep_unknown": True,
        "add_missing_indicator": True,
        "log_transform": False,
        "clip_closes_at_h": None,
        "k_values": [1, 3, 5, 7, 11, 15, 21, 31],
        "is_kaggle": True,
        "default_target_col": "class",
    },
    "phiusiil": {
        "keep_unknown": True,
        "add_missing_indicator": False,
        "log_transform": False,
        "clip_closes_at_h": None,
        "k_values": [1, 3, 5, 7, 11, 15, 21, 31],
        "is_kaggle": False,
        "default_target_col": "label",
    },
}

SCALERS = [None, "standard", "minmax", "robust"]
WEIGHTS_OPTIONS = ["uniform", "distance"]
METRICS_OPTIONS = ["euclidean", "manhattan", "chebyshev"]
ALGORITHMS_OPTIONS = ["brute", "kd_tree", "ball_tree"]


# ---------------------------------------------------------------------------
# Helpers compatible with shared_utils.py v2 signatures
# ---------------------------------------------------------------------------
def _unpack_dataset(loaded) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Unpack su.load_dataset(..., return_groups=False) cleanly."""
    if isinstance(loaded, tuple) and len(loaded) >= 4:
        X, y, num_cols, cat_cols = loaded[:4]
        return X, y, list(num_cols), list(cat_cols)
    raise ValueError(f"Unexpected return format from load_dataset(): {type(loaded)}")


def _unpack_kaggle_test(loaded) -> tuple[pd.DataFrame, pd.Series, str]:
    """Safely unpack su.load_kaggle_test() regardless of tuple order."""
    if not isinstance(loaded, tuple):
        raise ValueError(f"Unexpected return format from load_kaggle_test(): {type(loaded)}")

    X_test = None
    ids = None
    id_col_name = "ID"

    for item in loaded:
        if isinstance(item, pd.DataFrame) and X_test is None:
            X_test = item
        elif isinstance(item, str):
            id_col_name = item
        elif ids is None:
            ids = item

    if X_test is None or ids is None:
        raise ValueError("Could not extract (X_test, ids) from load_kaggle_test().")
    return X_test, ids, id_col_name


def _maybe_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    max_samples: int | None,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Return a stratified subsample if max_samples is smaller than len(X)."""
    if max_samples is None or len(X) <= max_samples:
        return X, y, False
    X_sub, _, y_sub, _ = train_test_split(
        X, y, train_size=max_samples, stratify=y, random_state=seed
    )
    return X_sub, y_sub, True


def _build_pipeline(
    dataset_name: str,
    num_cols: list[str],
    cat_cols: list[str],
    prep_cfg: dict,
    knn_cfg: dict,
    n_jobs: int = 1,
) -> Pipeline:
    """Build leakage-free Pipeline: preprocessor (from shared_utils) + k-NN."""
    preprocessor = su.build_preprocessor(
        num_cols,
        cat_cols,
        dataset_name=dataset_name,
        scaler=prep_cfg["scaler"],
        add_missing_indicator=prep_cfg["add_missing_indicator"],
        log_transform=prep_cfg["log_transform"],
        keep_unknown=prep_cfg["keep_unknown"],
        sparse_output=False,
    )
    clf = KNeighborsClassifier(
        n_neighbors=knn_cfg["n_neighbors"],
        weights=knn_cfg["weights"],
        metric=knn_cfg["metric"],
        algorithm=knn_cfg["algorithm"],
        n_jobs=n_jobs,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def _safe_predict_with_proba(pipe: Pipeline, X_eval: pd.DataFrame):
    """
    Compute y_pred and y_proba in a single neighbor search pass.
    (KNeighborsClassifier.predict ties match np.argmax over predict_proba.)
    """
    t0 = time.perf_counter()
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X_eval)
        classes = pipe.named_steps["clf"].classes_
        y_pred = classes[np.argmax(proba, axis=1)]
    else:
        proba = None
        classes = None
        y_pred = pipe.predict(X_eval)
    predict_time = time.perf_counter() - t0
    return y_pred, proba, classes, predict_time


def _get_n_features_out(pipe: Pipeline) -> int:
    try:
        return int(len(pipe.named_steps["prep"].get_feature_names_out()))
    except Exception:
        return -1


def _make_base_row(
    experiment_group: str,
    dataset_name: str,
    classifier: str,
    validation: str,
    n_samples_used: int,
    is_subsampled: bool,
    prep_cfg: dict,
    knn_cfg: dict,
    n_jobs: int,
    param_varied: str = "",
    param_value: str = "",
) -> dict:
    return {
        "experiment_group": experiment_group,
        "dataset": dataset_name,
        "classifier": classifier,
        "validation": validation,
        "n_samples_used": int(n_samples_used),
        "is_subsampled": bool(is_subsampled),
        "n_features_out": -1,
        "param_varied": param_varied,
        "param_value": param_value,
        "scaler": "none" if prep_cfg["scaler"] is None else str(prep_cfg["scaler"]),
        "add_missing_indicator": bool(prep_cfg["add_missing_indicator"]),
        "log_transform": bool(prep_cfg["log_transform"]),
        "keep_unknown": bool(prep_cfg["keep_unknown"]),
        "clip_closes_at_h": (
            "none" if prep_cfg["clip_closes_at_h"] is None else str(prep_cfg["clip_closes_at_h"])
        ),
        "n_neighbors": knn_cfg.get("n_neighbors", np.nan),
        "weights": knn_cfg.get("weights", ""),
        "metric": knn_cfg.get("metric", ""),
        "algorithm": knn_cfg.get("algorithm", ""),
        "n_jobs": int(n_jobs),
    }


def _evaluate_cv(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    prep_cfg: dict,
    knn_cfg: dict,
    experiment_group: str,
    is_subsampled: bool,
    n_splits: int = 5,
    n_jobs: int = 1,
    param_varied: str = "",
    param_value: str = "",
) -> dict:
    """Run Stratified K-Fold CV and aggregate mean/std of all metrics and timings."""
    splitter = su.get_cv_splitter(n_splits=n_splits, grouped=False)
    fold_metrics: list[dict] = []
    fit_times: list[float] = []
    pred_times: list[float] = []
    n_features_list: list[int] = []

    for train_idx, val_idx in splitter.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipe = _build_pipeline(dataset_name, num_cols, cat_cols, prep_cfg, knn_cfg, n_jobs=n_jobs)

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t0)

        y_pred, proba, classes, pred_time = _safe_predict_with_proba(pipe, X_val)
        pred_times.append(pred_time)
        n_features_list.append(_get_n_features_out(pipe))

        metrics = su.compute_metrics(y_val, y_pred, y_proba=proba, classes=classes)
        fold_metrics.append(metrics)

    row = _make_base_row(
        experiment_group=experiment_group,
        dataset_name=dataset_name,
        classifier="k-NN",
        validation=f"stratified_{n_splits}fold_cv",
        n_samples_used=len(X),
        is_subsampled=is_subsampled,
        prep_cfg=prep_cfg,
        knn_cfg=knn_cfg,
        n_jobs=n_jobs,
        param_varied=param_varied,
        param_value=param_value,
    )
    row["n_features_out"] = int(round(np.mean(n_features_list))) if n_features_list else -1

    # Aggregate whatever metric keys su.compute_metrics() returns
    metric_keys = list(fold_metrics[0].keys())
    for k in metric_keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        if np.all(np.isnan(vals)):
            row[f"{k}_mean"] = float("nan")
            row[f"{k}_std"] = float("nan")
        else:
            row[f"{k}_mean"] = float(np.nanmean(vals))
            row[f"{k}_std"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0

    row["fit_time_sec"] = float(np.mean(fit_times))
    row["fit_time_std"] = float(np.std(fit_times, ddof=1)) if len(fit_times) > 1 else 0.0
    row["predict_time_sec"] = float(np.mean(pred_times))
    row["predict_time_std"] = float(np.std(pred_times, ddof=1)) if len(pred_times) > 1 else 0.0
    row["total_time_sec"] = row["fit_time_sec"] + row["predict_time_sec"]
    return row


def _evaluate_holdout(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    prep_cfg: dict,
    knn_cfg: dict,
    experiment_group: str,
    is_subsampled: bool,
    n_jobs: int = 1,
    param_varied: str = "",
    param_value: str = "",
    return_cm: bool = False,
) -> tuple[dict, dict | None]:
    """Run stratified 80/20 Holdout using su.get_holdout_split()."""
    X_tr, X_te, y_tr, y_te = su.get_holdout_split(X, y)
    pipe = _build_pipeline(dataset_name, num_cols, cat_cols, prep_cfg, knn_cfg, n_jobs=n_jobs)

    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - t0

    y_pred, proba, classes, pred_time = _safe_predict_with_proba(pipe, X_te)
    metrics = su.compute_metrics(y_te, y_pred, y_proba=proba, classes=classes)

    row = _make_base_row(
        experiment_group=experiment_group,
        dataset_name=dataset_name,
        classifier="k-NN",
        validation="holdout_80_20",
        n_samples_used=len(X),
        is_subsampled=is_subsampled,
        prep_cfg=prep_cfg,
        knn_cfg=knn_cfg,
        n_jobs=n_jobs,
        param_varied=param_varied,
        param_value=param_value,
    )
    row["n_features_out"] = _get_n_features_out(pipe)

    for k, v in metrics.items():
        row[f"{k}_mean"] = float(v)
        row[f"{k}_std"] = float("nan")

    row["fit_time_sec"] = float(fit_time)
    row["fit_time_std"] = float("nan")
    row["predict_time_sec"] = float(pred_time)
    row["predict_time_std"] = float("nan")
    row["total_time_sec"] = float(fit_time + pred_time)

    cm_payload = None
    if return_cm:
        labels = list(pipe.named_steps["clf"].classes_)
        cm = confusion_matrix(y_te, y_pred, labels=labels)
        cm_payload = {
            "labels": [str(lbl) for lbl in labels],
            "matrix": cm.tolist(),
            "n_test": int(len(y_te)),
            "config": {
                "scaler": row["scaler"],
                "add_missing_indicator": row["add_missing_indicator"],
                "log_transform": row["log_transform"],
                "keep_unknown": row["keep_unknown"],
                "clip_closes_at_h": row["clip_closes_at_h"],
                "n_neighbors": int(knn_cfg["n_neighbors"]),
                "weights": knn_cfg["weights"],
                "metric": knn_cfg["metric"],
                "algorithm": knn_cfg["algorithm"],
                "n_samples_used": int(len(X)),
                "is_subsampled": bool(is_subsampled),
            },
        }
    return row, cm_payload


def _evaluate_dummy_baseline(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    is_subsampled: bool,
    n_splits: int = 5,
) -> dict:
    """ZeroR (majority class) baseline on the exact same CV folds."""
    splitter = su.get_cv_splitter(n_splits=n_splits, grouped=False)
    fold_metrics = []
    fit_times, pred_times = [], []
    for train_idx, val_idx in splitter.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        clf = DummyClassifier(strategy="most_frequent")
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        proba = clf.predict_proba(X_val)
        y_pred = clf.classes_[np.argmax(proba, axis=1)]
        pred_times.append(time.perf_counter() - t1)
        fold_metrics.append(su.compute_metrics(y_val, y_pred, y_proba=proba, classes=clf.classes_))

    row = _make_base_row(
        experiment_group="baseline_dummy",
        dataset_name=dataset_name,
        classifier="Dummy_MostFrequent",
        validation=f"stratified_{n_splits}fold_cv",
        n_samples_used=len(X),
        is_subsampled=is_subsampled,
        prep_cfg={
            "scaler": None,
            "add_missing_indicator": False,
            "log_transform": False,
            "keep_unknown": True,
            "clip_closes_at_h": None,
        },
        knn_cfg={"n_neighbors": np.nan, "weights": "", "metric": "", "algorithm": ""},
        n_jobs=1,
        param_varied="baseline",
        param_value="most_frequent",
    )
    row["n_features_out"] = int(X.shape[1])
    for k in fold_metrics[0].keys():
        vals = np.array([m[k] for m in fold_metrics], dtype=float)
        row[f"{k}_mean"] = float("nan") if np.all(np.isnan(vals)) else float(np.nanmean(vals))
        row[f"{k}_std"] = (
            float("nan")
            if np.all(np.isnan(vals))
            else (float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0)
        )
    row["fit_time_sec"] = float(np.mean(fit_times))
    row["fit_time_std"] = float(np.std(fit_times, ddof=1)) if len(fit_times) > 1 else 0.0
    row["predict_time_sec"] = float(np.mean(pred_times))
    row["predict_time_std"] = float(np.std(pred_times, ddof=1)) if len(pred_times) > 1 else 0.0
    row["total_time_sec"] = row["fit_time_sec"] + row["predict_time_sec"]
    return row


def _selection_key(row: dict) -> tuple[float, float]:
    """Primary: macro F1; tiebreaker: balanced accuracy (handles imbalance fairly)."""
    f1 = row.get("f1_macro_mean", np.nan)
    bacc = row.get("balanced_accuracy_mean", np.nan)
    return (
        -1.0 if np.isnan(f1) else float(f1),
        -1.0 if np.isnan(bacc) else float(bacc),
    )


def _fmt_score(row: dict) -> str:
    return (
        f"acc={row.get('accuracy_mean', np.nan):.4f} | "
        f"bacc={row.get('balanced_accuracy_mean', np.nan):.4f} | "
        f"f1_macro={row.get('f1_macro_mean', np.nan):.4f} | "
        f"roc_auc={row.get('roc_auc_mean', np.nan):.4f} | "
        f"fit={row.get('fit_time_sec', np.nan):.4f}s | "
        f"pred={row.get('predict_time_sec', np.nan):.4f}s"
    )


def _load_for_cfg(dataset_name: str, prep_cfg: dict):
    return _unpack_dataset(
        su.load_dataset(
            dataset_name,
            keep_unknown=prep_cfg["keep_unknown"],
            clip_closes_at_h=prep_cfg["clip_closes_at_h"],
            return_groups=False,
        )
    )


# ---------------------------------------------------------------------------
# Main experiment suite per dataset
# ---------------------------------------------------------------------------
def run_dataset_experiments(
    dataset_name: str,
    n_splits: int = 5,
    phiusiil_sample_size: int = 20_000,
    full_phiusiil: bool = False,
    make_kaggle: bool = False,
    n_jobs: int = 1,
) -> tuple[list[dict], dict, list[dict], dict]:
    print("\n" + "=" * 78)
    print(f"DATASET: {dataset_name}")
    print("=" * 78)

    defaults = DATASET_DEFAULTS[dataset_name]
    all_rows: list[dict] = []

    base_prep = {
        "scaler": "standard",
        "add_missing_indicator": defaults["add_missing_indicator"],
        "log_transform": defaults["log_transform"],
        "keep_unknown": defaults["keep_unknown"],
        "clip_closes_at_h": defaults["clip_closes_at_h"],
    }
    base_knn = {
        "n_neighbors": 5,
        "weights": "uniform",
        "metric": "euclidean",
        "algorithm": "auto",
    }

    # Load default version of dataset
    X_full, y_full, num_cols, cat_cols = _load_for_cfg(dataset_name, base_prep)
    max_samples = phiusiil_sample_size if dataset_name == "phiusiil" else None
    X, y, is_subsampled = _maybe_subsample(X_full, y_full, max_samples, seed=RANDOM_STATE)

    print(
        f"Loaded full shape={X_full.shape} | num={len(num_cols)} | cat={len(cat_cols)} "
        f"| classes={y_full.nunique()} | using={len(X)} rows (subsampled={is_subsampled})"
    )
    if is_subsampled:
        print(
            f"  [Note] PhiUSIIL tuning uses stratified n={len(X)} (random_state={RANDOM_STATE}). "
            "Share this exact rule with Students 2 & 3."
        )

    # 0. ZeroR / Majority-Class baseline (CV)
    dummy_row = _evaluate_dummy_baseline(dataset_name, X, y, is_subsampled, n_splits=n_splits)
    all_rows.append(dummy_row)
    print(f"[0. ZeroR Baseline ] {_fmt_score(dummy_row)}")

    # 1. Scaling comparison (none vs standard vs minmax vs robust), k=5
    print("\n--- Step 1: Scaling comparison (k=5, uniform, euclidean) ---")
    scaling_rows = []
    for sc in SCALERS:
        prep = {**base_prep, "scaler": sc}
        row = _evaluate_cv(
            dataset_name, X, y, num_cols, cat_cols, prep, base_knn,
            experiment_group="scaling",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=n_jobs,
            param_varied="scaler",
            param_value="none" if sc is None else sc,
        )
        all_rows.append(row)
        scaling_rows.append(row)
        print(f"  scaler={str(sc):8s} -> {_fmt_score(row)}")

    best_scaling_row = max(scaling_rows, key=_selection_key)
    best_scaler = None if best_scaling_row["scaler"] == "none" else best_scaling_row["scaler"]
    work_prep = {**base_prep, "scaler": best_scaler}
    print(f"  => Best scaler by CV f1_macro: {best_scaling_row['scaler']}")

    # 2. EDA-driven preprocessing ablations (one change at a time)
    print("\n--- Step 2: EDA-driven preprocessing ablations ---")
    ablation_candidates: list[tuple[str, str, dict, bool]] = []
    # (param_varied, param_value, candidate_prep, needs_reload)

    if dataset_name == "municipality_growth":
        ablation_candidates.append((
            "add_missing_indicator", "False (default)", {**work_prep, "add_missing_indicator": False}, False
        ))
        ablation_candidates.append((
            "add_missing_indicator", "True", {**work_prep, "add_missing_indicator": True}, False
        ))
    elif dataset_name == "venue_types":
        ablation_candidates.append((
            "keep_unknown", "True (default)", {**work_prep, "keep_unknown": True}, False
        ))
        ablation_candidates.append((
            "keep_unknown", "False", {**work_prep, "keep_unknown": False}, True
        ))
        ablation_candidates.append((
            "log_transform", "True", {**work_prep, "log_transform": True}, False
        ))
        ablation_candidates.append((
            "clip_closes_at_h", "24.0", {**work_prep, "clip_closes_at_h": 24.0}, True
        ))
        ablation_candidates.append((
            "add_missing_indicator", "False", {**work_prep, "add_missing_indicator": False}, False
        ))
    elif dataset_name == "phiusiil":
        ablation_candidates.append((
            "log_transform", "False (default)", {**work_prep, "log_transform": False}, False
        ))
        ablation_candidates.append((
            "log_transform", "True", {**work_prep, "log_transform": True}, False
        ))
    else:
        print("  (No dataset-specific missing/unknown/log ablations needed for ai4i2020.)")

    best_prep_row = best_scaling_row
    best_prep = dict(work_prep)

    # Track single-factor winning choices cleanly
    for p_name, p_val, cand_prep, needs_reload in ablation_candidates:
        if needs_reload:
            Xc_full, yc_full, n_c, c_c = _load_for_cfg(dataset_name, cand_prep)
            Xc, yc, _ = _maybe_subsample(Xc_full, yc_full, max_samples, seed=RANDOM_STATE)
        else:
            Xc, yc, n_c, c_c = X, y, num_cols, cat_cols

        row = _evaluate_cv(
            dataset_name, Xc, yc, n_c, c_c, cand_prep, base_knn,
            experiment_group="preprocessing_ablation",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=n_jobs,
            param_varied=p_name,
            param_value=p_val,
        )
        all_rows.append(row)
        print(f"  {p_name}={p_val:15s} (d={row['n_features_out']:3d}) -> {_fmt_score(row)}")

        if _selection_key(row) > _selection_key(best_prep_row):
            best_prep_row = row
            best_prep = dict(cand_prep)

    # Reload active dataset if winning preprocessing changed keep_unknown or clip_closes_at_h
    if (
        best_prep["keep_unknown"] != base_prep["keep_unknown"]
        or best_prep["clip_closes_at_h"] != base_prep["clip_closes_at_h"]
    ):
        X_full, y_full, num_cols, cat_cols = _load_for_cfg(dataset_name, best_prep)
        X, y, is_subsampled = _maybe_subsample(X_full, y_full, max_samples, seed=RANDOM_STATE)

    print(
        f"  => Active prep for tuning: scaler={best_prep['scaler']}, "
        f"missing_ind={best_prep['add_missing_indicator']}, "
        f"log1p={best_prep['log_transform']}, "
        f"keep_unknown={best_prep['keep_unknown']}, "
        f"clip_closes_at_h={best_prep['clip_closes_at_h']}"
    )

    # 3. Hyperparameter tuning (one parameter at a time)
    print("\n--- Step 3a: Sensitivity to n_neighbors (k) ---")
    k_rows = []
    for k in defaults["k_values"]:
        knn_cfg = {**base_knn, "n_neighbors": k}
        row = _evaluate_cv(
            dataset_name, X, y, num_cols, cat_cols, best_prep, knn_cfg,
            experiment_group="tuning_k",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=n_jobs,
            param_varied="n_neighbors",
            param_value=str(k),
        )
        all_rows.append(row)
        k_rows.append(row)
        print(f"  k={k:2d} -> {_fmt_score(row)}")

    best_k_row = max(k_rows, key=_selection_key)
    best_k = int(best_k_row["n_neighbors"])
    print(f"  => Best k by CV f1_macro: {best_k}")

    # Step 3b: weights (if best_k == 1, uniform and distance are mathematically identical,
    # so evaluate at k=5 to make the weighting effect observable and log that clearly).
    weights_k = best_k if best_k > 1 else 5
    if best_k == 1:
        print("\n--- Step 3b: Sensitivity to weights (using k=5 since k=1 gives identical votes) ---")
    else:
        print(f"\n--- Step 3b: Sensitivity to weights (at k={weights_k}) ---")
    w_rows = []
    for w in WEIGHTS_OPTIONS:
        knn_cfg = {**base_knn, "n_neighbors": weights_k, "weights": w}
        row = _evaluate_cv(
            dataset_name, X, y, num_cols, cat_cols, best_prep, knn_cfg,
            experiment_group="tuning_weights",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=n_jobs,
            param_varied="weights",
            param_value=w,
        )
        all_rows.append(row)
        w_rows.append(row)
        print(f"  weights={w:8s} (k={weights_k}) -> {_fmt_score(row)}")

    best_w_row = max(w_rows, key=_selection_key)
    best_weight = "uniform" if best_k == 1 else str(best_w_row["weights"])
    print(f"  => Best weights: {best_w_row['weights']} (active for best config: {best_weight})")

    # Step 3c: distance metric (at best_k, uniform)
    print(f"\n--- Step 3c: Sensitivity to metric (at k={best_k}, weights=uniform) ---")
    m_rows = []
    for metric in METRICS_OPTIONS:
        knn_cfg = {**base_knn, "n_neighbors": best_k, "weights": "uniform", "metric": metric}
        row = _evaluate_cv(
            dataset_name, X, y, num_cols, cat_cols, best_prep, knn_cfg,
            experiment_group="tuning_metric",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=n_jobs,
            param_varied="metric",
            param_value=metric,
        )
        all_rows.append(row)
        m_rows.append(row)
        print(f"  metric={metric:9s} -> {_fmt_score(row)}")

    best_m_row = max(m_rows, key=_selection_key)
    best_metric = str(best_m_row["metric"])
    print(f"  => Best metric: {best_metric}")

    # Step 4: Algorithm runtime benchmark (STRICTLY n_jobs=1 for fair comparison)
    print("\n--- Step 4: Neighbor search algorithm benchmark (n_jobs=1) ---")
    algo_rows = []
    for algo in ALGORITHMS_OPTIONS:
        knn_cfg = {
            "n_neighbors": best_k,
            "weights": best_weight,
            "metric": best_metric,
            "algorithm": algo,
        }
        row = _evaluate_cv(
            dataset_name, X, y, num_cols, cat_cols, best_prep, knn_cfg,
            experiment_group="algorithm_benchmark",
            is_subsampled=is_subsampled,
            n_splits=n_splits,
            n_jobs=1,
            param_varied="algorithm",
            param_value=algo,
        )
        all_rows.append(row)
        algo_rows.append(row)
        print(
            f"  algorithm={algo:9s} | d={row['n_features_out']:3d} | "
            f"fit={row['fit_time_sec']:.5f}s | pred={row['predict_time_sec']:.5f}s | "
            f"total={row['total_time_sec']:.5f}s"
        )

    fastest_algo_row = min(algo_rows, key=lambda r: r["total_time_sec"])
    best_algo = str(fastest_algo_row["algorithm"])
    print(f"  => Fastest algorithm: {best_algo} ({fastest_algo_row['total_time_sec']:.5f}s)")

    # Step 5: Final combined best configuration -> CV vs Holdout (+ confusion matrix)
    best_knn_cfg = {
        "n_neighbors": best_k,
        "weights": best_weight,
        "metric": best_metric,
        "algorithm": best_algo,
    }
    print("\n--- Step 5: Final Best Config (Holdout 80/20 vs Stratified 5-Fold CV) ---")
    best_cv_row = _evaluate_cv(
        dataset_name, X, y, num_cols, cat_cols, best_prep, best_knn_cfg,
        experiment_group="final_best",
        is_subsampled=is_subsampled,
        n_splits=n_splits,
        n_jobs=n_jobs,
        param_varied="final_best",
        param_value=f"k={best_k},w={best_weight},m={best_metric},a={best_algo}",
    )
    best_ho_row, cm_payload = _evaluate_holdout(
        dataset_name, X, y, num_cols, cat_cols, best_prep, best_knn_cfg,
        experiment_group="final_best",
        is_subsampled=is_subsampled,
        n_jobs=n_jobs,
        param_varied="final_best",
        param_value=f"k={best_k},w={best_weight},m={best_metric},a={best_algo}",
        return_cm=True,
    )
    all_rows.extend([best_cv_row, best_ho_row])
    print(f"  CV      -> {_fmt_score(best_cv_row)}")
    print(f"  Holdout -> {_fmt_score(best_ho_row)}")

    # Optional: Full PhiUSIIL holdout run (235,795 rows) for true large-scale runtime
    if dataset_name == "phiusiil" and full_phiusiil:
        print("\n--- Step 6 (optional): Full PhiUSIIL Holdout (all rows, may take minutes) ---")
        full_ho_row, full_cm = _evaluate_holdout(
            dataset_name, X_full, y_full, num_cols, cat_cols, best_prep, best_knn_cfg,
            experiment_group="final_best_full",
            is_subsampled=False,
            n_jobs=n_jobs,
            param_varied="final_best_full",
            param_value=f"k={best_k},w={best_weight},m={best_metric},a={best_algo}",
            return_cm=True,
        )
        all_rows.append(full_ho_row)
        print(f"  Full Holdout ({len(X_full)} rows) -> {_fmt_score(full_ho_row)}")
        cm_payload = full_cm

    # Optional: Kaggle submission (retrain best pipeline on 100% of .lrn.csv)
    if make_kaggle and defaults["is_kaggle"]:
        print(f"\n--- Kaggle submission for {dataset_name} (100% .lrn.csv) ---")
        X_kag_test, ids, id_col_name = _unpack_kaggle_test(
            su.load_kaggle_test(
                dataset_name,
                num_cols=num_cols,
                cat_cols=cat_cols,
                keep_unknown=best_prep["keep_unknown"],
                clip_closes_at_h=best_prep["clip_closes_at_h"],
            )
        )
        pipe_full = _build_pipeline(
            dataset_name, num_cols, cat_cols, best_prep, best_knn_cfg, n_jobs=n_jobs
        )
        t0 = time.perf_counter()
        pipe_full.fit(X_full, y_full)
        fit_t = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_kag_pred = pipe_full.predict(X_kag_test)
        pred_t = time.perf_counter() - t1

        assert len(ids) == len(y_kag_pred), "Submission length mismatch!"
        assert not pd.isna(y_kag_pred).any(), "NaN predictions detected!"

        sub_name = f"knn_{dataset_name}_submission.csv"
        sub_path = su.save_kaggle_submission(
            ids,
            y_kag_pred,
            sub_name,
            id_col_name=id_col_name,
            target_col_name=defaults["default_target_col"],
        )
        print(
            f"  Retrained on {len(X_full)} rows in {fit_t:.3f}s; predicted {len(X_kag_test)} rows "
            f"in {pred_t:.3f}s -> {sub_path}"
        )
        print(f"  Predicted class counts: {pd.Series(y_kag_pred).value_counts().sort_index().to_dict()}")

    return all_rows, best_cv_row, [best_cv_row, best_ho_row], cm_payload


def save_env_metadata(args: argparse.Namespace) -> Path:
    meta = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "cli_args": vars(args),
    }
    out_path = RESULTS_DIR / "knn_env_versions.json"
    out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Student 1 - k-NN experiments for Exercise 2 (Group 59)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DEFAULT_DATASETS,
        default=DEFAULT_DATASETS,
        help="Datasets to run (default: all 4, smallest to largest).",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of Stratified CV folds (default: 5).")
    parser.add_argument(
        "--phiusiil-sample-size",
        type=int,
        default=20_000,
        help="Stratified subsample size for PhiUSIIL tuning sweep (default: 20000).",
    )
    parser.add_argument(
        "--full-phiusiil",
        action="store_true",
        help="Also run final best k-NN Holdout on the full PhiUSIIL dataset (slow).",
    )
    parser.add_argument(
        "--make-kaggle",
        action="store_true",
        help="Retrain best models on 100%% of .lrn.csv and save Kaggle submission CSVs.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Number of CPU threads for k-NN tuning/final eval (algorithm benchmark always uses n_jobs=1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Student 1 (k-NN) Experiment Runner - Group 59")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | Pandas {pd.__version__} | sklearn {sklearn.__version__}")
    print(f"RANDOM_STATE={RANDOM_STATE} | Datasets={args.datasets} | n_splits={args.n_splits} | n_jobs={args.n_jobs}")

    all_rows: list[dict] = []
    best_cv_rows: list[dict] = []
    ho_vs_cv_rows: list[dict] = []
    confusion_matrices: dict[str, dict] = {}

    t_start = time.perf_counter()
    for ds_name in args.datasets:
        ds_rows, ds_best_cv, ds_pair, ds_cm = run_dataset_experiments(
            ds_name,
            n_splits=args.n_splits,
            phiusiil_sample_size=args.phiusiil_sample_size,
            full_phiusiil=args.full_phiusiil,
            make_kaggle=args.make_kaggle,
            n_jobs=args.n_jobs,
        )
        all_rows.extend(ds_rows)
        best_cv_rows.append(ds_best_cv)
        ho_vs_cv_rows.extend(ds_pair)
        if ds_cm is not None:
            confusion_matrices[ds_name] = ds_cm

    # NOTE: shared_utils.save_results expects list[dict] (NOT a pd.DataFrame)
    path_all = su.save_results(all_rows, "results_knn_student1.csv")
    path_best = su.save_results(best_cv_rows, "best_knn_summary.csv")
    path_pair = su.save_results(ho_vs_cv_rows, "best_knn_holdout_vs_cv.csv")

    cm_path = RESULTS_DIR / "knn_confusion_matrices.json"
    cm_path.write_text(json.dumps(confusion_matrices, indent=2), encoding="utf-8")

    env_path = save_env_metadata(args)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 78)
    print(f"DONE in {elapsed:.2f}s")
    print(f"  All experiments : {path_all} ({len(all_rows)} rows)")
    print(f"  Best CV summary : {path_best} ({len(best_cv_rows)} rows)")
    print(f"  Holdout vs CV   : {path_pair} ({len(ho_vs_cv_rows)} rows)")
    print(f"  Confusion mats  : {cm_path}")
    print(f"  Env metadata    : {env_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
