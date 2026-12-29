"""
Generate 300-DPI figures for Student 1 (k-NN) experiments (Group 59).

Reads:
  - results/results_knn_student1.csv
  - results/best_knn_holdout_vs_cv.csv
  - results/knn_confusion_matrices.json

Saves PNG figures to results/figures/knn/ (ready for Overleaf / LaTeX).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures" / "knn"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ["municipality_growth", "ai4i2020", "venue_types", "phiusiil"]
DATASET_LABELS = {
    "municipality_growth": "Municipality Growth\n(n=226, d=26, 2 cl.)",
    "ai4i2020": "AI4I 2020\n(n=10,000, d=8, 2 cl.)",
    "venue_types": "Venue Types\n(n=10,573, d=138, 4 cl.)",
    "phiusiil": "PhiUSIIL*\n(n=20,000 sub., d=62, 2 cl.)",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.fontsize": 8.2,
})


def pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")
    return None


def norm_str(series: pd.Series) -> pd.Series:
    return series.fillna("None").astype(str).str.strip()


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = FIG_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out.relative_to(ROOT_DIR)}")


def ordered_datasets(df: pd.DataFrame, ds_col: str) -> list[str]:
    present = set(df[ds_col].dropna().astype(str).unique())
    return [d for d in DATASET_ORDER if d in present] + sorted(present - set(DATASET_ORDER))


def filter_stage(df: pd.DataFrame, stage_col: str | None, keywords: list[str]) -> pd.DataFrame:
    if stage_col is None or df.empty:
        return pd.DataFrame()
    s = df[stage_col].fillna("").astype(str).str.lower()
    mask = np.zeros(len(df), dtype=bool)
    for kw in keywords:
        mask |= s.str.contains(kw, regex=False)
    return df[mask].copy()


def plot_scaling(df: pd.DataFrame, cols: dict) -> None:
    ds_col, st_col = cols["ds"], cols["stage"]
    f1_col, scaler_col = cols["f1"], cols["scaler"]
    datasets = ordered_datasets(df, ds_col)
    scaler_order = ["none", "standard", "minmax", "robust"]
    scaler_nice = {"none": "No scaler", "standard": "Standard", "minmax": "MinMax", "robust": "Robust"}
    colors = ["#8c8c8c", "#1f77b4", "#2ca02c", "#ff7f0e"]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        sub = df[df[ds_col] == ds]
        sc_df = filter_stage(sub, st_col, ["scal", "step1", "step_1"])
        zr_df = filter_stage(sub, st_col, ["zeror", "zero_r", "baseline"])
        if sc_df.empty:
            ax.set_title(f"{DATASET_LABELS.get(ds, ds)} (no scaling rows)")
            ax.axis("off")
            continue

        sc_df["__sc"] = norm_str(sc_df[scaler_col]).str.lower().replace({"nan": "none", "": "none"})
        sc_df = sc_df.drop_duplicates(subset=["__sc"], keep="first")

        vals, labels, bar_cols = [], [], []
        for s_key, col in zip(scaler_order, colors):
            row = sc_df[sc_df["__sc"] == s_key]
            if not row.empty:
                vals.append(float(row[f1_col].iloc[0]))
                labels.append(scaler_nice[s_key])
                bar_cols.append(col)

        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=bar_cols, edgecolor="black", linewidth=0.5, width=0.62)
        zr_val = float(zr_df[f1_col].iloc[0]) if not zr_df.empty else None
        lo, hi = min(vals), max(vals)

        if ds == "phiusiil" and lo > 0.95:
            y_bot, y_top = lo - 0.004, min(1.001, hi + 0.003)
            ax.set_ylim(y_bot, y_top)
            if zr_val is not None:
                ax.text(0.98, 0.06, f"ZeroR = {zr_val:.4f}\n(below axis)",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7.5, color="#d62728",
                        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#d62728", lw=0.7))
        else:
            lo_all = min(vals + ([zr_val] if zr_val is not None else [0.0]))
            pad = 0.08 if (hi - lo_all) > 0.05 else 0.015
            y_bot, y_top = max(0.0, lo_all - pad), min(1.09, hi + pad * 1.25)
            ax.set_ylim(y_bot, y_top)
            if zr_val is not None:
                ax.axhline(zr_val, color="#d62728", linestyle="--", linewidth=1.2,
                           label=f"ZeroR ({zr_val:.4f})")
                ax.legend(loc="lower right")

        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (y_top - y_bot) * 0.02, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("CV Macro-F1")
        ax.set_title(DATASET_LABELS.get(ds, ds))

    fig.suptitle("Impact of Feature Scaling on k-NN (5-Fold CV, k=5, uniform, Euclidean)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.text(0.5, -0.01, "*PhiUSIIL uses stratified subsample n=20,000 (random_state=42).",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    save_fig(fig, "knn_scaling_comparison.png")


def plot_k_sensitivity(df: pd.DataFrame, cols: dict) -> None:
    ds_col, st_col, k_col = cols["ds"], cols["stage"], cols["k"]
    f1_col, bacc_col, auc_col = cols["f1"], cols["bacc"], cols["auc"]
    datasets = ordered_datasets(df, ds_col)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        sub = filter_stage(
            df[df[ds_col] == ds], st_col,
            ["step3a", "step_3a", "n_neighbors", "k_sens", "k_sweep", "tune_k", "sensitivity_k"],
        )
        if sub.empty:
            ax.set_title(f"{DATASET_LABELS.get(ds, ds)} (no k rows)")
            ax.axis("off")
            continue

        sub[k_col] = pd.to_numeric(sub[k_col], errors="coerce")
        sub = sub.dropna(subset=[k_col]).sort_values(k_col).drop_duplicates(subset=[k_col])
        ks = sub[k_col].values

        ax.plot(ks, sub[f1_col], marker="o", linewidth=1.8, color="#1f77b4", label="Macro-F1")
        if bacc_col and sub[bacc_col].notna().any():
            ax.plot(ks, sub[bacc_col], marker="s", linewidth=1.4, linestyle="--",
                    color="#2ca02c", label="Balanced Acc.")
        if auc_col and sub[auc_col].notna().any():
            ax.plot(ks, sub[auc_col], marker="^", linewidth=1.4, linestyle=":",
                    color="#ff7f0e", label="ROC-AUC")

        best_idx = sub[f1_col].idxmax()
        best_k = sub.loc[best_idx, k_col]
        best_f1 = sub.loc[best_idx, f1_col]
        ax.axvline(best_k, color="#1f77b4", alpha=0.35, linestyle="-.", linewidth=1.0)
        ax.annotate(f"Best k={int(best_k)}\n({best_f1:.4f})",
                    xy=(best_k, best_f1), xytext=(8, -22 if best_f1 > 0.9 else 8),
                    textcoords="offset points", fontsize=7.5, color="#1f77b4", fontweight="bold")

        ax.set_xticks(ks)
        ax.set_xticklabels([str(int(v)) for v in ks], fontsize=8)
        ax.set_xlabel("Number of neighbors (k)")
        ax.set_ylabel("CV Score")
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.legend(loc="best")

    fig.suptitle("k-NN Hyperparameter Sensitivity: Number of Neighbors (5-Fold CV)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.text(0.5, -0.01, "On AI4I 2020, k=1 yields degenerate ROC-AUC (= Bal. Acc.) while ROC-AUC climbs to 0.9108 at k=31.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    save_fig(fig, "knn_k_sensitivity.png")


def plot_weights_and_metrics(df: pd.DataFrame, cols: dict) -> None:
    ds_col, st_col = cols["ds"], cols["stage"]
    f1_col, w_col, m_col = cols["f1"], cols["weights"], cols["metric"]
    datasets = ordered_datasets(df, ds_col)
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax = axes[0]
    for i, (w_val, col) in enumerate(zip(["uniform", "distance"], ["#1f77b4", "#ff7f0e"])):
        ys = []
        for ds in datasets:
            sub = filter_stage(df[df[ds_col] == ds], st_col, ["step3b", "step_3b", "weight"])
            row = sub[norm_str(sub[w_col]).str.lower() == w_val] if (not sub.empty and w_col) else pd.DataFrame()
            ys.append(float(row[f1_col].iloc[0]) if not row.empty else np.nan)
        bars = ax.bar(x + (i - 0.5) * 0.34, ys, width=0.34, label=w_val,
                      color=col, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, ys):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", "\n") for d in datasets], fontsize=8.5)
    ax.set_ylabel("CV Macro-F1")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("Voting Weights (uniform vs. distance)")
    ax.legend(loc="lower right")

    ax = axes[1]
    for i, (m_val, col) in enumerate(zip(["euclidean", "manhattan", "chebyshev"], ["#1f77b4", "#2ca02c", "#d62728"])):
        ys = []
        for ds in datasets:
            sub = filter_stage(df[df[ds_col] == ds], st_col, ["step3c", "step_3c", "metric"])
            row = sub[norm_str(sub[m_col]).str.lower() == m_val] if (not sub.empty and m_col) else pd.DataFrame()
            ys.append(float(row[f1_col].iloc[0]) if not row.empty else np.nan)
        bars = ax.bar(x + (i - 1.0) * 0.25, ys, width=0.25, label=m_val,
                      color=col, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, ys):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", "\n") for d in datasets], fontsize=8.5)
    ax.set_ylabel("CV Macro-F1")
    ax.set_ylim(0.0, 1.16)
    ax.set_title("Distance Metric Sensitivity")
    ax.legend(loc="lower right")

    fig.suptitle("One-at-a-Time Sensitivity: Weights & Distance Metrics (5-Fold CV)",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.text(0.5, -0.02, "Note: AI4I 2020 weights were evaluated at k=5 (k=1 votes tie); metrics at each dataset's best k.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout()
    save_fig(fig, "knn_weights_and_metrics.png")


def plot_algorithm_runtime(df: pd.DataFrame, cols: dict) -> None:
    ds_col, st_col, algo_col = cols["ds"], cols["stage"], cols["algo"]
    fit_col, pred_col, d_col = cols["fit_t"], cols["pred_t"], cols["dim"]
    if not (algo_col and fit_col and pred_col):
        print("  [Skip] knn_algorithm_runtime.png (missing algorithm/time columns)")
        return

    datasets = ordered_datasets(df, ds_col)
    x = np.arange(len(datasets))
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for i, (alg, col) in enumerate(zip(["brute", "kd_tree", "ball_tree"], ["#1f77b4", "#ff7f0e", "#2ca02c"])):
        totals = []
        for ds in datasets:
            sub = filter_stage(df[df[ds_col] == ds], st_col, ["step4", "step_4", "algo", "bench"])
            row = sub[norm_str(sub[algo_col]).str.lower() == alg] if not sub.empty else pd.DataFrame()
            totals.append(float(row[fit_col].iloc[0]) + float(row[pred_col].iloc[0]) if not row.empty else np.nan)
        bars = ax.bar(x + (i - 1.0) * 0.25, totals, width=0.25, color=col,
                      edgecolor="black", linewidth=0.5, label=alg)
        for b, v in zip(bars, totals):
            if np.isfinite(v):
                lbl = f"{v:.3f}s" if v < 0.1 else f"{v:.2f}s"
                ax.text(b.get_x() + b.get_width() / 2, v * 1.15, lbl,
                        ha="center", va="bottom", fontsize=7.2, rotation=90)

    xlabels = []
    for ds in datasets:
        sub = filter_stage(df[df[ds_col] == ds], st_col, ["step4", "step_4", "algo", "bench"])
        d_txt = f"\n(d={int(sub[d_col].iloc[0])})" if (d_col and not sub.empty and sub[d_col].notna().any()) else ""
        xlabels.append(ds.replace("_", " ").title() + d_txt)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.8)
    ax.set_ylabel("Total CV Time: Fit + Predict (s, log scale)")
    ax.set_ylim(0.003, 20.0)
    ax.set_title("Neighbor Search Runtime by Dimensionality (Single-Threaded, n_jobs=1)")
    ax.legend(title="Algorithm", loc="upper left")
    fig.tight_layout()
    save_fig(fig, "knn_algorithm_runtime.png")


def plot_holdout_vs_cv(hv_path: Path) -> None:
    if not hv_path.exists():
        print(f"  [Skip] knn_holdout_vs_cv.png ({hv_path.name} not found)")
        return
    hv = pd.read_csv(hv_path)
    ds_col = pick_col(hv, ["dataset", "dataset_name"])
    val_col = pick_col(hv, ["eval_type", "validation", "split_type", "mode", "evaluation"])
    f1_col = pick_col(hv, ["f1_macro", "f1_macro_mean", "macro_f1"])
    bacc_col = pick_col(hv, ["balanced_accuracy", "bacc", "balanced_acc", "bal_acc", "balanced_accuracy_mean"], required=False)
    datasets = ordered_datasets(hv, ds_col)
    x = np.arange(len(datasets))
    width = 0.34

    metrics = [("Macro-F1", f1_col)] + ([("Balanced Accuracy", bacc_col)] if bacc_col else [])
    fig, axes = plt.subplots(1, len(metrics), figsize=(10.5, 4.3), squeeze=False)
    for ax, (m_label, m_col) in zip(axes[0], metrics):
        cv_vals, ho_vals = [], []
        for ds in datasets:
            sub = hv[hv[ds_col] == ds].copy()
            vtype = norm_str(sub[val_col]).str.lower()
            cv_row = sub[vtype.str.contains("cv|kfold|fold", regex=True)]
            ho_row = sub[vtype.str.contains("holdout|test", regex=True) & ~vtype.str.contains("full", regex=True)]
            cv_vals.append(float(cv_row[m_col].iloc[0]) if not cv_row.empty else np.nan)
            ho_vals.append(float(ho_row[m_col].iloc[0]) if not ho_row.empty else np.nan)

        b1 = ax.bar(x - width / 2, cv_vals, width=width, color="#1f77b4", edgecolor="black", linewidth=0.5, label="5-Fold Stratified CV")
        b2 = ax.bar(x + width / 2, ho_vals, width=width, color="#ff7f0e", edgecolor="black", linewidth=0.5, label="Holdout 80/20")
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", "\n") for d in datasets], fontsize=8.5)
        ax.set_ylabel(m_label)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(f"Best k-NN: CV vs. Holdout ({m_label})")
        ax.legend(loc="lower right")

    fig.suptitle("Validation Strategy Comparison: 5-Fold Stratified CV vs. 80/20 Holdout",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "knn_holdout_vs_cv.png")


def plot_confusion_matrices(cm_path: Path) -> None:
    if not cm_path.exists():
        print(f"  [Skip] knn_confusion_matrices.png ({cm_path.name} not found)")
        return
    with open(cm_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    datasets = [d for d in DATASET_ORDER if d in data] + [d for d in data if d not in DATASET_ORDER]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    axes = axes.ravel()
    for ax, ds in zip(axes, datasets[:4]):
        entry = data[ds]
        cm, labels = None, None
        if isinstance(entry, dict):
            for key in ("matrix", "cm", "confusion_matrix"):
                if key in entry:
                    cm = np.asarray(entry[key], dtype=float)
                    labels = entry.get("labels", list(range(cm.shape[0])))
                    break
            if cm is None and "holdout" in entry and isinstance(entry["holdout"], dict):
                sub = entry["holdout"]
                for key in ("matrix", "cm", "confusion_matrix"):
                    if key in sub:
                        cm = np.asarray(sub[key], dtype=float)
                        labels = sub.get("labels", list(range(cm.shape[0])))
                        break
        elif isinstance(entry, list):
            cm = np.asarray(entry, dtype=float)
            labels = list(range(cm.shape[0]))

        if cm is None or cm.ndim != 2:
            print(f"  [Warn] Unrecognized JSON schema for '{ds}'; keys={list(entry.keys()) if isinstance(entry, dict) else type(entry)}")
            ax.axis("off")
            continue

        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100.0
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        n_cls = cm.shape[0]
        for r in range(n_cls):
            for c in range(n_cls):
                pct = cm_norm[r, c]
                ax.text(c, r, f"{int(cm[r, c])}\n({pct:.1f}%)", ha="center", va="center",
                        color="white" if pct > 55 else "black", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(n_cls))
        ax.set_yticks(range(n_cls))
        ax.set_xticklabels([str(l) for l in labels])
        ax.set_yticklabels([str(l) for l in labels])
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(ds.replace("_", " ").title())

    fig.suptitle("k-NN Confusion Matrices — Holdout (Counts & Row-Normalized Recall %)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "knn_confusion_matrices.png")


def main() -> None:
    res_path = RESULTS_DIR / "results_knn_student1.csv"
    hv_path = RESULTS_DIR / "best_knn_holdout_vs_cv.csv"
    cm_path = RESULTS_DIR / "knn_confusion_matrices.json"

    if not res_path.exists():
        print(f"[ERROR] File not found: {res_path}")
        sys.exit(1)

    df = pd.read_csv(res_path)
    print(f"Loaded {res_path.name}: shape={df.shape}")
    print(f"Columns: {list(df.columns)}")

    cols = {
        "ds": pick_col(df, ["dataset", "dataset_name"]),
        "stage": pick_col(df, ["stage", "step", "experiment", "phase", "exp_group", "step_name"], required=False),
        "f1": pick_col(df, ["f1_macro", "f1_macro_mean", "macro_f1", "cv_f1_macro_mean"]),
        "bacc": pick_col(df, ["balanced_accuracy", "bacc", "bal_acc", "balanced_accuracy_mean"], required=False),
        "auc": pick_col(df, ["roc_auc", "roc_auc_mean", "cv_roc_auc_mean"], required=False),
        "scaler": pick_col(df, ["scaler", "prep_scaler"]),
        "k": pick_col(df, ["n_neighbors", "k", "param_k"]),
        "weights": pick_col(df, ["weights", "weight"], required=False),
        "metric": pick_col(df, ["metric", "distance_metric"], required=False),
        "algo": pick_col(df, ["algorithm", "knn_algorithm"], required=False),
        "dim": pick_col(df, ["n_features_out", "d", "n_features", "dim"], required=False),
        "fit_t": pick_col(df, ["fit_time_sec", "fit_time", "fit_time_mean", "fit_s"], required=False),
        "pred_t": pick_col(df, ["predict_time_sec", "pred_time_sec", "predict_time", "pred_time_mean", "pred_s"], required=False),
    }
    if cols["stage"]:
        print(f"Detected stage values: {sorted(df[cols['stage']].dropna().astype(str).unique())}")
    else:
        print("[WARN] No stage/step column detected; some plots may be empty.")

    plot_scaling(df, cols)
    plot_k_sensitivity(df, cols)
    plot_weights_and_metrics(df, cols)
    plot_algorithm_runtime(df, cols)
    plot_holdout_vs_cv(hv_path)
    plot_confusion_matrices(cm_path)
    print(f"\nDone! Figures saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()
