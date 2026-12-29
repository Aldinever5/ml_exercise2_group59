"""Shared data loading, preprocessing, splitting, evaluation, and export utilities
for Exercise 2 (Group 59).

Datasets supported:
    - "phiusiil"             (PhiUSIIL Phishing URL, binary)
    - "ai4i2020"             (AI4I 2020 Predictive Maintenance, binary, imbalanced)
    - "venue_types"          (Kaggle Large, 4-class, has .tes.csv)
    - "municipality_growth"  (Kaggle Small, binary, has .tes.csv)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# 1. Global reproducible settings & per-dataset defaults (Group 59)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
SUBMISSIONS_DIR = RESULTS_DIR / "submissions"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN_MISSING_TOKENS = {"?", "", "na", "n/a", "null", "none", "-"}

# Labeled CSV files used for local Holdout / Cross-Validation experiments
DATASET_PATHS = {
    "phiusiil": DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv",
    "ai4i2020": DATA_DIR / "ai4i2020.csv",
    "venue_types": DATA_DIR / "VenueTypesID.shuf.lrn.csv",
    "municipality_growth": DATA_DIR / "MunicipalityGrowthID.shuf.lrn.csv",
}

# Unlabeled Kaggle test files (used ONLY to generate final submission CSVs)
KAGGLE_TEST_PATHS = {
    "venue_types": DATA_DIR / "VenueTypesID.shuf.tes.csv",
    "municipality_growth": DATA_DIR / "MunicipalityGrowthID.shuf.tes.csv",
}

ALL_DATASETS = ["phiusiil", "ai4i2020", "venue_types", "municipality_growth"]

# Per-dataset OneHotEncoder min_frequency defaults informed by EDA:
# - phiusiil: TLD has 695 unique values; 0.01 keeps dense memory ~112 MB instead of ~1.3 GB
# - venue_types: None preserves rare informative values (e.g., takeaway=="no", n=43)
# - ai4i2020: Type only has 3 values (L, M, H)
# - municipality_growth: no categorical columns
DEFAULT_MIN_FREQUENCY = {
    "phiusiil": 0.01,
    "ai4i2020": None,
    "venue_types": None,
    "municipality_growth": None,
}

# Optional shortcut-feature ablation columns (only dropped when drop_shortcut_cols=True)
DATASET_SHORTCUT_COLS = {
    "phiusiil": ["URLSimilarityIndex"],
}


# ---------------------------------------------------------------------------
# 2. Custom transformer & missing-token cleaning (leak-free)
# ---------------------------------------------------------------------------
class SafeLog1pTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p ONLY to non-negative, non-binary, right-skewed numeric columns.

    Columns to transform are learned strictly inside fit() on training data
    to prevent data leakage.
    """

    def __init__(self, skew_threshold: float = 1.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]

        cols_to_log = []
        for j in range(arr.shape[1]):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if valid.size < 3:
                continue
            if np.unique(valid).size <= 2:
                continue
            if valid.min() < 0:
                continue
            skew_val = pd.Series(valid).skew()
            if np.isfinite(skew_val) and skew_val >= self.skew_threshold:
                cols_to_log.append(j)
        self.log_cols_ = np.array(cols_to_log, dtype=int)
        return self

    def transform(self, X):
        arr = np.array(X, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if self.log_cols_.size > 0:
            sub = arr[:, self.log_cols_]
            # Clip unexpected negative test values to 0 to avoid NaN outputs
            arr[:, self.log_cols_] = np.log1p(
                np.where(np.isnan(sub), np.nan, np.clip(sub, 0.0, None))
            )
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def _resolve_path(dataset_name: str, path_map: dict[str, Path]) -> Path:
    if dataset_name not in path_map:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Choose from {list(path_map.keys())}."
        )
    path = path_map[dataset_name]
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def _find_id_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if col.strip().lower() == "id":
            return col
    return None


def _clean_hidden_missing(df: pd.DataFrame, keep_unknown: bool = True) -> pd.DataFrame:
    """Replace disguised missing tokens with np.nan across non-numeric columns.

    When keep_unknown=True, 'unknown' is preserved (normalized to lowercase) as
    an informative nominal category (crucial for Venue Types).
    """
    df = df.copy()
    tokens = set(HIDDEN_MISSING_TOKENS)
    if not keep_unknown:
        tokens.add("unknown")

    text_cols = df.select_dtypes(
        exclude=["number", "bool", "datetime", "timedelta"]
    ).columns
    for col in text_cols:
        s = df[col]
        is_na = s.isna().to_numpy(dtype=bool, na_value=True)
        stripped = s.astype(object).where(~is_na, "").astype(str).str.strip()
        lower = stripped.str.lower()
        is_hidden = lower.isin(tokens).to_numpy(dtype=bool, na_value=True)
        bad = is_na | is_hidden
        cleaned = stripped.where(lower != "unknown", "unknown")
        df[col] = cleaned.astype(object).where(~bad, np.nan)
    return df


# ---------------------------------------------------------------------------
# 3. Data loading (labeled training sets + unlabeled Kaggle test sets)
# ---------------------------------------------------------------------------
def load_dataset(
    dataset_name: str,
    keep_unknown: bool = True,
    drop_shortcut_cols: bool = False,
    extra_drop_cols: list[str] | None = None,
    clip_closes_at_h: float | None = None,
    return_groups: bool = False,
):
    """Load one of the 4 Group 59 datasets.

    Returns:
        (X, y, num_cols, cat_cols) by default, or
        (X, y, num_cols, cat_cols, groups) when return_groups=True.
    """
    path = _resolve_path(dataset_name, DATASET_PATHS)
    df = pd.read_csv(path)
    groups = None

    if dataset_name == "phiusiil":
        target_col = "label"
        if return_groups and "Domain" in df.columns:
            groups = df["Domain"].astype(str).reset_index(drop=True)
        drop_cols = ["FILENAME", "URL", "Domain", "Title", target_col]
        if drop_shortcut_cols:
            drop_cols.extend(DATASET_SHORTCUT_COLS.get("phiusiil", []))
        if extra_drop_cols:
            drop_cols.extend(extra_drop_cols)
        y = df[target_col].astype(int)
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        # Catch hidden missing strings (e.g., 19 entries in TLD)
        X = _clean_hidden_missing(X, keep_unknown=keep_unknown)
        cat_cols = ["TLD"] if "TLD" in X.columns else []
        num_cols = [c for c in X.columns if c not in cat_cols]

    elif dataset_name == "ai4i2020":
        target_col = "Machine failure"
        # Drop IDs and the 5 failure-mode columns to prevent target leakage
        drop_cols = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", target_col]
        if extra_drop_cols:
            drop_cols.extend(extra_drop_cols)
        y = df[target_col].astype(int)
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        X = _clean_hidden_missing(X, keep_unknown=keep_unknown)
        cat_cols = ["Type"] if "Type" in X.columns else []
        num_cols = [c for c in X.columns if c not in cat_cols]

    elif dataset_name in ("venue_types", "municipality_growth"):
        target_col = "class"
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in {path}.")
        y = df[target_col].copy()
        if pd.api.types.is_numeric_dtype(y) and np.all(np.isfinite(y)) and np.all(y == np.floor(y)):
            y = y.astype(int)

        drop_cols = [c for c in df.columns if c.strip().lower() in ("id", "unnamed: 0")]
        drop_cols.append(target_col)
        if extra_drop_cols:
            drop_cols.extend(extra_drop_cols)
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])
        X = _clean_hidden_missing(X, keep_unknown=keep_unknown)

        # Convert text columns that actually store numeric values
        for col in X.columns:
            if X[col].dtype == "object" or str(X[col].dtype) == "string":
                non_na = X[col].notna().sum()
                if non_na > 0:
                    converted = pd.to_numeric(X[col], errors="coerce")
                    if converted.notna().sum() == non_na:
                        X[col] = converted

        if (
            dataset_name == "venue_types"
            and clip_closes_at_h is not None
            and "closes-at-h" in X.columns
        ):
            X["closes-at-h"] = X["closes-at-h"].clip(upper=clip_closes_at_h)

        cat_cols = X.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns.tolist()
        num_cols = [c for c in X.columns if c not in cat_cols]

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if return_groups:
        return X, y, num_cols, cat_cols, groups
    return X, y, num_cols, cat_cols


def load_kaggle_test(
    dataset_name: str,
    num_cols=None,
    cat_cols=None,
    keep_unknown: bool = True,
    clip_closes_at_h: float | None = None,
):
    """Load an unlabeled Kaggle .tes.csv aligned strictly with the training schema.

    Returns:
        X_test (pd.DataFrame), ids (pd.Series), id_col_name (str)
    """
    if num_cols is None or cat_cols is None:
        _, _, ref_num, ref_cat = load_dataset(dataset_name, keep_unknown=keep_unknown)
        num_cols = ref_num if num_cols is None else num_cols
        cat_cols = ref_cat if cat_cols is None else cat_cols

    path = _resolve_path(dataset_name, KAGGLE_TEST_PATHS)
    df = pd.read_csv(path)

    id_col = _find_id_column(df)
    if id_col is not None:
        ids = df[id_col].reset_index(drop=True)
        id_col_name = id_col
    else:
        ids = pd.Series(range(len(df)), name="ID")
        id_col_name = "ID"

    drop_cols = [c for c in df.columns if c.strip().lower() in ("id", "unnamed: 0", "class")]
    X_test = df.drop(columns=drop_cols)
    X_test = _clean_hidden_missing(X_test, keep_unknown=keep_unknown)

    expected_cols = list(num_cols) + list(cat_cols)
    missing_cols = [c for c in expected_cols if c not in X_test.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in '{path.name}': {missing_cols[:10]}")

    X_test = X_test[expected_cols].copy()
    for col in num_cols:
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")
    if (
        dataset_name == "venue_types"
        and clip_closes_at_h is not None
        and "closes-at-h" in X_test.columns
    ):
        X_test["closes-at-h"] = X_test["closes-at-h"].clip(upper=clip_closes_at_h)
    for col in cat_cols:
        X_test[col] = X_test[col].where(X_test[col].notna(), np.nan).astype(object)

    return X_test, ids, id_col_name


# ---------------------------------------------------------------------------
# 4. Shared splits (identical across all 3 students)
# ---------------------------------------------------------------------------
def get_holdout_split(X: pd.DataFrame, y: pd.Series):
    """Stratified 80/20 holdout split with fixed RANDOM_STATE."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def get_cv_splitter(n_splits: int = N_SPLITS, grouped: bool = False):
    """Return StratifiedKFold (default) or StratifiedGroupKFold (e.g., PhiUSIIL Domain)."""
    if grouped:
        return StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
    return StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# 5. Preprocessing pipeline builder (leak-free, configurable for ablations)
# ---------------------------------------------------------------------------
def build_preprocessor(
    num_cols,
    cat_cols,
    dataset_name: str | None = None,
    scaler: str | None = "standard",
    add_missing_indicator: bool = True,
    log_transform: bool = False,
    skew_threshold: float = 1.0,
    min_frequency: float | int | str | None = "auto",
    drop_if_binary: bool = False,
    cat_impute_strategy: str = "auto",
    keep_unknown: bool = True,
    sparse_output: bool = False,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and categorical features.

    Key switches for experiments:
        - scaler: "standard", "robust", "minmax", or None
        - log_transform: apply SafeLog1pTransformer to non-negative skewed features
        - add_missing_indicator: append binary NaN indicator columns in SimpleImputer
        - min_frequency: "auto" resolves DEFAULT_MIN_FREQUENCY[dataset_name]
        - drop_if_binary: keep False by default (safer with unseen test values);
          True reduces binary OHE columns (e.g., Venue Types 44 -> 39)
        - cat_impute_strategy: "auto" uses constant="unknown" when keep_unknown=True,
          else "most_frequent"
    """
    if min_frequency == "auto":
        resolved_min_freq = DEFAULT_MIN_FREQUENCY.get(dataset_name, None)
    else:
        resolved_min_freq = min_frequency

    num_steps = []
    if log_transform:
        num_steps.append(("log1p", SafeLog1pTransformer(skew_threshold=skew_threshold)))
    num_steps.append(
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_missing_indicator))
    )
    if scaler == "standard":
        num_steps.append(("scaler", StandardScaler(with_mean=not sparse_output)))
    elif scaler == "robust":
        num_steps.append(("scaler", RobustScaler(with_centering=not sparse_output)))
    elif scaler == "minmax":
        if sparse_output:
            raise ValueError("MinMaxScaler does not support sparse_output=True.")
        num_steps.append(("scaler", MinMaxScaler()))
    elif scaler is not None:
        raise ValueError(
            f"Unsupported scaler='{scaler}'. Use 'standard', 'robust', 'minmax', or None."
        )
    num_pipe = Pipeline(steps=num_steps)

    if cat_impute_strategy == "auto":
        if keep_unknown:
            cat_imputer = SimpleImputer(strategy="constant", fill_value="unknown")
        else:
            cat_imputer = SimpleImputer(strategy="most_frequent")
    elif cat_impute_strategy == "constant":
        cat_imputer = SimpleImputer(strategy="constant", fill_value="unknown")
    elif cat_impute_strategy == "most_frequent":
        cat_imputer = SimpleImputer(strategy="most_frequent")
    else:
        raise ValueError(
            f"Unsupported cat_impute_strategy='{cat_impute_strategy}'. "
            "Use 'auto', 'constant', or 'most_frequent'."
        )

    cat_pipe = Pipeline(
        steps=[
            ("imputer", cat_imputer),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=resolved_min_freq,
                    drop="if_binary" if drop_if_binary else None,
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipe, list(num_cols)))
    if cat_cols:
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers=transformers, remainder="drop")


# ---------------------------------------------------------------------------
# 6. Evaluation & export helpers
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    """Compute the standard Group 59 classification metrics."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        cls = np.unique(y_true) if classes is None else np.asarray(classes)
        try:
            if len(cls) == 2:
                pos_label = cls[1]
                scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                y_bin = (y_true == pos_label).astype(int)
                metrics["roc_auc"] = float(roc_auc_score(y_bin, scores))
                metrics["pr_auc"] = float(average_precision_score(y_bin, scores))
            elif len(cls) > 2:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="macro", labels=cls
                    )
                )
        except ValueError:
            pass
    return metrics


def evaluate_holdout(pipeline: Pipeline, X_train, y_train, X_test, y_test) -> dict:
    """Fit pipeline on train, predict on test, and log metrics + runtime."""
    model = clone(pipeline)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - t1

    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
    classes = getattr(model, "classes_", None)
    metrics = compute_metrics(y_test, y_pred, y_proba, classes=classes)
    metrics["fit_time_sec"] = float(fit_time)
    metrics["predict_time_sec"] = float(predict_time)
    return metrics


def evaluate_cv(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splitter=None,
    groups=None,
) -> dict:
    """Run stratified (or grouped) CV and return mean/std for each metric + runtime."""
    if cv_splitter is None:
        cv_splitter = get_cv_splitter(grouped=groups is not None)
    splits = (
        cv_splitter.split(X, y, groups)
        if groups is not None
        else cv_splitter.split(X, y)
    )

    fold_metrics = []
    for train_idx, val_idx in splits:
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

        model = clone(pipeline)
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = model.predict(X_va)
        pred_t = time.perf_counter() - t1

        y_proba = model.predict_proba(X_va) if hasattr(model, "predict_proba") else None
        classes = getattr(model, "classes_", None)
        m = compute_metrics(y_va, y_pred, y_proba, classes=classes)
        m["fit_time_sec"] = float(fit_t)
        m["predict_time_sec"] = float(pred_t)
        fold_metrics.append(m)

    df_folds = pd.DataFrame(fold_metrics)
    summary = {}
    for col in df_folds.columns:
        summary[f"{col}_mean"] = float(df_folds[col].mean())
        summary[f"{col}_std"] = float(df_folds[col].std(ddof=1))
    return summary


def save_results(rows: list[dict], filename: str) -> Path:
    """Save experiment metrics to results/<filename>."""
    out_path = RESULTS_DIR / filename
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {len(rows)} rows to {out_path}")
    return out_path


def save_kaggle_submission(
    ids,
    y_pred,
    filename: str,
    id_col_name: str = "ID",
    target_col_name: str = "class",
) -> Path:
    """Save Kaggle predictions in (ID, class) format under results/submissions/."""
    out_path = SUBMISSIONS_DIR / filename
    submission = pd.DataFrame({
        id_col_name: pd.Series(ids).reset_index(drop=True),
        target_col_name: np.asarray(y_pred),
    })
    submission.to_csv(out_path, index=False)
    print(f"Saved Kaggle submission ({len(submission)} rows) to {out_path}")
    return out_path


if __name__ == "__main__":
    for ds in ALL_DATASETS:
        try:
            X, y, num_c, cat_c = load_dataset(ds)
            print(
                f"[OK] {ds:20s} | train X={X.shape} | "
                f"num={len(num_c):3d} | cat={len(cat_c):2d} | classes={y.nunique()} | "
                f"nans={int(X.isna().sum().sum())}"
            )
            prep = build_preprocessor(
                num_c,
                cat_c,
                dataset_name=ds,
                scaler="standard",
                add_missing_indicator=True,
                log_transform=False,
                min_frequency="auto",
                keep_unknown=True,
            )
            X_prep = prep.fit_transform(X)
            mb = X_prep.nbytes / (1024**2)
            finite_ok = bool(np.all(np.isfinite(X_prep)))
            print(
                f"     -> prep check      | out={X_prep.shape} | "
                f"mem={mb:.1f} MB | finite={finite_ok}"
            )
            if ds in KAGGLE_TEST_PATHS:
                X_tes, ids, id_name = load_kaggle_test(ds, num_c, cat_c)
                X_tes_prep = prep.transform(X_tes)
                print(
                    f"     -> kaggle test     | test X={X_tes.shape} -> {X_tes_prep.shape} | "
                    f"id_col='{id_name}' | ids={len(ids)}"
                )
        except Exception as exc:
            print(f"[SKIP] {ds:18s} | {exc}")
