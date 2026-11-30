"""Helpers for stage 6: feature lists, data split, preprocessing and metrics."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, ID_COL, TARGET

SEED = 42

# One column from each near-duplicate pair found in stage 5 (Spearman > 0.9).
DROP_DUPLICATES = [
    "handset_age_months",          # = CurrentEquipmentDays / 30.4
    "RetentionCalls",              # ~ MadeCallToRetentionTeam
    "syn_charge_avg_kzt",          # = MonthlyRevenue in tenge
    "PercChangeRevenues",          # ~ revenue_change_ratio
    "syn_dropped_last3",           # ~ DroppedCalls
    "syn_care_last3",              # ~ CustomerCareCalls
    "care_calls_per_100_min",      # ~ CustomerCareCalls
    "syn_minutes_last2_vs_base",   # ~ syn_minutes_last_vs_base
    "syn_minutes_slope_rel",       # ~ syn_minutes_last_vs_base
    "overage_share",               # ~ OverageMinutes
    "syn_months_since_late",       # ~ syn_late_payments_6m
    "HandsetModels",               # ~ Handsets
]

RETENTION_COLS = ["MadeCallToRetentionTeam", "RetentionOffersAccepted"]


def feature_columns(mart: pd.DataFrame, synthetic: bool = True, retention: bool = True) -> list[str]:
    cols = [c for c in mart.columns if c not in (ID_COL, TARGET) and c not in DROP_DUPLICATES]
    if not synthetic:
        cols = [c for c in cols if not c.startswith("syn_")]
    if not retention:
        cols = [c for c in cols if c not in RETENTION_COLS]
    return cols


def split(mart: pd.DataFrame, seed: int = SEED):
    """60 / 20 / 20 stratified split: train, valid (tuning, calibration), test (final check only)."""
    train, rest = train_test_split(mart, test_size=0.4, stratify=mart[TARGET], random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logreg_preprocessor(cols: list[str]) -> ColumnTransformer:
    """Median fill + missing flags, signed log for long tails, scaling, one-hot for categories."""
    numeric = [c for c in cols if c not in CATEGORICAL]
    categorical = [c for c in cols if c in CATEGORICAL]
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(_signed_log)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=200)),
    ])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)])


def to_object_categories(X: pd.DataFrame) -> pd.DataFrame:
    """sklearn's imputer wants plain strings, not pandas categories."""
    X = X.copy()
    for c in X.columns.intersection(CATEGORICAL):
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def lift_recall_at(y_true, y_score, top: float = 0.1) -> tuple[float, float]:
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(y_score))
    k = int(np.ceil(top * len(y_true)))
    hits = y_true[order[:k]].sum()
    return (hits / k) / y_true.mean(), hits / y_true.sum()


def evaluate(y_true, y_score) -> dict:
    lift, recall = lift_recall_at(y_true, y_score, 0.1)
    return {
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "lift@10%": lift,
        "recall@10%": recall,
        "brier": brier_score_loss(y_true, y_score),
    }


def bootstrap_ci(y_true, score_a, score_b=None, metric=average_precision_score,
                 n: int = 1000, seed: int = SEED) -> tuple[float, float, float]:
    """95% bootstrap interval for a metric, or for the difference a - b if score_b is given."""
    rng = np.random.default_rng(seed)
    y_true, score_a = np.asarray(y_true), np.asarray(score_a)
    score_b = None if score_b is None else np.asarray(score_b)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        v = metric(y_true[idx], score_a[idx])
        if score_b is not None:
            v -= metric(y_true[idx], score_b[idx])
        values.append(v)
    point = metric(y_true, score_a) - (metric(y_true, score_b) if score_b is not None else 0)
    low, high = np.percentile(values, [2.5, 97.5])
    return point, low, high


def to_catboost(X: pd.DataFrame) -> pd.DataFrame:
    """CatBoost wants categorical columns as strings without NaN."""
    X = X.copy()
    for c in X.columns.intersection(CATEGORICAL):
        X[c] = X[c].astype(object).fillna("missing").astype(str)
    return X
