"""
Step 2: Tabular baselines (XGBoost + Random Forest) on BitcoinHeist.

Two experiment tiers:
TIER 1 (PRIMARY): Models trained on ALL 8 features, evaluated on
held-out BitcoinHeist families (temporal OOD split).
TIER 2 (SECONDARY): Models trained on 4 shared features only,
evaluated on both held-out BitcoinHeist families AND raw Ransomwhere.

Statistical rigor:

- Threshold optimization via PR curve on CV predictions (no test leakage).
- Bootstrap 95% confidence intervals on F1, Precision, Recall.
- McNemar's test for pairwise model comparison.

References:

- Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More Informative
  than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.
- McNemar (1947). Note on the sampling error of the difference between
  correlated proportions or percentages. Psychometrika.
- Efron & Tibshirani (1993). An Introduction to the Bootstrap.

Author: Brent Broeren
Thesis: Generalizing Ransomware Detection (2026)

Usage:
python step2_tabular_baselines.py
--bitcoinheist bitcoinheist.csv
--ransomwhere-json ransomwhere.json
--n-iter 15 --cv-folds 3
"""

import argparse
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*The least populated class.*")

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

ALL_FEATURES = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]
DEPRIVED_FEATURES = ["year", "day", "count", "income"]
SKEWED_FEATURES = ["length", "weight", "count", "looped", "neighbors", "income"]
BENIGN_LABEL = "white"

# ─────────────────────────────────────────────────────────────────────────────
# GPU / cluster detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_gpu() -> bool:
    """Return True if a CUDA-capable GPU is visible to XGBoost."""
    try:
        import xgboost as _xgb
        probe = _xgb.XGBClassifier(device="cuda", n_estimators=1)
        probe.fit(np.zeros((2, 2)), [0, 1])
        return True
    except Exception:
        return False


def get_n_cpu_jobs() -> int:
    """
    Use all CPUs on the cluster node.
    SLURM exposes SLURM_CPUS_PER_TASK; fall back to os.cpu_count().
    Capped at 2 on small machines via the laptop guard in build_rf().
    """
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        return int(slurm_cpus)
    return os.cpu_count() or 1


USE_GPU = detect_gpu()
N_CPU_JOBS = get_n_cpu_jobs()

# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_bitcoinheist(filepath: str) -> pd.DataFrame:
    print(f"Loading {filepath} …")
    df = pd.read_csv(filepath)
    if "address" in df.columns:
        df = df.drop(columns=["address"])
    df["binary_target"] = (df["label"] != BENIGN_LABEL).astype(int)
    print(f"  -> {len(df):,} rows. Class balance: {df['binary_target'].mean():.4%} ransomware.")
    return df


def select_holdout_families(df: pd.DataFrame) -> list:
    """
    Deterministic, rule-based holdout selection for a meaningful OOD evaluation.

    Rule: Hold out (1) all ransomware families with a first-year equal to the
    latest year present in the dataset, plus (2) the three most-populous
    families from the second-latest year, excluding families among the top-3
    largest overall (to preserve the dominant activity patterns in training
    and prevent a single large family from dominating the holdout).

    This rule avoids the degenerate case of an unbalanced temporal holdout
    (where one family dominates 99% of the test set) while retaining a
    temporal flavor and ensuring ≥3 held-out families contain meaningful
    sample sizes for robust per-family statistics.

    Returns a sorted list of family labels to hold out.
    """
    ransomware = df[df["label"] != BENIGN_LABEL]
    fam_stats = ransomware.groupby("label").agg(
        first_year=("year", "min"),
        n=("year", "count"),
    ).reset_index()

    latest_year = fam_stats["first_year"].max()
    second_year = fam_stats[fam_stats["first_year"] < latest_year]["first_year"].max()

    top_overall = set(fam_stats.nlargest(3, "n")["label"].tolist())

    latest_fams = fam_stats[fam_stats["first_year"] == latest_year]["label"].tolist()
    second_year_pool = (
        fam_stats[
            (fam_stats["first_year"] == second_year)
            & (~fam_stats["label"].isin(top_overall))
        ]
        .nlargest(3, "n")["label"]
        .tolist()
    )

    return sorted(latest_fams + second_year_pool)


def family_level_ood_split(df: pd.DataFrame, holdout_fraction: float = 0.25):
    """
    Rule-based family-level OOD split (see select_holdout_families).
    Benign addresses are split randomly, stratified by year, so that both
    train and test contain representative benign activity distributions.
    The holdout_fraction parameter controls the benign split only; the
    ransomware split is fully determined by the family selection rule.
    """
    ransomware = df[df["label"] != BENIGN_LABEL]
    benign = df[df["label"] == BENIGN_LABEL]

    holdout_families = select_holdout_families(df)

    rw_train = ransomware[~ransomware["label"].isin(holdout_families)]
    rw_test = ransomware[ransomware["label"].isin(holdout_families)]

    ben_train, ben_test = train_test_split(
        benign, test_size=holdout_fraction, stratify=benign["year"],
        random_state=RANDOM_SEED,
    )

    train_df = pd.concat([rw_train, ben_train], ignore_index=True)
    test_df = pd.concat([rw_test, ben_test], ignore_index=True)

    print(f"\nFamily-level OOD split (rule-based):")
    print(f"  Held-out families ({len(holdout_families)}): {holdout_families}")
    holdout_sizes = rw_test.groupby("label").size().sort_values(ascending=False)
    print(f"  Holdout family sizes:")
    for fam, n in holdout_sizes.items():
        print(f"    {fam:30s}  n={n}")
    print(f"  Train: {len(train_df):,} ({train_df['binary_target'].mean():.4%} rw)")
    print(f"  Test:  {len(test_df):,} ({test_df['binary_target'].mean():.4%} rw)")
    print(f"  Train benign: {len(ben_train):,} | Test benign: {len(ben_test):,}")
    print(f"  Train rw families: {rw_train['label'].nunique()} | Test rw families: {rw_test['label'].nunique()}")
    return train_df, test_df, holdout_families

# ─────────────────────────────────────────────────────────────────────────────
# Ransomwhere JSON -> aligned CSV (basic features only)
# ─────────────────────────────────────────────────────────────────────────────

def load_or_convert_ransomwhere(json_path: str, csv_path: str) -> pd.DataFrame:
    if Path(csv_path).exists():
        print(f"Loading {csv_path} …")
        return pd.read_csv(csv_path)
    if not Path(json_path).exists():
        return None
    print(f"Converting {json_path} -> {csv_path} …")
    with open(json_path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "result" in data:
        data = data["result"]
    rows = []
    for item in data:
        txs = item.get("transactions", [])
        if not txs:
            continue
        first_time = min(tx["time"] for tx in txs)
        dt = datetime.utcfromtimestamp(first_time)
        total_amount = sum(tx.get("amount", 0) for tx in txs)
        rows.append({
            "address": item.get("address"),
            "year": dt.year,
            "day": dt.timetuple().tm_yday,
            "count": len(txs),
            "income": total_amount,
            "label": item.get("family", "unknown"),
        })
    rw = pd.DataFrame(rows)
    rw.to_csv(csv_path, index=False)
    print(f"  -> {len(rw):,} addresses saved to {csv_path}")
    return rw


# ─────────────────────────────────────────────────────────────────────────────
# Model pipelines
# ─────────────────────────────────────────────────────────────────────────────

def build_preprocessor(features: list) -> ColumnTransformer:
    skewed = [f for f in features if f in SKEWED_FEATURES]
    standard = [f for f in features if f not in SKEWED_FEATURES]
    transformers = []
    if skewed:
        transformers.append(("skewed", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
        ]), skewed))
    if standard:
        transformers.append(("standard", StandardScaler(), standard))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_xgb(features, pos_weight):
    """
    GPU-accelerated XGBoost when CUDA is available (device='cuda'),
    otherwise falls back to CPU histogram method.
    tree_method='hist' is correct for both; device controls the executor.
    """
    xgb_params = dict(
        tree_method="hist",
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
    )
    if USE_GPU:
        xgb_params["device"] = "cuda"
        xgb_params["n_jobs"] = 1       # n_jobs ignored on GPU; avoids warning
        print("  [XGBoost] GPU mode (device=cuda)")
    else:
        xgb_params["n_jobs"] = N_CPU_JOBS
        print(f"  [XGBoost] CPU mode ({N_CPU_JOBS} jobs)")

    return Pipeline([
        ("prep", build_preprocessor(features)),
        ("clf", XGBClassifier(**xgb_params)),
    ])


def build_rf(features):
    """
    RF is CPU-only (scikit-learn has no GPU backend).
    Uses all SLURM-allocated CPUs, or os.cpu_count() on local machines.
    """
    n_jobs = N_CPU_JOBS
    print(f"  [RandomForest] CPU mode ({n_jobs} jobs)")
    return Pipeline([
        ("prep", build_preprocessor(features)),
        ("clf", RandomForestClassifier(
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=RANDOM_SEED,
        )),
    ])


XGB_GRID = {
    "clf__n_estimators": [200, 400, 600],
    "clf__max_depth": [4, 6, 8],
    "clf__learning_rate": [0.03, 0.1, 0.2],
    "clf__subsample": [0.7, 0.85, 1.0],
    "clf__colsample_bytree": [0.7, 0.85, 1.0],
    "clf__min_child_weight": [1, 5, 10],
}

RF_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [10, 20, 30],
    "clf__min_samples_split": [2, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
    "clf__max_features": ["sqrt", "log2"],
}

# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def tune_and_fit(pipeline, grid, X, y, n_iter, cv_folds, name):
    print(f"\n— Tuning {name} ({n_iter} iters, {cv_folds}-fold) —")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        pipeline, grid, n_iter=n_iter, cv=cv, scoring="average_precision",
        n_jobs=1,   # outer loop always 1: inner parallelism handled per model
        verbose=1, random_state=RANDOM_SEED, refit=True,
    )
    search.fit(X, y)
    print(f"  Best CV AP: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")
    return search


# ─────────────────────────────────────────────────────────────────────────────
# Threshold optimization
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(model, X_train, y_train, cv_folds=3):
    """
    Use cross-validated probability predictions on the training set
    to find the threshold that maximizes F1 on the PR curve.
    """
    print("  Finding optimal classification threshold via CV predictions…")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    probs = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_train, probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    print(f"  Optimal threshold: {best_threshold:.4f}")
    print(f"  At this threshold: F1={f1_scores[best_idx]:.4f}, "
          f"Precision={precisions[best_idx]:.4f}, Recall={recalls[best_idx]:.4f}")
    return best_threshold


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence intervals
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(y_true, preds, probs, n_bootstrap=1000, ci=0.95, seed=42):
    """
    Compute bootstrap 95% confidence intervals for F1, Precision, Recall, AP.
    Reference: Efron & Tibshirani (1993).
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    alpha = (1 - ci) / 2

    metrics = {"f1": [], "precision": [], "recall": [], "ap": []}
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        y_b = y_true[idx]
        p_b = preds[idx]
        pr_b = probs[idx]

        if y_b.sum() == 0:
            continue

        metrics["f1"].append(f1_score(y_b, p_b, zero_division=0))
        metrics["precision"].append(precision_score(y_b, p_b, zero_division=0))
        metrics["recall"].append(recall_score(y_b, p_b, zero_division=0))
        metrics["ap"].append(average_precision_score(y_b, pr_b))

    result = {}
    for name, values in metrics.items():
        values = np.array(values)
        result[name] = {
            "mean": float(np.mean(values)),
            "ci_lower": float(np.percentile(values, 100 * alpha)),
            "ci_upper": float(np.percentile(values, 100 * (1 - alpha))),
        }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# McNemar's test
# ─────────────────────────────────────────────────────────────────────────────

def mcnemar_test(y_true, preds_a, preds_b, name_a, name_b):
    """
    McNemar's test comparing two classifiers on the same test set.

    Includes Cohen's g effect size to address the large-N sensitivity
    problem: on datasets with N > 100K, McNemar's chi² will almost always
    be significant, so effect size is needed for practical interpretation.

    References:
      - McNemar (1947). Psychometrika.
      - Cohen (1988). Statistical Power Analysis for the Behavioral Sciences.
    """
    from scipy.stats import chi2 as chi2_dist

    def _run_mcnemar(y, pa, pb, label=""):
        correct_a = (pa == y)
        correct_b = (pb == y)

        b = int(np.sum(correct_a & ~correct_b))
        c = int(np.sum(~correct_a & correct_b))

        if b + c == 0:
            chi2, p_value, cohens_g = 0.0, 1.0, 0.0
        else:
            chi2 = (abs(b - c) - 1) ** 2 / (b + c)
            p_value = float(1 - chi2_dist.cdf(chi2, df=1))
            cohens_g = abs(b / (b + c) - 0.5)

        prefix = f"    [{label}] " if label else "    "
        print(f"{prefix}{name_a} correct, {name_b} wrong: {b:,}")
        print(f"{prefix}{name_a} wrong, {name_b} correct: {c:,}")
        print(f"{prefix}Chi² = {chi2:.4f}, p = {p_value:.6f}, Cohen's g = {cohens_g:.4f}")
        if cohens_g < 0.05:
            print(f"{prefix}-> Negligible effect size")
        elif cohens_g < 0.15:
            print(f"{prefix}-> Small effect size")
        elif cohens_g < 0.25:
            print(f"{prefix}-> Medium effect size")
        else:
            print(f"{prefix}-> Large effect size")

        return {
            "b_a_right_b_wrong": b, "c_a_wrong_b_right": c,
            "chi2": float(chi2), "p_value": p_value, "cohens_g": float(cohens_g),
        }

    print(f"\n  McNemar's test: {name_a} vs {name_b}")
    print(f"  On full test set (n={len(y_true):,}):")
    full_result = _run_mcnemar(y_true, preds_a, preds_b, "all")

    rw_mask = (y_true == 1)
    if rw_mask.sum() > 0:
        print(f"  On ransomware only (n={int(rw_mask.sum()):,}):")
        rw_result = _run_mcnemar(
            y_true[rw_mask], preds_a[rw_mask], preds_b[rw_mask], "ransomware"
        )
    else:
        rw_result = None

    return {
        "comparison": f"{name_a} vs {name_b}",
        "full_test": full_result,
        "ransomware_only": rw_result,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, X, y, df, name, threshold=0.5, n_bootstrap=1000):
    print(f"\n{'='*60}")
    print(f"  {name} (threshold={threshold:.4f})")
    print(f"{'='*60}")
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    y_np = np.array(y)

    print(classification_report(y_np, preds, target_names=["Benign", "Ransomware"], digits=4))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    cm = confusion_matrix(y_np, preds)
    print(cm)

    df_eval = df.copy()
    df_eval["pred"] = preds
    rw_only = df_eval[df_eval["label"] != BENIGN_LABEL]
    if len(rw_only) > 0:
        fam_recall = rw_only.groupby("label").apply(
            lambda g: g["pred"].mean()
        ).sort_values(ascending=False)
        print(f"\nPer-family recall ({len(fam_recall)} families):")
        for fam, rec in fam_recall.items():
            n = (df["label"] == fam).sum()
            print(f"  {fam:30s}  recall={rec:.4f}  (n={n})")
    else:
        fam_recall = pd.Series(dtype=float)

    p, r, f1, _ = precision_recall_fscore_support(y_np, preds, average="binary")
    ap = average_precision_score(y_np, probs)

    print(f"\n  Bootstrap 95% CIs ({n_bootstrap} iterations):")
    ci = bootstrap_ci(y_np, preds, probs, n_bootstrap=n_bootstrap)
    for metric_name, vals in ci.items():
        print(f"    {metric_name:>10s}: {vals['mean']:.4f}  [{vals['ci_lower']:.4f}, {vals['ci_upper']:.4f}]")

    return {
        "name": name, "threshold": float(threshold),
        "precision": float(p), "recall": float(r),
        "f1": float(f1), "average_precision": float(ap),
        "confusion_matrix": cm.tolist(),
        "bootstrap_ci": ci,
        "per_family_recall": {k: float(v) for k, v in fam_recall.to_dict().items()},
        "_preds": preds, "_probs": probs,
    }


def evaluate_positive_only(model, X, df, name, threshold=0.5):
    """For Ransomwhere: all rows are ransomware, so we report Recall only."""
    print(f"\n{'='*60}")
    print(f"  {name} (threshold={threshold:.4f}, positive-only)")
    print(f"{'='*60}")
    y = np.ones(len(X), dtype=int)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    rec = recall_score(y, preds)

    print(f"Total addresses:  {len(X):,}")
    print(f"Detected (TP):    {int(preds.sum()):,}")
    print(f"Missed (FN):      {int(len(X) - preds.sum()):,}")
    print(f"Recall:           {rec:.4f}")
    print(f"Mean P(ransomware): {probs.mean():.4f}")

    df_eval = df.copy()
    df_eval["pred"] = preds
    fam_recall = df_eval.groupby("label").apply(
        lambda g: g["pred"].mean()
    ).sort_values(ascending=False)
    print(f"\nPer-family recall (top 20 of {len(fam_recall)}):")
    for fam, r in fam_recall.head(20).items():
        n = (df["label"] == fam).sum()
        print(f"  {fam:30s}  recall={r:.4f}  (n={n})")

    ci = bootstrap_ci(y, preds, probs, n_bootstrap=1000)
    print(f"\n  Bootstrap 95% CI on Recall: [{ci['recall']['ci_lower']:.4f}, {ci['recall']['ci_upper']:.4f}]")

    return {
        "name": name, "threshold": float(threshold),
        "recall": float(rec), "n": int(len(X)),
        "mean_prob": float(probs.mean()),
        "bootstrap_ci_recall": ci["recall"],
        "per_family_recall": {k: float(v) for k, v in fam_recall.to_dict().items()},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bitcoinheist", default="bitcoinheist.csv")
    parser.add_argument("--ransomwhere-json", default="ransomwhere.json")
    parser.add_argument("--ransomwhere-csv", default="ransomwhere_aligned.csv")
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--n-iter", type=int, default=15)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--results-out", default="tabular_baseline_results.json")
    args = parser.parse_args()

    # Log environment for reproducibility (rubric 4A)
    import sys, sklearn, xgboost as xgb_lib, scipy
    print("Environment:")
    print(f"  Python:       {sys.version.split()[0]}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print(f"  xgboost:      {xgb_lib.__version__}")
    print(f"  pandas:       {pd.__version__}")
    print(f"  numpy:        {np.__version__}")
    print(f"  scipy:        {scipy.__version__}")
    print(f"  GPU detected: {USE_GPU}")
    print(f"  CPU jobs:     {N_CPU_JOBS}")
    print(f"  RANDOM_SEED:  {RANDOM_SEED}")
    print(f"  args:         {vars(args)}\n")

    df = load_bitcoinheist(args.bitcoinheist)
    train_df, test_df, holdout_fams = family_level_ood_split(df, args.holdout_fraction)

    y_train = train_df["binary_target"]
    y_test = test_df["binary_target"]

    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    print(f"\nscale_pos_weight = {pos_weight:.2f}")

    results = {}

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 1: Full 8-feature models on BitcoinHeist (PRIMARY)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("TIER 1 (PRIMARY): All 8 BitcoinHeist features")
    print("=" * 72)

    X_train_full = train_df[ALL_FEATURES]
    X_test_full = test_df[ALL_FEATURES]

    xgb_full = tune_and_fit(build_xgb(ALL_FEATURES, pos_weight), XGB_GRID,
                             X_train_full, y_train, args.n_iter, args.cv_folds,
                             "XGBoost (full)")
    xgb_full_thresh = find_optimal_threshold(
        xgb_full.best_estimator_, X_train_full, y_train, args.cv_folds)
    results["xgb_full"] = evaluate(
        xgb_full, X_test_full, y_test, test_df,
        "XGBoost (full) -> BitcoinHeist OOD", xgb_full_thresh)

    rf_full = tune_and_fit(build_rf(ALL_FEATURES), RF_GRID,
                            X_train_full, y_train, args.n_iter, args.cv_folds,
                            "Random Forest (full)")
    rf_full_thresh = find_optimal_threshold(
        rf_full.best_estimator_, X_train_full, y_train, args.cv_folds)
    results["rf_full"] = evaluate(
        rf_full, X_test_full, y_test, test_df,
        "Random Forest (full) -> BitcoinHeist OOD", rf_full_thresh)

    mcnemar_full = mcnemar_test(
        np.array(y_test),
        results["xgb_full"]["_preds"], results["rf_full"]["_preds"],
        "XGBoost (full)", "Random Forest (full)")

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 2: Deprived 4-feature models (for Ransomwhere comparison)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("TIER 2 (SECONDARY): Deprived 4-feature models")
    print("=" * 72)

    X_train_dep = train_df[DEPRIVED_FEATURES]
    X_test_dep = test_df[DEPRIVED_FEATURES]

    xgb_dep = tune_and_fit(build_xgb(DEPRIVED_FEATURES, pos_weight), XGB_GRID,
                            X_train_dep, y_train, args.n_iter, args.cv_folds,
                            "XGBoost (deprived)")
    xgb_dep_thresh = find_optimal_threshold(
        xgb_dep.best_estimator_, X_train_dep, y_train, args.cv_folds)
    results["xgb_deprived"] = evaluate(
        xgb_dep, X_test_dep, y_test, test_df,
        "XGBoost (deprived) -> BitcoinHeist OOD", xgb_dep_thresh)

    rf_dep = tune_and_fit(build_rf(DEPRIVED_FEATURES), RF_GRID,
                           X_train_dep, y_train, args.n_iter, args.cv_folds,
                           "Random Forest (deprived)")
    rf_dep_thresh = find_optimal_threshold(
        rf_dep.best_estimator_, X_train_dep, y_train, args.cv_folds)
    results["rf_deprived"] = evaluate(
        rf_dep, X_test_dep, y_test, test_df,
        "Random Forest (deprived) -> BitcoinHeist OOD", rf_dep_thresh)

    mcnemar_dep = mcnemar_test(
        np.array(y_test),
        results["xgb_deprived"]["_preds"], results["rf_deprived"]["_preds"],
        "XGBoost (deprived)", "Random Forest (deprived)")

    mcnemar_ablation = mcnemar_test(
        np.array(y_test),
        results["xgb_full"]["_preds"], results["xgb_deprived"]["_preds"],
        "XGBoost (full)", "XGBoost (deprived)")

    # ══════════════════════════════════════════════════════════════════════════
    # TIER 2 continued: External validation on Ransomwhere
    # ══════════════════════════════════════════════════════════════════════════
    rw_df = load_or_convert_ransomwhere(args.ransomwhere_json, args.ransomwhere_csv)

    if rw_df is not None:
        print("\n" + "=" * 72)
        print("EXTERNAL VALIDATION: Ransomwhere (4 shared features)")
        print("=" * 72)
        if "address" in rw_df.columns:
            rw_df = rw_df.drop(columns=["address"])
        X_rw = rw_df[DEPRIVED_FEATURES]

        results["xgb_ransomwhere"] = evaluate_positive_only(
            xgb_dep, X_rw, rw_df,
            "XGBoost (deprived) -> Ransomwhere", xgb_dep_thresh)
        results["rf_ransomwhere"] = evaluate_positive_only(
            rf_dep, X_rw, rw_df,
            "Random Forest (deprived) -> Ransomwhere", rf_dep_thresh)

        from scipy.stats import mannwhitneyu
        print(f"\n  Probability distribution comparison (XGBoost deprived):")
        benign_probs = xgb_dep.predict_proba(X_test_dep[y_test == 0])[:, 1]
        rw_probs = xgb_dep.predict_proba(X_rw)[:, 1]
        U, p_mw = mannwhitneyu(rw_probs, benign_probs, alternative="greater")
        # Rank-biserial r for mannwhitneyu with alternative='greater':
        # r = 2U/(n1*n2) - 1, range [-1, 1], positive -> rw_probs stochastically larger.
        r_effect = (2 * U) / (len(rw_probs) * len(benign_probs)) - 1
        print(f"    Ransomwhere mean P(rw): {rw_probs.mean():.4f} (median: {np.median(rw_probs):.4f})")
        print(f"    Benign test mean P(rw): {benign_probs.mean():.4f} (median: {np.median(benign_probs):.4f})")
        print(f"    Mann-Whitney U: p = {p_mw:.2e}, rank-biserial r = {r_effect:.4f}")
        if r_effect > 0.3:
            print(f"    -> Ransomwhere addresses receive substantially higher scores than benign")
        elif r_effect > 0.1:
            print(f"    -> Moderate separation between Ransomwhere and benign scores")
        else:
            print(f"    -> Weak separation: model struggles to distinguish Ransomwhere from benign")

        results["prob_distribution_comparison"] = {
            "rw_mean_prob": float(rw_probs.mean()),
            "rw_median_prob": float(np.median(rw_probs)),
            "benign_mean_prob": float(benign_probs.mean()),
            "benign_median_prob": float(np.median(benign_probs)),
            "mannwhitney_p": float(p_mw),
            "rank_biserial_r": float(r_effect),
        }
    else:
        print(f"\nRansomwhere data not found. Skipping external validation.")

    # ══════════════════════════════════════════════════════════════════════════
    # Export row-level predictions for error analysis (rubric 4D)
    # ══════════════════════════════════════════════════════════════════════════
    def _export_predictions(tag, features, X_data, y_true, result_dict, source_df):
        """Save per-row predictions + features to CSV for post-hoc error analysis."""
        out_df = source_df[features + ["label"]].copy()
        out_df["y_true"] = np.array(y_true)
        out_df["y_pred"] = result_dict["_preds"]
        out_df["prob_ransomware"] = result_dict["_probs"]
        out_df["error_type"] = "correct"
        out_df.loc[(out_df["y_true"] == 1) & (out_df["y_pred"] == 0), "error_type"] = "FN"
        out_df.loc[(out_df["y_true"] == 0) & (out_df["y_pred"] == 1), "error_type"] = "FP"
        path = f"predictions_{tag}.csv"
        out_df.to_csv(path, index=False)
        print(f"  Predictions exported: {path} ({len(out_df):,} rows)")

    _export_predictions("xgb_full", ALL_FEATURES, X_test_full, y_test,
                        results["xgb_full"], test_df)
    _export_predictions("rf_full", ALL_FEATURES, X_test_full, y_test,
                        results["rf_full"], test_df)
    _export_predictions("xgb_deprived", DEPRIVED_FEATURES, X_test_dep, y_test,
                        results["xgb_deprived"], test_df)
    _export_predictions("rf_deprived", DEPRIVED_FEATURES, X_test_dep, y_test,
                        results["rf_deprived"], test_df)
    print()

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for k, v in results.items():
        if "f1" in v:
            ci = v.get("bootstrap_ci", {})
            f1_ci = ci.get("f1", {})
            ci_str = (f"  F1 95%CI=[{f1_ci['ci_lower']:.4f}, {f1_ci['ci_upper']:.4f}]"
                      if f1_ci else "")
            print(f"  {v['name']:50s}  F1={v['f1']:.4f}  Recall={v['recall']:.4f}  "
                  f"Prec={v['precision']:.4f}  AP={v['average_precision']:.4f}{ci_str}")
        else:
            ci_r = v.get("bootstrap_ci_recall", {})
            ci_str = (f"  Recall 95%CI=[{ci_r['ci_lower']:.4f}, {ci_r['ci_upper']:.4f}]"
                      if ci_r else "")
            print(f"  {v['name']:50s}  Recall={v['recall']:.4f}  (n={v['n']:,}){ci_str}")

    mcnemar_results = {
        "full_xgb_vs_rf": mcnemar_full,
        "deprived_xgb_vs_rf": mcnemar_dep,
        "ablation_xgb_full_vs_deprived": mcnemar_ablation,
    }

    for k in results:
        for internal_key in ("_preds", "_probs"):
            if internal_key in results[k]:
                del results[k][internal_key]

    output = {"model_results": results, "mcnemar_tests": mcnemar_results}
    with open(args.results_out, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {args.results_out}")
    print("\nNext step: run step3_graphsage.py on GPU4EDU cluster.")


if __name__ == "__main__":
    main()
