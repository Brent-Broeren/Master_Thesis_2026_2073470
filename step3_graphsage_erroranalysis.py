"""
Step 3: GraphSAGE on kNN feature-similarity graph for ransomware detection.

This script:
  1. Loads BitcoinHeist, applies the same temporal family split as step 2.
  2. Constructs a kNN feature-similarity graph on the training set.
  3. Trains a GraphSAGE model using mini-batch neighborhood sampling,
     with early stopping on VALIDATION AP (not training loss).
  4. Optimizes classification threshold via PR curve on validation predictions
     (consistent with step 2, no test leakage).
  5. At inference, connects test/external nodes to the training graph via
     directed kNN edges (inductive setup, Hamilton et al., 2017).
  6. Evaluates on held-out BitcoinHeist families and raw Ransomwhere
     (4 shared features: year, day, count, income).
  7. Computes bootstrap 95% CIs on all metrics (consistent with step 2).
  8. Runs sensitivity analysis over k and distance metric (SRQ1).

Designed for GPU4EDU cluster (NVIDIA A40, SLURM).

Key design decisions:
  - Graph construction uses FAISS for scalable kNN search.
  - Test nodes connect to training nodes via directed edges only,
    preventing label leakage (Hamilton et al., 2017).
  - Early stopping on validation AP prevents overfitting.
  - Threshold optimized on validation PR curve (no test leakage).
  - Bootstrap CIs enable fair statistical comparison with step 2 baselines.
  - num_neighbors in NeighborLoader matches graph k for consistency.
  - External validation uses 4 shared features (year, day, count, income)
    to match Ransomwhere feature availability, same as step 2 TIER 2.

References:
  - Hamilton, W.L., Ying, R., & Leskovec, J. (2017). Inductive
    Representation Learning on Large Graphs. NeurIPS.
  - Efron & Tibshirani (1993). An Introduction to the Bootstrap.
  - Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More
    Informative than the ROC Plot When Evaluating Binary Classifiers
    on Imbalanced Datasets.

Author: Brent Broeren
Thesis: Generalizing Ransomware Detection (2026)

Usage:
  python step3_graphsage.py \
    --bitcoinheist bitcoinheist.csv \
    --ransomwhere-json ransomwhere.json \
    --k-values 5 10 15 \
    --distance-metrics cosine euclidean
"""

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Targeted warning filters (matching step 2 — no blanket suppression)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="torch_geometric")

RANDOM_SEED = 42
BENIGN_LABEL = "white"
ALL_FEATURES = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]
DEPRIVED_FEATURES = ["year", "day", "count", "income"]   # shared with Ransomwhere
SKEWED_FEATURES = ["length", "weight", "count", "looped", "neighbors", "income"]


# ─────────────────────────────────────────────────────────────────────────────
# Lazy PyG imports (avoids import errors if PyG not installed at module load)
# ─────────────────────────────────────────────────────────────────────────────
def import_pyg():
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.nn import SAGEConv
    return Data, NeighborLoader, SAGEConv


# ─────────────────────────────────────────────────────────────────────────────
# Data loading — identical split logic to step 2 for fair comparison
# ─────────────────────────────────────────────────────────────────────────────
def select_holdout_families(df: pd.DataFrame) -> list:
    """
    Deterministic, rule-based holdout selection for a meaningful OOD evaluation.
    Identical to step 2 (ensures directly comparable test sets).

    Rule: Hold out (1) all ransomware families with a first-year equal to the
    latest year present in the dataset, plus (2) the three most-populous
    families from the second-latest year, excluding families among the top-3
    largest overall (to preserve the dominant activity patterns in training
    and prevent a single large family from dominating the holdout).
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


def load_and_split(filepath: str, holdout_fraction: float = 0.25, val_fraction: float = 0.15):
    """
    Rule-based family-level OOD split (see select_holdout_families).
    Carves a validation set out of the training data for early stopping and
    threshold optimization. Identical holdout rule to step 2 for fair comparison.
    """
    df = pd.read_csv(filepath)
    if "address" in df.columns:
        df = df.drop(columns=["address"])
    df["binary_target"] = (df["label"] != BENIGN_LABEL).astype(int)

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

    train_df, val_df = train_test_split(
        train_df, test_size=val_fraction,
        stratify=train_df["binary_target"],
        random_state=RANDOM_SEED,
    )

    print(f"Loaded {len(df):,} rows.")
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print(f"Held-out families ({len(holdout_families)}): {holdout_families}")
    holdout_sizes = rw_test.groupby("label").size().sort_values(ascending=False)
    print(f"Holdout family sizes:")
    for fam, n in holdout_sizes.items():
        print(f"  {fam:30s}  n={n}")
    print(f"Train rw balance: {train_df['binary_target'].mean():.4%}")
    print(f"Val rw balance:   {val_df['binary_target'].mean():.4%}")
    print(f"Test rw balance:  {test_df['binary_target'].mean():.4%}")
    return train_df, val_df, test_df, holdout_families


# ─────────────────────────────────────────────────────────────────────────────
# Feature preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_features(train_df, val_df, test_df, features):
    """
    Log1p transform skewed features, then StandardScaler fitted on train only.
    Returns float32 arrays and the fitted scaler (reused for Ransomwhere).
    """
    scaler = StandardScaler()

    def _transform(df):
        X = df[features].values.astype(np.float32)
        for i, f in enumerate(features):
            if f in SKEWED_FEATURES:
                X[:, i] = np.log1p(X[:, i])
        return X

    X_train = scaler.fit_transform(_transform(train_df)).astype(np.float32)
    X_val = scaler.transform(_transform(val_df)).astype(np.float32)
    X_test = scaler.transform(_transform(test_df)).astype(np.float32)
    return X_train, X_val, X_test, scaler


def preprocess_external(rw_df, scaler, features):
    """Apply the training scaler to an external dataset."""
    X = rw_df[features].values.astype(np.float32)
    for i, f in enumerate(features):
        if f in SKEWED_FEATURES:
            X[:, i] = np.log1p(X[:, i])
    return scaler.transform(X).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Ransomwhere loading (raw JSON -> 4 shared features, positive-only)
# ─────────────────────────────────────────────────────────────────────────────
def load_ransomwhere(json_path: str, csv_cache: str = "ransomwhere_aligned.csv"):
    if Path(csv_cache).exists():
        print(f"Loading cached Ransomwhere from {csv_cache}")
        return pd.read_csv(csv_cache)
    if not Path(json_path).exists():
        return None
    print(f"Converting {json_path} -> {csv_cache}")
    with open(json_path) as f:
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
        rows.append({
            "year": dt.year,
            "day": dt.timetuple().tm_yday,
            "count": len(txs),
            "income": sum(tx.get("amount", 0) for tx in txs),
            "label": item.get("family", "unknown"),
        })
    rw = pd.DataFrame(rows)
    rw.to_csv(csv_cache, index=False)
    print(f"  -> {len(rw):,} addresses saved.")
    return rw


# ─────────────────────────────────────────────────────────────────────────────
# Graph diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def compute_edge_homophily(edge_index, y):
    """
    Fraction of edges connecting nodes of the same class.
    High homophily justifies message passing in feature-space kNN graphs.
    Reference: Zhu et al. (2020), Beyond Homophily in GNNs.
    """
    src, dst = edge_index[0], edge_index[1]
    same_class = (y[src] == y[dst]).sum()
    return float(same_class / max(1, edge_index.shape[1]))


# ─────────────────────────────────────────────────────────────────────────────
# kNN graph construction via FAISS
# ─────────────────────────────────────────────────────────────────────────────
def build_knn_graph_faiss(X_train, k, metric="cosine"):
    """
    Build a kNN graph on training features using FAISS.
    Returns edge_index (2, num_edges) as numpy int64.
    Self-loops are removed.
    """
    import faiss

    n, d = X_train.shape
    print(f"Building kNN graph: n={n:,}, d={d}, k={k}, metric={metric}")
    t0 = time.time()

    X = X_train.copy()
    if metric == "cosine":
        faiss.normalize_L2(X)
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)

    index.add(X)
    _, indices = index.search(X, k + 1)  # +1 because self is returned

    edges = []
    for i in range(n):
        neighbors = [j for j in indices[i] if j != i][:k]
        for j in neighbors:
            edges.append((i, j))

    edge_array = np.ascontiguousarray(np.array(edges, dtype=np.int64).T)
    print(f"  -> {edge_array.shape[1]:,} edges in {time.time() - t0:.1f}s")
    return edge_array


def inject_test_nodes(X_train, X_test, k, metric="cosine"):
    """
    Inductive inference: connect each test/external node to its k nearest
    TRAINING nodes via directed edges (train -> test).
    Test nodes receive information from training nodes but cannot influence
    each other or the training graph, preventing label leakage.
    """
    import faiss

    n_train, d = X_train.shape
    n_test = X_test.shape[0]

    X_tr = X_train.copy()
    X_te = X_test.copy()

    if metric == "cosine":
        faiss.normalize_L2(X_tr)
        faiss.normalize_L2(X_te)
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)

    index.add(X_tr)
    _, indices = index.search(X_te, k)

    # Test node IDs are offset by n_train in the combined node list
    test_ids = np.repeat(np.arange(n_test) + n_train, k)
    train_neighbors = indices.flatten()
    edge_index = np.stack([train_neighbors, test_ids], axis=0).astype(np.int64)
    print(f"  -> {edge_index.shape[1]:,} injection edges for {n_test:,} nodes")
    return edge_index


# ─────────────────────────────────────────────────────────────────────────────
# GraphSAGE model
# ─────────────────────────────────────────────────────────────────────────────
class GraphSAGENet(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, num_layers=2, dropout=0.3, aggr="mean"):
        super().__init__()
        _, _, SAGEConv = import_pyg()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
        self.classifier = nn.Linear(hidden_channels, 2)
        self.dropout = dropout

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# Training with validation-based early stopping
# ─────────────────────────────────────────────────────────────────────────────
def train_graphsage(
    X_train, y_train, train_edge_index,
    X_val, y_val, val_edge_index,
    k,
    hidden=128, layers=2, dropout=0.3, aggr="mean",
    lr=0.001, epochs=200, patience=20,
    batch_size=2048, device="cuda",
):
    """
    Trains GraphSAGE with early stopping on VALIDATION average precision.
    num_neighbors in NeighborLoader is set to k (matching graph construction)
    for methodological consistency.
    """
    Data, NeighborLoader, _ = import_pyg()

    # Training graph
    x_tr = torch.tensor(X_train, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.long)
    ei_tr = torch.tensor(train_edge_index, dtype=torch.long).contiguous()
    data_train = Data(x=x_tr, edge_index=ei_tr, y=y_tr)
    data_train.train_mask = torch.ones(len(y_train), dtype=torch.bool)

    # Validation graph: val nodes injected into training graph
    n_train = len(X_train)
    n_val = len(X_val)
    X_combined_val = np.vstack([X_train, X_val])
    combined_ei_val = np.hstack([train_edge_index, val_edge_index])
    x_val_comb = torch.tensor(X_combined_val, dtype=torch.float32)
    ei_val_comb = torch.tensor(combined_ei_val, dtype=torch.long).contiguous()
    y_val_full = np.concatenate([y_train, y_val])
    data_val = Data(x=x_val_comb, edge_index=ei_val_comb,
                    y=torch.tensor(y_val_full, dtype=torch.long))
    val_mask = torch.zeros(n_train + n_val, dtype=torch.bool)
    val_mask[n_train:] = True
    data_val.predict_mask = val_mask

    # Weighted loss for class imbalance
    n_pos = int(y_tr.sum().item())
    n_neg = len(y_train) - n_pos
    # Dampened class weights: sqrt reduces FP rate vs raw ratio
    # Raw ratio ~67:1 causes extreme false-positive bias;
    # sqrt(~67) ≈ 8.2 preserves minority emphasis without overwhelming
    import math
    rw_weight = math.sqrt(n_neg / max(n_pos, 1))
    weight = torch.tensor([1.0, rw_weight], dtype=torch.float32).to(device)

    # num_neighbors matches k from graph construction
    num_neighbors = [k, max(k // 2, 1)]

    loader = NeighborLoader(
        data_train,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=data_train.train_mask,
        shuffle=True,
    )

    val_loader = NeighborLoader(
        data_val,
        num_neighbors=num_neighbors,
        batch_size=batch_size * 2,
        input_nodes=data_val.predict_mask,
        shuffle=False,
    )

    model = GraphSAGENet(
        in_channels=X_train.shape[1],
        hidden_channels=hidden,
        num_layers=layers,
        dropout=dropout,
        aggr=aggr,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weight)

    best_val_ap = -1.0
    patience_counter = 0
    best_state = None

    print(f"\nTraining GraphSAGE: layers={layers}, hidden={hidden}, "
          f"lr={lr}, batch={batch_size}, num_neighbors={num_neighbors}")
    print(f"Device: {device} | Train nodes: {len(y_train):,} | "
          f"Val nodes: {n_val:,} | Edges: {ei_tr.shape[1]:,}")
    print(f"Early stopping on: validation average precision (patience={patience})")

    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        total_loss = 0
        total_nodes = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index)[:batch.batch_size]
            target = batch.y[:batch.batch_size]
            loss = criterion(out, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.batch_size
            total_nodes += batch.batch_size
        avg_loss = total_loss / max(total_nodes, 1)

        # --- Validation AP ---
        val_probs = _predict_probs(model, val_loader, device)
        val_ap = average_precision_score(y_val, val_probs)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | Val AP: {val_ap:.4f}")

        # Early stopping on validation AP (higher is better)
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            patience_counter = 0
            best_state = {k_: v.cpu().clone() for k_, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch} "
                      f"(best val AP: {best_val_ap:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    print(f"  Best validation AP: {best_val_ap:.4f}")
    return model, best_val_ap


@torch.no_grad()
def _predict_probs(model, loader, device):
    """Return softmax probabilities for class 1 for all seed nodes in loader."""
    model.eval()
    all_probs = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index)[:batch.batch_size]
        probs = F.softmax(out, dim=1)[:, 1]
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs)


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, X_all, edge_index, node_mask, device="cuda", batch_size=4096, k=10):
    """
    Predict on specific nodes (identified by node_mask) in the combined graph.
    Returns (preds, probs) at default threshold 0.5;
    caller applies the optimized threshold.
    """
    Data, NeighborLoader, _ = import_pyg()

    x = torch.tensor(X_all, dtype=torch.float32)
    ei = torch.tensor(edge_index, dtype=torch.long).contiguous()
    mask = torch.tensor(node_mask, dtype=torch.bool)

    data = Data(x=x, edge_index=ei)
    data.predict_mask = mask

    num_neighbors = [k, max(k // 2, 1)]
    loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=data.predict_mask,
        shuffle=False,
    )

    model = model.to(device)
    model.eval()
    all_probs = _predict_probs(model, loader, device)
    return all_probs


# ─────────────────────────────────────────────────────────────────────────────
# Threshold optimization (PR curve on validation set, no test leakage)
# ─────────────────────────────────────────────────────────────────────────────
def find_optimal_threshold(val_probs, y_val):
    """
    Find threshold maximizing F1 on the validation PR curve.
    Consistent with step 2 methodology.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1] /
                 (precisions[:-1] + recalls[:-1] + 1e-10))
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    print(f"  Optimal threshold: {best_threshold:.4f} "
          f"(F1={f1_scores[best_idx]:.4f}, "
          f"P={precisions[best_idx]:.4f}, R={recalls[best_idx]:.4f})")
    return float(best_threshold)


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap confidence intervals (consistent with step 2)
# ─────────────────────────────────────────────────────────────────────────────
def bootstrap_ci(y_true, preds, probs, n_bootstrap=1000, ci=0.95, seed=42):
    """
    Bootstrap 95% CIs for F1, Precision, Recall, AP.
    Reference: Efron & Tibshirani (1993).
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    alpha = (1 - ci) / 2
    metrics = {"f1": [], "precision": [], "recall": [], "ap": []}

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        y_b, p_b, pr_b = y_true[idx], preds[idx], probs[idx]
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
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_predictions(y_true, probs, df, name, threshold, n_bootstrap=1000):
    preds = (probs >= threshold).astype(int)
    print(f"\n{'='*60}")
    print(f"  {name} (threshold={threshold:.4f})")
    print(f"{'='*60}")
    print(classification_report(y_true, preds,
                                target_names=["Benign", "Ransomware"], digits=4))
    print("Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_true, preds))

    df_eval = df.copy()
    df_eval["pred"] = preds
    rw_only = df_eval[df_eval["label"] != BENIGN_LABEL]
    fam_recall = pd.Series(dtype=float)
    if len(rw_only) > 0:
        fam_recall = rw_only.groupby("label").apply(
            lambda g: g["pred"].mean()
        ).sort_values(ascending=False)
        print(f"\nPer-family recall ({len(fam_recall)} families):")
        for fam, rec in fam_recall.items():
            n = (df["label"] == fam).sum()
            print(f"  {fam:30s}  recall={rec:.4f}  (n={n})")

    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary")
    ap = average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")

    print(f"\n  Bootstrap 95% CIs ({n_bootstrap} iterations):")
    ci = bootstrap_ci(y_true, preds, probs, n_bootstrap=n_bootstrap)
    for metric_name, vals in ci.items():
        print(f"    {metric_name:>10s}: {vals['mean']:.4f}  "
              f"[{vals['ci_lower']:.4f}, {vals['ci_upper']:.4f}]")

    return {
        "name": name, "threshold": float(threshold),
        "precision": float(p), "recall": float(r),
        "f1": float(f1), "average_precision": float(ap),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "bootstrap_ci": ci,
        "per_family_recall": {k: float(v) for k, v in fam_recall.to_dict().items()},
    }


def evaluate_positive_only(probs, df, name, threshold):
    """For Ransomwhere: all rows are ransomware, report Recall + confidence distribution."""
    preds = (probs >= threshold).astype(int)
    y = np.ones(len(preds), dtype=int)
    rec = recall_score(y, preds)

    # Probability distribution analysis for zero-day sensitivity assessment
    p25, p50, p75 = np.percentile(probs, [25, 50, 75])

    print(f"\n{'='*60}")
    print(f"  {name} (threshold={threshold:.4f}, positive-only)")
    print(f"{'='*60}")
    print(f"Total: {len(preds):,} | Detected: {int(preds.sum()):,} | "
          f"Missed: {int(len(preds) - preds.sum()):,} | Recall: {rec:.4f}")
    print(f"Confidence distribution: mean={probs.mean():.4f} | "
          f"P25={p25:.4f} | median={p50:.4f} | P75={p75:.4f}")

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
    print(f"\n  Bootstrap 95% CI on Recall: "
          f"[{ci['recall']['ci_lower']:.4f}, {ci['recall']['ci_upper']:.4f}]")

    return {
        "name": name, "threshold": float(threshold),
        "recall": float(rec), "n": int(len(preds)),
        "bootstrap_ci_recall": ci["recall"],
        "per_family_recall": {k: float(v) for k, v in fam_recall.to_dict().items()},
        "prob_distribution": {
            "mean": float(probs.mean()), "p25": float(p25),
            "median": float(p50), "p75": float(p75),
        },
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
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--distance-metrics", nargs="+", default=["cosine", "euclidean"])
    parser.add_argument("--aggr", nargs="+", default=["mean"],
                        help="SAGEConv aggregators to test: mean, max (Hamilton et al. 2017)")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--results-out", default="graphsage_results.json")
    args = parser.parse_args()

    # Environment logging for reproducibility (rubric 4A)
    import sys
    import torch_geometric
    print("Environment:")
    print(f"  Python:          {sys.version.split()[0]}")
    print(f"  PyTorch:         {torch.__version__}")
    print(f"  PyG:             {torch_geometric.__version__}")
    print(f"  numpy:           {np.__version__}")
    print(f"  CUDA available:  {torch.cuda.is_available()}")
    print(f"  RANDOM_SEED:     {RANDOM_SEED}")
    print(f"  args:            {vars(args)}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # ── Load and split ────────────────────────────────────────────────────────
    train_df, val_df, test_df, holdout_fams = load_and_split(
        args.bitcoinheist, args.holdout_fraction, args.val_fraction
    )

    # Full 8-feature sets
    X_train, X_val, X_test, scaler_full = preprocess_features(
        train_df, val_df, test_df, ALL_FEATURES
    )
    y_train = train_df["binary_target"].values
    y_val = val_df["binary_target"].values
    y_test = test_df["binary_target"].values

    # 4-feature sets for Ransomwhere-compatible external validation
    X_train_dep, X_val_dep, X_test_dep, scaler_dep = preprocess_features(
        train_df, val_df, test_df, DEPRIVED_FEATURES
    )

    # ── Load Ransomwhere ──────────────────────────────────────────────────────
    rw_df = load_ransomwhere(args.ransomwhere_json, args.ransomwhere_csv)
    X_rw = None
    if rw_df is not None:
        X_rw = preprocess_external(rw_df, scaler_dep, DEPRIVED_FEATURES)
        print(f"Ransomwhere loaded: {len(rw_df):,} addresses, "
              f"{rw_df['label'].nunique()} families")

    all_results = {}
    sensitivity_summary = []

    # ── Sensitivity analysis: loop over k, distance metric, and aggregator (SRQ1)
    for aggr in args.aggr:
     for metric in args.distance_metrics:
        for k in args.k_values:
            exp_name = f"graphsage_k{k}_{metric}_{aggr}"
            print(f"\n{'#'*72}")
            print(f"# EXPERIMENT: {exp_name}")
            print(f"{'#'*72}")

            # 1. Build training graph (full features)
            train_edge_index = build_knn_graph_faiss(X_train.copy(), k, metric)
            homophily_8d = compute_edge_homophily(train_edge_index, y_train)
            print(f"  8-feature edge homophily: {homophily_8d:.4f}")

            # 2. Build validation injection edges
            val_edge_index = inject_test_nodes(X_train.copy(), X_val.copy(), k, metric)

            # 3. Train GraphSAGE with validation-based early stopping
            model, best_val_ap = train_graphsage(
                X_train, y_train, train_edge_index,
                X_val, y_val, val_edge_index,
                k=k, aggr=aggr,
                hidden=args.hidden, layers=args.layers, dropout=args.dropout,
                lr=args.lr, epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, device=device,
            )

            # 4. Get validation probabilities for threshold optimization
            n_train = len(X_train)
            n_val = len(X_val)
            X_comb_val = np.vstack([X_train, X_val])
            ei_comb_val = np.hstack([train_edge_index, val_edge_index])
            val_mask = np.zeros(n_train + n_val, dtype=bool)
            val_mask[n_train:] = True
            val_probs = predict(model, X_comb_val, ei_comb_val, val_mask, device, k=k)

            print("\n  Finding optimal threshold on validation set:")
            threshold = find_optimal_threshold(val_probs, y_val)

            # 5. Evaluate on BitcoinHeist OOD test set
            test_edge_index = inject_test_nodes(X_train.copy(), X_test.copy(), k, metric)
            n_test = len(X_test)
            X_comb_test = np.vstack([X_train, X_test])
            ei_comb_test = np.hstack([train_edge_index, test_edge_index])
            test_mask = np.zeros(n_train + n_test, dtype=bool)
            test_mask[n_train:] = True

            test_probs = predict(model, X_comb_test, ei_comb_test,
                                 test_mask, device, k=k)
            bh_result = evaluate_predictions(
                y_test, test_probs, test_df,
                f"GraphSAGE (k={k}, {metric}, {aggr}) -> BitcoinHeist OOD",
                threshold,
            )
            all_results[exp_name + "_bitcoinheist"] = bh_result

            # Export row-level predictions for error analysis (rubric 4D)
            test_preds = (test_probs >= threshold).astype(int)
            pred_df = test_df[ALL_FEATURES + ["label"]].copy()
            pred_df["y_true"] = y_test
            pred_df["y_pred"] = test_preds
            pred_df["prob_ransomware"] = test_probs
            pred_df["error_type"] = "correct"
            pred_df.loc[(pred_df["y_true"] == 1) & (pred_df["y_pred"] == 0), "error_type"] = "FN"
            pred_df.loc[(pred_df["y_true"] == 0) & (pred_df["y_pred"] == 1), "error_type"] = "FP"
            pred_path = f"predictions_{exp_name}.csv"
            pred_df.to_csv(pred_path, index=False)
            print(f"  Predictions exported: {pred_path} ({len(pred_df):,} rows)")

            # 6. External validation on Ransomwhere (deprived 4-feature model)
            if X_rw is not None:
                # Build deprived-feature training graph for this k/metric
                train_ei_dep = build_knn_graph_faiss(X_train_dep.copy(), k, metric)
                homophily_4d = compute_edge_homophily(train_ei_dep, y_train)
                print(f"  4-feature edge homophily: {homophily_4d:.4f}")
                val_ei_dep = inject_test_nodes(X_train_dep.copy(), X_val_dep.copy(), k, metric)

                model_dep, _ = train_graphsage(
                    X_train_dep, y_train, train_ei_dep,
                    X_val_dep, y_val, val_ei_dep,
                    k=k, aggr=aggr,
                    hidden=args.hidden, layers=args.layers, dropout=args.dropout,
                    lr=args.lr, epochs=args.epochs, patience=args.patience,
                    batch_size=args.batch_size, device=device,
                )

                # Threshold from deprived val set
                X_comb_val_dep = np.vstack([X_train_dep, X_val_dep])
                ei_comb_val_dep = np.hstack([train_ei_dep, val_ei_dep])
                val_probs_dep = predict(model_dep, X_comb_val_dep, ei_comb_val_dep,
                                        val_mask[:n_train + n_val], device, k=k)
                thresh_dep = find_optimal_threshold(val_probs_dep, y_val)

                rw_edge_index = inject_test_nodes(X_train_dep.copy(), X_rw.copy(), k, metric)
                n_rw = len(X_rw)
                X_comb_rw = np.vstack([X_train_dep, X_rw])
                ei_comb_rw = np.hstack([train_ei_dep, rw_edge_index])
                rw_mask = np.zeros(n_train + n_rw, dtype=bool)
                rw_mask[n_train:] = True

                rw_probs = predict(model_dep, X_comb_rw, ei_comb_rw,
                                   rw_mask, device, k=k)
                rw_result = evaluate_positive_only(
                    rw_probs, rw_df,
                    f"GraphSAGE (k={k}, {metric}, {aggr}) -> Ransomwhere",
                    thresh_dep,
                )
                all_results[exp_name + "_ransomwhere"] = rw_result

                del model_dep
                torch.cuda.empty_cache()

            # Sensitivity summary row
            sensitivity_summary.append({
                "k": k, "metric": metric, "aggr": aggr,
                "val_ap": float(best_val_ap),
                "test_f1": float(bh_result["f1"]),
                "test_recall": float(bh_result["recall"]),
                "test_ap": float(bh_result["average_precision"]),
                "homophily_8d": float(homophily_8d),
            })

            del model
            torch.cuda.empty_cache()

            # Intermediate save: prevents total data loss on SLURM timeout
            _intermediate = {
                "model_results": all_results,
                "sensitivity_summary": sensitivity_summary,
            }
            with open(args.results_out, "w") as f:
                json.dump(_intermediate, f, indent=2, default=str)
            print(f"  [Intermediate save -> {args.results_out}]")

    # ── Sensitivity analysis summary (SRQ1) ───────────────────────────────────
    print(f"\n{'='*72}")
    print("SENSITIVITY ANALYSIS SUMMARY (SRQ1)")
    print(f"{'='*72}")
    print(f"  {'k':>4}  {'metric':>10}  {'val_AP':>8}  {'test_F1':>8}  "
          f"{'test_R':>8}  {'test_AP':>8}  {'homoph':>8}")
    for row in sensitivity_summary:
        print(f"  {row['k']:>4}  {row['metric']:>10}  {row['val_ap']:>8.4f}  "
              f"{row['test_f1']:>8.4f}  {row['test_recall']:>8.4f}  "
              f"{row['test_ap']:>8.4f}  {row['homophily_8d']:>8.4f}")

    # ── Full results summary ──────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print("FULL RESULTS SUMMARY")
    print(f"{'='*72}")
    for key, res in all_results.items():
        if "f1" in res:
            ci = res.get("bootstrap_ci", {}).get("f1", {})
            ci_str = (f"  F1 95%CI=[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]"
                      if ci else "")
            print(f"  {res['name']:55s}  F1={res['f1']:.4f}  "
                  f"Recall={res['recall']:.4f}{ci_str}")
        else:
            ci_r = res.get("bootstrap_ci_recall", {})
            ci_str = (f"  Recall 95%CI=[{ci_r['ci_lower']:.4f}, {ci_r['ci_upper']:.4f}]"
                      if ci_r else "")
            print(f"  {res['name']:55s}  Recall={res['recall']:.4f}  "
                  f"(n={res['n']:,}){ci_str}")

    output = {
        "model_results": all_results,
        "sensitivity_summary": sensitivity_summary,
    }
    with open(args.results_out, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {args.results_out}")


if __name__ == "__main__":
    main()
