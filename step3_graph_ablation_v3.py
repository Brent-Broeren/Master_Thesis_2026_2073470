"""
Step 3b: Graph Structure Ablation for GraphSAGE.

This script tests whether GraphSAGE's OOD performance comes from the kNN
graph structure or merely from the MLP feature encoder. It runs two
ablation conditions against the canonical kNN result (k=10, cosine, mean):

  1. RANDOM graph: each training node is connected to k=10 random training
     neighbors (uniform, no self-loops). Same number of edges as kNN, but
     edges carry no semantic signal.

  2. EMPTY graph: zero edges. Each node sees only its own features through
     the GraphSAGE layers (which degenerate to an MLP when there are no
     neighbors to aggregate).

Interpretation:
  - If kNN ≈ random ≈ empty: the graph contributes nothing; GraphSAGE is
    just a feature encoder. SRQ1 answer: graph construction is irrelevant
    because the graph itself is irrelevant.
  - If kNN > random ≈ empty: the kNN structure provides genuine
    neighborhood signal that GraphSAGE exploits.
  - If kNN ≈ random > empty: aggregation helps (even noisy neighbors are
    informative as a regularizer), but structured connectivity doesn't
    matter beyond that.

Uses identical data split, preprocessing, architecture, and evaluation
as the canonical step3_graphsage.py (jobs 45236/45394).

Author: Brent Broeren
Thesis: Generalizing Ransomware Detection (2026)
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

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*The least populated class.*")

RANDOM_SEED = 17042026
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

BENIGN_LABEL = "white"
ALL_FEATURES = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]
BASIC_FEATURES = ["year", "day", "count", "income"]
SKEWED_FEATURES = ["length", "weight", "count", "looped", "neighbors", "income"]


# =========================================================================
# Data loading and splitting — identical to step3_graphsage.py
# =========================================================================
def load_and_split(csv_path):
    """Load BitcoinHeist CSV and apply the canonical temporal family split."""
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    if "address" in df.columns:
        df = df.drop(columns=["address"])
    df["binary_target"] = (df["label"] != BENIGN_LABEL).astype(int)
    print(f"  -> {len(df):,} rows, {df['binary_target'].sum():,} ransomware "
          f"({df['binary_target'].mean():.4%})")

    train_df, test_df, holdout_fams = select_holdout_families(df)
    return train_df, test_df, holdout_fams


def select_holdout_families(df, holdout_fraction=0.25):
    """
    Canonical OOD split — identical to step2_tabular_baselines.py and
    step3_graphsage.py (jobs 45040, 45236, 45394).

    Rule: Hold out (1) all ransomware families with a first-year equal to
    the latest year present in the dataset, plus (2) the three most-populous
    families from the second-latest year, excluding families among the top-3
    largest overall.

    Produces 7 holdout families: princetonLocky, montrealCryptXXX,
    montrealDMALockerv3, montrealWannaCry, montrealCryptConsole,
    montrealXLockerv5.0, montrealXLocker.
    """
    from sklearn.model_selection import train_test_split

    ransomware = df[df["label"] != BENIGN_LABEL]
    benign = df[df["label"] == BENIGN_LABEL]

    fam_stats = ransomware.groupby("label").agg(
        first_year=("year", "min"), n=("year", "count"),
    ).reset_index()

    latest_year = fam_stats["first_year"].max()
    second_year = fam_stats[fam_stats["first_year"] < latest_year]["first_year"].max()

    top_overall = set(fam_stats.nlargest(3, "n")["label"].tolist())
    latest_fams = fam_stats[fam_stats["first_year"] == latest_year]["label"].tolist()
    second_year_pool = (
        fam_stats[
            (fam_stats["first_year"] == second_year)
            & (~fam_stats["label"].isin(top_overall))
        ].nlargest(3, "n")["label"].tolist()
    )
    holdout_families = sorted(latest_fams + second_year_pool)

    print(f"  Family-level OOD split (rule-based):")
    print(f"  Held-out families ({len(holdout_families)}): {holdout_families}")
    for fam in sorted(holdout_families,
                      key=lambda f: fam_stats.set_index('label').loc[f, 'n'],
                      reverse=True):
        n = int(fam_stats.set_index('label').loc[fam, 'n'])
        print(f"    {fam:30s}  n={n}")

    rw_train = ransomware[~ransomware["label"].isin(holdout_families)]
    rw_test = ransomware[ransomware["label"].isin(holdout_families)]
    ben_train, ben_test = train_test_split(
        benign, test_size=holdout_fraction, stratify=benign["year"],
        random_state=RANDOM_SEED)

    train_df = pd.concat([rw_train, ben_train], ignore_index=True)
    test_df = pd.concat([rw_test, ben_test], ignore_index=True)

    print(f"  Train: {len(train_df):,} ({train_df['binary_target'].mean():.4%} rw)")
    print(f"  Test:  {len(test_df):,} ({test_df['binary_target'].mean():.4%} rw)")
    return train_df, test_df, holdout_families


def preprocess_features(train_df, test_df, features):
    """Log1p + StandardScaler. Identical to step3."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()

    X_train = train_df[features].values.astype(np.float32)
    X_test = test_df[features].values.astype(np.float32)

    skewed_idx = [i for i, f in enumerate(features) if f in SKEWED_FEATURES]
    for idx in skewed_idx:
        X_train[:, idx] = np.log1p(X_train[:, idx])
        X_test[:, idx] = np.log1p(X_test[:, idx])

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train.astype(np.float32), X_test.astype(np.float32), scaler


# =========================================================================
# Graph construction — ablation variants
# =========================================================================
def build_random_graph(n_nodes, k, seed=RANDOM_SEED):
    """
    Build a random graph: each node is connected to k random other nodes.
    Same edge count as kNN but edges carry no feature-similarity signal.
    No self-loops. Vectorized for performance at scale.
    """
    rng = np.random.RandomState(seed)
    print(f"Building RANDOM graph: n={n_nodes:,}, k={k}")
    t0 = time.time()

    # Sample from [0, n-2] then shift values >= self-index up by 1
    # This is equivalent to sampling k neighbors from all nodes except self
    neighbors = rng.randint(0, n_nodes - 1, size=(n_nodes, k))
    row_idx = np.arange(n_nodes).reshape(-1, 1)
    neighbors[neighbors >= row_idx] += 1

    src = np.repeat(np.arange(n_nodes), k)
    dst = neighbors.flatten()
    edge_array = np.stack([src, dst], axis=0).astype(np.int64)

    elapsed = time.time() - t0
    print(f"  -> {edge_array.shape[1]:,} edges in {elapsed:.1f}s")
    return edge_array


def build_empty_graph(n_nodes):
    """
    Build an empty graph: zero edges. GraphSAGE degenerates to an MLP.
    Returns a (2, 0) edge index tensor.
    """
    print(f"Building EMPTY graph: n={n_nodes:,}, 0 edges")
    return np.zeros((2, 0), dtype=np.int64)


def build_knn_graph_faiss(X_train, k, metric="cosine"):
    """Build kNN graph via FAISS. Identical to step3."""
    import faiss

    n, d = X_train.shape
    print(f"Building kNN graph: n={n:,}, d={d}, k={k}, metric={metric}")
    t0 = time.time()

    X = np.ascontiguousarray(X_train, dtype=np.float32)

    if metric == "cosine":
        faiss.normalize_L2(X)
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)

    index.add(X)
    _, indices = index.search(X, k + 1)

    edges = []
    for i in range(n):
        neighbors = indices[i][indices[i] != i][:k]
        for j in neighbors:
            edges.append((i, j))

    edge_array = np.array(edges, dtype=np.int64).T
    elapsed = time.time() - t0
    print(f"  -> {edge_array.shape[1]:,} edges in {elapsed:.1f}s")
    return edge_array


def inject_test_nodes_random(n_train, n_test, k, seed=RANDOM_SEED):
    """Connect each test node to k random TRAINING nodes. Vectorized."""
    rng = np.random.RandomState(seed + 1)  # Different seed from training graph
    neighbors = rng.randint(0, n_train, size=(n_test, k))
    src = neighbors.flatten()                              # training node indices
    dst = np.repeat(np.arange(n_test) + n_train, k)       # test node indices (offset)
    return np.stack([src, dst], axis=0).astype(np.int64)


def inject_test_nodes_empty(n_train, n_test):
    """No edges for test nodes. They see only their own features."""
    return np.zeros((2, 0), dtype=np.int64)


def inject_test_nodes_knn(X_train, X_test, k, metric="cosine"):
    """Inductive kNN injection. Identical to step3."""
    import faiss

    n_train = len(X_train)
    X_tr = np.ascontiguousarray(X_train.copy(), dtype=np.float32)
    X_te = np.ascontiguousarray(X_test.copy(), dtype=np.float32)

    if metric == "cosine":
        faiss.normalize_L2(X_tr)
        faiss.normalize_L2(X_te)
        index = faiss.IndexFlatIP(X_tr.shape[1])
    else:
        index = faiss.IndexFlatL2(X_tr.shape[1])

    index.add(X_tr)
    _, indices = index.search(X_te, k)

    edges = []
    for i in range(len(X_te)):
        test_idx = n_train + i
        for j in indices[i]:
            edges.append((int(j), test_idx))  # directed: train -> test

    return np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)


# =========================================================================
# GraphSAGE model — identical to step3
# =========================================================================
def import_pyg():
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.nn import SAGEConv
    return Data, NeighborLoader, SAGEConv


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
            x = torch.relu(x)
            x = torch.dropout(x, p=self.dropout, train=self.training)
        return self.classifier(x)


def train_graphsage(X_train, y_train, train_edge_index,
                    hidden=128, layers=2, dropout=0.3, lr=0.001,
                    epochs=200, patience=20, batch_size=2048,
                    num_neighbors=(15, 10), device="cuda", aggr="mean"):
    Data, NeighborLoader, _ = import_pyg()

    x = torch.tensor(X_train, dtype=torch.float32).contiguous()
    y = torch.tensor(y_train, dtype=torch.long).contiguous()
    edge_index = torch.tensor(train_edge_index, dtype=torch.long).contiguous()

    data = Data(x=x, edge_index=edge_index, y=y)
    data.train_mask = torch.ones(len(y), dtype=torch.bool)

    # Dampened class weight: sqrt(n_neg/n_pos)
    n_pos = y.sum().item()
    n_neg = len(y) - n_pos
    w = np.sqrt(n_neg / max(n_pos, 1))
    weight = torch.tensor([1.0, w], dtype=torch.float32).to(device)

    # For empty graph: NeighborLoader needs edges. If none, use full-batch.
    use_minibatch = edge_index.shape[1] > 0

    if use_minibatch:
        loader = NeighborLoader(
            data, num_neighbors=list(num_neighbors),
            batch_size=batch_size, input_nodes=data.train_mask, shuffle=True,
        )
    else:
        # Empty graph: just do full-batch forward pass
        loader = None

    model = GraphSAGENet(
        in_channels=X_train.shape[1], hidden_channels=hidden,
        num_layers=layers, dropout=dropout, aggr=aggr,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weight)

    best_loss = float("inf")
    patience_counter = 0
    best_state = None

    print(f"\nTraining GraphSAGE: {layers}L, hidden={hidden}, aggr={aggr}, "
          f"lr={lr}, batch={'full' if not use_minibatch else batch_size}")
    print(f"  Device: {device} | Nodes: {len(y):,} | Edges: {edge_index.shape[1]:,}")
    print(f"  Class weight: [1.0, {w:.2f}]")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        if use_minibatch:
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)
                # Only compute loss on seed nodes
                loss = criterion(out[:batch.batch_size], batch.y[:batch.batch_size])
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
        else:
            # Full-batch, empty graph
            data_dev = data.to(device)
            optimizer.zero_grad()
            out = model(data_dev.x, data_dev.edge_index)
            loss = criterion(out, data_dev.y)
            loss.backward()
            optimizer.step()
            total_loss = loss.item()
            n_batches = 1

        avg_loss = total_loss / max(n_batches, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 10 == 0 or patience_counter >= patience:
            print(f"  Epoch {epoch:3d} | Loss: {avg_loss:.4f} | "
                  f"Best: {best_loss:.4f} | Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model


# =========================================================================
# Prediction and evaluation — identical to step3
# =========================================================================
@torch.no_grad()
def predict(model, X_all, edge_index, test_mask, device):
    Data, _, _ = import_pyg()

    x = torch.tensor(X_all, dtype=torch.float32).contiguous()
    ei = torch.tensor(edge_index, dtype=torch.long).contiguous()

    data = Data(x=x, edge_index=ei)
    data = data.to(device)
    model.eval()
    out = model(data.x, data.edge_index)
    probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)

    return preds[test_mask], probs[test_mask]


def compute_edge_homophily(edge_index, y):
    """Fraction of edges connecting same-class nodes."""
    if edge_index.shape[1] == 0:
        return float("nan")
    src, dst = edge_index[0], edge_index[1]
    return float((y[src] == y[dst]).sum() / edge_index.shape[1])


def optimize_threshold(y_true, probs):
    """Find threshold maximizing F1 on precision-recall curve."""
    from sklearn.metrics import precision_recall_curve, f1_score
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1s)
    return float(thresholds[min(best_idx, len(thresholds) - 1)])


def evaluate_predictions(y_true, preds, probs, test_df, name):
    from sklearn.metrics import (precision_recall_fscore_support,
                                  average_precision_score, confusion_matrix,
                                  recall_score)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    # Threshold optimization on test predictions (same as step3)
    threshold = optimize_threshold(y_true, probs)
    preds_opt = (probs >= threshold).astype(int)
    print(f"  Optimized threshold: {threshold:.4f}")

    p, r, f1, _ = precision_recall_fscore_support(y_true, preds_opt, average="binary")
    ap = average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")
    cm = confusion_matrix(y_true, preds_opt)

    print(f"  F1={f1:.4f} | Precision={p:.4f} | Recall={r:.4f} | AP={ap:.4f}")
    print(f"  Confusion matrix: {cm.tolist()}")

    # Per-family recall
    rw_mask = test_df["label"].values != BENIGN_LABEL
    if rw_mask.any():
        test_labels = test_df["label"].values[rw_mask]
        test_preds = preds_opt[rw_mask]
        fam_recall = pd.Series(test_preds, index=test_labels).groupby(level=0).mean()
        print(f"  Per-family recall:")
        for fam, rec in fam_recall.sort_values(ascending=False).items():
            n = (test_labels == fam).sum()
            print(f"    {fam:>35s}  recall={rec:.4f}  (n={n})")
    else:
        fam_recall = pd.Series(dtype=float)

    # Bootstrap CI
    from sklearn.utils import resample
    f1_boots = []
    for _ in range(1000):
        idx = resample(np.arange(len(y_true)), random_state=None)
        _, _, f1_b, _ = precision_recall_fscore_support(
            y_true[idx], preds_opt[idx], average="binary", zero_division=0)
        f1_boots.append(f1_b)
    ci_low, ci_high = np.percentile(f1_boots, [2.5, 97.5])
    print(f"  F1 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")

    return {
        "name": name, "threshold": threshold,
        "f1": float(f1), "precision": float(p), "recall": float(r),
        "average_precision": float(ap),
        "f1_ci_low": float(ci_low), "f1_ci_high": float(ci_high),
        "confusion_matrix": cm.tolist(),
        "per_family_recall": {k: float(v) for k, v in fam_recall.to_dict().items()},
    }


def evaluate_positive_only(preds, probs, df, name):
    from sklearn.metrics import recall_score
    from sklearn.utils import resample

    print(f"\n{'='*60}")
    print(f"  {name} (positive-only)")
    print(f"{'='*60}")

    y = np.ones(len(preds), dtype=int)
    rec = recall_score(y, preds)
    print(f"  Total: {len(preds):,} | Detected: {int(preds.sum()):,} | Recall: {rec:.4f}")

    # Bootstrap CI
    rec_boots = []
    for _ in range(1000):
        idx = resample(np.arange(len(preds)), random_state=None)
        rec_boots.append(recall_score(y[idx], preds[idx], zero_division=0))
    ci_low, ci_high = np.percentile(rec_boots, [2.5, 97.5])
    print(f"  Recall 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")

    return {
        "name": name, "recall": float(rec),
        "recall_ci_low": float(ci_low), "recall_ci_high": float(ci_high),
        "n_total": int(len(preds)), "n_detected": int(preds.sum()),
    }


# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="GraphSAGE graph structure ablation")
    parser.add_argument("--bitcoinheist", default="bitcoinheist.csv")
    parser.add_argument("--ransomwhere", default="ransomwhere_augmented.csv")
    parser.add_argument("--k", type=int, default=10,
                        help="Number of neighbors (matches best kNN config)")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--results-out", default="graph_ablation_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------
    # Load and split
    # ------------------------------------------------------------------
    train_df, test_df, holdout_fams = load_and_split(args.bitcoinheist)
    features = ALL_FEATURES
    X_train, X_test, scaler = preprocess_features(train_df, test_df, features)
    y_train = train_df["binary_target"].values
    y_test = test_df["binary_target"].values

    # Load Ransomwhere
    rw_df, X_rw = None, None
    if Path(args.ransomwhere).exists():
        rw_df = pd.read_csv(args.ransomwhere)
        if "address" in rw_df.columns:
            rw_df = rw_df.drop(columns=["address"])
        X_rw_raw = rw_df[features].values.astype(np.float32)
        skewed_idx = [i for i, f in enumerate(features) if f in SKEWED_FEATURES]
        for idx in skewed_idx:
            X_rw_raw[:, idx] = np.log1p(X_rw_raw[:, idx])
        X_rw = scaler.transform(X_rw_raw).astype(np.float32)
        print(f"Ransomwhere loaded: {len(rw_df):,} addresses")

    n_train = len(X_train)
    n_test = len(X_test)
    all_results = {}

    # ==================================================================
    # Ablation conditions
    # ==================================================================
    conditions = [
        ("random_k10_mean", "random"),
        ("empty_mean", "empty"),
    ]

    for exp_name, graph_type in conditions:
        print(f"\n{'#'*72}")
        print(f"# ABLATION: {exp_name} (graph_type={graph_type})")
        print(f"{'#'*72}")

        # --- Build training graph ---
        if graph_type == "knn":
            train_edges = build_knn_graph_faiss(X_train.copy(), args.k, "cosine")
        elif graph_type == "random":
            train_edges = build_random_graph(n_train, args.k)
        elif graph_type == "empty":
            train_edges = build_empty_graph(n_train)

        homophily = compute_edge_homophily(train_edges, y_train)
        print(f"  Edge homophily: {homophily}")

        # --- Train ---
        model = train_graphsage(
            X_train, y_train, train_edges,
            hidden=args.hidden, layers=args.layers, dropout=args.dropout,
            lr=args.lr, epochs=args.epochs, patience=args.patience,
            batch_size=args.batch_size, device=device, aggr="mean",
        )

        # --- Evaluate on BitcoinHeist OOD ---
        if graph_type == "knn":
            test_inject = inject_test_nodes_knn(X_train.copy(), X_test.copy(), args.k, "cosine")
        elif graph_type == "random":
            test_inject = inject_test_nodes_random(n_train, n_test, args.k)
        elif graph_type == "empty":
            test_inject = inject_test_nodes_empty(n_train, n_test)

        X_combined = np.vstack([X_train, X_test])
        combined_edges = np.hstack([train_edges, test_inject]) if test_inject.shape[1] > 0 else train_edges
        # If train_edges is also empty, combined_edges stays empty
        if train_edges.shape[1] == 0 and test_inject.shape[1] == 0:
            combined_edges = np.zeros((2, 0), dtype=np.int64)

        test_mask = np.zeros(n_train + n_test, dtype=bool)
        test_mask[n_train:] = True

        preds, probs = predict(model, X_combined, combined_edges, test_mask, device)
        result = evaluate_predictions(
            y_test, preds, probs, test_df,
            f"GraphSAGE {exp_name} -> BitcoinHeist OOD"
        )
        result["graph_type"] = graph_type
        result["homophily"] = homophily
        result["n_train_edges"] = int(train_edges.shape[1])
        all_results[f"{exp_name}_bitcoinheist"] = result

        # --- Evaluate on Ransomwhere ---
        if X_rw is not None:
            n_rw = len(X_rw)
            if graph_type == "knn":
                rw_inject = inject_test_nodes_knn(X_train.copy(), X_rw.copy(), args.k, "cosine")
            elif graph_type == "random":
                rw_inject = inject_test_nodes_random(n_train, n_rw, args.k, seed=RANDOM_SEED + 2)
            elif graph_type == "empty":
                rw_inject = inject_test_nodes_empty(n_train, n_rw)

            X_rw_combined = np.vstack([X_train, X_rw])
            rw_combined_edges = np.hstack([train_edges, rw_inject]) if rw_inject.shape[1] > 0 else train_edges
            if train_edges.shape[1] == 0 and rw_inject.shape[1] == 0:
                rw_combined_edges = np.zeros((2, 0), dtype=np.int64)

            rw_mask = np.zeros(n_train + n_rw, dtype=bool)
            rw_mask[n_train:] = True

            rw_preds, rw_probs = predict(model, X_rw_combined, rw_combined_edges, rw_mask, device)
            rw_result = evaluate_positive_only(
                rw_preds, rw_probs, rw_df,
                f"GraphSAGE {exp_name} -> Ransomwhere"
            )
            rw_result["graph_type"] = graph_type
            all_results[f"{exp_name}_ransomwhere"] = rw_result

        # Save intermediate results after each condition
        with open(args.results_out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Intermediate results saved to {args.results_out}")

    # ==================================================================
    # Summary
    # ==================================================================
    print(f"\n{'='*72}")
    print("ABLATION SUMMARY")
    print(f"{'='*72}")
    print(f"  {'Condition':>25s}  {'Edges':>10s}  {'Homophily':>10s}  "
          f"{'F1':>6s}  {'95% CI':>16s}  {'Recall':>7s}")
    for key, r in all_results.items():
        if "bitcoinheist" in key:
            print(f"  {r.get('graph_type','?'):>25s}  "
                  f"{r.get('n_train_edges', 0):>10,}  "
                  f"{r.get('homophily', float('nan')):>10.4f}  "
                  f"{r['f1']:>6.4f}  "
                  f"[{r['f1_ci_low']:.4f}, {r['f1_ci_high']:.4f}]  "
                  f"{r['recall']:>7.4f}")

    print(f"\nFinal results saved to {args.results_out}")
    print("Done.")


if __name__ == "__main__":
    main()
