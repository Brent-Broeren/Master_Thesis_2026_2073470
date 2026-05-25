"""
Inter-ransomware homophily analysis for thesis discussion.

Computes three homophily metrics on the kNN feature-similarity graph:
  1. Binary edge homophily: fraction of edges connecting same-class nodes
     (ransomware-ransomware or benign-benign). Already in step3 but
     reproduced here for completeness.
  2. Inter-ransomware family homophily: among edges where BOTH endpoints
     are ransomware, what fraction connect nodes from the SAME family?
     Low values explain why GraphSAGE can't learn family-discriminative
     features via neighborhood aggregation.
  3. Ransomware-ransomware edge density: what fraction of ransomware
     nodes have at least one ransomware neighbor? If most ransomware
     nodes are surrounded entirely by benign neighbors, message passing
     provides no ransomware-specific signal at all.

Uses FAISS for kNN construction (same as step3) but runs on CPU.
No trained model needed — just the raw BitcoinHeist CSV.

References:
  - Zhu et al. (2020). Beyond Homophily in Graph Neural Networks.
  - Li et al. (2018). Deeper Insights into Graph Convolutional Networks
    for Semi-Supervised Learning.

Usage:
  python homophily_analysis.py --bitcoinheist bitcoinheist.csv
  
  Runs in ~5-10 minutes on a laptop for k=10.

Author: Brent Broeren
Thesis: Generalizing Ransomware Detection (2026)
"""

import argparse
import json
import time

import faiss
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
BENIGN_LABEL = "white"
ALL_FEATURES = ["year", "day", "length", "weight", "count", "looped", "neighbors", "income"]
DEPRIVED_FEATURES = ["year", "day", "count", "income"]
SKEWED_FEATURES = ["length", "weight", "count", "looped", "neighbors", "income"]


def select_holdout_families(df):
    """Identical to step2/step3 for consistency."""
    ransomware = df[df["label"] != BENIGN_LABEL]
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
    return sorted(latest_fams + second_year_pool)


def preprocess(df, features):
    """Log1p skewed features, then standardize. Returns float32 array."""
    X = df[features].values.astype(np.float32)
    for i, f in enumerate(features):
        if f in SKEWED_FEATURES:
            X[:, i] = np.log1p(X[:, i])
    scaler = StandardScaler()
    return scaler.fit_transform(X).astype(np.float32)


def build_knn(X, k, metric):
    """Build kNN graph via FAISS, return edge_index (2, num_edges)."""
    n, d = X.shape
    Xc = X.copy()
    if metric == "cosine":
        faiss.normalize_L2(Xc)
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)
    index.add(Xc)
    _, indices = index.search(Xc, k + 1)

    edges = []
    for i in range(n):
        neighbors = [j for j in indices[i] if j != i][:k]
        for j in neighbors:
            edges.append((i, j))
    return np.array(edges, dtype=np.int64).T


def compute_homophily(edge_index, binary_labels, family_labels):
    """
    Compute three homophily metrics:
      1. Binary homophily (same as step3)
      2. Inter-ransomware family homophily
      3. Ransomware neighbor density
    """
    src, dst = edge_index[0], edge_index[1]
    n_edges = edge_index.shape[1]

    # 1. Binary edge homophily
    same_binary = (binary_labels[src] == binary_labels[dst]).sum()
    binary_homophily = same_binary / n_edges

    # 2. Inter-ransomware family homophily
    # Among edges where BOTH endpoints are ransomware,
    # what fraction connect the same family?
    both_rw = (binary_labels[src] == 1) & (binary_labels[dst] == 1)
    n_rw_edges = both_rw.sum()
    if n_rw_edges > 0:
        same_family = (family_labels[src[both_rw]] == family_labels[dst[both_rw]]).sum()
        family_homophily = same_family / n_rw_edges
    else:
        family_homophily = 0.0

    # 3. Ransomware neighbor density
    # For each ransomware node, what fraction of its neighbors are also ransomware?
    rw_nodes = np.where(binary_labels == 1)[0]
    rw_set = set(rw_nodes)
    rw_has_rw_neighbor = 0
    rw_neighbor_fractions = []
    for node in rw_nodes:
        neighbors = dst[src == node]  # outgoing neighbors
        if len(neighbors) == 0:
            neighbors = src[dst == node]  # try incoming
        n_rw_neighbors = sum(1 for nb in neighbors if nb in rw_set)
        fraction = n_rw_neighbors / max(len(neighbors), 1)
        rw_neighbor_fractions.append(fraction)
        if n_rw_neighbors > 0:
            rw_has_rw_neighbor += 1

    rw_neighbor_fractions = np.array(rw_neighbor_fractions)

    return {
        "binary_homophily": float(binary_homophily),
        "n_edges": int(n_edges),
        "rw_rw_edges": int(n_rw_edges),
        "rw_rw_same_family": int(same_family) if n_rw_edges > 0 else 0,
        "family_homophily": float(family_homophily),
        "rw_with_rw_neighbor": int(rw_has_rw_neighbor),
        "rw_total": int(len(rw_nodes)),
        "rw_neighbor_density_mean": float(rw_neighbor_fractions.mean()),
        "rw_neighbor_density_median": float(np.median(rw_neighbor_fractions)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bitcoinheist", default="bitcoinheist.csv")
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 10, 15])
    parser.add_argument("--distance-metrics", nargs="+", default=["cosine", "euclidean"])
    parser.add_argument("--results-out", default="homophily_analysis.json")
    args = parser.parse_args()

    # Load and apply same split as step2/step3
    print("Loading BitcoinHeist...")
    df = pd.read_csv(args.bitcoinheist)
    if "address" in df.columns:
        df = df.drop(columns=["address"])
    df["binary_target"] = (df["label"] != BENIGN_LABEL).astype(int)

    holdout_families = select_holdout_families(df)
    ransomware = df[df["label"] != BENIGN_LABEL]
    benign = df[df["label"] == BENIGN_LABEL]
    rw_train = ransomware[~ransomware["label"].isin(holdout_families)]
    ben_train, _ = train_test_split(
        benign, test_size=0.25, stratify=benign["year"], random_state=RANDOM_SEED
    )
    train_df = pd.concat([rw_train, ben_train], ignore_index=True)

    print(f"Training set: {len(train_df):,} rows, "
          f"{train_df['binary_target'].sum():,} ransomware, "
          f"{train_df['label'].nunique() - 1} families")
    print(f"Ransomware prevalence: {train_df['binary_target'].mean():.4%}")

    binary_labels = train_df["binary_target"].values
    # Encode family labels as integers for fast comparison
    family_map = {fam: i for i, fam in enumerate(train_df["label"].unique())}
    family_labels = train_df["label"].map(family_map).values

    all_results = {}

    for feature_set_name, features in [("8_features", ALL_FEATURES),
                                        ("4_features", DEPRIVED_FEATURES)]:
        print(f"\n{'='*60}")
        print(f"  Feature set: {feature_set_name} ({len(features)} features)")
        print(f"{'='*60}")

        X = preprocess(train_df, features)

        for metric in args.distance_metrics:
            for k in args.k_values:
                key = f"{feature_set_name}_k{k}_{metric}"
                print(f"\n  Building kNN graph: k={k}, {metric}...")
                t0 = time.time()
                edge_index = build_knn(X, k, metric)
                build_time = time.time() - t0
                print(f"  -> {edge_index.shape[1]:,} edges in {build_time:.1f}s")

                result = compute_homophily(edge_index, binary_labels, family_labels)
                result["k"] = k
                result["metric"] = metric
                result["features"] = feature_set_name
                result["build_time_s"] = round(build_time, 1)

                print(f"  Binary homophily:         {result['binary_homophily']:.4f}")
                print(f"  RW-RW edges:              {result['rw_rw_edges']:,} / {result['n_edges']:,}")
                print(f"  Family homophily (RW-RW): {result['family_homophily']:.4f}")
                print(f"  RW with ≥1 RW neighbor:   {result['rw_with_rw_neighbor']:,} / {result['rw_total']:,} "
                      f"({result['rw_with_rw_neighbor']/max(result['rw_total'],1):.1%})")
                print(f"  Mean RW neighbor density:  {result['rw_neighbor_density_mean']:.4f}")

                all_results[key] = result

    # Summary table
    print(f"\n{'='*72}")
    print("SUMMARY TABLE")
    print(f"{'='*72}")
    print(f"  {'Config':>30s}  {'Binary':>8s}  {'Family':>8s}  "
          f"{'RW-RW':>8s}  {'Density':>8s}")
    for key, r in all_results.items():
        print(f"  {key:>30s}  {r['binary_homophily']:8.4f}  "
              f"{r['family_homophily']:8.4f}  "
              f"{r['rw_rw_edges']:>8,}  "
              f"{r['rw_neighbor_density_mean']:8.4f}")

    with open(args.results_out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.results_out}")


if __name__ == "__main__":
    main()
