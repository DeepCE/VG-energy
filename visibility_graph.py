"""
Visibility Graph construction and topological metrics.

Implements:
  - Natural Visibility Graph (NVG): O(N^2) algorithm
  - Horizontal Visibility Graph (HVG): O(N^2) with early termination

Key metric for alpha estimation: average temporal distance of edges.
"""

import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import expon, linregress
import matplotlib.pyplot as plt
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_nvg(y: np.ndarray) -> nx.Graph:
    """
    Build Natural Visibility Graph from time series y.

    Two nodes i and j (i < j) are connected iff for all k in (i, j):
        y[k] < y[i] + (y[j] - y[i]) / (j - i) * (k - i)
    Equivalently (for unit time steps):
        (y[k] - y[i]) / (k - i) < (y[j] - y[i]) / (j - i)

    O(N^2) algorithm: for each i, track the maximum slope seen so far.
    """
    N = len(y)
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N - 1):
        G.add_edge(i, i + 1, distance=1)
        max_slope = (y[i + 1] - y[i])          # slope * 1 (denominator = 1)
        for j in range(i + 2, N):
            slope_ij = (y[j] - y[i]) / (j - i)
            if slope_ij > max_slope:
                G.add_edge(i, j, distance=j - i)
            max_slope = max(max_slope, slope_ij)

    return G


def build_hvg(y: np.ndarray) -> nx.Graph:
    """
    Build Horizontal Visibility Graph from time series y.

    Two nodes i and j (i < j) are connected iff:
        min(y[i], y[j]) > max(y[k] for k in (i, j))

    O(N^2) with early termination: once max_between >= y[i],
    no further j can be visible from i.
    """
    N = len(y)
    G = nx.Graph()
    G.add_nodes_from(range(N))

    for i in range(N - 1):
        G.add_edge(i, i + 1, distance=1)
        max_between = -np.inf
        for j in range(i + 2, N):
            max_between = max(max_between, y[j - 1])
            if min(y[i], y[j]) > max_between:
                G.add_edge(i, j, distance=j - i)
            if max_between >= y[i]:
                break

    return G

# ---------------------------------------------------------------------------
# Topological metrics
# ---------------------------------------------------------------------------

def edge_distances(G: nx.Graph) -> np.ndarray:
    """Return array of temporal distances |i - j| for all edges."""
    return np.array([d["distance"] for _, _, d in G.edges(data=True)])


def degree_sequence(G: nx.Graph) -> np.ndarray:
    """Return degree sequence as array."""
    return np.array([d for _, d in G.degree()])


def fit_hvg_exponential(G: nx.Graph) -> dict:
    """
    Fit exponential distribution P(k) ~ exp(-lambda * k) to HVG degree sequence.
    Benchmark for iid: lambda_iid = ln(3/2) ≈ 0.405 (Luque et al. 2009).

    Uses MLE of exponential: lambda_hat = 1 / (mean(k) - k_min + 1)
    after shifting degrees to start from 0.
    """
    degrees = degree_sequence(G)
    # HVG degrees start at 2 (each node connected to at least 2 neighbours)
    k_min = 2
    shifted = degrees - k_min          # shift so minimum is 0
    lam_hat = 1.0 / (shifted.mean() + 1)   # MLE of geometric (discrete exponential)
    lam_iid = np.log(3 / 2)           # theoretical benchmark for iid
    return {
        "lambda":     lam_hat,
        "lambda_iid": lam_iid,
        "delta_lambda": lam_hat - lam_iid,   # positive = closer to iid (fast MR)
        "mean_degree": degrees.mean(),
        "mean_degree_iid": 4.0,              # theoretical for iid
    }


def compute_metrics(G: nx.Graph, graph_type: str = "NVG") -> dict:
    """
    Compute all topological metrics for a visibility graph.

    Parameters
    ----------
    G : nx.Graph
    graph_type : "NVG" or "HVG"

    Returns
    -------
    dict of scalar metrics
    """
    N = G.number_of_nodes()
    M = G.number_of_edges()
    degrees = degree_sequence(G)
    distances = edge_distances(G)

    metrics = {
        "graph_type":       graph_type,
        "N":                N,
        "M":                M,
        "density":          2 * M / (N * (N - 1)),
        "mean_degree":      degrees.mean(),
        "max_degree":       degrees.max(),
        "std_degree":       degrees.std(),
        "mean_distance":    distances.mean(),
        "median_distance":  np.median(distances),
        "std_distance":     distances.std(),
        "frac_dist1":       (distances == 1).mean(),
        "frac_dist_le5":    (distances <= 5).mean(),
        "clustering":       nx.average_clustering(G),
        "assortativity":    nx.degree_assortativity_coefficient(G),
    }

    if graph_type == "HVG":
        exp_fit = fit_hvg_exponential(G)
        metrics.update(exp_fit)

    return metrics


def summary_table(metrics_dict: dict) -> pd.DataFrame:
    """Build summary DataFrame from metrics dict keyed by market name."""
    rows = []
    for market, m in metrics_dict.items():
        row = {"market": market}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows).set_index("market")

# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------

def plot_degree_distribution(G: nx.Graph, market: str, graph_type: str,
                              save: bool = True):
    """Log-scale degree distribution with exponential fit (HVG) or power-law fit (NVG)."""
    degrees = degree_sequence(G)
    k_vals, counts = np.unique(degrees, return_counts=True)
    probs = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(k_vals, probs, "o", ms=4, color="steelblue", label="Empirical")

    if graph_type == "HVG":
        lam_iid = np.log(3 / 2)
        # Theoretical iid (Luque 2009): P(k) = (1/3)(2/3)^(k-2)
        k_range = np.arange(2, k_vals.max() + 1)
        p_iid = (1 / 3) * (2 / 3) ** (k_range - 2)
        ax.semilogy(k_range, p_iid, "--", color="red", lw=1.5,
                    label=r"i.i.d. benchmark $\lambda=\ln(3/2)$")
        exp_fit = fit_hvg_exponential(G)
        lam = exp_fit["lambda"]
        p_fit = (1 - np.exp(-lam)) * np.exp(-lam * (k_range - 2))
        ax.semilogy(k_range, p_fit, "-", color="orange", lw=1.5,
                    label=rf"Empirical fit $\lambda={lam:.3f}$")

    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P(k)$")
    ax.set_title(f"{graph_type} degree distribution — {market}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, f"degree_dist_{graph_type}_{market}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()


def plot_edge_distance_distribution(G: nx.Graph, market: str, graph_type: str,
                                     save: bool = True):
    """Distribution of temporal edge distances."""
    distances = edge_distances(G)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"{graph_type} edge distance distribution — {market}", fontsize=12)

    # Histogram (linear scale)
    axes[0].hist(distances, bins=50, color="steelblue", edgecolor="none", density=True)
    axes[0].axvline(distances.mean(), color="red", lw=1.5,
                    label=f"Mean = {distances.mean():.1f}")
    axes[0].set_xlabel("Temporal distance $|i - j|$")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Linear scale")
    axes[0].legend(fontsize=8)

    # Histogram (log scale)
    bins = np.logspace(0, np.log10(distances.max()), 40)
    axes[1].hist(distances, bins=bins, color="steelblue", edgecolor="none", density=True)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Temporal distance $|i - j|$ (log)")
    axes[1].set_ylabel("Density (log)")
    axes[1].set_title("Log-log scale")

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, f"edge_dist_{graph_type}_{market}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()


def plot_metrics_comparison(nvg_metrics: dict, hvg_metrics: dict,
                             save: bool = True):
    """Bar chart comparing key metrics across markets for NVG and HVG."""
    markets = list(nvg_metrics.keys())
    x = np.arange(len(markets))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Mean temporal distance
    nvg_dist = [nvg_metrics[m]["mean_distance"] for m in markets]
    hvg_dist = [hvg_metrics[m]["mean_distance"] for m in markets]
    axes[0].bar(x - width/2, nvg_dist, width, label="NVG", color="steelblue")
    axes[0].bar(x + width/2, hvg_dist, width, label="HVG", color="coral")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(markets)
    axes[0].set_ylabel("Mean edge distance (days)")
    axes[0].set_title("Mean temporal distance of connections")
    axes[0].legend()

    # HVG lambda vs iid benchmark
    hvg_lam = [hvg_metrics[m]["lambda"] for m in markets]
    lam_iid = hvg_metrics[markets[0]]["lambda_iid"]
    axes[1].bar(x, hvg_lam, color="steelblue", label=r"Empirical $\hat{\lambda}$")
    axes[1].axhline(lam_iid, color="red", lw=1.5, ls="--",
                    label=rf"i.i.d. $\lambda={lam_iid:.3f}$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(markets)
    axes[1].set_ylabel(r"$\hat{\lambda}$")
    axes[1].set_title(r"HVG exponential parameter $\hat{\lambda}$")
    axes[1].legend()

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, "metrics_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from preprocessing import preprocess, MARKETS

    print("=" * 60)
    print("Visibility Graph construction — VG mean reversion paper")
    print("=" * 60)

    nvg_metrics = {}
    hvg_metrics = {}

    for key in MARKETS:
        print(f"\n[{key}] {MARKETS[key]['label']}")
        data = preprocess(key)
        y = data["detrended"].values

        # Build graphs
        print("  Building NVG...", end=" ", flush=True)
        G_nvg = build_nvg(y)
        print("done.")

        print("  Building HVG...", end=" ", flush=True)
        G_hvg = build_hvg(y)
        print("done.")

        # Compute metrics
        nvg_metrics[key] = compute_metrics(G_nvg, "NVG")
        hvg_metrics[key] = compute_metrics(G_hvg, "HVG")

        # Print key metrics
        nm = nvg_metrics[key]
        hm = hvg_metrics[key]
        print(f"  NVG: edges={nm['M']}, mean_deg={nm['mean_degree']:.2f}, "
              f"max_deg={nm['max_degree']}, mean_dist={nm['mean_distance']:.2f}")
        print(f"  HVG: edges={hm['M']}, mean_deg={hm['mean_degree']:.2f}, "
              f"lambda={hm['lambda']:.4f} (iid={hm['lambda_iid']:.4f}), "
              f"mean_dist={hm['mean_distance']:.2f}")

        # Plots
        plot_degree_distribution(G_nvg, key, "NVG")
        plot_degree_distribution(G_hvg, key, "HVG")
        plot_edge_distance_distribution(G_nvg, key, "NVG")
        plot_edge_distance_distribution(G_hvg, key, "HVG")

    # Summary tables
    print("\n" + "=" * 60)
    print("NVG — Summary")
    print("=" * 60)
    nvg_df = summary_table(nvg_metrics)
    cols = ["N", "M", "mean_degree", "max_degree", "mean_distance",
            "median_distance", "clustering", "assortativity"]
    print(nvg_df[cols].to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 60)
    print("HVG — Summary")
    print("=" * 60)
    hvg_df = summary_table(hvg_metrics)
    cols_hvg = ["N", "M", "mean_degree", "max_degree", "mean_distance",
                "lambda", "lambda_iid", "clustering", "assortativity"]
    print(hvg_df[cols_hvg].to_string(float_format=lambda x: f"{x:.4f}"))

    # Comparison plot
    plot_metrics_comparison(nvg_metrics, hvg_metrics)

    # Save metrics to CSV
    nvg_df.to_csv(os.path.join(OUT_DIR, "nvg_metrics.csv"))
    hvg_df.to_csv(os.path.join(OUT_DIR, "hvg_metrics.csv"))
    print("\nMetrics saved to results/")
