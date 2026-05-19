"""
Compute innovations eps_t = X_t - (1 - alpha_hat) * X_{t-1}
using alpha estimates from the TCN paper.

Also computes descriptive statistics and compares empirical HVG
degree distribution against the analytical iid benchmark (Luque 2009).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from preprocessing import preprocess, MARKETS
from visibility_graph import build_hvg, build_nvg, edge_distances, degree_sequence

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# alpha estimates from TCN paper (Table real_data)
# ---------------------------------------------------------------------------

ALPHA_TCN = {
    "PSV": 0.0975,
    "PUN": 0.2857,
    "HH":  0.1996,
    "PJM": 0.3540,
}

# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def compute_innovations(detrended: pd.Series, alpha: float) -> pd.Series:
    """
    eps_t = X_t - (1 - alpha) * X_{t-1}   for t = 1, ..., T-1

    Parameters
    ----------
    detrended : pd.Series  (X_t, detrended log-price)
    alpha     : float      (mean-reversion speed from TCN)

    Returns
    -------
    pd.Series of innovations, length T-1
    """
    X = detrended.values
    eps = X[1:] - (1.0 - alpha) * X[:-1]
    return pd.Series(eps, index=detrended.index[1:], name="eps")


def describe_innovations(eps: pd.Series) -> pd.Series:
    """Descriptive statistics of innovations (Pearson kurtosis)."""
    return pd.Series({
        "T":       len(eps),
        "mean":    eps.mean(),
        "std":     eps.std(),
        "skew":    eps.skew(),
        "kurt":    eps.kurt() + 3,   # Pearson kurtosis
        "min":     eps.min(),
        "max":     eps.max(),
    })


def hvg_iid_benchmark(k_max: int) -> np.ndarray:
    """
    Analytical HVG degree distribution for iid processes (Luque et al. 2009):
        P(k) = (1/3) * (2/3)^(k-2),  k >= 2
    """
    k = np.arange(2, k_max + 1)
    return (1.0 / 3.0) * (2.0 / 3.0) ** (k - 2)

# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------

def plot_innovations(eps: pd.Series, market: str, save: bool = True):
    """Time series and histogram of innovations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Innovations $\\varepsilon_t$ — {market} "
                 f"($\\hat{{\\alpha}}$ = {ALPHA_TCN[market]})", fontsize=12)

    axes[0].plot(eps.index, eps.values, color="steelblue", lw=0.7)
    axes[0].axhline(0, color="red", lw=0.8, ls="--")
    axes[0].set_title("Time series")
    axes[0].set_ylabel("$\\varepsilon_t$")

    axes[1].hist(eps.values, bins=60, color="steelblue",
                 edgecolor="none", density=True)
    axes[1].set_title("Histogram")
    axes[1].set_xlabel("$\\varepsilon_t$")
    axes[1].set_ylabel("Density")

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, f"innovations_{market}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"    Saved: {path}")
    plt.close()


def plot_hvg_vs_benchmark(eps: pd.Series, market: str, save: bool = True):
    """
    HVG degree distribution of innovations vs analytical iid benchmark.
    Deviations from the benchmark reveal non-iid structure in eps_t.
    """
    G_hvg  = build_hvg(eps.values)
    degrees = degree_sequence(G_hvg)
    k_vals, counts = np.unique(degrees, return_counts=True)
    probs = counts / counts.sum()

    k_max    = max(k_vals.max(), 20)
    k_bench  = np.arange(2, k_max + 1)
    p_bench  = hvg_iid_benchmark(k_max)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(k_vals, probs, "o", ms=5, color="steelblue",
                label="Empirical $P(k)$")
    ax.semilogy(k_bench, p_bench, "--", color="red", lw=1.5,
                label=r"i.i.d. benchmark $P(k)=\frac{1}{3}\left(\frac{2}{3}\right)^{k-2}$")

    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P(k)$")
    ax.set_title(f"HVG degree distribution of $\\varepsilon_t$ — {market}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, f"hvg_benchmark_{market}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"    Saved: {path}")
    plt.close()

    return G_hvg, degrees

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Innovations  eps_t = X_t - (1-alpha)*X_{t-1}")
    print("=" * 60)

    stats_rows = []
    hvg_rows   = []

    for key in MARKETS:
        alpha = ALPHA_TCN[key]
        print(f"\n[{key}]  alpha_TCN = {alpha}")

        data = preprocess(key)
        eps  = compute_innovations(data["detrended"], alpha)

        # Save innovations
        out_path = os.path.join(OUT_DIR, f"innovations_{key}.csv")
        eps.to_csv(out_path, header=True)

        # Statistics
        st = describe_innovations(eps)
        stats_rows.append(st.rename(key))
        print(st.to_string())

        # Plots
        plot_innovations(eps, key)
        G_hvg, degrees = plot_hvg_vs_benchmark(eps, key)

        # HVG summary
        lam_emp = 1.0 / (degrees.mean() - 2 + 1)   # MLE geometric
        lam_iid = np.log(3.0 / 2.0)
        hvg_rows.append({
            "market":       key,
            "mean_degree":  degrees.mean(),
            "lambda_emp":   lam_emp,
            "lambda_iid":   lam_iid,
            "delta_lambda": lam_emp - lam_iid,
        })
        print(f"    HVG: mean_deg={degrees.mean():.3f}, "
              f"lambda={lam_emp:.4f} (iid={lam_iid:.4f})")

    # Summary tables
    stats_df = pd.DataFrame(stats_rows).T
    print("\n" + "=" * 60)
    print("Summary — innovations eps_t")
    print("=" * 60)
    print(stats_df.to_string(float_format=lambda x: f"{x:.4f}"))

    hvg_df = pd.DataFrame(hvg_rows).set_index("market")
    print("\n" + "=" * 60)
    print("HVG metrics vs iid benchmark")
    print("=" * 60)
    print(hvg_df.to_string(float_format=lambda x: f"{x:.4f}"))

    # Save
    stats_df.to_csv(os.path.join(OUT_DIR, "innovations_stats.csv"))
    hvg_df.to_csv(os.path.join(OUT_DIR, "innovations_hvg.csv"))
    print("\nSaved to results/")
