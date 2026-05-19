"""Paper figures for the Physica A submission (VG_Article).

Generates two figures for the final paper:
1. ``fig_innovations_4markets.pdf`` — time series + KDE vs Gaussian (4 markets)
2. ``fig_nvg_showcase_4markets.pdf`` — NVG arc representation on an 80-obs
   window around the local maximum of each of the four markets.

Output written under ``results/figs_paper/``.
"""

import os
import sys

import warnings

import matplotlib.pyplot as plt
import numpy as np
from arch import arch_model
from matplotlib.patches import Arc
from scipy.stats import gaussian_kde, norm
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import preprocess, load_series
from innovations import compute_innovations, ALPHA_TCN
from visibility_graph import build_nvg


def standardise_garch(eps):
    """Fit GARCH(1,1) Gauss on eps and return z = eps/sigma."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    sigma = np.asarray(res.conditional_volatility)
    return eps / sigma

LOESS_BANDWIDTHS = [0.05, 0.10, 0.20]


OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figs_paper")
os.makedirs(OUT_DIR, exist_ok=True)

MARKETS = ["PSV", "PUN", "HH", "PJM"]
LABELS = {
    "PSV": "PSV (IT gas)",
    "PUN": "PUN (IT power)",
    "HH":  "HH (US gas)",
    "PJM": "PJM (US power)",
}
WINDOW = 80


def load_innovations():
    """Load the innovations ``eps_t`` for the 4 markets."""
    out = {}
    for m in MARKETS:
        data = preprocess(m)
        eps = compute_innovations(data["detrended"], ALPHA_TCN[m])
        out[m] = eps
    return out


# ============================================================================
# Figure 1 — innovations 4 markets
# ============================================================================

def fig_innovations(eps_dict, save_path):
    """
    4×3 grid for each market (row):
      col 0: log-price + 3 LOESS trends (bandwidths in LOESS_BANDWIDTHS)
      col 1: time series of innovations eps_t
      col 2: KDE vs Gaussian (semi-log)
    """
    fig, axes = plt.subplots(4, 3, figsize=(15, 10),
                             gridspec_kw={"width_ratios": [1.6, 2.2, 1]})

    loess_colors = ["#1f77b4", "crimson", "darkorange"]   # h=0.05, 0.10, 0.20
    loess_styles = [":", "-", "--"]

    for row, m in enumerate(MARKETS):
        eps = eps_dict[m].values
        T_eps = len(eps)

        # ---------- LOESS trends ---------------------------------------------
        ax = axes[row, 0]
        prices = load_series(m).values
        log_p = np.log(prices)
        x_grid = np.arange(len(log_p))
        ax.plot(x_grid, log_p, color="black", lw=0.5, alpha=0.55,
                label=r"$\log P_t$" if row == 0 else None)
        for h, c, ls in zip(LOESS_BANDWIDTHS, loess_colors, loess_styles):
            trend = lowess(log_p, x_grid, frac=h, return_sorted=False)
            lab = (rf"LOESS $h={h:.2f}$" if row == 0 else None)
            ax.plot(x_grid, trend, color=c, lw=1.6, ls=ls, label=lab)
        ax.set_xlim(0, len(log_p) - 1)
        ax.set_ylabel(r"$\log P_t$")
        if row == 3:
            ax.set_xlabel("Time index")
        ax.set_title(f"{LABELS[m]}", loc="left", fontsize=11, fontweight="bold")
        if row == 0:
            ax.legend(fontsize=8, loc="best", ncol=2)

        # ---------- Innovations time series ----------------------------------
        ax = axes[row, 1]
        ax.plot(np.arange(T_eps), eps, color="steelblue", lw=0.6)
        ax.axhline(0, color="black", lw=0.5, ls="--", alpha=0.5)
        ax.set_xlim(0, T_eps - 1)
        ax.set_ylabel(r"$\varepsilon_t$")
        if row == 3:
            ax.set_xlabel("Time index $t$")
        # Annotate moments
        s = eps.std()
        sk = ((eps - eps.mean()) ** 3).mean() / s ** 3
        ku = ((eps - eps.mean()) ** 4).mean() / s ** 4
        ax.text(0.99, 0.95,
                f"$\\sigma$={s:.3f}\n$\\gamma_1$={sk:+.2f}\n$\\kappa$={ku:.1f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec="grey", alpha=0.85))

        # ---------- KDE vs Gaussian -----------------------------------------
        ax = axes[row, 2]
        kde = gaussian_kde(eps, bw_method="scott")
        x_lo, x_hi = np.percentile(eps, [0.5, 99.5])
        x_range = max(abs(x_lo), abs(x_hi)) * 1.15
        x = np.linspace(-x_range, x_range, 400)
        ax.plot(x, kde(x), color="steelblue", lw=1.6,
                label="Empirical KDE" if row == 0 else None)
        ax.plot(x, norm.pdf(x, loc=eps.mean(), scale=s),
                color="red", lw=1.2, ls="--",
                label="Gaussian" if row == 0 else None)
        ax.set_xlim(-x_range, x_range)
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(kde(x).min(), 1e-4))
        if row == 3:
            ax.set_xlabel(r"$\varepsilon_t$")
        ax.set_ylabel("Density")
        if row == 0:
            ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.savefig(save_path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================================
# Figure 2 — NVG showcase 4 markets
# ============================================================================

def find_window(eps, window_size=WINDOW):
    """Trova window centrata sul massimo locale assoluto, evitando bordi."""
    T = len(eps)
    half = window_size // 2
    idx_max = int(np.argmax(np.abs(eps)))
    start = max(0, idx_max - half)
    end = start + window_size
    if end > T:
        end = T
        start = T - window_size
    return start, end


def draw_arc_nvg(ax, eps_window, color_palette="plasma",
                 min_span=3):
    """
    Draw NVG arc representation on ax.
    Bottom: bars showing eps values (red=positive, blue=negative).
    Top: arcs representing visibility edges with span >= min_span,
    colored by edge length, height scaled with temporal distance.
    """
    G = build_nvg(eps_window)
    N = len(eps_window)
    eps_max = np.abs(eps_window).max()

    # --- Bars (innovations) ---------------------------------------------------
    bar_height_scale = 0.55  # bars confined to the lower half; arcs fill the upper
    ax.bar(np.arange(N), eps_window * bar_height_scale,
           width=0.78,
           color=["crimson" if v > 0 else "steelblue" for v in eps_window],
           edgecolor="black", linewidth=0.25, alpha=0.85, zorder=2)
    ax.axhline(0, color="black", lw=0.5, zorder=3)

    # --- Arcs ----------------------------------------------------------------
    cmap = plt.get_cmap(color_palette)
    arc_baseline = eps_max * bar_height_scale + eps_max * 0.05
    arc_height_max = eps_max * 1.85  # ceiling height

    edges = [(min(i, j), max(i, j)) for i, j in G.edges()]
    edges.sort(key=lambda e: e[1] - e[0])  # short edges first, long ones on top

    for (i, j) in edges:
        span = j - i
        if span < min_span:
            continue
        center = (i + j) / 2
        # Sqrt-scaled height: more visual spread on short arcs
        height = arc_height_max * np.sqrt(span / N)
        # Color encode temporal distance
        c = cmap((span - min_span) / max(N - min_span, 1))
        # Wider line for longer arcs (more visible)
        lw = 0.6 + 0.9 * (span / N)
        # More transparent for short arcs (avoid saturation)
        alpha = 0.35 + 0.45 * (span / N)
        arc = Arc((center, arc_baseline),
                  width=span, height=height,
                  theta1=0, theta2=180,
                  color=c, lw=lw, alpha=alpha, zorder=1)
        ax.add_patch(arc)

    ax.set_xlim(-1, N)
    ax.set_ylim(-eps_max * bar_height_scale * 1.25,
                arc_baseline + arc_height_max * 0.55)
    ax.set_xticks([])
    return G


def fig_nvg_showcase(eps_dict, save_path):
    """
    2×2 grid: arc representation of the z-NVG (operational substrate of
    NVG-GARCH) on a 60-observation window per market, selected around
    the local extreme of the standardised residual series.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    win_size = 60
    for idx, m in enumerate(MARKETS):
        row, col = idx // 2, idx % 2
        ax = axes[row, col]

        eps = eps_dict[m].values
        z = standardise_garch(eps)
        start, end = find_window(z, win_size)
        z_w = z[start:end]

        G = draw_arc_nvg(ax, z_w)

        ax.set_ylabel(r"$z_t$", fontsize=10)
        ax.set_title(
            f"{LABELS[m]}  —  window $[{start},\\,{end-1}]$\n"
            f"$|E|={G.number_of_edges()}$, "
            f"$\\langle k\\rangle={2*G.number_of_edges()/G.number_of_nodes():.2f}$, "
            f"$k_{{\\max}}={max(dict(G.degree()).values())}$",
            loc="left", fontsize=10, fontweight="bold")

        if row == 1:
            ax.set_xlabel("Time index within window", fontsize=10)
            ax.set_xticks(np.arange(0, win_size + 1, 10))
        else:
            ax.set_xticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.savefig(save_path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Generating paper figures for VG_Article (Physica A)")
    print("=" * 60)

    print("\n[1] Loading innovations from preprocessing pipeline...")
    eps_dict = load_innovations()
    for m in MARKETS:
        print(f"    {m}: T={len(eps_dict[m])}, "
              f"std={eps_dict[m].std():.4f}, "
              f"kurt={eps_dict[m].kurt() + 3:.2f}")

    print("\n[2] Generating fig_innovations_4markets...")
    fig_innovations(eps_dict, os.path.join(OUT_DIR, "fig_innovations_4markets.pdf"))

    print("\n[3] Generating fig_nvg_showcase_4markets...")
    fig_nvg_showcase(eps_dict, os.path.join(OUT_DIR, "fig_nvg_showcase_4markets.pdf"))

    print("\nDone. Figures in:")
    print(f"  {OUT_DIR}")
