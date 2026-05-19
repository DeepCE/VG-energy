"""Dual structural characterisation: epsilon-NVG vs z-NVG (post-GARCH).

For each market:
  - epsilon-NVG: AR(1) innovations (original Section 3 input)
  - z-NVG:       standardised GARCH(1,1) Gaussian residuals

Metrics computed for both graphs:
  edges, mean_deg, max_deg, clustering, assortativity, mean_distance,
  power-law gamma + p_KS (Clauset 2009), HVG decay lambda, DFA Hurst.

Output:
  results/network/network_metrics_dual.csv
  results/figs_paper/fig_degree_log_dual.pdf
  results/figs_paper/fig_hvg_vs_iid_dual.pdf
  results/figs_paper/fig_dfa_dual.pdf
  results/figs_paper/tab_network_dual.tex
"""

import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN
from visibility_graph import (build_nvg, build_hvg, degree_sequence,
                                compute_metrics, fit_hvg_exponential)
from network_analysis import fit_powerlaw_clauset, dfa

OUT_DIR = Path(__file__).parent.parent / "results" / "figs_paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MARKETS = ["PSV", "PUN", "HH", "PJM"]
LABELS = {"PSV": "PSV (IT gas)", "PUN": "PUN (IT power)",
          "HH":  "HH (US gas)",  "PJM": "PJM (US power)"}
SERIES_LABELS = {"z": r"$z$-NVG", "eps": r"$\varepsilon$-NVG"}
SERIES_COLORS = {"z": "steelblue", "eps": "darkorange"}
SERIES_MARKERS = {"z": "o", "eps": "^"}
# z is primary (the substrate of the NVG-GARCH model);
# eps is comparison (the raw-innovation NVG, sanity check)
SERIES_ORDER = ["z", "eps"]


# ============================================================================
# GARCH wrap to obtain z_t
# ============================================================================

def standardise_garch(eps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(eps, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
        res = am.fit(disp="off", show_warning=False)
    sigma = np.asarray(res.conditional_volatility)
    z = eps / sigma
    return z, sigma


# ============================================================================
# Per-market analysis (returns dict for both eps and z)
# ============================================================================

def analyse(market):
    print(f"\n[{market}]")
    data = preprocess(market)
    eps = compute_innovations(data["detrended"], ALPHA_TCN[market]).values
    z, _ = standardise_garch(eps)
    X_t = data["detrended"].values
    print(f"  T(eps)={len(eps)}  T(z)={len(z)}  T(X_t)={len(X_t)}")

    out = {"market": market, "X_t": X_t, "series": {}}
    for tag, series in [("eps", eps), ("z", z)]:
        print(f"  --> NVG/HVG on {tag} ...", end=" ", flush=True)
        G_nvg = build_nvg(series)
        G_hvg = build_hvg(series)
        nvg_m = compute_metrics(G_nvg, "NVG")
        hvg_m = compute_metrics(G_hvg, "HVG")
        deg_nvg = degree_sequence(G_nvg)
        deg_hvg = degree_sequence(G_hvg)
        pl = fit_powerlaw_clauset(deg_nvg)
        scales, F, H = dfa(series, scale_min=8, scale_max=len(series) // 4)
        out["series"][tag] = {
            "series":     series,
            "nvg_m":      nvg_m,
            "hvg_m":      hvg_m,
            "deg_nvg":    deg_nvg,
            "deg_hvg":    deg_hvg,
            "pl":         pl,
            "dfa":        (scales, F, H),
        }
        print(f"|E|={nvg_m['M']}  C={nvg_m['clustering']:.3f}  "
              f"gamma={pl['gamma']:.2f}  H={H:.3f}")

    # DFA also on X_t
    sX, FX, HX = dfa(X_t, scale_min=8, scale_max=len(X_t) // 4)
    out["dfa_X"] = (sX, FX, HX)
    return out


# ============================================================================
# Plots — overlay eps vs z
# ============================================================================

def plot_degree_log(results, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    layout = list(zip(MARKETS, axes.flat))
    for m, ax in layout:
        r = results[m]
        for tag in SERIES_ORDER:
            d = r["series"][tag]["deg_nvg"]
            kv, ct = np.unique(d, return_counts=True)
            p = ct / ct.sum()
            ax.loglog(kv, p, SERIES_MARKERS[tag], ms=4, alpha=0.85,
                      color=SERIES_COLORS[tag],
                      label=SERIES_LABELS[tag])
            pl = r["series"][tag]["pl"]
            if not np.isnan(pl["gamma"]):
                kmin = pl["kmin"]
                gamma = pl["gamma"]
                k_range = np.arange(kmin, kv.max() + 1)
                tail_mass = (d >= kmin).mean()
                unnorm = (k_range / (kmin - 0.5)) ** (-gamma)
                p_fit = unnorm * tail_mass / unnorm.sum()
                ax.loglog(k_range, p_fit, "-",
                          color=SERIES_COLORS[tag], lw=1.2, alpha=0.7,
                          label=fr"PL $\gamma={gamma:.2f}$")
        ax.set_xlabel("Degree $k$")
        ax.set_ylabel("$P(k)$")
        ax.set_title(LABELS[m], fontsize=10)
        ax.legend(fontsize=7.5, ncol=2)
        ax.grid(True, alpha=0.3, which="both")
    fig.suptitle(r"NVG degree distribution: $z$-NVG (primary, "
                 r"NVG-GARCH substrate) vs $\varepsilon$-NVG (raw "
                 r"innovations)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.savefig(str(out_path).replace(".pdf", ".png"), dpi=180,
                bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_hvg_vs_iid(results, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    layout = list(zip(MARKETS, axes.flat))
    for m, ax in layout:
        r = results[m]
        for tag in SERIES_ORDER:
            d = r["series"][tag]["deg_hvg"]
            kv, ct = np.unique(d, return_counts=True)
            p = ct / ct.sum()
            ax.semilogy(kv, p, SERIES_MARKERS[tag], ms=5, alpha=0.85,
                        color=SERIES_COLORS[tag],
                        label=SERIES_LABELS[tag])
        # i.i.d. benchmark Luque
        k_range = np.arange(2, 22)
        p_iid = (1 / 3) * (2 / 3) ** (k_range - 2)
        ax.semilogy(k_range, p_iid, "--", color="red", lw=1.4,
                    label=r"i.i.d. $\frac{1}{3}(2/3)^{k-2}$")
        ax.set_xlabel("Degree $k$")
        ax.set_ylabel("$P(k)$")
        ax.set_title(LABELS[m], fontsize=10)
        ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3)
    fig.suptitle(r"HVG degree distribution: $z$-HVG (primary) vs "
                 r"$\varepsilon$-HVG vs i.i.d.\ benchmark "
                 r"(Luque et al. 2009)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.savefig(str(out_path).replace(".pdf", ".png"), dpi=180,
                bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_dfa(results, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    layout = list(zip(MARKETS, axes.flat))
    for m, ax in layout:
        r = results[m]
        # X_t (reference: detrended log-price)
        sX, FX, HX = r["dfa_X"]
        valid = ~np.isnan(FX) & (FX > 0)
        ax.loglog(sX[valid], FX[valid], "s-", color="black", ms=4, lw=1.0,
                  label=fr"$X_t$  $H={HX:.3f}$")
        # z (primary: NVG-GARCH substrate)
        s_z, F_z, H_z = r["series"]["z"]["dfa"]
        valid = ~np.isnan(F_z) & (F_z > 0)
        ax.loglog(s_z[valid], F_z[valid], "o-",
                  color=SERIES_COLORS["z"], ms=4, lw=1.0,
                  label=fr"$z_t$  $H={H_z:.3f}$")
        # eps (comparison: raw innovations)
        s_e, F_e, H_e = r["series"]["eps"]["dfa"]
        valid = ~np.isnan(F_e) & (F_e > 0)
        ax.loglog(s_e[valid], F_e[valid], "^-",
                  color=SERIES_COLORS["eps"], ms=4, lw=1.0,
                  label=fr"$\varepsilon_t$  $H={H_e:.3f}$")
        ax.set_xlabel("Scale $s$ (days)")
        ax.set_ylabel("$F(s)$")
        ax.set_title(LABELS[m], fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which="both")
    fig.suptitle(r"DFA scaling: detrended log-price $X_t$, "
                 r"GARCH-standardised residuals $z_t$ (NVG-GARCH "
                 r"substrate), innovations $\varepsilon_t$", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.savefig(str(out_path).replace(".pdf", ".png"), dpi=180,
                bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ============================================================================
# Tables
# ============================================================================

def write_tables(results, out_csv, out_tex):
    rows = []
    for m in MARKETS:
        r = results[m]
        for tag in SERIES_ORDER:
            s = r["series"][tag]
            n = s["nvg_m"]; h = s["hvg_m"]; pl = s["pl"]
            _, _, H = s["dfa"]
            rows.append({
                "market":      m,
                "series":      tag,
                "edges":       n["M"],
                "mean_deg":    n["mean_degree"],
                "max_deg":     n["max_degree"],
                "C":           n["clustering"],
                "r":           n["assortativity"],
                "mean_dist":   n["mean_distance"],
                "gamma":       pl["gamma"],
                "kmin":        pl["kmin"],
                "p_KS":        pl["p_value"],
                "hvg_lambda":  h["lambda"],
                "H":           H,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv}")

    # LaTeX (compact, two rows per market)
    def fmt(x, p=3, sign=False):
        if pd.isna(x): return "--"
        return f"{x:+.{p}f}" if sign else f"{x:.{p}f}"

    lines = [
        r"\begin{table}[H]",
        r"\caption{Topological metrics of the $z$-NVG "
        r"(GARCH-standardised residuals; the operational substrate of "
        r"the NVG-GARCH model) and of the $\varepsilon$-NVG (raw AR(1) "
        r"innovations; reported for comparison) for the four markets. "
        r"$|E|$: edges; $\bar k$: mean degree; "
        r"$k_{\max}$: maximum degree; $C$: clustering coefficient; $r$: "
        r"degree assortativity; $\gamma$: power-law exponent (fitted above "
        r"$k_{\min}$ via Clauset et al.~\cite{clauset2009}); $p_{KS}$: "
        r"bootstrap KS $p$-value; $\hat\lambda$: HVG exponential decay "
        r"rate ($\lambda_{\text{iid}}=\ln(3/2)\simeq 0.4055$); "
        r"$H$: DFA Hurst exponent on the corresponding series.}",
        r"\label{tab:network-dual}",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"Market & Graph & $|E|$ & $\bar k$ & $k_{\max}$ & $C$ & $r$ & "
        r"$\gamma$ & $p_{KS}$ & $\hat\lambda$ & $H$ \\",
        r"\midrule",
    ]
    cur = None
    for _, row in df.iterrows():
        m = row["market"]
        m_show = m if m != cur else r""
        cur = m
        lines.append(
            f"{m_show} & {SERIES_LABELS[row['series']].replace('$', '$')} "
            f"& {int(row['edges'])} & {fmt(row['mean_deg'], 2)} "
            f"& {int(row['max_deg'])} & {fmt(row['C'], 3)} "
            f"& {fmt(row['r'], 3, sign=True)} "
            f"& {fmt(row['gamma'], 2)} "
            f"& {fmt(row['p_KS'], 2)} "
            f"& {fmt(row['hvg_lambda'], 3)} "
            f"& {fmt(row['H'], 3)} \\\\"
        )
        if row["series"] == "eps" and m != "PJM":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_tex.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: {out_tex}")


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 72)
    print("Dual NVG/HVG analysis: epsilon-NVG vs z-NVG (post-GARCH)")
    print("=" * 72)

    results = {m: analyse(m) for m in MARKETS}

    print("\nGenerating tables and figures...")
    write_tables(results,
                 OUT_DIR / "network_metrics_dual.csv",
                 OUT_DIR / "tab_network_dual.tex")
    plot_degree_log(results, OUT_DIR / "fig_degree_log_dual.pdf")
    plot_hvg_vs_iid(results, OUT_DIR / "fig_hvg_vs_iid_dual.pdf")
    plot_dfa(results, OUT_DIR / "fig_dfa_dual.pdf")

    # Summary table
    print("\n" + "=" * 72)
    print("Summary (eps vs z):")
    print("=" * 72)
    rows = []
    for m in MARKETS:
        for tag in SERIES_ORDER:
            s = results[m]["series"][tag]
            rows.append({
                "market":   m,
                "graph":    tag,
                "|E|":      s["nvg_m"]["M"],
                "<k>":      f"{s['nvg_m']['mean_degree']:.2f}",
                "k_max":    s["nvg_m"]["max_degree"],
                "C":        f"{s['nvg_m']['clustering']:.3f}",
                "r":        f"{s['nvg_m']['assortativity']:+.3f}",
                "gamma":    f"{s['pl']['gamma']:.2f}"
                            if not np.isnan(s['pl']['gamma']) else "--",
                "p_KS":     f"{s['pl']['p_value']:.2f}"
                            if not np.isnan(s['pl']['p_value']) else "--",
                "hvg_lam":  f"{s['hvg_m']['lambda']:.3f}",
                "H":        f"{s['dfa'][2]:.3f}",
            })
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
