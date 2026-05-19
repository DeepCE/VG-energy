"""
Preprocessing pipeline for VG mean reversion paper.
Pipeline: log(P_t) -> LOESS detrending (h=0.1) -> X_t = log(P_t) - T_hat_t

Output: detrended log-price series X_t for each market (not standardised,
since standardisation is monotone and does not affect VG topology).
"""

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Market definitions
# ---------------------------------------------------------------------------
MARKETS = {
    "PSV": {
        "file":      "gas_1826.dat",
        "label":     "PSV (IT gas)",
        "start":     "2019-01-01",
        "freq":      "D",          # calendar days
        "currency":  "EUR/MWh",
    },
    "PUN": {
        "file":      "power_1826.dat",
        "label":     "PUN (IT power)",
        "start":     "2019-01-01",
        "freq":      "D",
        "currency":  "EUR/MWh",
    },
    "HH": {
        "file":      "HH_1252.dat",
        "label":     "HH (US gas)",
        "start":     "2019-01-02",  # first business day of 2019
        "freq":      "B",          # business days
        "currency":  "USD/MMBtu",
    },
    "PJM": {
        "file":      "PJM_1225.dat",
        "label":     "PJM (US power)",
        "start":     "2019-01-02",
        "end":       "2023-12-29",   # last business day of 2023; 1225 trading days
        "freq":      "B",
        "currency":  "USD/MWh",
    },
}

LOESS_BANDWIDTH = 0.10   # fraction of data used in each local fit (~6 months)

# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def load_series(market_key: str) -> pd.Series:
    """Load raw price series with date index."""
    cfg   = MARKETS[market_key]
    path  = os.path.join(DATA_DIR, cfg["file"])
    prices = np.loadtxt(path)
    if "end" in cfg:
        # Use exact start/end dates with periods interpolation (correct calendar span)
        dates = pd.date_range(start=cfg["start"], end=cfg["end"], periods=len(prices))
    else:
        dates = pd.date_range(start=cfg["start"], periods=len(prices), freq=cfg["freq"])
    return pd.Series(prices, index=dates, name=market_key)


def loess_detrend(log_prices: pd.Series, frac: float = LOESS_BANDWIDTH) -> tuple:
    """
    Apply LOESS smoothing to extract trend, return detrended series.

    Parameters
    ----------
    log_prices : pd.Series
        Log-transformed price series.
    frac : float
        LOESS bandwidth (fraction of data used per local fit).

    Returns
    -------
    trend : pd.Series
        LOESS trend estimate T_hat_t.
    detrended : pd.Series
        Residual X_t = log(P_t) - T_hat_t.
    """
    x = np.arange(len(log_prices))
    y = log_prices.values
    smoothed = lowess(y, x, frac=frac, return_sorted=False)
    trend     = pd.Series(smoothed, index=log_prices.index, name="trend")
    detrended = log_prices - trend
    detrended.name = log_prices.name
    return trend, detrended


def preprocess(market_key: str, frac: float = LOESS_BANDWIDTH) -> dict:
    """
    Full preprocessing pipeline for one market.

    Returns dict with keys:
        raw        : raw price series
        log        : log-price series
        trend      : LOESS trend
        detrended  : X_t (detrended log-price — input to VG analysis)
    """
    raw       = load_series(market_key)
    log_p     = np.log(raw)
    log_p.name = market_key
    trend, detrended = loess_detrend(log_p, frac=frac)
    return {
        "raw":       raw,
        "log":       log_p,
        "trend":     trend,
        "detrended": detrended,
    }

# ---------------------------------------------------------------------------
# Descriptive statistics on X_t
# ---------------------------------------------------------------------------

def describe_detrended(detrended: pd.Series) -> pd.Series:
    """Basic stats on detrended series X_t and its first differences."""
    dx = detrended.diff().dropna()
    stats = pd.Series({
        "T":        len(detrended),
        "mean_X":   detrended.mean(),
        "std_X":    detrended.std(),
        "mean_dX":  dx.mean(),
        "std_dX":   dx.std(),
        "skew_dX":  dx.skew(),
        "kurt_dX":  dx.kurt() + 3,   # Pearson kurtosis (Gaussian = 3)
    })
    return stats

# ---------------------------------------------------------------------------
# Diagnostic plot
# ---------------------------------------------------------------------------

def plot_preprocessing(results: dict, market_key: str, save: bool = True):
    """Four-panel preprocessing diagnostic plot."""
    cfg  = MARKETS[market_key]
    data = results[market_key]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(f"Preprocessing — {cfg['label']}", fontsize=13)

    # Panel 1: raw price
    axes[0, 0].plot(data["raw"].index, data["raw"].values, color="steelblue", lw=0.8)
    axes[0, 0].set_title("Raw price")
    axes[0, 0].set_ylabel(cfg["currency"])

    # Panel 2: log-price + LOESS trend
    axes[0, 1].plot(data["log"].index, data["log"].values,
                    color="steelblue", lw=0.8, label="log price")
    axes[0, 1].plot(data["trend"].index, data["trend"].values,
                    color="red", lw=1.5, label=f"LOESS (h={LOESS_BANDWIDTH})")
    axes[0, 1].set_title("Log-price + LOESS trend")
    axes[0, 1].legend(fontsize=8)

    # Panel 3: detrended series X_t
    axes[1, 0].plot(data["detrended"].index, data["detrended"].values,
                    color="steelblue", lw=0.8)
    axes[1, 0].axhline(0, color="red", lw=0.8, ls="--")
    axes[1, 0].set_title(r"Detrended log-price $X_t$")

    # Panel 4: first differences (log-returns)
    dx = data["detrended"].diff().dropna()
    axes[1, 1].plot(dx.index, dx.values, color="steelblue", lw=0.6)
    axes[1, 1].axhline(0, color="red", lw=0.8, ls="--")
    axes[1, 1].set_title(r"First differences $\Delta X_t$")

    plt.tight_layout()
    if save:
        path = os.path.join(OUT_DIR, f"preprocessing_{market_key}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = {}
    stats_list = []

    print("=" * 55)
    print("Preprocessing pipeline — VG mean reversion paper")
    print(f"LOESS bandwidth: {LOESS_BANDWIDTH}")
    print("=" * 55)

    for key in MARKETS:
        print(f"\n[{key}] {MARKETS[key]['label']}")
        results[key] = preprocess(key)
        st = describe_detrended(results[key]["detrended"])
        stats_list.append(st.rename(key))
        print(st.to_string())
        plot_preprocessing(results, key)

    # Summary table
    stats_df = pd.DataFrame(stats_list).T
    print("\n" + "=" * 55)
    print("Summary — detrended series X_t")
    print("=" * 55)
    print(stats_df.to_string(float_format=lambda x: f"{x:.4f}"))

    # Save detrended series for subsequent VG analysis
    for key in MARKETS:
        out_path = os.path.join(OUT_DIR, f"X_detrended_{key}.csv")
        results[key]["detrended"].to_csv(out_path, header=True)
        print(f"\nSaved detrended series: {out_path}")
