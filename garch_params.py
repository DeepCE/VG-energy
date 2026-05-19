"""Extract Gaussian GARCH(1,1) parameters fitted on eps_t (full sample) for
the four markets.  Print the table and save CSV + LaTeX outputs.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figs_paper")
os.makedirs(OUT_DIR, exist_ok=True)

MARKETS = ["PSV", "PUN", "HH", "PJM"]
LABELS = {"PSV": "PSV", "PUN": "PUN", "HH": "HH", "PJM": "PJM"}


def fit_garch(eps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am  = arch_model(eps, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
        res = am.fit(disp="off", show_warning=False)
    p = res.params
    se = res.std_err
    return {
        "omega":   float(p["omega"]),
        "alpha":   float(p["alpha[1]"]),
        "beta":    float(p["beta[1]"]),
        "se_omega": float(se["omega"]),
        "se_alpha": float(se["alpha[1]"]),
        "se_beta":  float(se["beta[1]"]),
        "persistence": float(p["alpha[1]"]) + float(p["beta[1]"]),
        "loglik":  float(res.loglikelihood),
        "T": len(eps),
    }


def main():
    print("=" * 72)
    print("GARCH(1,1) Gaussian QMLE -- parameters for the 4 markets")
    print("=" * 72)

    rows = []
    for m in MARKETS:
        data = preprocess(m)
        eps = compute_innovations(data["detrended"], ALPHA_TCN[m]).values
        f = fit_garch(eps)
        rows.append({"market": m, **f})
        print(f"\n[{m}]  T={f['T']}")
        print(f"  omega = {f['omega']:.6f}  ({f['se_omega']:.6f})")
        print(f"  alpha = {f['alpha']:.4f}  ({f['se_alpha']:.4f})")
        print(f"  beta  = {f['beta']:.4f}   ({f['se_beta']:.4f})")
        print(f"  alpha+beta = {f['persistence']:.4f}   "
              f"loglik = {f['loglik']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "garch_params.csv"), index=False)

    # LaTeX table
    lines = [
        r"\begin{table}[H]",
        r"\caption{Estimated GARCH(1,1) Gaussian QMLE parameters of the "
        r"volatility module $\sigma_t^2 = \omega + a\,\varepsilon_{t-1}^2 + "
        r"b\,\sigma_{t-1}^2$, fitted on the full innovation sample of each "
        r"market. Robust standard errors~\cite{bollerslev1992} in "
        r"parentheses; $a+b$ is the persistence coefficient.}",
        r"\label{tab:garch-params}",
        r"\centering\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Market & $\hat\omega \times 10^{4}$ & $\hat a$ & $\hat b$ & "
        r"$\hat a + \hat b$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['market']} & "
            f"${r['omega']*1e4:.3f}$ ({r['se_omega']*1e4:.3f}) & "
            f"${r['alpha']:.3f}$ ({r['se_alpha']:.3f}) & "
            f"${r['beta']:.3f}$ ({r['se_beta']:.3f}) & "
            f"${r['persistence']:.3f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_tex = os.path.join(OUT_DIR, "tab_garch_params.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "=" * 72)
    print(f"Saved: {OUT_DIR}/garch_params.csv")
    print(f"Saved: {out_tex}")


if __name__ == "__main__":
    main()
