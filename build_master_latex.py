"""Generate the two master LaTeX tables:

- ``tab_master_pass.tex``   -- binary pass/fail summary (paper Sec. 5)
- ``tab_master_detail.tex`` -- numeric detail table (appendix)
"""

import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, 'results')

df = pd.read_csv(os.path.join(OUTDIR, 'tab_master.csv'))

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
MODELS = ['NVG-GARCH', 'GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']

# Critical values
KS_CRIT = {'PSV': 1.36/np.sqrt(548), 'PUN': 1.36/np.sqrt(548),
           'HH': 1.36/np.sqrt(376), 'PJM': 1.36/np.sqrt(368)}
from scipy.stats import chi2
LB5_CRIT = float(chi2.ppf(0.95, 5))
LB10_CRIT = float(chi2.ppf(0.95, 10))
CELL_MIN = 4.0  # full coverage (4/4 moments inside HO band) required for "pass"

def pass_flag(model, market, metric):
    sub = df[(df.market == market) & (df.model == model)]
    if len(sub) == 0:
        return None
    r = sub.iloc[0]
    if metric == 'cells':
        return r.cells_ho >= CELL_MIN
    elif metric == 'ks':
        return r.ks < KS_CRIT[market]
    elif metric == 'LB5':
        return r.LB_5 < LB5_CRIT
    elif metric == 'LB10':
        return r.LB_10 < LB10_CRIT
    return None

def cell_str(model, market):
    """Quadruplet of pass/fail symbols, e.g. \\cmark\\cmark\\cmark\\xmark"""
    syms = []
    for m in ['cells', 'ks', 'LB5', 'LB10']:
        ok = pass_flag(model, market, m)
        syms.append(r'\cmark' if ok else r'\xmark')
    return ''.join(syms)

def count_pass(model):
    n = 0
    for mk in MARKETS:
        for met in ['cells', 'ks', 'LB5', 'LB10']:
            if pass_flag(model, mk, met):
                n += 1
    return n

# =========================================================================
# Pass/fail table (compact, for §5)
# =========================================================================
lines = []
lines.append(r"\begin{table}[H]")
lines.append(r"\caption{Cross-market hold-out evaluation summary: pass (\cmark) versus fail (\xmark) at the 5\% significance level for the four statistical tests --- joint moment coverage (C: cells ${}\geq 3/4$), Kolmogorov-Smirnov uniformity of the PIT (K), Ljung-Box at lag~5 on the PIT (5), Ljung-Box at lag~10 on the PIT (10). Each market entry shows the four-symbol code \texttt{C\,K\,5\,10}. Last column reports the total number of passed tests out of 16 (4 markets~$\times$~4 tests). Detailed numerical values are reported in Appendix~\ref{app:master-detail}.}")
lines.append(r"\label{tab:master-pass}")
lines.append(r"\centering")
lines.append(r"\begin{tabular}{l|cccc|c}")
lines.append(r"\toprule")
lines.append(r"Model & PSV & PUN & HH & PJM & Pass~/16 \\")
lines.append(r"      & \texttt{C\,K\,5\,10} & \texttt{C\,K\,5\,10} & \texttt{C\,K\,5\,10} & \texttt{C\,K\,5\,10} & \\")
lines.append(r"\midrule")
for model in MODELS:
    n = count_pass(model)
    cells_4 = ' & '.join(cell_str(model, mk) for mk in MARKETS)
    name = (r'\textbf{NVG-GARCH}' if model == 'NVG-GARCH' else model)
    bold_n = (r'\textbf{' + str(n) + r'}') if model == 'NVG-GARCH' else str(n)
    lines.append(f"{name} & {cells_4} & {bold_n} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
tab_pass = '\n'.join(lines)

with open(os.path.join(HERE, '..', 'paper_physica_a', 'tables', 'tab_master_pass.tex'), 'w', encoding='utf-8') as f:
    f.write(tab_pass + '\n')

# =========================================================================
# Detail table (numerical, for Appendix)
# =========================================================================
def fmt(x, p):
    if pd.isna(x): return '--'
    return f"{x:.{p}f}"

def bold_if(s, cond):
    return f"\\textbf{{{s}}}" if cond else s

lines2 = []
lines2.append(r"\begin{table}[H]")
lines2.append(r"\caption{Detailed cross-market hold-out metrics: joint moment cell coverage (\textsc{cells}, mean over 5 seeds, out of 4), band coverage of the squared-innovation autocorrelation profile (\textsc{B-sq}) and of the absolute-innovation autocorrelation profile (\textsc{B-abs}), Kolmogorov--Smirnov statistic on the PIT (KS), Ljung--Box statistics at lags~5 and~10 on the PIT (LB$_5$, LB$_{10}$). Values are \textbf{bold} when they pass the corresponding test at the 5\% level. Critical values: $\mathrm{KS}_{\mathrm{c}} = 1.36/\sqrt{T_{\textsc{ho}}}$ ($0.058$ for PSV/PUN, $0.070$ for HH, $0.071$ for PJM); $\mathrm{LB}_{5,\mathrm{c}} = 11.07$; $\mathrm{LB}_{10,\mathrm{c}} = 18.31$.}")
lines2.append(r"\label{tab:master-detail}")
lines2.append(r"\centering")
lines2.append(r"\small")
lines2.append(r"\begin{tabular}{llrrrrrr}")
lines2.append(r"\toprule")
lines2.append(r"Market & Model & \textsc{cells} & \textsc{B-sq} & \textsc{B-abs} & KS & LB$_5$ & LB$_{10}$ \\")
lines2.append(r"\midrule")
for mk in MARKETS:
    for model in MODELS:
        sub = df[(df.market == mk) & (df.model == model)]
        if len(sub) == 0: continue
        r = sub.iloc[0]
        c = bold_if(fmt(r.cells_ho, 2), r.cells_ho >= CELL_MIN)
        bsq = fmt(r.bcov_ho_sq, 3)
        babs = fmt(r.bcov_ho_abs, 3)
        ks = bold_if(fmt(r.ks, 4), r.ks < KS_CRIT[mk])
        lb5 = bold_if(fmt(r.LB_5, 2), r.LB_5 < LB5_CRIT)
        lb10 = bold_if(fmt(r.LB_10, 2), r.LB_10 < LB10_CRIT)
        mname = r'\textbf{NVG-GARCH}' if model == 'NVG-GARCH' else model
        lines2.append(f"{mk} & {mname} & {c} & {bsq} & {babs} & {ks} & {lb5} & {lb10} \\\\")
    if mk != MARKETS[-1]:
        lines2.append(r"\midrule")
lines2.append(r"\bottomrule")
lines2.append(r"\end{tabular}")
lines2.append(r"\end{table}")
tab_detail = '\n'.join(lines2)

with open(os.path.join(HERE, '..', 'paper_physica_a', 'tables', 'tab_master_detail.tex'), 'w', encoding='utf-8') as f:
    f.write(tab_detail + '\n')

# Counts summary
print('\n=== PASS SUMMARY ===')
print(f"{'Model':<12} {'PSV':<10} {'PUN':<10} {'HH':<10} {'PJM':<10} Total")
for model in MODELS:
    quads = [''.join('1' if pass_flag(model,mk,m) else '0' for m in ['cells','ks','LB5','LB10']) for mk in MARKETS]
    n = count_pass(model)
    print(f"{model:<12} {quads[0]:<10} {quads[1]:<10} {quads[2]:<10} {quads[3]:<10} {n}/16")

print('\nSaved:')
print('  paper_physica_a/tables/tab_master_pass.tex')
print('  paper_physica_a/tables/tab_master_detail.tex')
