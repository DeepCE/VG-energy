"""
Per-cell pass/fail table for all 7 models (NVG-GARCH adaptive + 6 benchmarks),
4 markets x 4 moments = 16 cells per model.
NVG-GARCH: per-seed pass/fail computed from saved .npy arrays.
Benchmarks: per-seed pass/fail read from eval_suite_summary.csv (boolean
columns ho_std, ho_skew, ho_kurt, ho_acf1 already provide the in-band flag
per (model, market, seed)).
Robust pass = in-band in >=3 of 5 seeds (paper protocol).
"""

import os, io
import numpy as np
import pandas as pd

import config

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
TABLES_OUT = os.path.join(HERE, '..', 'paper_physica_a', 'tables')

BUCKET     = config.bucket()
INPUT_PFX  = config.input_prefix()
OUTPUT_PFX = config.output_prefix()
cli = config.minio_client()


def dl(key):
    return np.load(io.BytesIO(cli.get_object(BUCKET, key).read()))

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
MODELS_ORDER = ['NVG-GARCH', 'GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']
SEEDS_PER_MARKET = 5
PATHS_PER_SEED = 200
HOLDOUT_FRAC = 0.7
MOMENTS = ['std', 'skew', 'kurt', 'rho1']
MOMENT_LABELS = ['s', 'sk', 'k', r'\rho']


def acf_lag1_sq(x):
    xs = x ** 2
    xc = xs - xs.mean()
    n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0: return 0.0
    return float(np.dot(xc[:-1], xc[1:])) / (n * c0)


# ============================================================================
# Step 1: NVG-GARCH per-seed pass/fail from .npy
# ============================================================================
nvg_passcount = {}  # nvg_passcount[market][moment] = count over 5 seeds
for mkt in MARKETS:
    eps = dl(f'{INPUT_PFX}{mkt}_eps.npy')
    T = len(eps); Ttr = int(HOLDOUT_FRAC * T)
    eps_te = eps[Ttr:]
    obs = {
        'std':  float(pd.Series(eps_te).std()),
        'skew': float(pd.Series(eps_te).skew()),
        'kurt': float(pd.Series(eps_te).kurt()) + 3.0,
        'rho1': acf_lag1_sq(eps_te),
    }
    mom = np.load(os.path.join(RES, f'{mkt}_mom_ho.npy'))     # (1000, 3)
    acf = np.load(os.path.join(RES, f'{mkt}_acf_sq_ho.npy'))  # (1000, 30)
    cnt = {m: 0 for m in MOMENTS}
    for s in range(SEEDS_PER_MARKET):
        lo, hi = s * PATHS_PER_SEED, (s + 1) * PATHS_PER_SEED
        def inb(arr, x):
            return float(np.percentile(arr, 5)) <= x <= float(np.percentile(arr, 95))
        if inb(mom[lo:hi, 0], obs['std']):  cnt['std']  += 1
        if inb(mom[lo:hi, 1], obs['skew']): cnt['skew'] += 1
        if inb(mom[lo:hi, 2], obs['kurt']): cnt['kurt'] += 1
        if inb(acf[lo:hi, 0], obs['rho1']): cnt['rho1'] += 1
    nvg_passcount[mkt] = cnt


# ============================================================================
# Step 2: Benchmark per-seed pass/fail from eval_suite_summary.csv
# ============================================================================
b = cli.get_object(BUCKET, f'{OUTPUT_PFX}eval_suite/eval_suite_summary.csv').read()
df = pd.read_csv(io.BytesIO(b))

# Map model names from CSV to display order
# (CSV: 'GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT')
bench_passcount = {}  # bench_passcount[model][market][moment] = count
for model in ['GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']:
    bench_passcount[model] = {}
    for mkt in MARKETS:
        sub = df[(df.model == model) & (df.market == mkt)]
        # Aggregating: count seeds with ho_std=True, etc.
        cnt = {
            'std':  int(sub['ho_std'].sum()),
            'skew': int(sub['ho_skew'].sum()),
            'kurt': int(sub['ho_kurt'].sum()),
            'rho1': int(sub['ho_acf1'].sum()),
        }
        bench_passcount[model][mkt] = cnt


# ============================================================================
# Step 3: Combine all 7 models
# ============================================================================
all_pass = {'NVG-GARCH': nvg_passcount, **bench_passcount}


def sym(count):
    """Symbol: cmark variants by robustness level, xmark for fail."""
    if count == 5: return r'\cmark'
    if count == 4: return r'\cmark'
    if count == 3: return r'\cmark$^{\dag}$'
    return r'\xmark'


def total_pass(d):
    """Total number of robustly-passing cells (count >= 3) out of 16."""
    return sum(1 for mkt in MARKETS for m in MOMENTS if d[mkt][m] >= 3)


# Generate LaTeX
lines = []
lines.append(r'\begin{table}[ht]')
lines.append(r'\caption{Per-moment robust coverage on the four markets, for the NVG-GARCH model (under the configuration of Table~\ref{tab:feat-by-market}) and for the six benchmarks of Sec.~\ref{sec:results}. Each cell tabulates the pass/fail of one moment (s: standard deviation, sk: skewness, k: kurtosis, $\rho$: lag-$1$ autocorrelation of squared innovations) on one market. Symbols follow the multi-seed-robust protocol of Sec.~\ref{sec:protocol}: $\cmark$ if the observed value falls within the $[P_5,P_{95}]$ simulated band in at least four of the five seeds; $\cmark^{\dag}$ if in exactly three of five (marginal robust pass); $\xmark$ otherwise. The last column reports the total number of robustly-passing cells out of $16$ ($4$ markets $\times$ $4$ moments).}')
lines.append(r'\label{tab:cells-detail-all}')
lines.append(r'\centering')
lines.append(r'\small')
lines.append(r'\setlength{\tabcolsep}{4pt}')
lines.append(r'\begin{tabular}{l|cccc|cccc|cccc|cccc|c}')
lines.append(r'\toprule')
lines.append(r'\multirow{2}{*}{Model}'
              r' & \multicolumn{4}{c|}{PSV}'
              r' & \multicolumn{4}{c|}{PUN}'
              r' & \multicolumn{4}{c|}{HH}'
              r' & \multicolumn{4}{c|}{PJM}'
              r' & \multirow{2}{*}{$\Sigma/16$} \\')
hdr = []
for _ in MARKETS:
    hdr += ['s', 'sk', 'k', r'$\rho$']
lines.append(' & ' + ' & '.join(hdr) + r' & \\')
lines.append(r'\midrule')
for model in MODELS_ORDER:
    row = [model] if model != 'NVG-GARCH' else [r'\textbf{NVG-GARCH}']
    d = all_pass[model]
    for mkt in MARKETS:
        for m in MOMENTS:
            row.append(sym(d[mkt][m]))
    tot = total_pass(d)
    row.append(r'\textbf{' + str(tot) + r'}' if model == 'NVG-GARCH' else str(tot))
    lines.append(' & '.join(row) + r' \\')
lines.append(r'\bottomrule')
lines.append(r'\end{tabular}')
lines.append(r'\end{table}')

out_path = os.path.join(TABLES_OUT, 'tab_cells_detail_all.tex')
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')

# Summary
print('Per-cell robust pass count (>=3/5 seeds):')
print(f'{"Model":<12}  PSV       PUN       HH        PJM       Total/16')
for model in MODELS_ORDER:
    d = all_pass[model]
    parts = []
    for mkt in MARKETS:
        cells = ''.join('+' if d[mkt][m] >= 3 else '-' for m in MOMENTS)
        parts.append(cells)
    tot = total_pass(d)
    print(f'{model:<12}  {parts[0]:<8}  {parts[1]:<8}  {parts[2]:<8}  {parts[3]:<8}  {tot}')

print(f'\nSaved: {out_path}')
