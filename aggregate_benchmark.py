"""Aggregate benchmark results (Phase 4) for the Physica A paper.

Input:
  results/benchmark/benchmark_summary.csv   (6 benchmarks x 4 markets)
  results/benchmark/benchmark_results.pkl   (full incl. ACF arrays)
  results/4markets/aggregated/summary_aggregated.csv  (NVG-SAS, from Phase 2)

Output (in results/benchmark/aggregated/):
  table_benchmark_coverage.tex   -- 7 models x 4 markets, 4 stats each (compact)
  table_benchmark_mae.tex        -- MAE-ACF per (model, market)
  fig_benchmark_acf.pdf          -- ACF comparison: 4 sub-panels (markets),
                                     one curve per model
  benchmark_aggregated.csv       -- machine-readable dump
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
MODELS_BENCH = ['GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']

ROOT = Path(__file__).parent / '..'
BENCH_DIR = ROOT / 'results' / 'benchmark'
NVG_DIR   = ROOT / 'results' / '4markets'
OUT_DIR   = BENCH_DIR / 'aggregated'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fmt(x, p=4, sign=False):
    if pd.isna(x):
        return '--'
    return f'{x:+.{p}f}' if sign else f'{x:.{p}f}'


def chk(b):
    return r'\checkmark' if bool(b) else r'$\times$'


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_benchmark():
    csv_path = BENCH_DIR / 'benchmark_summary.csv'
    if not csv_path.exists():
        sys.exit(f'ERROR: {csv_path} missing. Run submit_benchmark.py first.')
    df = pd.read_csv(csv_path)
    pkl_path = BENCH_DIR / 'benchmark_results.pkl'
    full = None
    if pkl_path.exists():
        with open(pkl_path, 'rb') as f:
            full = pickle.load(f)
    return df, full


def load_nvg():
    """NVG-SAS coverage from Phase 2 (pivot wide on ``statistic``)."""
    csv = NVG_DIR / 'aggregated' / 'summary_aggregated.csv'
    if not csv.exists():
        return None
    df = pd.read_csv(csv)
    # Columns: market, statistic, observed, sim_median, sim_p5, sim_p95, in_band
    return df


# ---------------------------------------------------------------------------
# Compact coverage table (7 models including NVG-SAS)
# ---------------------------------------------------------------------------

def write_coverage_table(df_b, df_nvg):
    # Combine NVG-SAS + benchmarks in a single DataFrame
    rows = []
    if df_nvg is not None:
        # df_nvg has 16 rows (4 markets x 4 stats). Pivot to 4 rows (per market).
        for m in MARKETS:
            sub = df_nvg[df_nvg['market'] == m].set_index('statistic')
            r = {'model': 'NVG-SAS', 'market': m}
            for stat in ['std', 'skew', 'kurt', 'acf1']:
                if stat in sub.index:
                    r[f'{stat}_in'] = bool(sub.loc[stat, 'in_band'])
                else:
                    r[f'{stat}_in'] = None
            rows.append(r)

    for _, row in df_b.iterrows():
        r = {
            'model':   row['model'],
            'market':  row['market'],
            'std_in':  bool(row['std_in']),
            'skew_in': bool(row['skew_in']),
            'kurt_in': bool(row['kurt_in']),
            'acf1_in': bool(row['acf1_in']),
        }
        rows.append(r)

    cov_df = pd.DataFrame(rows)

    # Model order: NVG-SAS first, then benchmarks
    model_order = ['NVG-SAS'] + MODELS_BENCH
    cov_df['model'] = pd.Categorical(cov_df['model'], categories=model_order, ordered=True)
    cov_df['market'] = pd.Categorical(cov_df['market'], categories=MARKETS, ordered=True)
    cov_df = cov_df.sort_values(['market', 'model'])

    # LaTeX
    lines = [
        r'\begin{table}[H]',
        r'\caption{Coverage of observed moments and lag-1 ACF of squared '
        r'innovations within $[p_5, p_{95}]$ bands of $N=500$ simulated paths. '
        r'$\checkmark$: observed value within band. '
        r'NVG-SAS: proposed framework ($k=10$, $W=100$). '
        r'Benchmarks: GARCH-G = GARCH(1,1) Gaussian; GARCH-ST = GARCH(1,1) '
        r'skew-$t$ (Hansen); JD = AR(1)+Jump-Diffusion (Lucia-Schwartz); '
        r'RS = AR(1)+Regime-Switching 2-state (Hamilton); '
        r'FHS = Filtered Historical Simulation (Barone-Adesi); '
        r'KNN-BOOT = NVG empirical $k$-NN bootstrap (within-framework ablation).}',
        r'\label{tab:benchmark_coverage}',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{llcccc}',
        r'\toprule',
        r'Market & Model & $\hat\sigma$ & $\hat\gamma$ & $\hat\kappa$ & '
        r'$\hat\rho_1(\varepsilon^2)$ \\',
        r'\midrule',
    ]
    for m in MARKETS:
        sub = cov_df[cov_df['market'] == m]
        first = True
        for _, r in sub.iterrows():
            mark = m if first else ''
            first = False
            lines.append(
                f'{mark} & {r["model"]} & {chk(r["std_in"])} & '
                f'{chk(r["skew_in"])} & {chk(r["kurt_in"])} & '
                f'{chk(r["acf1_in"])} \\\\'
            )
        lines.append(r'\midrule')
    if lines[-1] == r'\midrule':
        lines.pop()
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    out = OUT_DIR / 'table_benchmark_coverage.tex'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'  Saved: {out}')
    return cov_df


# ---------------------------------------------------------------------------
# MAE-ACF table
# ---------------------------------------------------------------------------

def write_mae_table(df_b, df_nvg):
    """``mae_acf`` table: model x market."""
    # Build wide: rows=model, cols=market
    rows_data = {}
    # NVG-SAS comes from the Phase 2 summary CSV when available.
    nvg_summary_csv = NVG_DIR / 'summary.csv'
    if nvg_summary_csv.exists():
        nvg_df = pd.read_csv(nvg_summary_csv)
        nvg_mae = dict(zip(nvg_df['market'], nvg_df['mae_acf']))
        rows_data['NVG-SAS'] = nvg_mae

    for model in MODELS_BENCH:
        sub = df_b[df_b['model'] == model]
        rows_data[model] = dict(zip(sub['market'], sub['mae_acf']))

    lines = [
        r'\begin{table}[H]',
        r'\caption{Mean Absolute Error of the lag-1\,--\,30 ACF of squared '
        r'innovations between simulated and observed series, by model and '
        r'market. Lower is better. $N=500$ paths.}',
        r'\label{tab:benchmark_mae}',
        r'\centering',
        r'\begin{tabular}{l' + 'c' * len(MARKETS) + r'}',
        r'\toprule',
        r'Model & ' + ' & '.join(MARKETS) + r' \\',
        r'\midrule',
    ]
    for model in ['NVG-SAS'] + MODELS_BENCH:
        if model not in rows_data:
            continue
        d = rows_data[model]
        cells = ' & '.join(fmt(d.get(m, np.nan), 4) for m in MARKETS)
        lines.append(f'{model} & {cells} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    out = OUT_DIR / 'table_benchmark_mae.tex'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'  Saved: {out}')


# ---------------------------------------------------------------------------
# Multi-panel ACF figure with all models
# ---------------------------------------------------------------------------

def make_acf_figure(full):
    """4 sub-panels (one per market); curves = models + observed.

    ``full = {(market, model): cov}``, where ``cov`` contains ``'acfs_med'``
    and similar keys.
    """
    # Also load NVG-SAS ACF arrays

    nvg_acf = {}
    for m in MARKETS:
        f = NVG_DIR / f'{m}_acf_all.npy'
        if f.exists():
            arr = np.load(f)  # (N_SIM, N_LAGS)
            nvg_acf[m] = np.median(arr, axis=0)
        else:
            nvg_acf[m] = None

    # Observed ACF (recomputed from innovations)
    sys.path.insert(0, str(Path(__file__).parent))
    from preprocessing import preprocess
    from innovations import compute_innovations, ALPHA_TCN

    obs_acf = {}
    for m in MARKETS:
        data = preprocess(m)
        eps  = compute_innovations(data['detrended'], ALPHA_TCN[m]).values
        x2 = eps ** 2; xc = x2 - x2.mean(); n = len(xc)
        c0 = float(np.dot(xc, xc)) / n
        obs_acf[m] = np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                               for k in range(1, 31)])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    layout = [('PSV', axes[0, 0]), ('PUN', axes[0, 1]),
              ('HH',  axes[1, 0]), ('PJM', axes[1, 1])]
    lags = np.arange(1, 31)

    colors = {
        'GARCH-G':  '#1f77b4',
        'GARCH-ST': '#ff7f0e',
        'JD':       '#2ca02c',
        'RS':       '#9467bd',
        'FHS':      '#8c564b',
        'KNN-BOOT': '#7f7f7f',
        'NVG-SAS':  '#d62728',
    }

    for m, ax in layout:
        # Observed
        ax.plot(lags, obs_acf[m], 'k-', lw=2.0, label='Observed', zorder=10)
        # NVG-SAS (red, thick)
        if nvg_acf.get(m) is not None:
            ax.plot(lags, nvg_acf[m], color=colors['NVG-SAS'], lw=1.6,
                    label='NVG-SAS', zorder=9)
        # Benchmarks
        for model in MODELS_BENCH:
            r = full.get((m, model)) if full else None
            if r and not r.get('error') and 'acfs_med' in r:
                ax.plot(lags, r['acfs_med'], color=colors[model], lw=1.0,
                        ls='--', alpha=0.8, label=model)
        ax.axhline(0, color='gray', lw=0.5, ls=':')
        ax.set_title(m, fontsize=11)
        ax.grid(True, alpha=0.3)
        if ax in axes[1, :]:
            ax.set_xlabel('Lag')
        if ax in axes[:, 0]:
            ax.set_ylabel(r'ACF($\varepsilon_t^2$)')

    # External legend at the bottom
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=8, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle('Volatility clustering -- benchmark comparison (median over $N=500$ paths)',
                 fontsize=12)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])

    out = OUT_DIR / 'fig_benchmark_acf.pdf'
    plt.savefig(out, bbox_inches='tight')
    plt.savefig(out.with_suffix('.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out} (+ .png)')


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

def console_summary(cov_df, df_b):
    print('\nCoverage summary (rows = market x model):')
    print(cov_df.to_string(index=False))
    print('\nMAE-ACF by model x market:')
    pivot = df_b.pivot(index='model', columns='market', values='mae_acf')
    print(pivot.to_string(float_format=lambda x: f'{x:.4f}'))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 60)
    print('Aggregating benchmark results (Phase 4)')
    print(f'Input:  {BENCH_DIR}')
    print(f'Output: {OUT_DIR}')
    print('=' * 60)

    df_b, full = load_benchmark()
    df_nvg     = load_nvg()

    print(f'\n[1/4] Compact coverage table (7 models x 4 markets)...')
    cov_df = write_coverage_table(df_b, df_nvg)

    print(f'\n[2/4] MAE-ACF table...')
    write_mae_table(df_b, df_nvg)

    print(f'\n[3/4] Multi-panel ACF figure...')
    if full is not None:
        make_acf_figure(full)
    else:
        print('  WARNING: pickle not available, skipping figure')

    print(f'\n[4/4] Machine-readable dump...')
    cov_df.to_csv(OUT_DIR / 'benchmark_aggregated.csv', index=False)
    print(f'  Saved: {OUT_DIR / "benchmark_aggregated.csv"}')

    console_summary(cov_df, df_b)

    print(f'\nAggregation complete. Output in {OUT_DIR}')


if __name__ == '__main__':
    main()
