"""Aggregate 4-market results for the Physica A paper.

Input (expected in results/4markets/, fetched from MinIO by submit_4markets.py):
  {market}_acf_all.npy   shape (N_SIM, N_LAGS)
  {market}_mom_all.npy   shape (N_SIM, 3) -- [std, skew, kurt]
  summary.csv

Output (in results/4markets/aggregated/):
  table_descriptive.tex     -- descriptive statistics of innovations (paper Tab. 1)
  table_coverage.tex        -- 4x4 coverage with [p5, p95] bands (paper Tab. 2)
  fig_acf_4markets.pdf      -- 2x2 multi-panel ACF figure (paper)
  summary_aggregated.csv    -- machine-readable dump
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '.')
from preprocessing import preprocess, MARKETS as MARKETS_CFG
from innovations import compute_innovations, ALPHA_TCN

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']

IN_DIR  = Path(__file__).parent / '..' / 'results' / '4markets'
OUT_DIR = IN_DIR / 'aggregated'
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_LAGS = 30


# ---------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------

def fmt(x: float, prec: int = 4, sign: bool = False) -> str:
    if pd.isna(x):
        return '--'
    s = f'{x:+.{prec}f}' if sign else f'{x:.{prec}f}'
    return s


def coverage_flag(obs: float, p5: float, p95: float) -> str:
    return r'\checkmark' if (p5 <= obs <= p95) else r'$\times$'


# ---------------------------------------------------------------------------
# Recompute observed moments (sanity)
# ---------------------------------------------------------------------------

def observed_stats() -> dict:
    out = {}
    for key in MARKETS:
        alpha = ALPHA_TCN[key]
        data  = preprocess(key)
        eps   = compute_innovations(data['detrended'], alpha).values
        s     = pd.Series(eps)
        # ACF1(eps^2) via formula simple
        x2 = eps**2; xc = x2 - x2.mean(); n = len(xc)
        c0 = float(np.dot(xc, xc)) / n
        acf1 = float(np.dot(xc[:-1], xc[1:])) / (n * c0) if c0 > 0 else 0.0
        out[key] = {
            'T':    int(len(eps)),
            'std':  float(s.std()),
            'skew': float(s.skew()),
            'kurt': float(s.kurt() + 3.0),
            'acf1': acf1,
            'alpha': alpha,
            'eps':  eps,
        }
    return out


# ---------------------------------------------------------------------------
# Descriptive table (paper Tab. 1)
# ---------------------------------------------------------------------------

def write_table_descriptive(stats: dict) -> None:
    rows = []
    for m in MARKETS:
        s = stats[m]
        rows.append((m, s['T'], s['alpha'], s['std'], s['skew'],
                     s['kurt'], s['acf1']))

    lines = [
        r'\begin{table}[H]',
        r'\caption{Descriptive statistics of AR(1) innovations $\varepsilon_t$ '
        r'for the four markets. $T$: number of innovations. $\hat\alpha$: '
        r'mean-reversion speed estimated by the distribution-free TCN of '
        r'\cite{MM2026}. Kurtosis is Pearson (Gaussian $=3$). '
        r'$\hat\rho_1(\varepsilon_t^2)$: first-order autocorrelation of '
        r'squared innovations.}',
        r'\label{tab:stats4}',
        r'\centering',
        r'\begin{tabular}{lcccccc}',
        r'\toprule',
        r'Market & $T$ & $\hat\alpha$ & $\hat\sigma$ & $\hat\gamma$ & '
        r'$\hat\kappa$ & $\hat\rho_1(\varepsilon_t^2)$ \\',
        r'\midrule',
    ]
    for m, T, a, sd, sk, kt, r1 in rows:
        lines.append(
            f'{m} & {T} & {fmt(a, 4)} & {fmt(sd, 4)} & '
            f'{fmt(sk, 3, sign=True)} & {fmt(kt, 2)} & {fmt(r1, 3)} \\\\'
        )
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    out = OUT_DIR / 'table_descriptive.tex'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'  Saved: {out}')


# ---------------------------------------------------------------------------
# Coverage table (paper Tab. 2)
# ---------------------------------------------------------------------------

def write_table_coverage(stats: dict) -> None:
    """4x4 coverage table with [p5, p95] bands."""
    lines = [
        r'\begin{table}[H]',
        r'\caption{Coverage of observed moments and lag-1 ACF of squared '
        r'innovations within $[p_5, p_{95}]$ bands of $N=500$ simulated paths '
        r'(NVG-SAS framework, $W=100$, $k=10$). $\checkmark$: observed value '
        r'within band. All four statistics are covered simultaneously for each '
        r'market with no market-specific recalibration.}',
        r'\label{tab:coverage4}',
        r'\centering',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{llccccc}',
        r'\toprule',
        r'Market & & Observed & Median & $p_5$ & $p_{95}$ & In band \\',
        r'\midrule',
    ]
    for m in MARKETS:
        f_acf = IN_DIR / f'{m}_acf_all.npy'
        f_mom = IN_DIR / f'{m}_mom_all.npy'
        if not (f_acf.exists() and f_mom.exists()):
            print(f'  WARNING: missing {m} arrays in {IN_DIR}')
            continue
        acf_all = np.load(f_acf)        # (N, N_LAGS)
        mom_all = np.load(f_mom)        # (N, 3)
        s = stats[m]

        rows = [
            (r'$\hat\sigma$',                           s['std'],  mom_all[:, 0], 4, False),
            (r'$\hat\gamma$',                           s['skew'], mom_all[:, 1], 3, True),
            (r'$\hat\kappa$',                           s['kurt'], mom_all[:, 2], 2, False),
            (r'$\hat\rho_1(\varepsilon_t^2)$',          s['acf1'], acf_all[:, 0], 3, False),
        ]
        lines.append(rf'\multirow{{4}}{{*}}{{{m}}}')
        for label, obs, sample, prec, sign in rows:
            med = float(np.median(sample))
            p5  = float(np.percentile(sample,  5))
            p95 = float(np.percentile(sample, 95))
            flag = coverage_flag(obs, p5, p95)
            lines.append(
                f'  & {label} & {fmt(obs, prec, sign)} & '
                f'{fmt(med, prec, sign)} & {fmt(p5, prec, sign)} & '
                f'{fmt(p95, prec, sign)} & {flag} \\\\'
            )
        lines.append(r'\midrule')
    if lines[-1] == r'\midrule':
        lines.pop()
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    out = OUT_DIR / 'table_coverage.tex'
    out.write_text('\n'.join(lines), encoding='utf-8')
    print(f'  Saved: {out}')


# ---------------------------------------------------------------------------
# Multi-panel ACF figure (2x2)
# ---------------------------------------------------------------------------

def make_acf_figure(stats: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    layout = [('PSV', axes[0, 0]), ('PUN', axes[0, 1]),
              ('HH',  axes[1, 0]), ('PJM', axes[1, 1])]

    for m, ax in layout:
        f_acf = IN_DIR / f'{m}_acf_all.npy'
        if not f_acf.exists():
            ax.text(0.5, 0.5, f'{m}: missing', ha='center', va='center',
                    transform=ax.transAxes)
            continue
        acf_all = np.load(f_acf)        # (N, N_LAGS)
        eps = stats[m]['eps']
        # Observed ACF
        x2 = eps**2; xc = x2 - x2.mean(); n = len(xc)
        c0 = float(np.dot(xc, xc)) / n
        obs_acf = np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                            for k in range(1, N_LAGS + 1)])
        med = np.median(acf_all, axis=0)
        p5  = np.percentile(acf_all,  5, axis=0)
        p95 = np.percentile(acf_all, 95, axis=0)
        mae = float(np.abs(med - obs_acf).mean())

        lags = np.arange(1, N_LAGS + 1)
        ci   = 1.96 / np.sqrt(n)
        ax.plot(lags, obs_acf, 'k-', lw=1.6, label='Observed', zorder=6)
        ax.axhline( ci, color='gray', lw=0.6, ls=':', alpha=0.5)
        ax.axhline(-ci, color='gray', lw=0.6, ls=':', alpha=0.5)
        ax.fill_between(lags, p5, p95, alpha=0.15, color='firebrick',
                        label='$[p_5, p_{95}]$')
        ax.plot(lags, med, color='firebrick', lw=1.3,
                label=f'Median (MAE={mae:.3f})')
        ax.set_title(f'{m}', fontsize=11)
        ax.grid(True, alpha=0.3)
        if ax in axes[1, :]:
            ax.set_xlabel('Lag')
        if ax in axes[:, 0]:
            ax.set_ylabel(r'ACF($\varepsilon_t^2$)')
        ax.legend(fontsize=8, loc='upper right')

    fig.suptitle('Volatility clustering -- NVG-SAS framework, $k=10$, $W=100$',
                 fontsize=12)
    plt.tight_layout()
    out = OUT_DIR / 'fig_acf_4markets.pdf'
    plt.savefig(out, bbox_inches='tight')
    plt.savefig(out.with_suffix('.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out} (+ .png)')


# ---------------------------------------------------------------------------
# Summary CSV machine-readable
# ---------------------------------------------------------------------------

def write_summary_csv(stats: dict) -> None:
    rows = []
    for m in MARKETS:
        f_acf = IN_DIR / f'{m}_acf_all.npy'
        f_mom = IN_DIR / f'{m}_mom_all.npy'
        if not (f_acf.exists() and f_mom.exists()):
            continue
        acf_all = np.load(f_acf)
        mom_all = np.load(f_mom)
        s = stats[m]

        def stat_row(label, obs, sample):
            return {
                'market':     m,
                'statistic':  label,
                'observed':   obs,
                'sim_median': float(np.median(sample)),
                'sim_p5':     float(np.percentile(sample,  5)),
                'sim_p95':    float(np.percentile(sample, 95)),
                'in_band':    bool(np.percentile(sample, 5) <= obs
                                   <= np.percentile(sample, 95)),
            }

        rows.append(stat_row('std',  s['std'],  mom_all[:, 0]))
        rows.append(stat_row('skew', s['skew'], mom_all[:, 1]))
        rows.append(stat_row('kurt', s['kurt'], mom_all[:, 2]))
        rows.append(stat_row('acf1', s['acf1'], acf_all[:, 0]))

    df  = pd.DataFrame(rows)
    out = OUT_DIR / 'summary_aggregated.csv'
    df.to_csv(out, index=False)
    print(f'  Saved: {out}')

    print('\nCoverage summary (console view):')
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print('=' * 60)
    print('Aggregating 4-market results for Physica A paper')
    print(f'Input:  {IN_DIR}')
    print(f'Output: {OUT_DIR}')
    print('=' * 60)

    missing = [m for m in MARKETS
               if not (IN_DIR / f'{m}_acf_all.npy').exists()
               or not (IN_DIR / f'{m}_mom_all.npy').exists()]
    if missing:
        print(f'\nERROR: missing files for: {missing}')
        print(f'  Run submit_4markets.py first to download the results.')
        sys.exit(1)

    print('\n[1/4] Recompute observed innovation stats...')
    stats = observed_stats()

    print('\n[2/4] Descriptive table...')
    write_table_descriptive(stats)

    print('\n[3/4] 4x4 coverage table...')
    write_table_coverage(stats)

    print('\n[4/4] Multi-panel ACF figure...')
    make_acf_figure(stats)

    print('\nSummary CSV...')
    write_summary_csv(stats)

    print(f'\nAggregation complete. Output in {OUT_DIR}')


if __name__ == '__main__':
    main()
