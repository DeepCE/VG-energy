"""
Build tab:ablations best-config LaTeX from ablations_bestconfig.csv.

For each (market, ablation):
  - aggregate over the 5 seeds (mean) for cells_ho, log_score, ks, LB_10
  - search over the 7 variants x 6 k grid (only for grid ablations)
  - select (S_N*, k*) by max cells_ho, tiebreak max log_score
  - report Configuration | cells_ho/4 | KS pass/4 | LB(10) pass/4 | log_score

Reference row per market = adaptive configuration from tab:feat-by-market
(read from the ablations_adaptive.csv produced by the previous Ray job).

PIT-pass thresholds (multi-seed-robust):
  - KS pass:  ks < 1.36/sqrt(N_HO)
  - LB(10) pass: LB_10 < chi2.ppf(0.95, 10) = 18.307
"""

import io, os
import numpy as np
import pandas as pd
from scipy import stats

import config

BUCKET     = config.bucket()
INPUT_PFX  = config.input_prefix()

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES_OUT = os.path.join(HERE, '..', 'paper_physica_a', 'tables')

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
REFERENCE_CONFIG = {
    'PSV': {'variant': 'Z-KURT',   'k': 15},
    'PUN': {'variant': 'AGG-MEAN', 'k': 15},
    'HH':  {'variant': 'AGG-FULL', 'k': 15},
    'PJM': {'variant': 'AGG-MEAN', 'k': 10},
}
ABLATION_ORDER = ['reference', 'no_wrap', 'global_sas', 'gmm_density']
ABLATION_LABEL = {
    'reference':   r'\textbf{Reference (adaptive)}',
    'no_wrap':     'No GARCH wrap',
    'global_sas':  'Global SAS (drop $k$-NN)',
    'gmm_density': 'GMM density (replace SAS)',
}

# Rename map: historical variant names (used in CSV from Ray jobs)
# → publication-facing names with consistent <POINTWISE>-<AGGREGATE>
# convention. See paper §5.6 for the rationale.
RENAME_MAP = {
    'Z-KURT':   'Z-KURT',
    'Z-MAG':    'Z-VOL',
    'AGG-MEAN': 'Z2-VOL',
    'AGG-SKEW': 'Z2-SKEW',
    'AGG-KURT': 'Z2-KURT',
    'PURE-NVG': 'A-VK',
    'AGG-FULL': 'A-FULL',
}


def _display(variant):
    return RENAME_MAP.get(variant, variant)

# N_HO per market (hold-out length); used to compute KS threshold.
# Defaults to 600 if not specified per market; we will infer the true value
# from the data when available.
N_HO_DEFAULT = 600
LB5_CRIT = float(stats.chi2.ppf(0.95, 5))
LB10_CRIT = float(stats.chi2.ppf(0.95, 10))


def _minio():
    return config.minio_client()


def _load_csv(key, local_fallback=None):
    cli = _minio()
    try:
        b = cli.get_object(BUCKET, key).read()
        return pd.read_csv(io.BytesIO(b))
    except Exception as e:
        if local_fallback and os.path.exists(local_fallback):
            print(f'MinIO read failed ({e}); using local fallback')
            return pd.read_csv(local_fallback)
        raise


def _get_n_ho(market):
    """Infer hold-out length from input arrays on MinIO (epsilon series)."""
    try:
        cli = _minio()
        b = cli.get_object(BUCKET, f'{INPUT_PFX}{market}_eps.npy').read()
        eps = np.load(io.BytesIO(b))
        return len(eps) - int(0.7 * len(eps))
    except Exception:
        return N_HO_DEFAULT


def _ks_crit(n_ho, alpha=0.05):
    return 1.358 / np.sqrt(n_ho)  # 5% two-sided large-N approximation


def _select_best_grid(df_grid_ablation, market, ablation):
    """Best (variant, k) for one (market, ablation) over the 7x6 grid,
    by max cells_ho_sum, tiebreak max log_score."""
    sub = df_grid_ablation[(df_grid_ablation.market == market) &
                           (df_grid_ablation.ablation == ablation)]
    if len(sub) == 0:
        return None
    # group by (variant, k) and aggregate over seeds
    g = sub.groupby(['variant', 'k']).agg(
        cells_ho=('cells_ho_sum', 'mean'),
        log_score=('log_score', 'mean'),
        ks=('ks', 'mean'),
        LB_5=('LB_5', 'mean'),
        LB_10=('LB_10', 'mean'),
    ).reset_index()
    g = g.sort_values(['cells_ho', 'LB_10'], ascending=[False, True])
    return g.iloc[0].to_dict()


def _ref_metrics(df_ref, market, n_ho):
    """Get reference (adaptive) metrics from ablations_adaptive.csv for
    ablation == 'reference'."""
    sub = df_ref[(df_ref.market == market) & (df_ref.ablation == 'reference')]
    if len(sub) == 0:
        return None
    return {
        'variant':   REFERENCE_CONFIG[market]['variant'],
        'k':         REFERENCE_CONFIG[market]['k'],
        'cells_ho':  sub.cells_ho_sum.mean(),
        'log_score': sub.log_score.mean(),
        'ks':        sub.ks.mean(),
        'LB_5':      sub.LB_5.mean(),
        'LB_10':     sub.LB_10.mean(),
    }


def _global_sas_metrics(df_grid, market):
    """For global_sas there's no grid: aggregate the 5 seeds for the single
    (variant placeholder) row."""
    sub = df_grid[(df_grid.market == market) & (df_grid.ablation == 'global_sas')]
    if len(sub) == 0:
        return None
    return {
        'variant':   '--',
        'k':         '--',
        'cells_ho':  sub.cells_ho_sum.mean(),
        'log_score': sub.log_score.mean(),
        'ks':        sub.ks.mean(),
        'LB_5':      sub.LB_5.mean(),
        'LB_10':     sub.LB_10.mean(),
    }


def _fmt_cfg(d):
    v = d.get('variant', '--'); k = d.get('k', '--')
    if v == '--': return '--'
    if isinstance(k, float): k = int(k)
    return f'{_display(v)}, $k{{=}}{k}$'


def main():
    print('Loading ablations_bestconfig.csv (grid)...')
    output_pfx = config.output_prefix()
    df_grid = _load_csv(
        f'{output_pfx}ablations_bestconfig/ablations_bestconfig.csv',
        local_fallback=os.path.join(HERE, 'results', 'ablations_bestconfig.csv')
    )
    print(f'  {len(df_grid)} rows; ablations: {sorted(df_grid.ablation.unique())}')

    print('Loading ablations_adaptive.csv (reference)...')
    df_ref = _load_csv(
        f'{output_pfx}ablations_adaptive/ablations_adaptive.csv',
        local_fallback=os.path.join(HERE, 'results', 'ablations_adaptive.csv')
    )

    # ========== Build result rows ==========
    rows = []
    n_ho_per_market = {m: _get_n_ho(m) for m in MARKETS}
    for m in MARKETS:
        ks_crit_m = _ks_crit(n_ho_per_market[m])
        # reference row (from adaptive CSV)
        ref = _ref_metrics(df_ref, m, n_ho_per_market[m])
        ref['market'] = m; ref['ablation'] = 'reference'
        ref['ks_crit'] = ks_crit_m
        rows.append(ref)
        # the 3 ablation variants
        for abl in ['no_wrap', 'global_sas', 'gmm_density']:
            if abl == 'global_sas':
                d = _global_sas_metrics(df_grid, m)
            else:
                d = _select_best_grid(df_grid, m, abl)
            if d is None:
                continue
            d['market'] = m; d['ablation'] = abl; d['ks_crit'] = ks_crit_m
            rows.append(d)

    res = pd.DataFrame(rows)
    res['ks_pass']  = res['ks']    < res['ks_crit']
    res['lb5_pass'] = res['LB_5']  < LB5_CRIT
    res['lb10_pass'] = res['LB_10'] < LB10_CRIT

    print('\n=== Best-config table (per market x ablation) ===')
    cols_show = ['market', 'ablation', 'variant', 'k', 'cells_ho',
                 'ks', 'ks_pass', 'LB_5', 'lb5_pass',
                 'LB_10', 'lb10_pass', 'log_score']
    print(res[cols_show].round(3).to_string(index=False))

    # ========== LaTeX table ==========
    lines = []
    lines.append(r'\begin{table}[H]')
    lines.append(r'\caption{Best-configuration ablation programme on NVG-GARCH. '
                 r'For each ablation variant on each market, the optimal '
                 r'$(\mathcal{S}_N, k)$ is selected over the same grid '
                 r'($7$ feature subsets $\times$ $6$ values of $k$) used to '
                 r'identify the NVG-GARCH reference configuration of '
                 r'Table~\ref{tab:feat-by-market}, by maximising the multi-seed '
                 r'mean hold-out cell count, with tiebreak on the lag-$10$ '
                 r'PIT Ljung--Box statistic. Reference rows reproduce the '
                 r'adaptive configuration. '
                 r'\textsc{ho}: hold-out moment cells (out of $4$); KS: '
                 r'Kolmogorov--Smirnov uniformity of PIT '
                 r'($\mathrm{KS}<1.358/\sqrt{N_{HO}}$); LB$_{5}$, LB$_{10}$: '
                 r'Ljung--Box independence of PIT at lags~$5$ and $10$ '
                 r'($Q < \chi^2_{0.95,5}=11.07$, '
                 r'$Q < \chi^2_{0.95,10}=18.31$).}')
    lines.append(r'\label{tab:ablations}')
    lines.append(r'\centering')
    lines.append(r'\footnotesize')
    lines.append(r'\setlength{\tabcolsep}{4pt}')
    lines.append(r'\begin{tabular}{lllcccc}')
    lines.append(r'\toprule')
    lines.append(r'Market & Ablation & Configuration & \textsc{ho} ($/4$) & KS & LB$_{5}$ & LB$_{10}$ \\')
    lines.append(r'\midrule')
    for m in MARKETS:
        sub = res[res.market == m].copy()
        order_map = {a: i for i, a in enumerate(ABLATION_ORDER)}
        sub['ord'] = sub['ablation'].map(order_map)
        sub = sub.sort_values('ord')
        for j, (_, r) in enumerate(sub.iterrows()):
            mkt_lbl = m if j == 0 else ''
            abl_lbl = ABLATION_LABEL[r['ablation']]
            cfg_lbl = _fmt_cfg(r)
            ho_v = f"{r['cells_ho']:.2f}"
            ks_v = f"{r['ks']:.3f}"
            ks_mark = r'$\checkmark$' if r['ks_pass'] else r'$\times$'
            lb5_v = f"{r['LB_5']:.1f}"
            lb5_mark = r'$\checkmark$' if r['lb5_pass'] else r'$\times$'
            lb10_v = f"{r['LB_10']:.1f}"
            lb10_mark = r'$\checkmark$' if r['lb10_pass'] else r'$\times$'
            if r['ablation'] == 'reference':
                ho_v = r'\textbf{' + ho_v + r'}'
                cfg_lbl = r'\textbf{' + cfg_lbl + r'}'
            lines.append(
                f"{mkt_lbl} & {abl_lbl} & {cfg_lbl} & "
                f"{ho_v} & {ks_v}\\,{ks_mark} & "
                f"{lb5_v}\\,{lb5_mark} & "
                f"{lb10_v}\\,{lb10_mark} \\\\")
        if m != MARKETS[-1]:
            lines.append(r'\midrule')
    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table}')

    out_path = os.path.join(TABLES_OUT, 'tab_ablations.tex')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
