"""Generate ``fig:acf-profile`` and ``fig:pit`` for the adaptive setup.

Output:
- ../paper_physica_a/figs_paper/fig_acf_4markets_adaptive.pdf
- ../paper_physica_a/figs_paper/fig_pit_4markets_adaptive.pdf
"""

import os, io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import kstest

import config

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
FIG_DIR = os.path.join(HERE, '..', 'paper_physica_a', 'figs_paper')
os.makedirs(FIG_DIR, exist_ok=True)

BUCKET    = config.bucket()
INPUT_PFX = config.input_prefix()
cli = config.minio_client()


def dl(key):
    return np.load(io.BytesIO(cli.get_object(BUCKET, key).read()))

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
HOLDOUT_FRAC = 0.7
N_LAGS = 30

def _acf_centered(x, nlags):
    xc = x - x.mean(); n = len(xc); c0 = float(np.dot(xc, xc)) / n
    if c0 == 0: return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])

# Load observed eps for each market (HO)
obs_acf_sq = {}
for mk in MARKETS:
    eps = dl(f'{INPUT_PFX}{mk}_eps.npy')
    T = len(eps); Ttr = int(HOLDOUT_FRAC * T)
    eps_te = eps[Ttr:]
    obs_acf_sq[mk] = _acf_centered(eps_te ** 2, N_LAGS)


# =========================================================================
# fig:acf-profile — Squared-innovation ACF band coverage (4 markets, adaptive)
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True)
axes = axes.flatten()

lags = np.arange(1, N_LAGS + 1)

for idx, mk in enumerate(MARKETS):
    ax = axes[idx]
    sim = np.load(os.path.join(RES, f'{mk}_acf_sq_ho.npy'))  # (1000, 30)
    p5 = np.percentile(sim, 5, axis=0)
    p95 = np.percentile(sim, 95, axis=0)
    median = np.percentile(sim, 50, axis=0)
    obs = obs_acf_sq[mk]

    ax.fill_between(lags, p5, p95, color='steelblue', alpha=0.3,
                    label=r'NVG-GARCH $[P_5, P_{95}]$ band')
    ax.plot(lags, median, color='steelblue', lw=1.0, ls='--',
            label='Simulated median')
    ax.plot(lags, obs, color='k', marker='o', ms=3.5, lw=1.2,
            label='Empirical (hold-out)')
    ax.axhline(0, color='gray', lw=0.5, alpha=0.5)
    ax.set_title(mk, fontsize=11)
    ax.set_xlim(0.5, N_LAGS + 0.5)
    ax.grid(alpha=0.3)
    if idx >= 2: ax.set_xlabel('Lag $h$')
    if idx % 2 == 0: ax.set_ylabel(r'$\rho_h(\varepsilon_t^2)$')

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.00), fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(FIG_DIR, 'fig_acf_4markets_adaptive.pdf')
fig.savefig(out, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'Saved: {out}')


# =========================================================================
# fig:pit — PIT histogram (4 markets, adaptive setup)
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
axes = axes.flatten()

T_HO = {'PSV': 548, 'PUN': 548, 'HH': 376, 'PJM': 368}
KS_CRIT = {mk: 1.36 / np.sqrt(t) for mk, t in T_HO.items()}

for idx, mk in enumerate(MARKETS):
    ax = axes[idx]
    pit = np.load(os.path.join(RES, f'{mk}_pit_ho.npy'))
    ks_stat, ks_p = kstest(pit, 'uniform')
    crit = KS_CRIT[mk]
    pass_flag = ks_stat < crit

    ax.hist(pit, bins=20, range=(0, 1), color='steelblue', alpha=0.7,
            edgecolor='white', linewidth=0.4)
    ax.axhline(len(pit) / 20, color='k', ls='--', lw=1.0, label='Uniform')

    flag = r'$\checkmark$' if pass_flag else r'$\times$'
    color = 'green' if pass_flag else 'red'
    ax.text(0.97, 0.95,
            f'$D_{{KS}}={ks_stat:.4f}$\n$p={ks_p:.3f}$\n{flag}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(facecolor='white', alpha=0.8, edgecolor=color,
                      boxstyle='round,pad=0.3', linewidth=1.0))

    ax.set_title(mk, fontsize=11)
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    if idx >= 2: ax.set_xlabel('PIT $u$')
    if idx % 2 == 0: ax.set_ylabel('Count')

plt.tight_layout()
out = os.path.join(FIG_DIR, 'fig_pit_4markets_adaptive.pdf')
fig.savefig(out, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'Saved: {out}')

print('\n--- KS statistics ---')
for mk in MARKETS:
    pit = np.load(os.path.join(RES, f'{mk}_pit_ho.npy'))
    ks_stat, ks_p = kstest(pit, 'uniform')
    crit = KS_CRIT[mk]
    print(f'  {mk}: KS={ks_stat:.4f}, crit={crit:.4f}, p={ks_p:.4f}, pass={ks_stat<crit}')
