"""Matched-paths figure for the VG_Article submission (Physica A).

For each market:
  1. Split train (70%) / test (30%) on the innovations eps_t.
  2. Fit Gaussian GARCH(1,1) on train; standardise -> z_t.
  3. NVG-SAS offline on z_t (local SAS fit at each training node).
  4. Seed loop: generate a path -> check whether it contains a spike of
     amplitude comparable to ``max(|eps_obs_test|)``; accept if so, then
     iterate until N_TARGET matched paths per market are collected.
  5. Plot a 4-panel figure: observed + grey ensemble + colored matched paths.
"""

import os
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figs_paper")
os.makedirs(OUT_DIR, exist_ok=True)

MARKETS = ["PSV", "PUN", "HH", "PJM"]
LABELS = {
    "PSV": "PSV (IT gas)",
    "PUN": "PUN (IT power)",
    "HH":  "HH (US gas)",
    "PJM": "PJM (US power)",
}

# ----------------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------------
HOLDOUT_FRAC = 0.70           # train fraction
W_ROLL       = 100
K_FIT        = 10
N_TARGET     = 3              # matched paths required per market
N_AMBIENT    = 8              # path "ensemble" grigi di sfondo
MAX_SEEDS    = 200            # budget di tentativi per match
SPIKE_FRAC   = 0.70           # |max sim| >= SPIKE_FRAC * |max obs| per match
AMBIENT_MAX  = 1.5            # ambient: |max sim| <= AMBIENT_MAX * |max obs|


# ============================================================================
# SAS, NVG, k-NN — copiate dal framework (no-Ray)
# ============================================================================

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell; w = delta * np.arcsinh(z) - eps; v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v ** 2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z ** 2) - np.log(ell))

def _sample_sas(ell, eps, delta, rng_):
    return ell * np.sinh((np.arcsinh(rng_.standard_normal()) + eps) / delta)

def _fit_sas(succ, ell_floor=None):
    fb = (float(np.std(succ)) + 1e-6, 0.0, 0.9)
    if len(succ) < 4: return fb
    def nl(p):
        ell = np.exp(p[0]); eps = p[1]; delta = np.exp(p[2]) + 0.1
        try:
            ll = _sas_logpdf(succ, ell, eps, delta)
            return -float(ll.sum()) if np.all(np.isfinite(ll)) else 1e10
        except Exception:
            return 1e10
    ell0 = float(np.std(succ)) + 1e-6
    x0 = [np.log(ell0), float(np.clip(np.mean(succ) / ell0, -1.5, 1.5)),
          np.log(max(0.7, 1e-4))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(nl, x0, method='Nelder-Mead',
                       options={'maxiter': 1000, 'xatol': 1e-5,
                                'fatol': 1e-5})
    if res.fun > 0.9e10: return fb
    ell_fit = float(np.exp(res.x[0]))
    if ell_floor is not None: ell_fit = max(ell_fit, ell_floor)
    return (ell_fit, float(np.clip(res.x[1], -3, 3)),
            float(np.exp(res.x[2]) + 0.1))


def _knn(q, F, k):
    d = np.sqrt(((F - q) ** 2).sum(axis=1))
    return np.argsort(d)[:k]

def _make_pre(W):
    last = W - 1; n = W - 1
    I = np.arange(n)[:, None]; K = np.arange(n)[None, :]
    valid = K > I
    denom = (last - I).astype(float); numer = (K - I).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(valid, numer / denom, 0.0)
    return {'I': I, 'K': K, 'valid': valid, 'frac': frac, 'last': last}

def _nvg(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk  = pre['valid'] & (y[pre['K']] >= line)
    nbr  = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0: return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])

def _build_feat(series, W=W_ROLL):
    pre = _make_pre(W)
    n = len(series) - 1
    rows = np.empty((n, 3))
    for i in range(n):
        start = max(0, i + 1 - W)
        w = series[start:i + 1]
        if len(w) < W:
            w = np.concatenate([np.zeros(W - len(w)), w])
        ec = series[i]
        tp = _nvg(w, pre)
        rows[i] = [ec ** 2, tp[0], tp[2]]
    return rows


# ============================================================================
# Offline calibration
# ============================================================================

def calibrate(eps_train):
    print(f"    [GARCH(1,1) fit on {len(eps_train)} obs]", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1,
                          dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega, a_g, b_g = float(p['omega']), float(p['alpha[1]']), float(p['beta[1]'])
    cond_vol = np.asarray(res.conditional_volatility)
    z_obs = eps_train / cond_vol

    feat = _build_feat(z_obs)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8
    fn = (feat - fm) / fs
    n_pool = len(z_obs) - 1
    ell_floor = 0.05 * float(np.std(z_obs))

    print(f"    [Fit local SAS on {n_pool} nodes (k={K_FIT})]", flush=True)
    sp = np.zeros((n_pool, 3))
    sp[:, 0] = np.std(z_obs); sp[:, 2] = 0.9
    t0 = time.time()
    for i in range(n_pool):
        if i % 200 == 0 and i > 0:
            elapsed = time.time() - t0
            rate = i / elapsed
            eta = (n_pool - i) / rate
            print(f"      {i}/{n_pool}  ({rate:.0f} nodes/s, ETA {eta:.0f}s)",
                  flush=True)
        nn = _knn(fn[i], fn[:n_pool], K_FIT + 1)
        nn = nn[nn != i][:K_FIT]
        v  = nn[nn < n_pool]
        if len(v) < 4: continue
        sp[i] = list(_fit_sas(z_obs[v + 1], ell_floor=ell_floor))

    return {
        'omega': omega, 'a_g': a_g, 'b_g': b_g,
        'sas_params': sp, 'feat_norm': fn, 'fm': fm, 'fs': fs,
        'cond_vol': cond_vol, 'z_obs': z_obs,
        'last_vol': float(cond_vol[-1]),
        'last_eps': float(eps_train[-1]),
    }


# ============================================================================
# Online simulation
# ============================================================================

def simulate_path(params, T, seed):
    rng_ = np.random.default_rng(int(seed))
    omega, a_g, b_g = params['omega'], params['a_g'], params['b_g']
    sp = params['sas_params']
    fn_v = params['feat_norm']
    fm, fs = params['fm'], params['fs']
    n_pool = len(sp)
    pre = _make_pre(W_ROLL)
    z_init = params['z_obs'][-W_ROLL:].copy()

    s2 = params['last_vol'] ** 2
    e_prev = params['last_eps']
    w_z = z_init.copy()
    es = np.empty(T)

    for t in range(T):
        s2 = omega + a_g * e_prev ** 2 + b_g * s2
        sigma_t = np.sqrt(s2)
        ec_z = w_z[-1]
        tp = _nvg(w_z, pre)
        f = np.array([ec_z ** 2, tp[0], tp[2]])
        fn_ = (f - fm) / fs
        j = int(_knn(fn_, fn_v[:n_pool], 1)[0])
        z_next = float(_sample_sas(*sp[j], rng_=rng_))
        e_next = sigma_t * z_next
        es[t] = e_next
        e_prev = e_next
        w_z = np.roll(w_z, -1); w_z[-1] = z_next
    return es


# ============================================================================
# Accept-reject loop on spike amplitude
# ============================================================================

def collect_paths(params, T, eps_test, n_target=N_TARGET,
                  n_ambient=N_AMBIENT, max_seeds=MAX_SEEDS,
                  spike_frac=SPIKE_FRAC, ambient_max=AMBIENT_MAX):
    obs_max = float(np.max(np.abs(eps_test)))
    target_amp = spike_frac * obs_max
    ambient_cap = ambient_max * obs_max
    matched, ambient = [], []
    seed = 0
    while seed < max_seeds and (len(matched) < n_target or
                                len(ambient) < n_ambient):
        seed += 1
        path = simulate_path(params, T, seed)
        max_amp = float(np.max(np.abs(path)))
        if (max_amp >= target_amp and len(matched) < n_target):
            matched.append((seed, path, max_amp))
            print(f"      seed={seed}: matched (max|eps|={max_amp:.3f} "
                  f">= {target_amp:.3f})", flush=True)
        elif (max_amp <= ambient_cap and len(ambient) < n_ambient):
            ambient.append((seed, path, max_amp))
    print(f"    (ambient cap: |max|<={ambient_cap:.2f})", flush=True)
    return matched, ambient


# ============================================================================
# Plot
# ============================================================================

def plot_panel(ax, m, eps_obs_train, eps_test, matched, ambient):
    T_test = len(eps_test)
    x_test = np.arange(T_test)
    obs_max = float(np.max(np.abs(eps_test)))

    # Ambient ensemble (light grey)
    for _, path, _ in ambient:
        ax.plot(x_test, path, color="gray", lw=0.5, alpha=0.32, zorder=1)

    # Matched paths in distinct colours
    palette = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for k, (seed, path, amp) in enumerate(matched):
        ax.plot(x_test, path, color=palette[k % len(palette)],
                lw=1.0, alpha=0.90, zorder=3,
                label=fr"seed {seed}: $\max|\varepsilon|={amp:.2f}$")

    # Observed test path (black)
    ax.plot(x_test, eps_test, color="black", lw=1.1, zorder=4,
            label=fr"observed ($\max|\varepsilon|={obs_max:.2f}$)")

    # Mark observed peak
    idx_peak = int(np.argmax(np.abs(eps_test)))
    ax.axvline(idx_peak, color="black", lw=0.5, ls=":", alpha=0.55, zorder=2)

    ax.axhline(0, color="black", lw=0.4, zorder=2)
    ax.set_xlim(0, T_test - 1)
    # Asse y fissato al max(matched, observed) con margine 15%
    matched_max = max([m[2] for m in matched]) if matched else obs_max
    y_lim = max(obs_max, matched_max) * 1.15
    ax.set_ylim(-y_lim, y_lim)
    ax.set_ylabel(r"$\varepsilon_t$  (test)")
    ax.set_title(f"{LABELS[m]}", loc="left", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right", ncol=2, framealpha=0.9)


def main():
    print("=" * 72)
    print("Generating fig_paths_matched_4markets")
    print("=" * 72)

    fig, axes = plt.subplots(4, 1, figsize=(13, 11))

    for row, m in enumerate(MARKETS):
        print(f"\n[{m}]")
        data = preprocess(m)
        eps = compute_innovations(data["detrended"], ALPHA_TCN[m]).values

        T = len(eps)
        T_train = int(np.floor(HOLDOUT_FRAC * T))
        T_test = T - T_train
        eps_train = eps[:T_train]
        eps_test  = eps[T_train:]
        print(f"    T={T}, T_train={T_train}, T_test={T_test}")

        params = calibrate(eps_train)

        print(f"    [Accept-reject: target {N_TARGET} matched paths "
              f"with spike >= {SPIKE_FRAC*100:.0f}% of "
              f"|max obs|={float(np.max(np.abs(eps_test))):.3f}]",
              flush=True)
        matched, ambient = collect_paths(params, T_test, eps_test)
        print(f"    -> {len(matched)} matched, {len(ambient)} ambient")

        plot_panel(axes[row], m, eps_train, eps_test, matched, ambient)
        if row == 3:
            axes[row].set_xlabel(r"Time index in hold-out window")

    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, "fig_paths_matched_4markets.pdf")
    plt.savefig(out_pdf, dpi=200, bbox_inches="tight")
    plt.savefig(out_pdf.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out_pdf}")


if __name__ == "__main__":
    main()
