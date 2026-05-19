"""PIT-only re-evaluation on the hold-out window.

Fix for the FHS in-sample trivial-pass: the PIT is recomputed for every t in
the hold-out window using the fit determined on the training window
(``fit_train``).  This makes the comparison fair between parametric and
empirical-bootstrap models.

Models: NVG-GARCH grid (k in {5,10,20,30,50}) + 6 benchmarks.

Output: s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}eval_suite/eval_suite_pit_ho.csv
"""

import io, time, warnings
import numpy as np
import pandas as pd
import ray
from scipy.stats import kstest, norm, chi2

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'eval_suite/'

W_ROLL = 100
N_LAGS = 30
CHUNK  = 32
HOLDOUT_FRAC = 0.7

ALPHA = {'PSV': 0.0975, 'PUN': 0.2857, 'HH': 0.1996, 'PJM': 0.3540}
MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
NVG_KS = [5, 10, 20, 30, 50]
BENCHMARKS = ['GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']


def _minio():
    return config.minio_client()

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_bytes(client, data, key, ctype='application/octet-stream'):
    client.put_object(BUCKET, key, io.BytesIO(data), length=len(data),
                      content_type=ctype)


# ===========================================================================
# Common helpers (SAS, NVG)
# ===========================================================================

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell; w = delta * np.arcsinh(z) - eps; v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v ** 2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z ** 2) - np.log(ell))

def _sas_cdf(x, ell, eps, delta):
    return norm.cdf(np.sinh(delta * np.arcsinh(x / ell) - eps))

def _fit_sas(succ, ell_floor=None):
    from scipy.optimize import minimize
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
                       options={'maxiter': 1000, 'xatol': 1e-5, 'fatol': 1e-5})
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

def _build_feat(eps_obs, W=W_ROLL):
    pre = _make_pre(W)
    n = len(eps_obs) - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W)
        w = eps_obs[start:i + 1]
        if len(w) < W:
            w = np.concatenate([np.zeros(W - len(w)), w])
        ec = eps_obs[i]
        tp = _nvg(w, pre)
        rows.append([ec ** 2, tp[0], tp[2]])
    return np.array(rows)


def _manual_lb(x, lags=10):
    x = np.asarray(x) - np.mean(x); n = len(x)
    c0 = float(np.dot(x, x)) / n
    if c0 <= 0: return float('nan'), float('nan')
    Q = 0.0
    for k in range(1, lags + 1):
        if n - k <= 0: break
        rk = float(np.dot(x[:-k], x[k:])) / (n * c0)
        Q += rk ** 2 / (n - k)
    Q *= n * (n + 2)
    return float(Q), float(1.0 - chi2.cdf(Q, df=lags))


# ===========================================================================
# Fit functions on TRAINING window (for HO PIT calc)
# ===========================================================================

@ray.remote(num_cpus=1)
def pc_chunk(node_indices, target_obs, feat_norm, k_fit, ell_floor):
    n = len(target_obs) - 1
    cp = np.zeros((len(node_indices), 3))
    cp[:, 0] = np.std(target_obs); cp[:, 2] = 0.9
    for ki, i in enumerate(node_indices):
        nn = _knn(feat_norm[i], feat_norm[:n], k_fit + 1)
        nn = nn[nn != i][:k_fit]
        v  = nn[nn < n]
        if len(v) < 4: continue
        cp[ki] = list(_fit_sas(target_obs[v + 1], ell_floor=ell_floor))
    return node_indices, cp


def fit_nvg_garch_train(eps_train, k_fit):
    """Fit NVG-GARCH on training window only."""
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a_g = float(p['alpha[1]']); b_g = float(p['beta[1]'])
    cond_vol_train = np.asarray(res.conditional_volatility)
    target_train = eps_train / cond_vol_train

    feat_train = _build_feat(target_train)
    fm = feat_train.mean(0); fs = feat_train.std(0) + 1e-8
    fn_train = (feat_train - fm) / fs
    n_nodes = len(target_train) - 1
    ell_floor = 0.05 * float(np.std(target_train))
    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(target_train); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, target_train, fn_train, k_fit, ell_floor)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]
    return {'k_fit': k_fit, 'omega': omega, 'a_g': a_g, 'b_g': b_g,
            'sas_params': sp, 'feat_train': feat_train,
            'fm': fm, 'fs': fs, 'fn_train': fn_train,
            'cond_vol_train': cond_vol_train,
            'last_vol_train': float(cond_vol_train[-1])}


def fit_garch_g_train(eps_train):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']),
            'last_vol': float(np.asarray(res.conditional_volatility)[-1]),
            'last_eps': float(eps_train[-1])}


def fit_garch_st_train(eps_train):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='skewt')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    nu_key = 'eta' if 'eta' in p.index else 'nu'
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']), 'nu': float(p[nu_key]),
            'lambda': float(p['lambda']),
            'last_vol': float(np.asarray(res.conditional_volatility)[-1]),
            'last_eps': float(eps_train[-1])}


def fit_jd_train(eps_train):
    from scipy.optimize import minimize
    from scipy.special import gammaln, logsumexp
    s0 = float(np.std(eps_train)) + 1e-8
    def neg_loglik(theta):
        log_sigma, log_lam, mu_j, log_sigma_j = theta
        sigma = np.exp(log_sigma); lam = np.exp(log_lam); sJ = np.exp(log_sigma_j)
        K = 10
        ks = np.arange(K + 1, dtype=float)
        log_pk = -lam + ks * np.log(lam + 1e-300) - gammaln(ks + 1)
        var_k = sigma ** 2 + ks * sJ ** 2
        mean_k = ks * mu_j
        diff = eps_train[:, None] - mean_k
        log_g = -0.5 * np.log(2 * np.pi * var_k) - 0.5 * diff ** 2 / var_k
        return -logsumexp(log_pk + log_g, axis=1).sum()
    x0 = [np.log(s0), np.log(0.05), 0.0, np.log(s0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(neg_loglik, x0, method='Nelder-Mead',
                       options={'maxiter': 10000, 'xatol': 1e-5, 'fatol': 1e-5})
    return {'sigma': float(np.exp(res.x[0])), 'lambda': float(np.exp(res.x[1])),
            'mu_J': float(res.x[2]), 'sigma_J': float(np.exp(res.x[3]))}


def fit_rs_train(eps_train):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            mod = MarkovRegression(eps_train, k_regimes=2, trend='n',
                                    switching_variance=True)
            res = mod.fit(disp=False, em_iter=10, maxiter=200)
            sig0 = float(np.sqrt(res.params['sigma2[0]']))
            sig1 = float(np.sqrt(res.params['sigma2[1]']))
            p00  = float(res.params['p[0->0]'])
            p11  = float(res.params['p[1->1]'])
            try:
                f = res.filtered_marginal_probabilities
                pi1_train = np.asarray(f.iloc[:, 1] if hasattr(f, 'iloc') else f[:, 1])
                pi1_init  = float(pi1_train[-1])
            except Exception:
                pi1_init = (1 - p00) / (2 - p00 - p11)
            return {'sigma_0': sig0, 'sigma_1': sig1, 'p00': p00, 'p11': p11,
                    'pi1_init': pi1_init}
        except Exception:
            med = np.median(np.abs(eps_train))
            return {'sigma_0': float(np.std(eps_train[np.abs(eps_train) <= med]) + 1e-6),
                    'sigma_1': float(np.std(eps_train[np.abs(eps_train) > med]) + 1e-6),
                    'p00': 0.95, 'p11': 0.85, 'pi1_init': 0.5}


def fit_fhs_train(eps_train):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility)
    z_pool = eps_train / cv     # training residuals only
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']),
            'last_vol': float(cv[-1]), 'last_eps': float(eps_train[-1]),
            'z_pool': z_pool}


def fit_knn_boot_train(eps_train):
    feat_train = _build_feat(eps_train)
    fm = feat_train.mean(0); fs = feat_train.std(0) + 1e-8
    fn = (feat_train - fm) / fs
    return {'feat_train': feat_train, 'fn_train': fn,
            'fm': fm, 'fs': fs, 'eps_train': eps_train.copy()}


# ===========================================================================
# PIT functions on HOLD-OUT window
# ===========================================================================

def _project_garch(omega, a, b, eps_test, last_vol, last_eps):
    """Roll forward conditional volatility on hold-out from training-final state."""
    T = len(eps_test)
    cv = np.empty(T)
    s2 = last_vol ** 2; ep = last_eps
    for t in range(T):
        s2 = omega + a * ep ** 2 + b * s2
        cv[t] = np.sqrt(s2)
        ep = eps_test[t]
    return cv


def _pit_predictive_simulation(eps_test, draw_fn, n_draw=2000):
    """Generic Monte Carlo PIT: draw n_draw from sequential predictive
    one-step at each t, then PIT_t = (#draws <= eps_test[t]) / n_draw."""
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    rng = np.random.default_rng(7)
    for t in range(T):
        samples = draw_fn(t, n_draw, rng)
        samples = np.asarray(samples)
        rank = float(np.searchsorted(np.sort(samples), eps_test[t], side='right')) / n_draw
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        # log-density via KDE-Gaussian
        bw = max(1e-3, 1.06 * np.std(samples) * n_draw ** (-0.2))
        u = (eps_test[t] - samples) / bw
        log_f = float(np.log(np.mean(np.exp(-0.5 * u ** 2)) /
                              (bw * np.sqrt(2 * np.pi)) + 1e-300))
        ls[t] = float(np.clip(log_f, -50, 50))
    return pit, ls


# --- NVG-GARCH ---------------------------------------------------------------
def pit_nvg_garch_ho(eps_test, params, eps_train):
    omega = params['omega']; a_g = params['a_g']; b_g = params['b_g']
    sp = params['sas_params']
    fm = params['fm']; fs = params['fs']; fn_train = params['fn_train']
    n_pool = len(sp)
    last_vol = params['last_vol_train']
    last_eps = float(eps_train[-1])
    pre = _make_pre(W_ROLL)
    z_window = (eps_train / params['cond_vol_train'])[-W_ROLL:].copy()

    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    s2 = last_vol ** 2; ep = last_eps
    for t in range(T):
        # Roll forward sigma_t
        s2 = omega + a_g * ep ** 2 + b_g * s2
        sigma_t = np.sqrt(s2)
        # Build current feature from rolling window of z (past window)
        ec_z = z_window[-1]
        tp = _nvg(z_window, pre)
        f = np.array([ec_z ** 2, tp[0], tp[2]])
        fn_ = (f - fm) / fs
        j = int(_knn(fn_, fn_train[:n_pool], 1)[0])
        ell, eps_p, delta = sp[j]
        # PIT/log-density on z = eps_test[t]/sigma_t
        z_t = eps_test[t] / sigma_t
        pit[t] = float(np.clip(_sas_cdf(z_t, ell, eps_p, delta), 1e-9, 1 - 1e-9))
        log_p_z = float(_sas_logpdf(np.array([z_t]), ell, eps_p, delta)[0])
        ls[t] = float(np.clip(log_p_z - np.log(sigma_t), -50, 50))
        # Roll forward eps and z window
        ep = eps_test[t]
        z_window = np.roll(z_window, -1); z_window[-1] = z_t
    return pit, ls


# --- GARCH-G -----------------------------------------------------------------
def pit_garch_g_ho(eps_test, params):
    cv = _project_garch(params['omega'], params['alpha'], params['beta'],
                          eps_test, params['last_vol'], params['last_eps'])
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        z = eps_test[t] / cv[t]
        pit[t] = float(np.clip(norm.cdf(z), 1e-9, 1 - 1e-9))
        ls[t]  = float(np.clip(norm.logpdf(z) - np.log(cv[t]), -50, 50))
    return pit, ls


# --- GARCH-ST ----------------------------------------------------------------
def pit_garch_st_ho(eps_test, params):
    from scipy.special import gammaln
    cv = _project_garch(params['omega'], params['alpha'], params['beta'],
                          eps_test, params['last_vol'], params['last_eps'])
    nu = params['nu']; lam = params['lambda']
    # Build empirical sample from skew-t for KS via ECDF
    rng_ = np.random.default_rng(123)
    from scipy.stats import t as student_t
    sample = np.empty(50000)
    c = float(np.exp(gammaln((nu + 1) / 2.) - gammaln(nu / 2.))
              / np.sqrt(np.pi * (nu - 2)))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    u = rng_.uniform(size=50000)
    z_t_samp = student_t.rvs(df=nu, size=50000, random_state=rng_)
    mask_lo = u < (1 - lam) / 2
    sc = np.sqrt((nu - 2) / nu)
    sample[mask_lo]  = (1 / b) * (sc * z_t_samp[mask_lo]  * (1 - lam) - a)
    sample[~mask_lo] = (1 / b) * (sc * z_t_samp[~mask_lo] * (1 + lam) - a)
    sample.sort()

    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        z = eps_test[t] / cv[t]
        rank = float(np.searchsorted(sample, z, side='right')) / len(sample)
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        denom = (1 - lam) if (b * z + a) < 0 else (1 + lam)
        arg = ((b * z + a) / denom) ** 2 / (nu - 2)
        log_f = float(np.log(b) + np.log(c) - (nu + 1) / 2 * np.log(1 + arg))
        ls[t] = float(np.clip(log_f - np.log(cv[t]), -50, 50))
    return pit, ls


# --- JD ----------------------------------------------------------------------
def pit_jd_ho(eps_test, params):
    from scipy.special import gammaln, logsumexp
    sigma = params['sigma']; lam = params['lambda']
    mu_J = params['mu_J']; sJ = params['sigma_J']
    K = 30
    ks = np.arange(K + 1, dtype=float)
    log_pk = -lam + ks * np.log(lam + 1e-300) - gammaln(ks + 1)
    var_k = sigma ** 2 + ks * sJ ** 2
    sd_k = np.sqrt(var_k); mean_k = ks * mu_J
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        e = eps_test[t]
        cdf_k = norm.cdf((e - mean_k) / sd_k)
        pit[t] = float(np.clip(float(np.sum(np.exp(log_pk) * cdf_k)),
                                1e-9, 1 - 1e-9))
        log_phi = -0.5 * np.log(2 * np.pi * var_k) - 0.5 * (e - mean_k) ** 2 / var_k
        ls[t] = float(np.clip(float(logsumexp(log_pk + log_phi)), -50, 50))
    return pit, ls


# --- RS ----------------------------------------------------------------------
def pit_rs_ho(eps_test, params):
    """Project regime probabilities forward via Markov transition; mixture of
    N(0, sigma_0^2) and N(0, sigma_1^2) per t."""
    s0 = params['sigma_0']; s1 = params['sigma_1']
    p00 = params['p00']; p11 = params['p11']
    pi1 = float(params['pi1_init'])
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    from scipy.special import logsumexp
    for t in range(T):
        e = eps_test[t]
        v = pi1 * norm.cdf(e / s1) + (1 - pi1) * norm.cdf(e / s0)
        pit[t] = float(np.clip(v, 1e-9, 1 - 1e-9))
        log_f1 = norm.logpdf(e, scale=s1); log_f0 = norm.logpdf(e, scale=s0)
        ls[t] = float(np.clip(float(logsumexp([np.log(pi1 + 1e-12) + log_f1,
                                                 np.log((1 - pi1) + 1e-12) + log_f0])),
                                -50, 50))
        # Markov forecast
        pi1_next = pi1 * p11 + (1 - pi1) * (1 - p00)
        pi1 = pi1_next
    return pit, ls


# --- FHS  (FIX: z_pool from training only; eps_test unseen) -----------------
def pit_fhs_ho(eps_test, params):
    """Hold-out PIT: ``cv`` projects forward; the ECDF of ``z_pool`` from the
    training set is applied to ``eps_test[t]/sigma_t`` -- no in-sample bias."""
    cv = _project_garch(params['omega'], params['alpha'], params['beta'],
                          eps_test, params['last_vol'], params['last_eps'])
    z_pool = np.asarray(params['z_pool']).copy(); z_pool.sort()
    n_pool = len(z_pool)
    bw = max(1e-3, 1.06 * np.std(z_pool) * n_pool ** (-0.2))
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        z = eps_test[t] / cv[t]
        rank = float(np.searchsorted(z_pool, z, side='right')) / n_pool
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        u = (z - z_pool) / bw
        log_f = float(np.log(np.mean(np.exp(-0.5 * u ** 2)) /
                              (bw * np.sqrt(2 * np.pi)) + 1e-300))
        ls[t] = float(np.clip(log_f - np.log(cv[t]), -50, 50))
    return pit, ls


# --- KNN-BOOT ----------------------------------------------------------------
def pit_knn_boot_ho(eps_test, params, eps_train, k_fit=10):
    feat_train = params['feat_train']; fn_train = params['fn_train']
    fm = params['fm']; fs = params['fs']
    n_pool = len(fn_train)
    pre = _make_pre(W_ROLL)
    win = eps_train[-W_ROLL:].copy()
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        ec = win[-1]; tp = _nvg(win, pre)
        f = np.array([ec ** 2, tp[0], tp[2]])
        fn_ = (f - fm) / fs
        nn = _knn(fn_, fn_train[:n_pool], k_fit)
        succ = eps_train[nn + 1]
        succ_sorted = np.sort(succ)
        e = eps_test[t]
        rank = float(np.searchsorted(succ_sorted, e, side='right')) / k_fit
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        bw = max(1e-3, 1.06 * np.std(succ) * max(k_fit, 2) ** (-0.2))
        u = (e - succ) / bw
        log_f = float(np.log(np.mean(np.exp(-0.5 * u ** 2)) /
                              (bw * np.sqrt(2 * np.pi)) + 1e-300))
        ls[t] = float(np.clip(log_f, -50, 50))
        # Roll window with realised
        win = np.roll(win, -1); win[-1] = e
    return pit, ls


# ===========================================================================
# Main
# ===========================================================================

def main():
    ray.init(address='auto')
    client = _minio()

    eps_data = {}
    for m in MARKETS:
        eps_data[m] = (_dl(client, DATA_PFX + f'{m}_eps.npy'),
                       float(_dl(client, DATA_PFX + f'{m}_X0.npy')))

    rows = []
    for market in MARKETS:
        eps_full, X0 = eps_data[market]
        T = len(eps_full); T_train = int(HOLDOUT_FRAC * T)
        eps_train = eps_full[:T_train]; eps_test = eps_full[T_train:]
        T_test = len(eps_test)
        print(f'\n[{market}] T_train={T_train} T_test={T_test}')

        # Pre-fit on TRAINING only
        ts = time.time()
        nvg_fits = {}
        for k in NVG_KS:
            nvg_fits[f'NVG-GARCH-k{k}'] = fit_nvg_garch_train(eps_train, k)
        bench_fits = {
            'GARCH-G':  fit_garch_g_train(eps_train),
            'GARCH-ST': fit_garch_st_train(eps_train),
            'JD':       fit_jd_train(eps_train),
            'RS':       fit_rs_train(eps_train),
            'FHS':      fit_fhs_train(eps_train),
            'KNN-BOOT': fit_knn_boot_train(eps_train),
        }
        print(f'    fits done in {time.time()-ts:.1f}s')

        # PIT on HO
        for name, p in nvg_fits.items():
            ts = time.time()
            try:
                pit, ls = pit_nvg_garch_ho(eps_test, p, eps_train)
                ks_s, ks_p = kstest(pit, 'uniform')
                lb_s, lb_p = _manual_lb(pit - 0.5, lags=10)
                rows.append({'model': name, 'market': market,
                             'ks_stat': float(ks_s), 'ks_pval': float(ks_p),
                             'lb_stat': lb_s, 'lb_pval': lb_p,
                             'mean_logscore': float(np.mean(ls)),
                             'median_logscore': float(np.median(ls))})
                print(f'    HO PIT {name:>16}: KS={ks_s:.3f}(p={ks_p:.3f}) '
                      f'LB={lb_s:.1f} ls={np.mean(ls):+.2f}  ({time.time()-ts:.1f}s)')
            except Exception as e:
                print(f'    HO PIT {name:>16}: FAILED -- {e}')

        for model, p in bench_fits.items():
            ts = time.time()
            try:
                if model == 'GARCH-G':    pit, ls = pit_garch_g_ho(eps_test, p)
                elif model == 'GARCH-ST': pit, ls = pit_garch_st_ho(eps_test, p)
                elif model == 'JD':       pit, ls = pit_jd_ho(eps_test, p)
                elif model == 'RS':       pit, ls = pit_rs_ho(eps_test, p)
                elif model == 'FHS':      pit, ls = pit_fhs_ho(eps_test, p)
                elif model == 'KNN-BOOT': pit, ls = pit_knn_boot_ho(eps_test, p, eps_train)
                ks_s, ks_p = kstest(pit, 'uniform')
                lb_s, lb_p = _manual_lb(pit - 0.5, lags=10)
                rows.append({'model': model, 'market': market,
                             'ks_stat': float(ks_s), 'ks_pval': float(ks_p),
                             'lb_stat': lb_s, 'lb_pval': lb_p,
                             'mean_logscore': float(np.mean(ls)),
                             'median_logscore': float(np.median(ls))})
                print(f'    HO PIT {model:>16}: KS={ks_s:.3f}(p={ks_p:.3f}) '
                      f'LB={lb_s:.1f} ls={np.mean(ls):+.2f}  ({time.time()-ts:.1f}s)')
            except Exception as e:
                print(f'    HO PIT {model:>16}: FAILED -- {e}')

    df = pd.DataFrame(rows)
    csv = df.to_csv(index=False).encode('utf-8')
    _ul_bytes(client, csv, OUT_PFX + 'eval_suite_pit_ho.csv', 'text/csv')
    print(f'\nSaved {len(rows)} HO PIT rows to s3://{BUCKET}/{OUT_PFX}eval_suite_pit_ho.csv')


if __name__ == '__main__':
    main()
