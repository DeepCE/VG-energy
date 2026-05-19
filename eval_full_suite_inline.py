"""
Eval full-suite multi-seed:
  - NVG-GARCH grid k in {5, 10, 20, 30, 50}
  - 6 benchmark (GARCH-G, GARCH-ST, JD, RS, FHS, KNN-BOOT)
  - 4 markets (PSV, PUN, HH, PJM)
  - 5 seeds × 200 paths = 1000 pooled paths per (model, market, mode)

For each configuration:
  - Coverage cells (sigma, skew, kurt, acf1) in / ho
  - MAE ACF(eps^2)         (current metric, kept for transparency)
  - MAE ACF(|eps|)          (Taylor effect, complementary)
  - Band Coverage ACF(eps^2) [P5,P95] over 30 lags  -- NEW
  - Band Coverage ACF(|eps|) [P5,P95] over 30 lags  -- NEW
  - PIT KS, PIT LB(10), mean_logscore, median_logscore

Output: s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}eval_suite/
  eval_suite_summary.csv     (per model, market, seed, mode)
  eval_suite_pit.csv         (per model, market, full sample only)
"""

import io, time, warnings
import numpy as np
import pandas as pd
import ray

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'eval_suite/'

W_ROLL = 100
N_LAGS = 30
N_SIM  = 200       # paths per seed (5 seeds x 200 = 1000 pooled)
CHUNK  = 32
BATCH  = 25
HOLDOUT_FRAC = 0.7

ALPHA = {'PSV': 0.0975, 'PUN': 0.2857, 'HH': 0.1996, 'PJM': 0.3540}
MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
SEEDS = [42, 100, 200, 300, 400]

# NVG-GARCH variants (k-grid)
NVG_KS = [5, 10, 20, 30, 50]
# Benchmark models
BENCHMARKS = ['GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']


def _minio():
    return config.minio_client()

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_bytes(client, data, key, ctype='application/octet-stream'):
    client.put_object(BUCKET, key, io.BytesIO(data), length=len(data),
                      content_type=ctype)


# ===========================================================================
# Helpers (SAS, NVG, ACF)
# ===========================================================================

from scipy.stats import kstest, norm, chi2

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell; w = delta * np.arcsinh(z) - eps; v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v ** 2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z ** 2) - np.log(ell))

def _sas_cdf(x, ell, eps, delta):
    return norm.cdf(np.sinh(delta * np.arcsinh(x / ell) - eps))

def _sample_sas(ell, eps, delta, rng_):
    return ell * np.sinh((np.arcsinh(rng_.standard_normal()) + eps) / delta)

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

def _acf_centered(x, nlags):
    """ACF su x (gia' eventualmente trasformato es x^2 o |x|)."""
    xc = x - x.mean(); n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0: return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])

def _acf_sq(x, nlags=30):  return _acf_centered(x ** 2, nlags)
def _acf_abs(x, nlags=30): return _acf_centered(np.abs(x), nlags)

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
# Coverage + extra metrics aggregator
# ===========================================================================

def coverage_extra(acf_sq_all, acf_abs_all, mom_all, eps_obs):
    """
    Compute coverage (band-membership) for moments and ACF lags.
    Inputs:
      acf_sq_all   : (B, N_LAGS) simulated ACF on eps^2
      acf_abs_all  : (B, N_LAGS) simulated ACF on |eps|
      mom_all      : (B, 3) [std, skew, kurt]
    """
    obs_std  = float(pd.Series(eps_obs).std())
    obs_skew = float(pd.Series(eps_obs).skew())
    obs_kurt = float(pd.Series(eps_obs).kurt()) + 3.0
    obs_acf_sq  = _acf_sq (eps_obs, N_LAGS)
    obs_acf_abs = _acf_abs(eps_obs, N_LAGS)

    def _band(arr, obs):
        med = float(np.median(arr)); p5 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return med, p5, p95, (p5 <= obs <= p95)

    cs  = _band(mom_all[:, 0], obs_std)
    csk = _band(mom_all[:, 1], obs_skew)
    ck  = _band(mom_all[:, 2], obs_kurt)
    ca1 = _band(acf_sq_all[:, 0], float(obs_acf_sq[0]))

    # Band coverage % over 30 lags
    p5_sq  = np.percentile(acf_sq_all,  5, axis=0)
    p95_sq = np.percentile(acf_sq_all, 95, axis=0)
    p5_abs  = np.percentile(acf_abs_all,  5, axis=0)
    p95_abs = np.percentile(acf_abs_all, 95, axis=0)
    band_cov_sq  = float(np.mean((obs_acf_sq  >= p5_sq)  & (obs_acf_sq  <= p95_sq)))
    band_cov_abs = float(np.mean((obs_acf_abs >= p5_abs) & (obs_acf_abs <= p95_abs)))

    mae_sq  = float(np.mean(np.abs(np.median(acf_sq_all,  axis=0) - obs_acf_sq)))
    mae_abs = float(np.mean(np.abs(np.median(acf_abs_all, axis=0) - obs_acf_abs)))

    return {
        'std_in': cs[3], 'skew_in': csk[3], 'kurt_in': ck[3], 'acf1_in': ca1[3],
        'mae_sq':  mae_sq,  'mae_abs':  mae_abs,
        'band_cov_sq':  band_cov_sq,
        'band_cov_abs': band_cov_abs,
    }


# ===========================================================================
# Hansen skew-t
# ===========================================================================

def _hansen_skewt_sample_vec(nu, lam, n, rng):
    from scipy.stats import t as student_t
    from scipy.special import gammaln
    c = np.exp(gammaln((nu + 1) / 2.) - gammaln(nu / 2.)) / np.sqrt(np.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    u = rng.uniform(size=n)
    z = student_t.rvs(df=nu, size=n, random_state=rng)
    out = np.empty(n); sc = np.sqrt((nu - 2) / nu)
    mask_lo = u < (1 - lam) / 2
    out[mask_lo]  = (1 / b) * (sc * z[mask_lo]  * (1 - lam) - a)
    out[~mask_lo] = (1 / b) * (sc * z[~mask_lo] * (1 + lam) - a)
    return out


# ===========================================================================
# Ray remote sim functions (each returns am_sq, am_abs, mom)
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


@ray.remote(num_cpus=1)
def sim_nvg_garch(seeds, params, T, alpha_ar):
    """NVG-GARCH (z-NVG primary): GARCH wrap + state-conditioned SAS on z."""
    omega = params['omega']; a_g = params['a_g']; b_g = params['b_g']
    sp = params['sas_params']
    feat_obs = params['feat_obs']
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn_v = (feat_obs - fm) / fs
    n_pool = len(sp)
    pre = _make_pre(W_ROLL)
    z_init = params['target_obs'][-W_ROLL:].copy()
    last_vol = params['last_vol']; last_eps = params['last_eps']

    B = len(seeds)
    am_sq  = np.empty((B, N_LAGS))
    am_abs = np.empty((B, N_LAGS))
    mm     = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        s2 = last_vol ** 2; e_prev = last_eps
        w_z = z_init.copy(); es = np.empty(T)
        for t in range(T):
            ec_z = w_z[-1]
            tp = _nvg(w_z, pre)
            f = np.array([ec_z ** 2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j = int(_knn(fn_, fn_v[:n_pool], 1)[0])
            z_next = float(_sample_sas(*sp[j], rng_=rng_))
            s2 = omega + a_g * e_prev ** 2 + b_g * s2
            sigma_t = np.sqrt(s2)
            e_next = sigma_t * z_next
            e_prev = e_next
            es[t] = e_next
            w_z = np.roll(w_z, -1); w_z[-1] = z_next
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_garch_g(seeds, params, T):
    omega = params['omega']; a = params['alpha']; b = params['beta']
    s2_init = params['s2_init']; e_init = params['e_init']
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        s2 = s2_init; ep = e_init; es = np.empty(T)
        for t in range(T):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * rng_.standard_normal()
            es[t] = e; ep = e
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_garch_st(seeds, params, T):
    omega = params['omega']; a = params['alpha']; b = params['beta']
    nu = params['nu']; lam = params['lambda']
    s2_init = params['s2_init']; e_init = params['e_init']
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        s2 = s2_init; ep = e_init; es = np.empty(T)
        zs = _hansen_skewt_sample_vec(nu, lam, T, rng_)
        for t in range(T):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * zs[t]
            es[t] = e; ep = e
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_jd(seeds, params, T):
    sigma = params['sigma']; lam = params['lambda']
    mu_J = params['mu_J']; sJ = params['sigma_J']
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        z = rng_.standard_normal(T) * sigma
        n = rng_.poisson(lam, T)
        j_mean = n * mu_J; j_std = np.sqrt(n) * sJ
        j = j_mean + j_std * rng_.standard_normal(T)
        es = z + j
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_rs(seeds, params, T):
    s0 = params['sigma_0']; s1 = params['sigma_1']
    p00 = params['p00']; p11 = params['p11']
    pi1_init = params['pi1_init']
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        st = 1 if rng_.uniform() < pi1_init else 0
        es = np.empty(T)
        for t in range(T):
            sigma = s1 if st == 1 else s0
            es[t] = sigma * rng_.standard_normal()
            stay = p11 if st == 1 else p00
            if rng_.uniform() > stay: st = 1 - st
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_fhs(seeds, params, T):
    omega = params['omega']; a = params['alpha']; b = params['beta']
    z_pool = params['z_pool']
    s2_init = params['s2_init']; e_init = params['e_init']
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        s2 = s2_init; ep = e_init; es = np.empty(T)
        zs = rng_.choice(z_pool, size=T, replace=True)
        for t in range(T):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * zs[t]
            es[t] = e; ep = e
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


@ray.remote(num_cpus=1)
def sim_knn_boot(seeds, eps_pool, feat_norm, feat_obs, T, n_pool, k_fit):
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    pre = _make_pre(W_ROLL); fn_v = feat_norm[:n_pool]
    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        w = eps_pool[-W_ROLL:].copy(); es = np.empty(T)
        for t in range(T):
            ec = w[-1]; tp = _nvg(w, pre)
            f = np.array([ec ** 2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            nn = _knn(fn_, fn_v, k_fit)
            j = int(rng_.choice(nn))
            en = float(eps_pool[j + 1])
            es[t] = en
            w = np.roll(w, -1); w[-1] = en
        am_sq [bi] = _acf_sq (es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


# ===========================================================================
# Fit functions (per-model, deterministic)
# ===========================================================================

def fit_nvg_garch(eps_obs, k_fit):
    """GARCH wrap + state-conditioned SAS on z. Returns dict with all needed fields."""
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a_g = float(p['alpha[1]']); b_g = float(p['beta[1]'])
    cond_vol = np.asarray(res.conditional_volatility)
    target_obs = eps_obs / cond_vol  # standardized z_t
    last_vol = float(cond_vol[-1])

    feat = _build_feat(target_obs)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8
    fn = (feat - fm) / fs
    n_nodes = len(target_obs) - 1
    ell_floor = 0.05 * float(np.std(target_obs))
    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(target_obs); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, target_obs, fn, k_fit, ell_floor)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]
    return {
        'k_fit': k_fit,
        'omega': omega, 'a_g': a_g, 'b_g': b_g,
        'sas_params': sp,
        'feat_obs': feat,
        'cond_vol': cond_vol, 'target_obs': target_obs,
        'last_vol': last_vol, 'last_eps': float(eps_obs[-1]),
    }


def fit_garch_g(eps_obs, last_state=False):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility)
    s2_init = float(cv[-1] ** 2) if last_state else float(np.var(eps_obs))
    e_init  = float(eps_obs[-1]) if last_state else 0.0
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']), 's2_init': s2_init, 'e_init': e_init,
            'cond_vol': cv}


def fit_garch_st(eps_obs, last_state=False):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='skewt')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    nu_key = 'eta' if 'eta' in p.index else 'nu'
    cv = np.asarray(res.conditional_volatility)
    s2_init = float(cv[-1] ** 2) if last_state else float(np.var(eps_obs))
    e_init  = float(eps_obs[-1]) if last_state else 0.0
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']), 'nu': float(p[nu_key]),
            'lambda': float(p['lambda']), 's2_init': s2_init, 'e_init': e_init,
            'cond_vol': cv}


def fit_jd(eps_obs):
    from scipy.optimize import minimize
    from scipy.special import gammaln, logsumexp
    s0 = float(np.std(eps_obs)) + 1e-8
    def neg_loglik(theta):
        log_sigma, log_lam, mu_j, log_sigma_j = theta
        sigma = np.exp(log_sigma); lam = np.exp(log_lam); sJ = np.exp(log_sigma_j)
        K = 10
        ks = np.arange(K + 1, dtype=float)
        log_pk = -lam + ks * np.log(lam + 1e-300) - gammaln(ks + 1)
        var_k = sigma ** 2 + ks * sJ ** 2
        mean_k = ks * mu_j
        diff = eps_obs[:, None] - mean_k
        log_g = -0.5 * np.log(2 * np.pi * var_k) - 0.5 * diff ** 2 / var_k
        return -logsumexp(log_pk + log_g, axis=1).sum()
    x0 = [np.log(s0), np.log(0.05), 0.0, np.log(s0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(neg_loglik, x0, method='Nelder-Mead',
                       options={'maxiter': 10000, 'xatol': 1e-5, 'fatol': 1e-5})
    return {'sigma': float(np.exp(res.x[0])), 'lambda': float(np.exp(res.x[1])),
            'mu_J': float(res.x[2]), 'sigma_J': float(np.exp(res.x[3]))}


def fit_rs(eps_obs, last_state=False):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            mod = MarkovRegression(eps_obs, k_regimes=2, trend='n',
                                    switching_variance=True)
            res = mod.fit(disp=False, em_iter=10, maxiter=200)
            sig0 = float(np.sqrt(res.params['sigma2[0]']))
            sig1 = float(np.sqrt(res.params['sigma2[1]']))
            p00  = float(res.params['p[0->0]'])
            p11  = float(res.params['p[1->1]'])
            try:
                f = res.filtered_marginal_probabilities
                pi1_seq = np.asarray(f.iloc[:, 1] if hasattr(f, 'iloc') else f[:, 1])
            except Exception:
                pi1_seq = np.full(len(eps_obs), (1 - p00) / (2 - p00 - p11))
            if last_state:
                pi1_init = float(pi1_seq[-1])
            else:
                pi1_init = (1 - p00) / (2 - p00 - p11) if (2 - p00 - p11) > 1e-8 else 0.5
            return {'sigma_0': sig0, 'sigma_1': sig1, 'p00': p00, 'p11': p11,
                    'pi1_init': pi1_init, 'pi1_seq': pi1_seq}
        except Exception:
            med = np.median(np.abs(eps_obs))
            return {'sigma_0': float(np.std(eps_obs[np.abs(eps_obs) <= med]) + 1e-6),
                    'sigma_1': float(np.std(eps_obs[np.abs(eps_obs) > med]) + 1e-6),
                    'p00': 0.95, 'p11': 0.85, 'pi1_init': 0.5,
                    'pi1_seq': np.full(len(eps_obs), 0.5)}


def fit_fhs(eps_obs, last_state=False):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility)
    z_pool = eps_obs / cv
    s2_init = float(cv[-1] ** 2) if last_state else float(np.var(eps_obs))
    e_init  = float(eps_obs[-1]) if last_state else 0.0
    return {'omega': float(p['omega']), 'alpha': float(p['alpha[1]']),
            'beta': float(p['beta[1]']), 's2_init': s2_init, 'e_init': e_init,
            'z_pool': z_pool, 'cond_vol': cv}


def fit_knn_boot(eps_obs):
    feat_obs = _build_feat(eps_obs)
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn = (feat_obs - fm) / fs
    return {'feat_obs': feat_obs, 'feat_norm': fn,
            'eps_pool': eps_obs.copy()}


# ===========================================================================
# PIT functions per model
# ===========================================================================

def pit_logscore_nvg_garch(eps_obs, params):
    sp = params['sas_params']
    feat_obs = params['feat_obs']
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn = (feat_obs - fm) / fs
    n_pool = len(sp)
    cond_vol = params['cond_vol']
    target_obs = params['target_obs']
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        sigma_t = cond_vol[t]; z_t = target_obs[t]
        i = max(0, t - 1)
        if i >= n_pool: i = n_pool - 1
        j = int(_knn(fn[i], fn[:n_pool], 1)[0])
        ell, eps_p, delta = sp[j]
        pit[t] = float(np.clip(_sas_cdf(z_t, ell, eps_p, delta), 1e-9, 1 - 1e-9))
        log_p_z = float(_sas_logpdf(np.array([z_t]), ell, eps_p, delta)[0])
        ls[t] = float(np.clip(log_p_z - np.log(sigma_t), -50, 50))
    return pit, ls


def pit_logscore_garch_g(eps_obs, params):
    cv = params['cond_vol']
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        sigma_t = cv[t]
        z = eps_obs[t] / sigma_t
        pit[t] = float(np.clip(norm.cdf(z), 1e-9, 1 - 1e-9))
        ls[t]  = float(np.clip(norm.logpdf(z) - np.log(sigma_t), -50, 50))
    return pit, ls


def pit_logscore_garch_st(eps_obs, params):
    """Hansen skew-t CDF/PDF on z_t = eps/sigma_t. Use approximation via samples."""
    cv = params['cond_vol']; nu = params['nu']; lam = params['lambda']
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    rng_ = np.random.default_rng(123)
    # Build empirical CDF from a large skew-t sample (since CDF analytic is complex)
    sample = _hansen_skewt_sample_vec(nu, lam, 100000, rng_)
    sample.sort()
    bw = max(1e-3, 1.06 * np.std(sample) * len(sample) ** (-0.2))  # Silverman
    for t in range(T):
        sigma_t = cv[t]
        z = eps_obs[t] / sigma_t
        # Empirical CDF
        rank = float(np.searchsorted(sample, z, side='right')) / len(sample)
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        # Density via KDE-Gaussian approximation on sample
        # Simpler: use t-density approximation
        from scipy.stats import t as student_t
        # Hansen skew-t density approx via student_t (ignoring skew correction);
        # but we have explicit form: f(x) = b*c*(1 + 1/(nu-2)*((bx+a)/(1+/-lam))^2)^{-(nu+1)/2}
        from scipy.special import gammaln
        c = float(np.exp(gammaln((nu + 1) / 2.) - gammaln(nu / 2.))
                  / np.sqrt(np.pi * (nu - 2)))
        a = 4 * lam * c * (nu - 2) / (nu - 1)
        b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
        denom = (1 - lam) if (b * z + a) < 0 else (1 + lam)
        arg = ((b * z + a) / denom) ** 2 / (nu - 2)
        log_f = (np.log(b) + np.log(c) - (nu + 1) / 2 * np.log(1 + arg))
        ls[t] = float(np.clip(log_f - np.log(sigma_t), -50, 50))
    return pit, ls


def pit_logscore_jd(eps_obs, params):
    """Mixture: f(eps) = sum_k Pois(k|lam) * N(eps; k*mu_J, sigma^2 + k*sigma_J^2)."""
    from scipy.special import gammaln, logsumexp
    sigma = params['sigma']; lam = params['lambda']
    mu_J = params['mu_J'];   sJ = params['sigma_J']
    K = 30
    ks = np.arange(K + 1, dtype=float)
    log_pk = -lam + ks * np.log(lam + 1e-300) - gammaln(ks + 1)
    var_k = sigma ** 2 + ks * sJ ** 2
    mean_k = ks * mu_J
    sd_k = np.sqrt(var_k)
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        e = eps_obs[t]
        # PIT: sum_k pi_k * Phi((e - mu_k)/sd_k)
        cdf_k = norm.cdf((e - mean_k) / sd_k)
        pit[t] = float(np.clip(float(np.sum(np.exp(log_pk) * cdf_k)),
                                1e-9, 1 - 1e-9))
        # Log-score: log f(e) = logsumexp(log_pk + log_phi)
        log_phi = -0.5 * np.log(2 * np.pi * var_k) - 0.5 * (e - mean_k) ** 2 / var_k
        ls[t] = float(np.clip(float(logsumexp(log_pk + log_phi)), -50, 50))
    return pit, ls


def pit_logscore_rs(eps_obs, params):
    """Mixture: pi1_t * N(0, sigma_1^2) + (1-pi1_t) * N(0, sigma_0^2)."""
    s0 = params['sigma_0']; s1 = params['sigma_1']
    pi1_seq = params['pi1_seq']
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        e = eps_obs[t]
        pi1 = pi1_seq[t] if t < len(pi1_seq) else pi1_seq[-1]
        # PIT: pi1 * Phi(e/s1) + (1-pi1)*Phi(e/s0)
        v = pi1 * norm.cdf(e / s1) + (1 - pi1) * norm.cdf(e / s0)
        pit[t] = float(np.clip(v, 1e-9, 1 - 1e-9))
        log_f1 = norm.logpdf(e, scale=s1)
        log_f0 = norm.logpdf(e, scale=s0)
        from scipy.special import logsumexp
        ls[t] = float(np.clip(float(logsumexp([np.log(pi1 + 1e-12) + log_f1,
                                                 np.log((1 - pi1) + 1e-12) + log_f0])),
                                -50, 50))
    return pit, ls


def pit_logscore_fhs(eps_obs, params):
    """PIT: empirical ECDF of z_pool, applied to z_t = eps_t/sigma_t.
       Density: KDE-Gaussian on z_pool / sigma_t."""
    cv = params['cond_vol']; z_pool = np.asarray(params['z_pool']).copy()
    z_pool.sort()
    bw = max(1e-3, 1.06 * np.std(z_pool) * len(z_pool) ** (-0.2))
    T = len(eps_obs); n_pool = len(z_pool)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        sigma_t = cv[t]
        z = eps_obs[t] / sigma_t
        rank = float(np.searchsorted(z_pool, z, side='right')) / n_pool
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        # KDE log-density at z
        u = (z - z_pool) / bw
        log_f = (np.log(np.mean(np.exp(-0.5 * u ** 2)) / (bw * np.sqrt(2 * np.pi)) + 1e-300))
        ls[t] = float(np.clip(log_f - np.log(sigma_t), -50, 50))
    return pit, ls


def pit_logscore_knn_boot(eps_obs, params, k_fit=10):
    """For each t, find k-NN in feature space, build empirical ECDF of successors,
       PIT = ECDF(eps_t), density = Gaussian KDE."""
    eps_pool = params['eps_pool']
    feat_obs = params['feat_obs']
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn = (feat_obs - fm) / fs
    n_pool = len(fn)
    T = len(eps_obs)
    pit = np.empty(T); ls = np.empty(T)
    for t in range(T):
        i = max(0, t - 1)
        if i >= n_pool: i = n_pool - 1
        nn = _knn(fn[i], fn[:n_pool], k_fit)
        succ = eps_pool[nn + 1]; succ_sorted = np.sort(succ)
        e = eps_obs[t]
        rank = float(np.searchsorted(succ_sorted, e, side='right')) / k_fit
        pit[t] = float(np.clip(rank, 1e-9, 1 - 1e-9))
        # KDE on succ
        bw = max(1e-3, 1.06 * np.std(succ) * max(k_fit, 2) ** (-0.2))
        u = (e - succ) / bw
        log_f = float(np.log(np.mean(np.exp(-0.5 * u ** 2)) / (bw * np.sqrt(2 * np.pi)) + 1e-300))
        ls[t] = float(np.clip(log_f, -50, 50))
    return pit, ls


# ===========================================================================
# Per-model run (multi-seed coverage + extras)
# ===========================================================================

def run_seed_model(model_name, params, eps_pool, T, seed, mode):
    """mode in {'in_sample','hold_out'}. Returns (acf_sq, acf_abs, mom)."""
    if mode == 'in_sample':
        seeds = list(range(seed, seed + N_SIM))
    else:
        seeds = list(range(seed + N_SIM, seed + 2 * N_SIM))
    batches = [seeds[b * BATCH:(b + 1) * BATCH]
               for b in range((N_SIM + BATCH - 1) // BATCH)]
    al_sq = []; al_abs = []; ml = []

    if model_name.startswith('NVG-GARCH-k'):
        for am_sq, am_abs, mm in ray.get([
                sim_nvg_garch.remote(b, params, T, ALPHA[params.get('_market', 'PSV')])
                for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'GARCH-G':
        for am_sq, am_abs, mm in ray.get([sim_garch_g.remote(b, params, T)
                                            for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'GARCH-ST':
        for am_sq, am_abs, mm in ray.get([sim_garch_st.remote(b, params, T)
                                            for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'JD':
        for am_sq, am_abs, mm in ray.get([sim_jd.remote(b, params, T)
                                            for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'RS':
        for am_sq, am_abs, mm in ray.get([sim_rs.remote(b, params, T)
                                            for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'FHS':
        for am_sq, am_abs, mm in ray.get([sim_fhs.remote(b, params, T)
                                            for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    elif model_name == 'KNN-BOOT':
        for am_sq, am_abs, mm in ray.get([sim_knn_boot.remote(
                b, params['eps_pool'], params['feat_norm'], params['feat_obs'],
                T, len(params['feat_norm']), 10) for b in batches]):
            al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
    return np.vstack(al_sq), np.vstack(al_abs), np.vstack(ml)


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

    cov_rows = []
    pit_rows = []
    for market in MARKETS:
        eps_full, X0 = eps_data[market]
        T = len(eps_full)
        T_train = int(HOLDOUT_FRAC * T)
        eps_train = eps_full[:T_train]
        eps_test  = eps_full[T_train:]
        T_test = len(eps_test)

        print(f'\n[{market}] T={T} T_train={T_train} T_test={T_test}')

        # ---- Pre-fit all models (full + train) -------------------------------
        t0 = time.time()
        fit_full = {}; fit_train = {}

        # NVG-GARCH grid
        for k in NVG_KS:
            name = f'NVG-GARCH-k{k}'
            ts = time.time()
            f_full = fit_nvg_garch(eps_full, k); f_full['_market'] = market
            f_train = fit_nvg_garch(eps_train, k); f_train['_market'] = market
            fit_full[name] = f_full; fit_train[name] = f_train
            print(f'    fit {name:>16}: {time.time()-ts:.1f}s')

        # Benchmarks
        for model in BENCHMARKS:
            ts = time.time()
            if model == 'GARCH-G':
                fit_full[model]  = fit_garch_g(eps_full, last_state=False)
                fit_train[model] = fit_garch_g(eps_train, last_state=True)
            elif model == 'GARCH-ST':
                fit_full[model]  = fit_garch_st(eps_full, last_state=False)
                fit_train[model] = fit_garch_st(eps_train, last_state=True)
            elif model == 'JD':
                fit_full[model]  = fit_jd(eps_full)
                fit_train[model] = fit_jd(eps_train)
            elif model == 'RS':
                fit_full[model]  = fit_rs(eps_full, last_state=False)
                fit_train[model] = fit_rs(eps_train, last_state=True)
            elif model == 'FHS':
                fit_full[model]  = fit_fhs(eps_full, last_state=False)
                fit_train[model] = fit_fhs(eps_train, last_state=True)
            elif model == 'KNN-BOOT':
                fit_full[model]  = fit_knn_boot(eps_full)
                fit_train[model] = fit_knn_boot(eps_train)
            print(f'    fit {model:>16}: {time.time()-ts:.1f}s')

        # ---- PIT (full sample only, deterministic per model) ----------------
        all_models = [f'NVG-GARCH-k{k}' for k in NVG_KS] + BENCHMARKS
        for model in all_models:
            ts = time.time()
            try:
                if model.startswith('NVG-GARCH-k'):
                    pit, ls = pit_logscore_nvg_garch(eps_full, fit_full[model])
                elif model == 'GARCH-G':
                    pit, ls = pit_logscore_garch_g(eps_full, fit_full[model])
                elif model == 'GARCH-ST':
                    pit, ls = pit_logscore_garch_st(eps_full, fit_full[model])
                elif model == 'JD':
                    pit, ls = pit_logscore_jd(eps_full, fit_full[model])
                elif model == 'RS':
                    pit, ls = pit_logscore_rs(eps_full, fit_full[model])
                elif model == 'FHS':
                    pit, ls = pit_logscore_fhs(eps_full, fit_full[model])
                elif model == 'KNN-BOOT':
                    pit, ls = pit_logscore_knn_boot(eps_full, fit_full[model])
                ks_s, ks_p = kstest(pit, 'uniform')
                lb_s, lb_p = _manual_lb(pit - 0.5, lags=10)
                pit_rows.append({
                    'model': model, 'market': market,
                    'ks_stat': float(ks_s), 'ks_pval': float(ks_p),
                    'lb_stat': lb_s, 'lb_pval': lb_p,
                    'mean_logscore': float(np.mean(ls)),
                    'median_logscore': float(np.median(ls)),
                })
                print(f'    PIT {model:>16}: KS={ks_s:.3f}(p={ks_p:.3f}) LB={lb_s:.1f} '
                      f'lscore={np.mean(ls):+.2f}  ({time.time()-ts:.1f}s)')
            except Exception as e:
                print(f'    PIT {model:>16}: FAILED -- {e}')

        # ---- Coverage cells + extras (multi-seed) ---------------------------
        for seed in SEEDS:
            for model in all_models:
                ts = time.time()
                try:
                    # IN
                    al_sq_in, al_abs_in, mom_in = run_seed_model(
                        model, fit_full[model], eps_full, T, seed, 'in_sample')
                    cov_in = coverage_extra(al_sq_in, al_abs_in, mom_in, eps_full)
                    # HO
                    al_sq_h, al_abs_h, mom_h = run_seed_model(
                        model, fit_train[model], eps_train, T_test, seed, 'hold_out')
                    cov_h = coverage_extra(al_sq_h, al_abs_h, mom_h, eps_test)
                    cov_rows.append({
                        'model': model, 'market': market, 'seed': seed,
                        'in_std': cov_in['std_in'], 'in_skew': cov_in['skew_in'],
                        'in_kurt': cov_in['kurt_in'], 'in_acf1': cov_in['acf1_in'],
                        'in_score': sum([cov_in['std_in'], cov_in['skew_in'],
                                          cov_in['kurt_in'], cov_in['acf1_in']]),
                        'in_mae_sq':  cov_in['mae_sq'],
                        'in_mae_abs': cov_in['mae_abs'],
                        'in_band_cov_sq':  cov_in['band_cov_sq'],
                        'in_band_cov_abs': cov_in['band_cov_abs'],
                        'ho_std': cov_h['std_in'], 'ho_skew': cov_h['skew_in'],
                        'ho_kurt': cov_h['kurt_in'], 'ho_acf1': cov_h['acf1_in'],
                        'ho_score': sum([cov_h['std_in'], cov_h['skew_in'],
                                          cov_h['kurt_in'], cov_h['acf1_in']]),
                        'ho_mae_sq':  cov_h['mae_sq'],
                        'ho_mae_abs': cov_h['mae_abs'],
                        'ho_band_cov_sq':  cov_h['band_cov_sq'],
                        'ho_band_cov_abs': cov_h['band_cov_abs'],
                    })
                    print(f'  seed={seed:>3} {model:>16}: '
                          f'cells_in={cov_in["std_in"]+cov_in["skew_in"]+cov_in["kurt_in"]+cov_in["acf1_in"]}/4 '
                          f'cells_ho={cov_h["std_in"]+cov_h["skew_in"]+cov_h["kurt_in"]+cov_h["acf1_in"]}/4 '
                          f'bcov_in_sq={cov_in["band_cov_sq"]:.2f} bcov_ho_sq={cov_h["band_cov_sq"]:.2f} '
                          f'({time.time()-ts:.1f}s)')
                except Exception as e:
                    print(f'  seed={seed:>3} {model:>16}: FAILED -- {e}')

        print(f'  [{market}] elapsed: {time.time()-t0:.0f}s')

    # ---- Save ---------------------------------------------------------------
    df_cov = pd.DataFrame(cov_rows)
    df_pit = pd.DataFrame(pit_rows)
    csv_cov = df_cov.to_csv(index=False).encode('utf-8')
    csv_pit = df_pit.to_csv(index=False).encode('utf-8')
    _ul_bytes(client, csv_cov, OUT_PFX + 'eval_suite_summary.csv', 'text/csv')
    _ul_bytes(client, csv_pit, OUT_PFX + 'eval_suite_pit.csv', 'text/csv')
    print(f'\nSaved {len(cov_rows)} coverage rows + {len(pit_rows)} PIT rows')
    print(f'  s3://{BUCKET}/{OUT_PFX}eval_suite_summary.csv')
    print(f'  s3://{BUCKET}/{OUT_PFX}eval_suite_pit.csv')


if __name__ == '__main__':
    main()
