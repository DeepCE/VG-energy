"""Hold-out coverage 70/30 (Phase 4-bis, step 2).

For every (market, model):
  T_train = floor(0.7 * T); training window [1, T_train]; test [T_train+1, T].
  Fit on the training window; simulate N=500 paths of length T_test.
  Coverage of the test-set moments against the simulated band.
  Stateful models (GARCH/RS/FHS/NVG-SAS/KNN-BOOT) start the simulation from
  the terminal state of the training window.

Output:
  s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}holdout/holdout_summary.csv
  s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}holdout/holdout_results.pkl
"""

import io
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import ray

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'holdout/'

ALPHA = {'PSV': 0.0975, 'PUN': 0.2857, 'HH': 0.1996, 'PJM': 0.3540}
MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
MODELS  = ['NVG-SAS', 'GARCH-G', 'GARCH-ST', 'JD', 'RS', 'FHS', 'KNN-BOOT']
N_SIM   = 500
N_LAGS  = 30
HOLDOUT_FRAC = 0.7
W_ROLL  = 100
K_FIT   = 10


# ===========================================================================
# Stats helpers
# ===========================================================================

def _acf_sq(x, nlags=30):
    x2 = x ** 2; xc = x2 - x2.mean(); n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0:
        return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])


def _path_stats(eps_path, nlags=30):
    s = pd.Series(eps_path)
    return (float(s.std()), float(s.skew()),
            float(s.kurt()) + 3.0, _acf_sq(eps_path, nlags))


# ===========================================================================
# SAS density / fit
# ===========================================================================

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell
    w = delta * np.arcsinh(z) - eps
    v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v ** 2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z ** 2) - np.log(ell))


def _sample_sas(ell, eps, delta, rng_):
    return ell * np.sinh((np.arcsinh(rng_.standard_normal()) + eps) / delta)


def _fit_sas(succ, ell_floor=None):
    from scipy.optimize import minimize
    fb = (float(np.std(succ)) + 1e-6, 0.0, 0.9)
    if len(succ) < 4:
        return fb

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
    if res.fun > 0.9e10:
        return fb
    ell_fit = float(np.exp(res.x[0]))
    if ell_floor is not None:
        ell_fit = max(ell_fit, ell_floor)
    return (ell_fit,
            float(np.clip(res.x[1], -3, 3)),
            float(np.exp(res.x[2]) + 0.1))


# ===========================================================================
# NVG features
# ===========================================================================

def _make_nvg_pre(W):
    last = W - 1; n = W - 1
    I = np.arange(n)[:, None]; K = np.arange(n)[None, :]
    valid = K > I
    denom = (last - I).astype(float); numer = (K - I).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(valid, numer / denom, 0.0)
    return {'I': I, 'K': K, 'valid': valid, 'frac': frac, 'last': last}


def _nvg_features(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk  = pre['valid'] & (y[pre['K']] >= line)
    nbr  = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0:
        return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])


def _knn(q, F, k):
    d = np.sqrt(((F - q) ** 2).sum(axis=1))
    return np.argsort(d)[:k]


def _build_feat(eps_obs, W=W_ROLL):
    pre = _make_nvg_pre(W)
    n = len(eps_obs) - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W)
        w = eps_obs[start:i + 1]
        if len(w) < W:
            w = np.concatenate([np.zeros(W - len(w)), w])
        tp = _nvg_features(w, pre)
        rows.append([eps_obs[i] ** 2, tp[0], tp[2]])
    return np.array(rows)


# ===========================================================================
# Hold-out fit + simulate, one function per model
# ===========================================================================

def fit_simulate_garch_gauss(eps_train, T_test, n_sim, rng):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a = float(p['alpha[1]']); b = float(p['beta[1]'])
    cond_vol = np.asarray(res.conditional_volatility)
    s2_last = float(cond_vol[-1] ** 2)
    e_last  = float(eps_train[-1])

    out = np.empty((n_sim, T_test))
    for s in range(n_sim):
        s2 = s2_last; ep = e_last
        for t in range(T_test):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * rng.standard_normal()
            out[s, t] = e
            ep = e
    return out


def _hansen_skewt_sample_vec(nu, lam, n, rng):
    from scipy.stats import t as student_t
    from scipy.special import gammaln
    c = np.exp(gammaln((nu + 1) / 2.) - gammaln(nu / 2.)) / np.sqrt(np.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    u = rng.uniform(size=n)
    z = student_t.rvs(df=nu, size=n, random_state=rng)
    out = np.empty(n)
    sc  = np.sqrt((nu - 2) / nu)
    mask_lo = u < (1 - lam) / 2
    out[mask_lo]  = (1 / b) * (sc * z[mask_lo]  * (1 - lam) - a)
    out[~mask_lo] = (1 / b) * (sc * z[~mask_lo] * (1 + lam) - a)
    return out


def fit_simulate_garch_skewt(eps_train, T_test, n_sim, rng):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='skewt')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    nu_key = 'eta' if 'eta' in p.index else 'nu'
    omega = float(p['omega']); a = float(p['alpha[1]']); b = float(p['beta[1]'])
    nu = float(p[nu_key]); lam = float(p['lambda'])
    cond_vol = np.asarray(res.conditional_volatility)
    s2_last = float(cond_vol[-1] ** 2)
    e_last  = float(eps_train[-1])

    out = np.empty((n_sim, T_test))
    for s in range(n_sim):
        s2 = s2_last; ep = e_last
        zs = _hansen_skewt_sample_vec(nu, lam, T_test, rng)
        for t in range(T_test):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * zs[t]
            out[s, t] = e
            ep = e
    return out


def fit_simulate_jd(eps_train, T_test, n_sim, rng):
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
    sigma = float(np.exp(res.x[0])); lam = float(np.exp(res.x[1]))
    mu_J = float(res.x[2]); sJ = float(np.exp(res.x[3]))
    z = rng.standard_normal((n_sim, T_test)) * sigma
    n = rng.poisson(lam, (n_sim, T_test))
    j_mean = n * mu_J
    j_std  = np.sqrt(n) * sJ
    j = j_mean + j_std * rng.standard_normal((n_sim, T_test))
    return z + j


def fit_simulate_rs(eps_train, T_test, n_sim, rng):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            mod = MarkovRegression(eps_train, k_regimes=2, trend='n',
                                    switching_variance=True)
            res = mod.fit(disp=False, em_iter=10, maxiter=200)
            s0 = float(np.sqrt(res.params['sigma2[0]']))
            s1 = float(np.sqrt(res.params['sigma2[1]']))
            p00 = float(res.params['p[0->0]']); p11 = float(res.params['p[1->1]'])
            # Filtered prob a fine training
            try:
                f = res.filtered_marginal_probabilities
                pi1_T = float(f.iloc[-1, 1] if hasattr(f, 'iloc') else f[-1, 1])
            except Exception:
                pi1_T = (1 - p00) / (2 - p00 - p11) if (2 - p00 - p11) > 1e-8 else 0.5
        except Exception:
            med = np.median(np.abs(eps_train))
            s0 = float(np.std(eps_train[np.abs(eps_train) <= med]) + 1e-6)
            s1 = float(np.std(eps_train[np.abs(eps_train) > med]) + 1e-6)
            p00 = 0.95; p11 = 0.85
            pi1_T = 0.5

    out = np.empty((n_sim, T_test))
    for sim in range(n_sim):
        st = 1 if rng.uniform() < pi1_T else 0
        for t in range(T_test):
            sigma = s1 if st == 1 else s0
            out[sim, t] = sigma * rng.standard_normal()
            stay = p11 if st == 1 else p00
            if rng.uniform() > stay:
                st = 1 - st
    return out


def fit_simulate_fhs(eps_train, T_test, n_sim, rng):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am  = arch_model(eps_train, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a = float(p['alpha[1]']); b = float(p['beta[1]'])
    cond_vol = np.asarray(res.conditional_volatility)
    z_pool = eps_train / cond_vol
    s2_last = float(cond_vol[-1] ** 2)
    e_last  = float(eps_train[-1])

    out = np.empty((n_sim, T_test))
    for s in range(n_sim):
        s2 = s2_last; ep = e_last
        zs = rng.choice(z_pool, size=T_test, replace=True)
        for t in range(T_test):
            s2 = omega + a * ep ** 2 + b * s2
            e  = np.sqrt(s2) * zs[t]
            out[s, t] = e
            ep = e
    return out


def fit_simulate_knn_boot(eps_train, T_test, n_sim, rng, W=W_ROLL, k_fit=K_FIT):
    feat = _build_feat(eps_train, W)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8
    fn = (feat - fm) / fs
    n_nodes = len(eps_train) - 1
    pre = _make_nvg_pre(W)

    out = np.empty((n_sim, T_test))
    for s in range(n_sim):
        win = eps_train[-W:].copy()
        for t in range(T_test):
            ec  = win[-1]
            tp  = _nvg_features(win, pre)
            f   = np.array([ec ** 2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            nn  = _knn(fn_, fn[:n_nodes], k_fit)
            j   = int(rng.choice(nn))
            e   = float(eps_train[j + 1])
            out[s, t] = e
            win = np.roll(win, -1); win[-1] = e
    return out


def fit_simulate_nvg_sas(eps_train, T_test, n_sim, rng, W=W_ROLL, k_fit=K_FIT):
    feat = _build_feat(eps_train, W)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8
    fn = (feat - fm) / fs
    n_nodes = len(eps_train) - 1
    ell_floor = 0.05 * float(np.std(eps_train))
    sas_params = np.zeros((n_nodes, 3))
    sas_params[:, 0] = np.std(eps_train); sas_params[:, 2] = 0.9
    for i in range(n_nodes):
        nn = _knn(fn[i], fn[:n_nodes], k_fit + 1)
        nn = nn[nn != i][:k_fit]
        v  = nn[nn < n_nodes]
        if len(v) < 4:
            continue
        sas_params[i] = list(_fit_sas(eps_train[v + 1], ell_floor=ell_floor))

    pre = _make_nvg_pre(W)
    out = np.empty((n_sim, T_test))
    for s in range(n_sim):
        win = eps_train[-W:].copy()
        for t in range(T_test):
            ec  = win[-1]
            tp  = _nvg_features(win, pre)
            f   = np.array([ec ** 2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j   = int(_knn(fn_, fn[:n_nodes], 1)[0])
            e   = float(_sample_sas(*sas_params[j], rng_=rng))
            out[s, t] = e
            win = np.roll(win, -1); win[-1] = e
    return out


# Registry
FITSIM = {
    'NVG-SAS':  fit_simulate_nvg_sas,
    'GARCH-G':  fit_simulate_garch_gauss,
    'GARCH-ST': fit_simulate_garch_skewt,
    'JD':       fit_simulate_jd,
    'RS':       fit_simulate_rs,
    'FHS':      fit_simulate_fhs,
    'KNN-BOOT': fit_simulate_knn_boot,
}


# ===========================================================================
# Coverage hold-out
# ===========================================================================

def coverage_holdout(eps_paths, eps_test, nlags=30):
    n_sim, T_test = eps_paths.shape
    stds = np.empty(n_sim); skws = np.empty(n_sim); kts = np.empty(n_sim)
    acfs = np.empty((n_sim, nlags))
    for i in range(n_sim):
        stds[i], skws[i], kts[i], acfs[i] = _path_stats(eps_paths[i], nlags)
    obs_std  = float(pd.Series(eps_test).std())
    obs_skew = float(pd.Series(eps_test).skew())
    obs_kurt = float(pd.Series(eps_test).kurt()) + 3.0
    obs_acf  = _acf_sq(eps_test, nlags)

    def _b(arr, obs):
        med = float(np.median(arr)); p5 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return med, p5, p95, (p5 <= obs <= p95)

    cs = _b(stds, obs_std);  csk = _b(skws, obs_skew)
    ck = _b(kts, obs_kurt);  ca  = _b(acfs[:, 0], float(obs_acf[0]))
    return {
        'obs_std': obs_std, 'obs_skew': obs_skew,
        'obs_kurt': obs_kurt, 'obs_acf1': float(obs_acf[0]),
        'std_med': cs[0], 'std_p5': cs[1], 'std_p95': cs[2], 'std_in': cs[3],
        'skew_med': csk[0], 'skew_p5': csk[1], 'skew_p95': csk[2], 'skew_in': csk[3],
        'kurt_med': ck[0], 'kurt_p5': ck[1], 'kurt_p95': ck[2], 'kurt_in': ck[3],
        'acf1_med': ca[0], 'acf1_p5': ca[1], 'acf1_p95': ca[2], 'acf1_in': ca[3],
        'mae_acf': float(np.abs(np.median(acfs, axis=0) - obs_acf).mean()),
        'acfs_med': np.median(acfs, axis=0),
        'acfs_p5':  np.percentile(acfs, 5, axis=0),
        'acfs_p95': np.percentile(acfs, 95, axis=0),
    }


# ===========================================================================
# MinIO + Ray
# ===========================================================================

def _minio():
    return config.minio_client()


def _dl_npy(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))


def _ul_bytes(client, data, key, ctype='application/octet-stream'):
    client.put_object(BUCKET, key, io.BytesIO(data), length=len(data),
                      content_type=ctype)


@ray.remote(num_cpus=2)
def fit_simulate_holdout_one(market, model, eps_obs, n_sim=N_SIM,
                              holdout=HOLDOUT_FRAC, base_seed=42):
    t0 = time.time()
    T = len(eps_obs)
    T_train = int(holdout * T)
    eps_train = eps_obs[:T_train]
    eps_test  = eps_obs[T_train:]
    T_test = len(eps_test)
    try:
        seed = base_seed + (hash(market + model) & 0xffffff)
        rng  = np.random.default_rng(seed)
        eps_paths = FITSIM[model](eps_train, T_test, n_sim, rng)
        cov = coverage_holdout(eps_paths, eps_test, N_LAGS)
        cov.update({'market': market, 'model': model,
                    'T_train': T_train, 'T_test': T_test,
                    'runtime': time.time() - t0, 'error': None})
    except Exception as e:
        import traceback
        cov = {'market': market, 'model': model,
               'T_train': T_train, 'T_test': T_test,
               'runtime': time.time() - t0,
               'error': f'{type(e).__name__}: {e}',
               'tb': traceback.format_exc()}
    return cov


def main():
    ray.init(address='auto')
    client = _minio()

    print(f'Hold-out 70/30 -- 4 markets x {len(MODELS)} models, N_SIM={N_SIM}')
    print(f'Markets: {MARKETS}')
    print(f'Models:  {MODELS}')

    eps_data = {}
    for m in MARKETS:
        eps_data[m] = _dl_npy(client, DATA_PFX + f'{m}_eps.npy')
        T = len(eps_data[m]); T_train = int(HOLDOUT_FRAC * T)
        print(f'  [{m}] T={T}  T_train={T_train}  T_test={T - T_train}')

    futures = []
    for market in MARKETS:
        for model in MODELS:
            f = fit_simulate_holdout_one.remote(market, model, eps_data[market])
            futures.append(f)
    print(f'\nDispatched {len(futures)} tasks. Waiting for completion...')

    results = {}
    while futures:
        ready, futures = ray.wait(futures, num_returns=1, timeout=None)
        cov = ray.get(ready[0])
        results[(cov['market'], cov['model'])] = cov
        if cov.get('error'):
            print(f'  [{cov["market"]:>3} | {cov["model"]:>9}]  ERROR in '
                  f'{cov["runtime"]:.1f}s: {cov["error"]}')
        else:
            flags = ('Y' if cov['std_in']  else '.') + \
                    ('Y' if cov['skew_in'] else '.') + \
                    ('Y' if cov['kurt_in'] else '.') + \
                    ('Y' if cov['acf1_in'] else '.')
            print(f'  [{cov["market"]:>3} | {cov["model"]:>9}]  '
                  f'{cov["runtime"]:5.1f}s  cov={flags}  '
                  f'MAE-ACF={cov["mae_acf"]:.3f}')

    pkl = pickle.dumps(results)
    _ul_bytes(client, pkl, OUT_PFX + 'holdout_results.pkl')

    rows = []
    for (market, model), r in results.items():
        if r.get('error'):
            rows.append({'market': market, 'model': model, 'error': r['error']})
            continue
        rows.append({
            'market': market, 'model': model,
            'T_train': r['T_train'], 'T_test': r['T_test'],
            'runtime': r['runtime'],
            'obs_std': r['obs_std'], 'obs_skew': r['obs_skew'],
            'obs_kurt': r['obs_kurt'], 'obs_acf1': r['obs_acf1'],
            'std_med': r['std_med'], 'std_p5': r['std_p5'], 'std_p95': r['std_p95'], 'std_in': r['std_in'],
            'skew_med': r['skew_med'], 'skew_p5': r['skew_p5'], 'skew_p95': r['skew_p95'], 'skew_in': r['skew_in'],
            'kurt_med': r['kurt_med'], 'kurt_p5': r['kurt_p5'], 'kurt_p95': r['kurt_p95'], 'kurt_in': r['kurt_in'],
            'acf1_med': r['acf1_med'], 'acf1_p5': r['acf1_p5'], 'acf1_p95': r['acf1_p95'], 'acf1_in': r['acf1_in'],
            'mae_acf': r['mae_acf'],
        })
    df = pd.DataFrame(rows)
    csv_b = df.to_csv(index=False).encode('utf-8')
    _ul_bytes(client, csv_b, OUT_PFX + 'holdout_summary.csv', 'text/csv')

    print('\n' + '=' * 80)
    print(f'Hold-out coverage: 4 stats per (market x model). Y = inside [p5,p95].')
    print('=' * 80)
    print(f'{"market":>6}  {"model":>9}  {"std":>3} {"skw":>3} {"kur":>3} {"ac1":>3}  '
          f'{"MAE-ACF":>7}  T_test')
    for market in MARKETS:
        for model in MODELS:
            r = results.get((market, model))
            if not r or r.get('error'):
                err = r.get('error', 'no result') if r else 'no result'
                print(f'{market:>6}  {model:>9}  ERR  {err[:50]}')
                continue
            f = lambda b: 'Y' if b else '.'
            print(f'{market:>6}  {model:>9}  '
                  f'{f(r["std_in"]):>3} {f(r["skew_in"]):>3} '
                  f'{f(r["kurt_in"]):>3} {f(r["acf1_in"]):>3}  '
                  f'{r["mae_acf"]:7.4f}  {r["T_test"]}')

    print(f'\nSaved: s3://{BUCKET}/{OUT_PFX}holdout_results.pkl')
    print(f'Saved: s3://{BUCKET}/{OUT_PFX}holdout_summary.csv')
    print('Done.')


if __name__ == '__main__':
    main()
