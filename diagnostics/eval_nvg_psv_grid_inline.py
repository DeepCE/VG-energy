"""PSV grid: 7 feature setups x 6 k values.

Feature variants (includes signed / skewed ones to capture the HH skewness
of +2.99):

  FULL       : (z^2, deg, maxdist)
  AGG-MEAN   : (z^2, z2_bar_N)
  AGG-KURT   : (z^2, kurt_N)
  AGG-SKEW   : (z^2, skew_N)
  PURE-NVG   : (z2_bar_N, kurt_N)
  AGG-Z      : (z, deg, maxdist)
  AGG-FULL   : (z_bar_N, z2_bar_N, kurt_N, skew_N) -- 4d pure NVG

k values: 5, 10, 15, 20, 30, 50.
"""

import io, os, sys, time, warnings
import numpy as np
import pandas as pd
import ray
from scipy.stats import kstest, norm, chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'nvg_psv_grid/'

W_ROLL = 100
N_LAGS = 30
N_SIM = 200
CHUNK = 32
BATCH = 25
HOLDOUT_FRAC = 0.7

MARKET = 'PSV'
SEEDS = [42, 100, 200, 300, 400]
VARIANTS = ['FULL', 'AGG-MEAN', 'AGG-KURT', 'AGG-SKEW', 'PURE-NVG', 'AGG-Z', 'AGG-FULL']
K_VALUES = [5, 10, 15, 20, 30, 50]


def _minio():
    return config.minio_client()

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_bytes(client, data, key, ctype='application/octet-stream'):
    client.put_object(BUCKET, key, io.BytesIO(data), length=len(data), content_type=ctype)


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

PRE_W = _make_pre(W_ROLL)


def _nvg_full(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk = pre['valid'] & (y[pre['K']] >= line)
    nbr = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0: return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])


def _nvg_neighbors_idx(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk = pre['valid'] & (y[pre['K']] >= line)
    nbr = np.where(~blk.any(axis=1))[0]
    return nbr


def _nvg_agg_stats(window, pre):
    nbr = _nvg_neighbors_idx(window, pre)
    if len(nbr) < 4:
        return {'z2_bar': float(window[-1] ** 2), 'kurt': 3.0,
                'skew': 0.0, 'z_bar': 0.0}
    vals = window[nbr]
    z2_bar = float(np.mean(vals ** 2))
    z_bar = float(np.mean(vals))
    m = vals.mean(); dev = vals - m
    m2 = float(np.mean(dev ** 2))
    if m2 > 1e-12:
        m3 = float(np.mean(dev ** 3))
        m4 = float(np.mean(dev ** 4))
        skew = m3 / (m2 ** 1.5)
        kurt = m4 / (m2 ** 2)
    else:
        skew = 0.0; kurt = 3.0
    return {'z2_bar': z2_bar, 'z_bar': z_bar,
            'kurt': float(kurt), 'skew': float(skew)}


def _build_query_feat(window, ec_z, variant):
    if variant == 'FULL':
        tp = _nvg_full(window, PRE_W)
        return np.array([ec_z ** 2, tp[0], tp[2]])
    if variant == 'AGG-Z':
        tp = _nvg_full(window, PRE_W)
        return np.array([ec_z, tp[0], tp[2]])
    agg = _nvg_agg_stats(window, PRE_W)
    if variant == 'AGG-MEAN':
        return np.array([ec_z ** 2, agg['z2_bar']])
    elif variant == 'AGG-KURT':
        return np.array([ec_z ** 2, agg['kurt']])
    elif variant == 'AGG-SKEW':
        return np.array([ec_z ** 2, agg['skew']])
    elif variant == 'PURE-NVG':
        return np.array([agg['z2_bar'], agg['kurt']])
    elif variant == 'AGG-FULL':
        return np.array([agg['z_bar'], agg['z2_bar'], agg['kurt'], agg['skew']])
    raise ValueError(variant)


def _build_feat_variant(target_obs, variant):
    n_nodes = len(target_obs) - 1
    rows = []
    for i in range(n_nodes):
        ec = target_obs[i]
        start = max(0, i + 1 - W_ROLL)
        w = target_obs[start:i + 1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
        rows.append(_build_query_feat(w, ec, variant))
    return np.array(rows, dtype=float)


def _acf_centered(x, nlags):
    xc = x - x.mean(); n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0: return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])

def _acf_sq(x, nlags=30):  return _acf_centered(x ** 2, nlags)
def _acf_abs(x, nlags=30): return _acf_centered(np.abs(x), nlags)


def coverage_extra(acf_sq_all, acf_abs_all, mom_all, eps_obs):
    obs_std = float(pd.Series(eps_obs).std())
    obs_skew = float(pd.Series(eps_obs).skew())
    obs_kurt = float(pd.Series(eps_obs).kurt()) + 3.0
    obs_acf_sq = _acf_sq(eps_obs, N_LAGS)
    obs_acf_abs = _acf_abs(eps_obs, N_LAGS)

    def _band(arr, obs):
        return float(np.percentile(arr, 5)) <= obs <= float(np.percentile(arr, 95))

    p5_sq = np.percentile(acf_sq_all, 5, axis=0); p95_sq = np.percentile(acf_sq_all, 95, axis=0)
    p5_abs = np.percentile(acf_abs_all, 5, axis=0); p95_abs = np.percentile(acf_abs_all, 95, axis=0)
    band_cov_sq = float(np.mean((obs_acf_sq >= p5_sq) & (obs_acf_sq <= p95_sq)))
    band_cov_abs = float(np.mean((obs_acf_abs >= p5_abs) & (obs_acf_abs <= p95_abs)))
    mae_sq = float(np.mean(np.abs(np.median(acf_sq_all, axis=0) - obs_acf_sq)))
    mae_abs = float(np.mean(np.abs(np.median(acf_abs_all, axis=0) - obs_acf_abs)))

    return {
        'std_in': _band(mom_all[:, 0], obs_std),
        'skew_in': _band(mom_all[:, 1], obs_skew),
        'kurt_in': _band(mom_all[:, 2], obs_kurt),
        'acf1_in': _band(acf_sq_all[:, 0], float(obs_acf_sq[0])),
        'mae_sq': mae_sq, 'mae_abs': mae_abs,
        'band_cov_sq': band_cov_sq, 'band_cov_abs': band_cov_abs,
    }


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


@ray.remote(num_cpus=1)
def pc_chunk(node_indices, target_obs, feat_norm, k_fit, ell_floor):
    n = len(target_obs) - 1
    cp = np.zeros((len(node_indices), 3))
    cp[:, 0] = np.std(target_obs); cp[:, 2] = 0.9
    for ki, i in enumerate(node_indices):
        nn = _knn(feat_norm[i], feat_norm[:n], k_fit + 1)
        nn = nn[nn != i][:k_fit]
        v = nn[nn < n]
        if len(v) < 4: continue
        cp[ki] = list(_fit_sas(target_obs[v + 1], ell_floor=ell_floor))
    return node_indices, cp


@ray.remote(num_cpus=1)
def sim_variant(seeds, params, T, variant):
    omega = params['omega']; a_g = params['a_g']; b_g = params['b_g']
    sp = params['sas_params']
    fm = params['fm']; fs = params['fs']; fn_v = params['fn_train']
    n_pool = len(sp)
    z_init = params['z_last_window'].copy()
    last_vol = params['last_vol']; last_eps = params['last_eps']

    B = len(seeds)
    am_sq = np.empty((B, N_LAGS)); am_abs = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        s2 = last_vol ** 2; e_prev = last_eps
        w_z = z_init.copy(); es = np.empty(T)
        for t in range(T):
            ec_z = w_z[-1]
            f = _build_query_feat(w_z, ec_z, variant)
            fn_ = (f - fm) / fs
            j = int(_knn(fn_, fn_v[:n_pool], 1)[0])
            z_next = float(_sample_sas(*sp[j], rng_=rng_))
            s2 = omega + a_g * e_prev ** 2 + b_g * s2
            sigma_t = np.sqrt(s2)
            e_next = sigma_t * z_next
            e_prev = e_next
            es[t] = e_next
            w_z = np.roll(w_z, -1); w_z[-1] = z_next
        am_sq[bi] = _acf_sq(es, N_LAGS)
        am_abs[bi] = _acf_abs(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]
    return am_sq, am_abs, mm


def fit_variant(eps_obs, variant, k_fit):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a_g = float(p['alpha[1]']); b_g = float(p['beta[1]'])
    cv = np.asarray(res.conditional_volatility)
    z = eps_obs / cv
    last_vol = float(cv[-1])

    feat = _build_feat_variant(z, variant)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8
    fn = (feat - fm) / fs
    n_nodes = len(z) - 1
    ell_floor = 0.05 * float(np.std(z))
    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(z); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, z, fn, k_fit, ell_floor)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]
    return {
        'variant': variant, 'k_fit': k_fit,
        'omega': omega, 'a_g': a_g, 'b_g': b_g,
        'sas_params': sp, 'fm': fm, 'fs': fs, 'fn_train': fn,
        'z_train': z, 'cond_vol_train': cv,
        'last_vol': last_vol, 'last_eps': float(eps_obs[-1]),
        'z_last_window': z[-W_ROLL:].copy(),
    }


def pit_logscore_variant(eps_test, params, eps_train, variant):
    omega = params['omega']; a_g = params['a_g']; b_g = params['b_g']
    sp = params['sas_params']
    fm = params['fm']; fs = params['fs']; fn_train = params['fn_train']
    n_pool = len(sp)
    last_vol = params['last_vol']; last_eps = float(eps_train[-1])
    z_window = params['z_last_window'].copy()
    T = len(eps_test)
    pit = np.empty(T); ls = np.empty(T)
    s2 = last_vol ** 2; ep = last_eps
    for t in range(T):
        s2 = omega + a_g * ep ** 2 + b_g * s2
        sigma_t = np.sqrt(s2)
        ec_z = z_window[-1]
        f = _build_query_feat(z_window, ec_z, variant)
        fn_ = (f - fm) / fs
        j = int(_knn(fn_, fn_train[:n_pool], 1)[0])
        ell, eps_p, delta = sp[j]
        z_t = eps_test[t] / sigma_t
        pit[t] = float(np.clip(_sas_cdf(z_t, ell, eps_p, delta), 1e-9, 1 - 1e-9))
        log_p_z = float(_sas_logpdf(np.array([z_t]), ell, eps_p, delta)[0])
        ls[t] = float(np.clip(log_p_z - np.log(sigma_t), -50, 50))
        ep = eps_test[t]
        z_window = np.roll(z_window, -1); z_window[-1] = z_t
    return pit, ls


def main():
    ray.init(address='auto')
    client = _minio()

    eps_full = _dl(client, DATA_PFX + f'{MARKET}_eps.npy')
    T = len(eps_full); T_train = int(HOLDOUT_FRAC * T)
    eps_train = eps_full[:T_train]; eps_test = eps_full[T_train:]
    T_test = len(eps_test)
    print(f'\n[{MARKET}] T={T} T_train={T_train} T_test={T_test}')

    cov_rows = []; pit_rows = []
    for variant in VARIANTS:
        for k_fit in K_VALUES:
            ts = time.time()
            fit_full = fit_variant(eps_full, variant, k_fit)
            fit_train = fit_variant(eps_train, variant, k_fit)
            print(f'  fit {variant:>10} k={k_fit:>2}: {time.time()-ts:.1f}s')

            try:
                pit, ls = pit_logscore_variant(eps_test, fit_train, eps_train, variant)
                ks_s, ks_p = kstest(pit, 'uniform')
                lb_s, lb_p = _manual_lb(pit - 0.5, lags=10)
                pit_rows.append({
                    'variant': variant, 'k_fit': k_fit, 'market': MARKET,
                    'ks_stat': float(ks_s), 'ks_pval': float(ks_p),
                    'lb_stat': lb_s, 'lb_pval': lb_p,
                    'mean_logscore': float(np.mean(ls)),
                })
                print(f'  PIT {variant:>10} k={k_fit:>2}: KS={ks_s:.3f} LB={lb_s:.1f} ls={np.mean(ls):+.2f}')
            except Exception as e:
                print(f'  PIT {variant:>10} k={k_fit:>2}: FAILED -- {e}')

            for seed in SEEDS:
                try:
                    seeds_in = list(range(seed, seed + N_SIM))
                    batches = [seeds_in[b*BATCH:(b+1)*BATCH] for b in range((N_SIM+BATCH-1)//BATCH)]
                    al_sq, al_abs, ml = [], [], []
                    for am_sq, am_abs, mm in ray.get([sim_variant.remote(b, fit_full, T, variant) for b in batches]):
                        al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
                    cov_in = coverage_extra(np.vstack(al_sq), np.vstack(al_abs), np.vstack(ml), eps_full)
                    seeds_h = list(range(seed+N_SIM, seed+2*N_SIM))
                    batches = [seeds_h[b*BATCH:(b+1)*BATCH] for b in range((N_SIM+BATCH-1)//BATCH)]
                    al_sq, al_abs, ml = [], [], []
                    for am_sq, am_abs, mm in ray.get([sim_variant.remote(b, fit_train, T_test, variant) for b in batches]):
                        al_sq.append(am_sq); al_abs.append(am_abs); ml.append(mm)
                    cov_h = coverage_extra(np.vstack(al_sq), np.vstack(al_abs), np.vstack(ml), eps_test)
                    cov_rows.append({
                        'variant': variant, 'k_fit': k_fit, 'market': MARKET, 'seed': seed,
                        'in_std': cov_in['std_in'], 'in_skew': cov_in['skew_in'],
                        'in_kurt': cov_in['kurt_in'], 'in_acf1': cov_in['acf1_in'],
                        'in_score': sum([cov_in['std_in'], cov_in['skew_in'], cov_in['kurt_in'], cov_in['acf1_in']]),
                        'in_mae_sq': cov_in['mae_sq'], 'in_mae_abs': cov_in['mae_abs'],
                        'in_band_cov_sq': cov_in['band_cov_sq'], 'in_band_cov_abs': cov_in['band_cov_abs'],
                        'ho_std': cov_h['std_in'], 'ho_skew': cov_h['skew_in'],
                        'ho_kurt': cov_h['kurt_in'], 'ho_acf1': cov_h['acf1_in'],
                        'ho_score': sum([cov_h['std_in'], cov_h['skew_in'], cov_h['kurt_in'], cov_h['acf1_in']]),
                        'ho_mae_sq': cov_h['mae_sq'], 'ho_mae_abs': cov_h['mae_abs'],
                        'ho_band_cov_sq': cov_h['band_cov_sq'], 'ho_band_cov_abs': cov_h['band_cov_abs'],
                    })
                except Exception as e:
                    print(f'    seed={seed:>3} {variant} k={k_fit}: FAILED -- {e}')

    df_cov = pd.DataFrame(cov_rows); df_pit = pd.DataFrame(pit_rows)
    _ul_bytes(client, df_cov.to_csv(index=False).encode('utf-8'),
              OUT_PFX + 'summary.csv', 'text/csv')
    _ul_bytes(client, df_pit.to_csv(index=False).encode('utf-8'),
              OUT_PFX + 'pit_ho.csv', 'text/csv')
    print(f'\nSaved {len(cov_rows)} coverage rows + {len(pit_rows)} PIT rows')


if __name__ == '__main__':
    main()
