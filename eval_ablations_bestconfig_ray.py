"""
Best-configuration ablation studies on NVG-GARCH (Ray version).

For each ablation in {gmm_density, epsilon_nvg, no_wrap}, search the same
(variant, k) grid used to identify the NVG-GARCH reference configuration
on each market, and report cells, KS-PIT, LB(10) and log-score at the
optimal (S_N*, k*) per (market, ablation). global_sas has no k-NN search
and runs once per market.

Grid:
    VARIANTS = ['Z-KURT','Z-MAG','AGG-MEAN','AGG-KURT','AGG-SKEW','PURE-NVG','AGG-FULL']
    K_VALUES = [5, 10, 15, 20, 30, 50]
    MARKETS  = ['PSV', 'PUN', 'HH', 'PJM']
    SEEDS    = [42, 100, 200, 300, 400]

Tasks: 7 * 6 * 4 * 3 = 504 (S_N,k,market,ablation) tasks for grid ablations,
plus 4 tasks for global_sas = 508 Ray remote calls. Each task runs the 5
seeds internally and emits 5 rows in the output CSV. Total CSV rows ~2540.

Output: s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}ablations_bestconfig/ablations_bestconfig.csv
"""

import io, os, time, warnings
import numpy as np
import pandas as pd
import ray
from scipy.stats import kstest, norm, chi2

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'ablations_bestconfig/'

W_ROLL = 100
N_LAGS = 30
N_SIM = 200
HOLDOUT_FRAC = 0.7
SEEDS = [42, 100, 200, 300, 400]
LAGS = [1, 3, 5, 7, 10, 14]

MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
VARIANTS_GRID = ['Z-KURT', 'Z-MAG', 'AGG-MEAN', 'AGG-KURT',
                 'AGG-SKEW', 'PURE-NVG', 'AGG-FULL']
K_VALUES = [5, 10, 15, 20, 30, 50]
ABLATIONS_GRID = ['gmm_density', 'epsilon_nvg', 'no_wrap']


def _minio():
    return config.minio_client()

def _dl(c, k):
    return np.load(io.BytesIO(c.get_object(BUCKET, k).read()))

def _ul(c, data, key, ct='application/octet-stream'):
    c.put_object(BUCKET, key, io.BytesIO(data), length=len(data), content_type=ct)


# ============================================================================
# SAS
# ============================================================================

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell; w = delta * np.arcsinh(z) - eps; v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v ** 2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z ** 2) - np.log(ell))

def _sas_cdf(x, ell, eps, delta):
    return norm.cdf(np.sinh(delta * np.arcsinh(x / ell) - eps))

def _sample_sas(ell, eps, delta, rng):
    return ell * np.sinh((np.arcsinh(rng.standard_normal()) + eps) / delta)

def _fit_sas(succ, ell_floor=None):
    from scipy.optimize import minimize
    fb = (float(np.std(succ)) + 1e-6, 0.0, 0.9)
    if len(succ) < 4: return fb
    def nl(p):
        ell = np.exp(p[0]); eps = p[1]; delta = np.exp(p[2]) + 0.1
        try:
            ll = _sas_logpdf(succ, ell, eps, delta)
            return -float(ll.sum()) if np.all(np.isfinite(ll)) else 1e10
        except: return 1e10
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


# ============================================================================
# GMM
# ============================================================================

def _fit_gmm(succ):
    if len(succ) < 6:
        m, s = float(np.mean(succ)), float(np.std(succ)) + 1e-6
        return np.array([1.0, 0.0]), np.array([m, m]), np.array([s, s + 1e-6])
    from sklearn.mixture import GaussianMixture
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gmm = GaussianMixture(n_components=2, random_state=0, max_iter=100, tol=1e-3)
        try:
            gmm.fit(succ.reshape(-1, 1))
            w = gmm.weights_; mu = gmm.means_.flatten(); sig = np.sqrt(gmm.covariances_.flatten())
        except Exception:
            m, s = float(np.mean(succ)), float(np.std(succ)) + 1e-6
            return np.array([1.0, 0.0]), np.array([m, m]), np.array([s, s + 1e-6])
    return w, mu, sig

def _sample_gmm(w, mu, sig, rng):
    c = int(rng.choice(2, p=w / w.sum()))
    return float(rng.normal(mu[c], sig[c]))

def _gmm_cdf(x, w, mu, sig):
    return float(np.dot(w, norm.cdf(x, mu, sig)))

def _gmm_logpdf(x, w, mu, sig):
    p = float(np.dot(w, norm.pdf(x, mu, sig)))
    return float(np.log(max(p, 1e-300)))


# ============================================================================
# NVG
# ============================================================================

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

def _nvg_nbr_idx(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk = pre['valid'] & (y[pre['K']] >= line)
    return np.where(~blk.any(axis=1))[0]

def _agg_stats(window, pre):
    nbr = _nvg_nbr_idx(window, pre)
    if len(nbr) < 4:
        return {'z2_bar': float(window[-1] ** 2), 'kurt': 3.0, 'skew': 0.0, 'z_bar': 0.0}
    v = window[nbr]
    z2_bar = float(np.mean(v ** 2)); z_bar = float(np.mean(v))
    m = v.mean(); dev = v - m
    m2 = float(np.mean(dev ** 2))
    if m2 > 1e-12:
        m3 = float(np.mean(dev ** 3)); m4 = float(np.mean(dev ** 4))
        skew = m3 / (m2 ** 1.5); kurt = m4 / (m2 ** 2)
    else:
        skew = 0.0; kurt = 3.0
    return {'z2_bar': z2_bar, 'z_bar': z_bar, 'kurt': float(kurt), 'skew': float(skew)}


def _build_feat(window, ec, variant):
    agg = _agg_stats(window, PRE_W)
    if variant == 'Z-KURT':   return np.array([ec, agg['kurt']])
    if variant == 'Z-MAG':    return np.array([ec, agg['z2_bar']])
    if variant == 'AGG-MEAN': return np.array([ec ** 2, agg['z2_bar']])
    if variant == 'AGG-KURT': return np.array([ec ** 2, agg['kurt']])
    if variant == 'AGG-SKEW': return np.array([ec ** 2, agg['skew']])
    if variant == 'PURE-NVG': return np.array([agg['z2_bar'], agg['kurt']])
    if variant == 'AGG-FULL':
        return np.array([agg['z_bar'], agg['z2_bar'], agg['kurt'], agg['skew']])
    raise ValueError(variant)


def _build_pool(target, variant):
    n = len(target) - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W_ROLL); w = target[start:i + 1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
        rows.append(_build_feat(w, target[i], variant))
    return np.array(rows, dtype=float)


def _acf_c(x, nlags):
    xc = x - x.mean(); n = len(xc); c0 = float(np.dot(xc, xc)) / n
    if c0 == 0: return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])

def _acf_sq(x, nl=30):  return _acf_c(x ** 2, nl)
def _acf_abs(x, nl=30): return _acf_c(np.abs(x), nl)

def _lb_at(x, H):
    x = np.asarray(x) - np.mean(x); n = len(x); c0 = float(np.dot(x, x)) / n
    if c0 <= 0: return float('nan'), float('nan')
    Q = 0.0
    for k in range(1, H + 1):
        if n - k <= 0: break
        rk = float(np.dot(x[:-k], x[k:])) / (n * c0); Q += rk ** 2 / (n - k)
    Q *= n * (n + 2)
    return float(Q), float(1.0 - chi2.cdf(Q, df=H))


# ============================================================================
# FIT + SIM + PIT
# ============================================================================

def fit_mod(eps, variant, kfit, ablation):
    from arch import arch_model
    if ablation == 'no_wrap':
        om, a, b = 0.0, 0.0, 0.0
        cv = np.ones_like(eps); target = eps; lv = 1.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
            r = am.fit(disp='off', show_warning=False)
        pp = r.params
        om = float(pp['omega']); a = float(pp['alpha[1]']); b = float(pp['beta[1]'])
        cv = np.asarray(r.conditional_volatility)
        target = eps / cv; lv = float(cv[-1])

    feat_source = eps if ablation == 'epsilon_nvg' else target
    ell_f = 0.05 * float(np.std(target))

    if ablation == 'global_sas':
        sas_g = _fit_sas(target, ell_floor=ell_f)
        return {'omega': om, 'a_g': a, 'b_g': b, 'sas_global': sas_g,
                'lv': lv, 'le': float(eps[-1]), 'zw': target[-W_ROLL:].copy(),
                'ablation': ablation, 'variant': variant,
                'feat_source_last': feat_source[-W_ROLL:].copy()}

    feat = _build_pool(feat_source, variant)
    fm = feat.mean(0); fs = feat.std(0) + 1e-8; fn = (feat - fm) / fs
    n = len(target) - 1

    if ablation == 'gmm_density':
        sp = []
        for i in range(n):
            nn = _knn(fn[i], fn[:n], kfit + 1); nn = nn[nn != i][:kfit]
            v = nn[nn < n]
            if len(v) < 4:
                m, s = float(np.mean(target)), float(np.std(target)) + 1e-6
                sp.append((np.array([1.0, 0.0]), np.array([m, m]), np.array([s, s + 1e-6])))
            else:
                sp.append(_fit_gmm(target[v + 1]))
    else:
        sp = np.zeros((n, 3)); sp[:, 0] = np.std(target); sp[:, 2] = 0.9
        for i in range(n):
            nn = _knn(fn[i], fn[:n], kfit + 1); nn = nn[nn != i][:kfit]
            v = nn[nn < n]
            if len(v) < 4: continue
            sp[i] = list(_fit_sas(target[v + 1], ell_floor=ell_f))

    return {'omega': om, 'a_g': a, 'b_g': b, 'sas': sp,
            'fm': fm, 'fs': fs, 'fn_train': fn, 'lv': lv,
            'le': float(eps[-1]), 'zw': target[-W_ROLL:].copy(),
            'ablation': ablation, 'variant': variant,
            'feat_source_last': feat_source[-W_ROLL:].copy()}


def sim_paths(seeds, p, T, variant, ablation):
    om, a, b = p['omega'], p['a_g'], p['b_g']
    zw_init = p['zw'].copy(); lv = p['lv']; le = p['le']
    ew_init = p['feat_source_last'].copy() if ablation == 'epsilon_nvg' else None

    if ablation != 'global_sas':
        fm = p['fm']; fs = p['fs']; fnv = p['fn_train']

    B = len(seeds)
    ams = np.empty((B, N_LAGS)); ama = np.empty((B, N_LAGS)); mm = np.empty((B, 3))

    for bi, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        s2 = lv ** 2; ep = le
        w = zw_init.copy()
        we = ew_init.copy() if ew_init is not None else None
        es = np.empty(T)

        for t in range(T):
            ec = w[-1]
            if ablation == 'epsilon_nvg':
                feat_window = we; ec_feat = we[-1]
            else:
                feat_window = w; ec_feat = ec

            if ablation == 'global_sas':
                zn = float(_sample_sas(*p['sas_global'], rng=rng))
            elif ablation == 'gmm_density':
                f = _build_feat(feat_window, ec_feat, variant); fn_ = (f - fm) / fs
                npool = len(p['sas'])
                j = int(_knn(fn_, fnv[:npool], 1)[0])
                wm, mu, sig = p['sas'][j]
                zn = _sample_gmm(wm, mu, sig, rng)
            else:
                f = _build_feat(feat_window, ec_feat, variant); fn_ = (f - fm) / fs
                npool = len(p['sas'])
                j = int(_knn(fn_, fnv[:npool], 1)[0])
                zn = float(_sample_sas(*p['sas'][j], rng=rng))

            if ablation == 'no_wrap':
                en = zn; ep = en; es[t] = en
            else:
                s2 = om + a * ep ** 2 + b * s2; sig_t = np.sqrt(s2)
                en = sig_t * zn; ep = en; es[t] = en

            w = np.roll(w, -1); w[-1] = zn
            if we is not None:
                we = np.roll(we, -1); we[-1] = en

        ams[bi] = _acf_sq(es, N_LAGS); ama[bi] = _acf_abs(es, N_LAGS)
        ser = pd.Series(es); mm[bi] = [ser.std(), ser.skew(), float(ser.kurt()) + 3]

    return ams, ama, mm


def cov_extra(am_sq, am_abs, mom, obs):
    o_std = float(pd.Series(obs).std())
    o_sk = float(pd.Series(obs).skew())
    o_k = float(pd.Series(obs).kurt()) + 3.0
    o_sq = _acf_sq(obs, N_LAGS); o_abs = _acf_abs(obs, N_LAGS)
    def _b(arr, ob): return float(np.percentile(arr, 5)) <= ob <= float(np.percentile(arr, 95))
    p5s = np.percentile(am_sq, 5, axis=0); p9s = np.percentile(am_sq, 95, axis=0)
    p5a = np.percentile(am_abs, 5, axis=0); p9a = np.percentile(am_abs, 95, axis=0)
    return {'std': _b(mom[:, 0], o_std),
            'skew': _b(mom[:, 1], o_sk),
            'kurt': _b(mom[:, 2], o_k),
            'acf1': _b(am_sq[:, 0], float(o_sq[0])),
            'bcov_sq': float(np.mean((o_sq >= p5s) & (o_sq <= p9s))),
            'bcov_abs': float(np.mean((o_abs >= p5a) & (o_abs <= p9a)))}


def pit_logscore(eps_t, p, eps_tr, variant, ablation):
    om, a, b = p['omega'], p['a_g'], p['b_g']
    lv = p['lv']; le = float(eps_tr[-1])
    zw = p['zw'].copy()
    we = p['feat_source_last'].copy() if ablation == 'epsilon_nvg' else None
    if ablation != 'global_sas':
        fm = p['fm']; fs = p['fs']; fnt = p['fn_train']
    T = len(eps_t)
    P = np.empty(T); ls = np.empty(T)
    s2 = lv ** 2; ep = le

    for t in range(T):
        if ablation == 'no_wrap':
            sig = 1.0
        else:
            s2 = om + a * ep ** 2 + b * s2; sig = np.sqrt(s2)

        if ablation == 'global_sas':
            zt = eps_t[t] / sig
            ell, eps_p, delta = p['sas_global']
            cdf_val = _sas_cdf(zt, ell, eps_p, delta)
            log_p_z = float(_sas_logpdf(np.array([zt]), ell, eps_p, delta)[0])
        else:
            if ablation == 'epsilon_nvg':
                f = _build_feat(we, we[-1], variant)
            else:
                f = _build_feat(zw, zw[-1], variant)
            fn_ = (f - fm) / fs
            zt = eps_t[t] if ablation == 'no_wrap' else eps_t[t] / sig
            npool = len(p['sas'])
            j = int(_knn(fn_, fnt[:npool], 1)[0])

            if ablation == 'gmm_density':
                wm, mu, sig_gmm = p['sas'][j]
                cdf_val = _gmm_cdf(zt, wm, mu, sig_gmm)
                log_p_z = _gmm_logpdf(zt, wm, mu, sig_gmm)
            else:
                ell, eps_p, delta = p['sas'][j]
                cdf_val = _sas_cdf(zt, ell, eps_p, delta)
                log_p_z = float(_sas_logpdf(np.array([zt]), ell, eps_p, delta)[0])

        P[t] = float(np.clip(cdf_val, 1e-9, 1 - 1e-9))
        ls[t] = float(np.clip(log_p_z if ablation == 'no_wrap' else log_p_z - np.log(sig), -50, 50))

        ep = eps_t[t]
        zw = np.roll(zw, -1); zw[-1] = (eps_t[t] / sig) if ablation != 'no_wrap' else eps_t[t]
        if ablation == 'epsilon_nvg':
            we = np.roll(we, -1); we[-1] = eps_t[t]

    return P, ls


# ============================================================================
# Ray remote task: one (market, ablation, variant, k) job — runs 5 seeds
# ============================================================================

@ray.remote(num_cpus=1)
def run_one_ray(market, ablation, variant, k):
    t0 = time.time()
    cli = _minio()
    eps_full = _dl(cli, DATA_PFX + f'{market}_eps.npy')
    T = len(eps_full); Ttr = int(HOLDOUT_FRAC * T)
    eps_tr = eps_full[:Ttr]; eps_te = eps_full[Ttr:]; Tte = len(eps_te)

    f_full = fit_mod(eps_full, variant, k, ablation)
    f_tr = fit_mod(eps_tr, variant, k, ablation)

    try:
        pit_arr, ls = pit_logscore(eps_te, f_tr, eps_tr, variant, ablation)
        ks_s, _ = kstest(pit_arr, 'uniform')
        lb_stats = {}
        for H in LAGS:
            Q, _ = _lb_at(pit_arr - 0.5, H)
            lb_stats[f'LB_{H}'] = Q
        ml = float(np.mean(ls))
    except Exception:
        ks_s = float('nan'); ml = float('nan')
        lb_stats = {f'LB_{H}': float('nan') for H in LAGS}

    rows = []
    for sd in SEEDS:
        try:
            seeds_in = list(range(sd, sd + N_SIM))
            ams_i, ama_i, mm_i = sim_paths(seeds_in, f_full, T, variant, ablation)
            ci = cov_extra(ams_i, ama_i, mm_i, eps_full)
            seeds_h = list(range(sd + N_SIM, sd + 2 * N_SIM))
            ams_h, ama_h, mm_h = sim_paths(seeds_h, f_tr, Tte, variant, ablation)
            ch = cov_extra(ams_h, ama_h, mm_h, eps_te)
            row = {
                'market': market, 'variant': variant, 'k': k,
                'ablation': ablation, 'seed': sd,
                'cells_in_std': ci['std'], 'cells_in_skew': ci['skew'],
                'cells_in_kurt': ci['kurt'], 'cells_in_acf1': ci['acf1'],
                'cells_ho_std': ch['std'], 'cells_ho_skew': ch['skew'],
                'cells_ho_kurt': ch['kurt'], 'cells_ho_acf1': ch['acf1'],
                'cells_in_sum': sum([ci['std'], ci['skew'], ci['kurt'], ci['acf1']]),
                'cells_ho_sum': sum([ch['std'], ch['skew'], ch['kurt'], ch['acf1']]),
                'bcov_ho_sq': ch['bcov_sq'], 'bcov_ho_abs': ch['bcov_abs'],
                'ks': float(ks_s), 'log_score': ml,
                **lb_stats,
            }
            rows.append(row)
        except Exception:
            pass

    elapsed = time.time() - t0
    print(f'[{market}/{ablation}/{variant}/k={k}] DONE ({elapsed:.0f}s) rows={len(rows)}',
          flush=True)
    return rows


def main():
    ray.init(address='auto')
    print(f'Cluster resources: {ray.cluster_resources()}', flush=True)

    t0 = time.time()
    jobs = []

    # global_sas: no grid — one task per market, variant/k irrilevanti (placeholder)
    for market in MARKETS:
        jobs.append((market, 'global_sas', 'AGG-MEAN', 10))

    # grid ablations: 7 variants x 6 k for each (market, ablation)
    for market in MARKETS:
        for ablation in ABLATIONS_GRID:
            for variant in VARIANTS_GRID:
                for kv in K_VALUES:
                    jobs.append((market, ablation, variant, kv))

    print(f'Total jobs: {len(jobs)}', flush=True)

    futures = [run_one_ray.remote(m, a, v, kk) for (m, a, v, kk) in jobs]
    all_rows_lists = ray.get(futures)
    all_rows = [r for rows in all_rows_lists for r in rows]

    df = pd.DataFrame(all_rows)
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    cli = _minio()
    _ul(cli, csv_bytes, OUT_PFX + 'ablations_bestconfig.csv', 'text/csv')
    print(f'\nSaved to MinIO: {OUT_PFX}ablations_bestconfig.csv ({len(df)} rows)')

    print(f'\nTOTAL wall-time: {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
