"""
Local re-run of NVG-best per market (4 configs) for master table closure.

Configurations (from memory):
  PSV: Z-KURT k=15           (z, kurt_N)
  PUN: AGG-MEAN k=15         (z^2, z2_bar_N)
  HH:  AGG-FULL k=15         (z_bar, z2_bar, kurt, skew)
  PJM: AGG-MEAN k=10         (z^2, z2_bar_N)

Outputs (per config):
  cells_in, cells_ho, ks, LB(1,3,5,7,10,14), log-score, bcov_ho_sq, bcov_ho_abs
"""

import io, os, time, warnings, multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.stats import kstest, norm, chi2

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'nvg_best_4mkt/'

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_OUT = os.path.join(HERE, 'results')

W_ROLL = 100
N_LAGS = 30
N_SIM = 200
HOLDOUT_FRAC = 0.7
SEEDS = [42, 100, 200, 300, 400]
LAGS = [1, 3, 5, 7, 10, 14]

CONFIGS = [
    {'market': 'PSV', 'variant': 'Z-KURT',   'k': 15},
    {'market': 'PUN', 'variant': 'AGG-MEAN', 'k': 15},
    {'market': 'HH',  'variant': 'AGG-FULL', 'k': 15},
    {'market': 'PJM', 'variant': 'AGG-MEAN', 'k': 10},
]


def _minio():
    return config.minio_client()

def _dl(c, k):
    return np.load(io.BytesIO(c.get_object(BUCKET, k).read()))

def _ul(c, d, k, ct='application/octet-stream'):
    c.put_object(BUCKET, k, io.BytesIO(d), length=len(d), content_type=ct)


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


def _nvg_nbr_idx(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk = pre['valid'] & (y[pre['K']] >= line)
    return np.where(~blk.any(axis=1))[0]

def _nvg_full(window, pre):
    nbr = _nvg_nbr_idx(window, pre)
    last = pre['last']
    if len(nbr) == 0: return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])

def _agg_stats(window, pre):
    nbr = _nvg_nbr_idx(window, pre)
    if len(nbr) < 4:
        return {'z2_bar': float(window[-1] ** 2), 'kurt': 3.0,
                'skew': 0.0, 'z_bar': 0.0}
    v = window[nbr]
    z2_bar = float(np.mean(v ** 2)); z_bar = float(np.mean(v))
    m = v.mean(); dev = v - m
    m2 = float(np.mean(dev ** 2))
    if m2 > 1e-12:
        m3 = float(np.mean(dev ** 3)); m4 = float(np.mean(dev ** 4))
        skew = m3 / (m2 ** 1.5); kurt = m4 / (m2 ** 2)
    else:
        skew = 0.0; kurt = 3.0
    return {'z2_bar': z2_bar, 'z_bar': z_bar,
            'kurt': float(kurt), 'skew': float(skew)}


def _build_feat(window, ec_z, variant):
    agg = _agg_stats(window, PRE_W)
    if variant == 'Z-KURT':
        return np.array([ec_z, agg['kurt']])
    if variant == 'AGG-MEAN':
        return np.array([ec_z ** 2, agg['z2_bar']])
    if variant == 'AGG-FULL':
        return np.array([agg['z_bar'], agg['z2_bar'], agg['kurt'], agg['skew']])
    raise ValueError(variant)


def _build_pool(target, variant):
    n = len(target) - 1; rows = []
    for i in range(n):
        start = max(0, i + 1 - W_ROLL); w = target[start:i + 1]
        if len(w) < W_ROLL: w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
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


def fit_mod(eps, variant, kfit):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        r = am.fit(disp='off', show_warning=False)
    pp = r.params
    om = float(pp['omega']); a = float(pp['alpha[1]']); b = float(pp['beta[1]'])
    cv = np.asarray(r.conditional_volatility); z = eps / cv; lv = float(cv[-1])
    feat = _build_pool(z, variant); fm = feat.mean(0); fs = feat.std(0) + 1e-8; fn = (feat - fm) / fs
    n = len(z) - 1; ell_f = 0.05 * float(np.std(z))
    sp = np.zeros((n, 3)); sp[:, 0] = np.std(z); sp[:, 2] = 0.9
    for i in range(n):
        nn = _knn(fn[i], fn[:n], kfit + 1); nn = nn[nn != i][:kfit]; v = nn[nn < n]
        if len(v) < 4: continue
        sp[i] = list(_fit_sas(z[v + 1], ell_floor=ell_f))
    return {'omega': om, 'a_g': a, 'b_g': b, 'sas': sp, 'fm': fm, 'fs': fs,
            'fn_train': fn, 'lv': lv, 'le': float(eps[-1]),
            'zw': z[-W_ROLL:].copy()}


def sim_paths(seeds, p, T, variant):
    om, a, b = p['omega'], p['a_g'], p['b_g']
    sp = p['sas']; fm = p['fm']; fs = p['fs']; fnv = p['fn_train']
    npool = len(sp); zw_init = p['zw']; lv = p['lv']; le = p['le']
    B = len(seeds)
    ams = np.empty((B, N_LAGS)); ama = np.empty((B, N_LAGS)); mm = np.empty((B, 3))
    for bi, s in enumerate(seeds):
        rng = np.random.default_rng(int(s))
        s2 = lv ** 2; ep = le; w = zw_init.copy(); es = np.empty(T)
        for t in range(T):
            ec = w[-1]; f = _build_feat(w, ec, variant); fn_ = (f - fm) / fs
            j = int(_knn(fn_, fnv[:npool], 1)[0])
            zn = float(_sample_sas(*sp[j], rng_=rng))
            s2 = om + a * ep ** 2 + b * s2; sig = np.sqrt(s2)
            en = sig * zn; ep = en; es[t] = en
            w = np.roll(w, -1); w[-1] = zn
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


def pit_logscore(eps_t, p, eps_tr, variant):
    om, a, b = p['omega'], p['a_g'], p['b_g']
    sp = p['sas']; fm = p['fm']; fs = p['fs']; fnt = p['fn_train']
    npool = len(sp); lv = p['lv']; le = float(eps_tr[-1]); zw = p['zw'].copy()
    T = len(eps_t)
    P = np.empty(T); ls = np.empty(T)
    s2 = lv ** 2; ep = le
    for t in range(T):
        s2 = om + a * ep ** 2 + b * s2; sig = np.sqrt(s2)
        ec = zw[-1]; f = _build_feat(zw, ec, variant); fn_ = (f - fm) / fs
        j = int(_knn(fn_, fnt[:npool], 1)[0])
        ell, eps_p, delta = sp[j]
        zt = eps_t[t] / sig
        P[t] = float(np.clip(_sas_cdf(zt, ell, eps_p, delta), 1e-9, 1 - 1e-9))
        log_p_z = float(_sas_logpdf(np.array([zt]), ell, eps_p, delta)[0])
        ls[t] = float(np.clip(log_p_z - np.log(sig), -50, 50))
        ep = eps_t[t]; zw = np.roll(zw, -1); zw[-1] = zt
    return P, ls


def run_one_config(cfg):
    market = cfg['market']; variant = cfg['variant']; k = cfg['k']
    t0 = time.time()
    cli = _minio()
    eps_full = _dl(cli, DATA_PFX + f'{market}_eps.npy')
    T = len(eps_full); Ttr = int(HOLDOUT_FRAC * T)
    eps_tr = eps_full[:Ttr]; eps_te = eps_full[Ttr:]
    Tte = len(eps_te)
    print(f'[{market}] {variant} k={k} | T={T} train={Ttr} test={Tte}', flush=True)

    t1 = time.time()
    f_full = fit_mod(eps_full, variant, k)
    f_tr = fit_mod(eps_tr, variant, k)
    print(f'  [{market}] fit done ({time.time() - t1:.1f}s)', flush=True)

    # PIT
    pit_arr, ls = pit_logscore(eps_te, f_tr, eps_tr, variant)
    ks_s, ks_p = kstest(pit_arr, 'uniform')
    out = {'market': market, 'variant': variant, 'k': k,
           'ks': float(ks_s), 'ks_p': float(ks_p),
           'mean_logscore': float(np.mean(ls))}
    for H in LAGS:
        Q, p_val = _lb_at(pit_arr - 0.5, H)
        out[f'LB_{H}'] = Q
        out[f'LB_{H}_p'] = p_val
        out[f'LB_{H}_pass'] = Q < float(chi2.ppf(0.95, H))

    # Save PIT array (for fig:pit)
    np.save(os.path.join(LOCAL_OUT, f'{market}_pit_ho.npy'), pit_arr)

    # Coverage (multi-seed) + accumulate ACF arrays for fig:acf-profile
    cell_ins, cell_hos, bcs, bcas = [], [], [], []
    all_ams_h, all_ama_h, all_mm_h = [], [], []
    all_ams_i, all_ama_i, all_mm_i = [], [], []
    for sd in SEEDS:
        t2 = time.time()
        seeds_in = list(range(sd, sd + N_SIM))
        ams_i, ama_i, mm_i = sim_paths(seeds_in, f_full, T, variant)
        ci = cov_extra(ams_i, ama_i, mm_i, eps_full)
        all_ams_i.append(ams_i); all_ama_i.append(ama_i); all_mm_i.append(mm_i)
        seeds_h = list(range(sd + N_SIM, sd + 2 * N_SIM))
        ams_h, ama_h, mm_h = sim_paths(seeds_h, f_tr, Tte, variant)
        ch = cov_extra(ams_h, ama_h, mm_h, eps_te)
        all_ams_h.append(ams_h); all_ama_h.append(ama_h); all_mm_h.append(mm_h)
        cell_ins.append(sum([ci['std'], ci['skew'], ci['kurt'], ci['acf1']]))
        cell_hos.append(sum([ch['std'], ch['skew'], ch['kurt'], ch['acf1']]))
        bcs.append(ch['bcov_sq']); bcas.append(ch['bcov_abs'])
        print(f'  [{market}] seed={sd}: cells_ho={cell_hos[-1]}/4 bcov_sq={bcs[-1]:.2f} ({time.time() - t2:.1f}s)', flush=True)

    out['cells_in'] = float(np.mean(cell_ins))
    out['cells_ho'] = float(np.mean(cell_hos))
    out['bcov_ho_sq'] = float(np.mean(bcs))
    out['bcov_ho_abs'] = float(np.mean(bcas))

    # Save accumulated ACF + moments arrays for fig:acf-profile
    np.save(os.path.join(LOCAL_OUT, f'{market}_acf_sq_ho.npy'), np.vstack(all_ams_h))
    np.save(os.path.join(LOCAL_OUT, f'{market}_acf_abs_ho.npy'), np.vstack(all_ama_h))
    np.save(os.path.join(LOCAL_OUT, f'{market}_mom_ho.npy'), np.vstack(all_mm_h))
    np.save(os.path.join(LOCAL_OUT, f'{market}_acf_sq_in.npy'), np.vstack(all_ams_i))
    np.save(os.path.join(LOCAL_OUT, f'{market}_acf_abs_in.npy'), np.vstack(all_ama_i))
    np.save(os.path.join(LOCAL_OUT, f'{market}_mom_in.npy'), np.vstack(all_mm_i))

    print(f'[{market}] DONE ({time.time() - t0:.1f}s) KS={out["ks"]:.4f} LB5={out["LB_5"]:.2f} LB10={out["LB_10"]:.2f} cells_ho={out["cells_ho"]:.2f} ls={out["mean_logscore"]:+.3f}', flush=True)
    return out


def main():
    os.makedirs(LOCAL_OUT, exist_ok=True)
    t0 = time.time()
    # 4 markets in parallel (4 physical cores)
    with mp.Pool(processes=4) as pool:
        rows = pool.map(run_one_config, CONFIGS)
    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    local_path = os.path.join(LOCAL_OUT, 'nvg_best_4mkt.csv')
    with open(local_path, 'wb') as f:
        f.write(csv_bytes)
    try:
        cli = _minio()
        _ul(cli, csv_bytes, OUT_PFX + 'nvg_best_4mkt.csv', 'text/csv')
        print(f'Saved -> MinIO + {local_path}')
    except Exception as e:
        print(f'Saved -> {local_path} (MinIO fail: {e})')
    print(f'TOTAL: {time.time() - t0:.1f}s')


if __name__ == '__main__':
    mp.freeze_support()
    main()
