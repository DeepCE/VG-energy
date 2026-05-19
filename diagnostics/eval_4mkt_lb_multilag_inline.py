"""4-market PIT LB multi-lag test.

For each market (PSV, PUN, HH, PJM), compute the PIT LB statistic at
lags H in {1, 3, 5, 7, 10, 14} together with the ACF of the PITs.

Per-market setup (best balanced KS + LB from earlier grids):
  PSV: AGG-Z k=20
  PUN: AGG-MEAN k=15 (best KS), AGG-MEAN k=5 (best LB)
  HH:  AGG-SKEW k=20, AGG-SKEW k=5
  PJM: AGG-SKEW k=5 (best LB), FULL k=10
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
OUT_PFX  = config.output_prefix() + '4mkt_lb_multilag/'

W_ROLL = 100; CHUNK = 32; HOLDOUT_FRAC = 0.7

CONFIGS = [
    ('PSV', 'AGG-Z', 20),
    ('PSV', 'AGG-Z', 5),
    ('PUN', 'AGG-MEAN', 15),
    ('PUN', 'AGG-MEAN', 5),
    ('HH', 'AGG-SKEW', 20),
    ('HH', 'AGG-SKEW', 5),
    ('HH', 'AGG-FULL', 15),
    ('PJM', 'AGG-SKEW', 5),
    ('PJM', 'FULL', 10),
    ('PJM', 'AGG-MEAN', 10),
]
LAGS = [1, 3, 5, 7, 10, 14]


def _minio(): return config.minio_client()
def _dl(client, key): return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))
def _ul_bytes(client, data, key, ctype='application/octet-stream'):
    client.put_object(BUCKET, key, io.BytesIO(data), length=len(data), content_type=ctype)

def _sas_logpdf(x, ell, eps, delta):
    z = x/ell; w = delta*np.arcsinh(z) - eps; v = np.sinh(w)
    return (-0.5*np.log(2*np.pi) - 0.5*v**2 + np.log(delta)
            + np.log(np.cosh(w)) - 0.5*np.log(1+z**2) - np.log(ell))

def _sas_cdf(x, ell, eps, delta):
    return norm.cdf(np.sinh(delta*np.arcsinh(x/ell) - eps))

def _fit_sas(succ, ell_floor=None):
    from scipy.optimize import minimize
    fb = (float(np.std(succ))+1e-6, 0.0, 0.9)
    if len(succ) < 4: return fb
    def nl(p):
        ell = np.exp(p[0]); eps = p[1]; delta = np.exp(p[2])+0.1
        try:
            ll = _sas_logpdf(succ, ell, eps, delta)
            return -float(ll.sum()) if np.all(np.isfinite(ll)) else 1e10
        except: return 1e10
    ell0 = float(np.std(succ))+1e-6
    x0 = [np.log(ell0), float(np.clip(np.mean(succ)/ell0, -1.5, 1.5)), np.log(max(0.7, 1e-4))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(nl, x0, method='Nelder-Mead', options={'maxiter':1000})
    if res.fun > 0.9e10: return fb
    ell_fit = float(np.exp(res.x[0]))
    if ell_floor is not None: ell_fit = max(ell_fit, ell_floor)
    return (ell_fit, float(np.clip(res.x[1], -3, 3)), float(np.exp(res.x[2])+0.1))

def _knn(q, F, k):
    d = np.sqrt(((F-q)**2).sum(axis=1))
    return np.argsort(d)[:k]

def _make_pre(W):
    last = W-1; I = np.arange(W-1)[:,None]; K = np.arange(W-1)[None,:]; valid = K>I
    denom = (last-I).astype(float); numer = (K-I).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(valid, numer/denom, 0.0)
    return {'I':I,'K':K,'valid':valid,'frac':frac,'last':last}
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
    return np.where(~blk.any(axis=1))[0]

def _nvg_agg_stats(window, pre):
    nbr = _nvg_neighbors_idx(window, pre)
    if len(nbr) < 4:
        return {'z2_bar': float(window[-1]**2), 'kurt': 3.0, 'skew': 0.0, 'z_bar': 0.0}
    vals = window[nbr]
    z2_bar = float(np.mean(vals**2))
    z_bar = float(np.mean(vals))
    m = vals.mean(); dev = vals - m
    m2 = float(np.mean(dev**2))
    if m2 > 1e-12:
        m3 = float(np.mean(dev**3)); m4 = float(np.mean(dev**4))
        skew = m3/(m2**1.5); kurt = m4/(m2**2)
    else: skew = 0.0; kurt = 3.0
    return {'z2_bar':z2_bar,'z_bar':z_bar,'kurt':float(kurt),'skew':float(skew)}

def _build_feat(window, ec_z, variant):
    if variant == 'FULL':
        tp = _nvg_full(window, PRE_W)
        return np.array([ec_z**2, tp[0], tp[2]])
    if variant == 'AGG-Z':
        tp = _nvg_full(window, PRE_W)
        return np.array([ec_z, tp[0], tp[2]])
    agg = _nvg_agg_stats(window, PRE_W)
    if variant == 'AGG-MEAN':
        return np.array([ec_z**2, agg['z2_bar']])
    elif variant == 'AGG-KURT':
        return np.array([ec_z**2, agg['kurt']])
    elif variant == 'AGG-SKEW':
        return np.array([ec_z**2, agg['skew']])
    elif variant == 'AGG-FULL':
        return np.array([agg['z_bar'], agg['z2_bar'], agg['kurt'], agg['skew']])
    raise ValueError(variant)

def _build_feat_pool(target, variant):
    n = len(target)-1
    rows = []
    for i in range(n):
        start = max(0, i+1-W_ROLL)
        w = target[start:i+1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL-len(w)), w])
        rows.append(_build_feat(w, target[i], variant))
    return np.array(rows, dtype=float)

def _lb_at(x, H):
    x = np.asarray(x) - np.mean(x); n = len(x)
    c0 = float(np.dot(x,x))/n
    if c0 <= 0: return float('nan'), float('nan')
    Q = 0.0
    for k in range(1, H+1):
        if n-k <= 0: break
        rk = float(np.dot(x[:-k], x[k:]))/(n*c0)
        Q += rk**2/(n-k)
    Q *= n*(n+2)
    return float(Q), float(1.0 - chi2.cdf(Q, df=H))

@ray.remote(num_cpus=1)
def pc_chunk(node_indices, target, feat_norm, k_fit, ell_floor):
    n = len(target)-1
    cp = np.zeros((len(node_indices), 3))
    cp[:,0] = np.std(target); cp[:,2] = 0.9
    for ki, i in enumerate(node_indices):
        nn = _knn(feat_norm[i], feat_norm[:n], k_fit+1)
        nn = nn[nn != i][:k_fit]
        v = nn[nn < n]
        if len(v) < 4: continue
        cp[ki] = list(_fit_sas(target[v+1], ell_floor=ell_floor))
    return node_indices, cp

def fit_model(eps_obs, variant, k_fit):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps_obs, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    omega = float(p['omega']); a_g = float(p['alpha[1]']); b_g = float(p['beta[1]'])
    cv = np.asarray(res.conditional_volatility)
    z = eps_obs/cv
    last_vol = float(cv[-1])
    feat = _build_feat_pool(z, variant)
    fm = feat.mean(0); fs = feat.std(0)+1e-8
    fn = (feat-fm)/fs
    n_nodes = len(z)-1
    ell_floor = 0.05*float(np.std(z))
    chunks = [list(range(i, min(i+CHUNK, n_nodes))) for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:,0] = np.std(z); sp[:,2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, z, fn, k_fit, ell_floor) for ch in chunks]):
        for ki, i in enumerate(idx): sp[i] = cp[ki]
    return {'omega':omega,'a_g':a_g,'b_g':b_g,'sas_params':sp,'fm':fm,'fs':fs,'fn_train':fn,
            'z_train':z,'last_vol':last_vol,'last_eps':float(eps_obs[-1]),
            'z_last_window':z[-W_ROLL:].copy()}

def pit_series(eps_test, params, eps_train, variant):
    omega, a_g, b_g = params['omega'], params['a_g'], params['b_g']
    sp = params['sas_params']; fm = params['fm']; fs = params['fs']
    fn_train = params['fn_train']; n_pool = len(sp)
    last_vol = params['last_vol']; last_eps = float(eps_train[-1])
    z_window = params['z_last_window'].copy()
    T = len(eps_test)
    pit = np.empty(T)
    s2 = last_vol**2; ep = last_eps
    for t in range(T):
        s2 = omega + a_g*ep**2 + b_g*s2
        sigma_t = np.sqrt(s2)
        ec_z = z_window[-1]
        f = _build_feat(z_window, ec_z, variant)
        fn_ = (f-fm)/fs
        j = int(_knn(fn_, fn_train[:n_pool], 1)[0])
        ell, eps_p, delta = sp[j]
        z_t = eps_test[t]/sigma_t
        pit[t] = float(np.clip(_sas_cdf(z_t, ell, eps_p, delta), 1e-9, 1-1e-9))
        ep = eps_test[t]
        z_window = np.roll(z_window, -1); z_window[-1] = z_t
    return pit

def main():
    ray.init(address='auto')
    client = _minio()
    rows = []
    for market, variant, k_fit in CONFIGS:
        ts = time.time()
        eps_full = _dl(client, DATA_PFX + f'{market}_eps.npy')
        T = len(eps_full); T_train = int(HOLDOUT_FRAC*T)
        eps_train = eps_full[:T_train]; eps_test = eps_full[T_train:]
        fit_train = fit_model(eps_train, variant, k_fit)
        pit = pit_series(eps_test, fit_train, eps_train, variant)
        ks_s, _ = kstest(pit, 'uniform')
        row = {'market':market,'variant':variant,'k':k_fit,'ks':float(ks_s)}
        # ACF
        x = pit-0.5; xc = x-x.mean(); c0 = float(np.dot(xc,xc))/len(xc)
        for h in range(1, 15):
            rk = float(np.dot(xc[:-h], xc[h:]))/(len(xc)*c0)
            row[f'acf_{h}'] = float(rk)
        # LB ai vari H
        for H in LAGS:
            Q, p = _lb_at(pit-0.5, H)
            row[f'LB_{H}'] = Q
            row[f'LB_{H}_pass'] = Q < float(chi2.ppf(0.95, H))
        rows.append(row)
        line = f'  {market:>4} {variant:>10} k={k_fit:>2} KS={ks_s:.4f}  '
        for H in LAGS:
            crit = float(chi2.ppf(0.95, H))
            mark = '✓' if row[f'LB_{H}'] < crit else '✗'
            line += f'LB({H})={row[f"LB_{H}"]:>5.1f}{mark} '
        line += f' ({time.time()-ts:.1f}s)'
        print(line)

    df = pd.DataFrame(rows)
    _ul_bytes(client, df.to_csv(index=False).encode('utf-8'),
              OUT_PFX + 'lb_multilag_4mkt.csv', 'text/csv')
    print(f'\nSaved {len(rows)} rows')

if __name__ == '__main__':
    main()
