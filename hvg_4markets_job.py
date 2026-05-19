"""HVG-SAS coverage comparison (Phase 3 ablation).

Same framework as ``sas_4markets_job.py`` but using HVG features instead of
NVG.  The only difference is the visibility criterion in the backward feature
computation:

  NVG: y[k] >= y[i] + (y[last] - y[i]) * (k - i) / (last - i)
  HVG: y[k] >= min(y[i], y[last])

Output:
  s3://${MINIO_BUCKET}/${MINIO_OUTPUT_PREFIX}hvg/HVG_summary.csv
  Per market: HVG_{market}_acf_all.npy / mom_all.npy / acf_plot.png
"""

import io, time, warnings
import numpy as np
import pandas as pd
import ray

import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'hvg/'

W_ROLL = 100
N_LAGS = 30
N_SIM  = 500
CHUNK  = 32
BATCH  = 25
K_FIT  = 10

ALPHA = {'PSV': 0.0975, 'PUN': 0.2857, 'HH': 0.1996, 'PJM': 0.3540}
MARKETS = ['PSV', 'PUN', 'HH', 'PJM']


def _minio():
    return config.minio_client()

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_npy(client, arr, key):
    buf = io.BytesIO(); np.save(buf, arr); buf.seek(0)
    client.put_object(BUCKET, key, buf, length=buf.getbuffer().nbytes,
                      content_type='application/octet-stream')

def _ul_png(client, png_bytes, key):
    client.put_object(BUCKET, key, io.BytesIO(png_bytes),
                      length=len(png_bytes), content_type='image/png')


# ---------------------------------------------------------------------------
# SAS helpers (same as in sas_4markets_job.py)
# ---------------------------------------------------------------------------

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell
    w = delta * np.arcsinh(z) - eps
    v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v**2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z**2) - np.log(ell))

def _sample_sas(ell, eps, delta, rng_):
    return ell * np.sinh((np.arcsinh(rng_.standard_normal()) + eps) / delta)

def _fit_sas(succ):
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
    x0   = [np.log(ell0), float(np.clip(np.mean(succ)/ell0, -1.5, 1.5)),
            np.log(max(0.7, 1e-4))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(nl, x0, method='Nelder-Mead',
                       options={'maxiter': 1000, 'xatol': 1e-5, 'fatol': 1e-5})
    if res.fun > 0.9e10:
        return fb
    return (float(np.exp(res.x[0])),
            float(np.clip(res.x[1], -3, 3)),
            float(np.exp(res.x[2]) + 0.1))


# ---------------------------------------------------------------------------
# HVG features (vectorised last-node) -- KEY DIFFERENCE vs NVG
# ---------------------------------------------------------------------------

def _knn(q, F, k):
    d = np.sqrt(((F - q)**2).sum(axis=1))
    return np.argsort(d)[:k]

def _make_pre(W):
    last = W - 1; n = W - 1
    I = np.arange(n)[:, None]; K = np.arange(n)[None, :]
    valid = K > I
    return {'I': I, 'K': K, 'valid': valid, 'last': last}

def _hvg(window, pre):
    """HVG backward features for the last node: y[k] >= min(y[i], y[last]) blocks i->last."""
    y = window; last = pre['last']
    threshold = np.minimum(y[pre['I']], y[last])
    blk = pre['valid'] & (y[pre['K']] >= threshold)
    nbr = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0:
        return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])

def _acf_sq(x, nlags=30):
    x2 = x**2; xc = x2 - x2.mean(); n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0:
        return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])


def _build_feat(eps_obs):
    """[eps^2, backward_degree, max_backward_dist] HVG, finestra W_ROLL."""
    pre = _make_pre(W_ROLL)
    n = len(eps_obs) - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W_ROLL)
        w = eps_obs[start:i + 1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
        ec = eps_obs[i]
        tp = _hvg(w, pre)
        rows.append([ec**2, tp[0], tp[2]])
    return np.array(rows)


# ---------------------------------------------------------------------------
# Ray remote tasks
# ---------------------------------------------------------------------------

@ray.remote(num_cpus=1)
def pc_chunk(node_indices, eps_obs, feat_norm, k_fit):
    n = len(eps_obs) - 1
    cp = np.zeros((len(node_indices), 3))
    cp[:, 0] = np.std(eps_obs); cp[:, 2] = 0.9
    for ki, i in enumerate(node_indices):
        nn = _knn(feat_norm[i], feat_norm[:n], k_fit + 1)
        nn = nn[nn != i][:k_fit]
        v  = nn[nn < n]
        if len(v) < 4:
            continue
        cp[ki] = list(_fit_sas(eps_obs[v + 1]))
    return node_indices, cp


@ray.remote(num_cpus=1)
def sim_batch(seeds, eps_obs, feat_norm, feat_obs, sas_params, alpha, X0, T):
    fm  = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    pre = _make_pre(W_ROLL); fn_v = feat_norm[:len(sas_params)]

    B  = len(seeds)
    am = np.empty((B, N_LAGS))
    mm = np.empty((B, 3))

    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        w    = eps_obs[-W_ROLL:].copy()
        Xc   = float(X0)
        es   = np.empty(T)

        for t in range(T):
            ec  = w[-1]
            tp  = _hvg(w, pre)            # <-- HVG instead of NVG
            f   = np.array([ec**2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j   = int(_knn(fn_, fn_v, 1)[0])
            en  = float(_sample_sas(*sas_params[j], rng_=rng_))
            Xc  = (1 - alpha) * Xc + en
            w   = np.roll(w, -1); w[-1] = en
            es[t] = en

        am[bi] = _acf_sq(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]

    return am, mm


def _acf_plot_png(market, obs_acf, acf_med, acf_p5, acf_p95, mae):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lags = np.arange(1, N_LAGS + 1)
    ci   = 1.96 / np.sqrt(len(obs_acf))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(lags, obs_acf, 'k-', lw=2.0, label='Observed', zorder=6)
    ax.axhline( ci, color='gray', lw=0.8, ls=':', alpha=0.5)
    ax.axhline(-ci, color='gray', lw=0.8, ls=':', alpha=0.5)
    ax.fill_between(lags, acf_p5, acf_p95, alpha=0.15, color='darkorange',
                    label='[p5, p95] simulated')
    ax.plot(lags, acf_med, color='darkorange', lw=1.5,
            label=f'HVG-SAS median  (MAE={mae:.4f})')
    ax.set_xlabel('Lag')
    ax.set_ylabel(r'ACF($\varepsilon_t^2$)')
    ax.set_title(f'HVG-SAS framework -- {market}  '
                 f'[feature: $\\varepsilon^2$, deg, dist;  k={K_FIT}]')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, dpi=150, bbox_inches='tight', format='png')
    plt.close()
    return buf.getvalue()


def run_market(market, eps_obs, X0):
    t0      = time.time()
    alpha   = ALPHA[market]
    T       = len(eps_obs)
    n_nodes = T - 1

    s        = pd.Series(eps_obs)
    obs_std  = float(s.std()); obs_skew = float(s.skew())
    obs_kurt = float(s.kurt()) + 3.0
    obs_acf  = _acf_sq(eps_obs, N_LAGS)
    obs_acf1 = obs_acf[0]

    print(f'\n[{market}] T={T}  alpha={alpha}')
    print(f'  Observed: std={obs_std:.4f}  skew={obs_skew:.4f}  '
          f'kurt={obs_kurt:.4f}  ACF1={obs_acf1:.4f}')

    feat_obs = _build_feat(eps_obs)
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn = (feat_obs - fm) / fs

    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(eps_obs); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, eps_obs, fn, K_FIT)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]
    print(f'  Phase 1 done in {time.time()-t0:.1f}s')

    batches = [[s_ for s_ in range(b * BATCH, min((b + 1) * BATCH, N_SIM))]
               for b in range((N_SIM + BATCH - 1) // BATCH)]
    al, ml = [], []
    for am, mm in ray.get([sim_batch.remote(b, eps_obs, fn, feat_obs,
                                             sp, alpha, X0, T)
                            for b in batches]):
        al.append(am); ml.append(mm)
    acf_all = np.vstack(al)
    mom_all = np.vstack(ml)
    print(f'  Phase 2 done in {time.time()-t0:.1f}s')

    obs_vals = [obs_std, obs_skew, obs_kurt, obs_acf1]
    labels   = ['std', 'skew', 'kurt', 'ACF1']
    cols     = [0, 1, 2, None]
    coverage = {}
    print(f'\n  {"moment":>6}  {"obs":>8}  {"median":>8}  {"p5":>8}  {"p95":>8}  inside')
    for lbl, col, ov in zip(labels, cols, obs_vals):
        arr = acf_all[:, 0] if col is None else mom_all[:, col]
        med = float(np.median(arr))
        p5  = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        ins = 'YES' if p5 <= ov <= p95 else 'NO'
        coverage[lbl] = (ov, med, p5, p95, ins)
        print(f'  {lbl:>6}  {ov:8.4f}  {med:8.4f}  {p5:8.4f}  {p95:8.4f}  {ins}')

    mae = float(np.abs(acf_all.mean(0) - obs_acf).mean())
    print(f'  MAE-ACF = {mae:.4f}')

    return {
        'acf_all': acf_all, 'mom_all': mom_all,
        'obs_acf': obs_acf, 'mae': mae, 'coverage': coverage,
        'obs_std': obs_std, 'obs_skew': obs_skew,
        'obs_kurt': obs_kurt, 'obs_acf1': obs_acf1,
    }


def main():
    ray.init(address='auto')
    client = _minio()
    print(f'HVG-SAS run -- 4 markets, k={K_FIT}, N_SIM={N_SIM}')

    results = {}
    for market in MARKETS:
        eps_obs = _dl(client, DATA_PFX + f'{market}_eps.npy')
        X0      = float(_dl(client, DATA_PFX + f'{market}_X0.npy'))
        results[market] = run_market(market, eps_obs, X0)

    for market, r in results.items():
        _ul_npy(client, r['acf_all'], OUT_PFX + f'{market}_acf_all.npy')
        _ul_npy(client, r['mom_all'], OUT_PFX + f'{market}_mom_all.npy')
        acf_med = np.median(r['acf_all'], axis=0)
        acf_p5  = np.percentile(r['acf_all'],  5, axis=0)
        acf_p95 = np.percentile(r['acf_all'], 95, axis=0)
        png = _acf_plot_png(market, r['obs_acf'], acf_med, acf_p5, acf_p95, r['mae'])
        _ul_png(client, png, OUT_PFX + f'{market}_acf_plot.png')

    print('\n' + '=' * 75)
    print(f'{"market":>8}  {"std":>7}  {"skew":>7}  {"kurt":>7}  '
          f'{"ACF1":>6}  {"MAE_ACF":>7}  coverage')
    print('=' * 75)
    rows = []
    for market in MARKETS:
        r = results[market]
        c = r['coverage']
        flags = '  '.join(c[k][4] for k in ['std', 'skew', 'kurt', 'ACF1'])
        print(f'{market:>8}  {r["obs_std"]:7.4f}  {r["obs_skew"]:+7.3f}  '
              f'{r["obs_kurt"]:7.3f}  {r["obs_acf1"]:6.3f}  '
              f'{r["mae"]:7.4f}  {flags}')
        rows.append({
            'market':   market, 'graph': 'HVG',
            'obs_std':  r['obs_std'], 'obs_skew': r['obs_skew'],
            'obs_kurt': r['obs_kurt'], 'obs_acf1': r['obs_acf1'],
            'mae_acf':  r['mae'],
            'cov_std':  c['std'][4],   'cov_skew': c['skew'][4],
            'cov_kurt': c['kurt'][4],  'cov_acf1': c['ACF1'][4],
        })
    df_csv = pd.DataFrame(rows).to_csv(index=False)
    client.put_object(BUCKET, OUT_PFX + 'HVG_summary.csv',
                      io.BytesIO(df_csv.encode('utf-8')),
                      length=len(df_csv.encode('utf-8')),
                      content_type='text/csv')
    print(f'\nSaved: s3://{BUCKET}/{OUT_PFX}HVG_summary.csv')
    print('Done.')


if __name__ == '__main__':
    main()
