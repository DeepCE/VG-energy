"""Benchmark PIT LB multi-lag for all 6 benchmarks on 4 markets.

Re-uses code from ``eval_pit_holdout_inline.py`` but stores LB(1,3,5,7,10,14).
"""

import io, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import kstest, norm, chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

BUCKET   = config.bucket()
DATA_PFX = config.input_prefix()
OUT_PFX  = config.output_prefix() + 'bench_lb_multilag/'
LOCAL_OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
HOLDOUT_FRAC = 0.7
MARKETS = ['PSV', 'PUN', 'HH', 'PJM']
LAGS = [1, 3, 5, 7, 10, 14]


def _minio(): return config.minio_client()
def _dl(c, k): return np.load(io.BytesIO(c.get_object(BUCKET, k).read()))
def _ul(c, d, k, ct='application/octet-stream'):
    c.put_object(BUCKET, k, io.BytesIO(d), length=len(d), content_type=ct)


# ===========================================================================
# FIT functions (training-only)
# ===========================================================================

def fit_garch_g_train(eps):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility)
    return {'omega':float(p['omega']),'alpha':float(p['alpha[1]']),
            'beta':float(p['beta[1]']),
            'last_vol':float(cv[-1]),'last_eps':float(eps[-1])}

def fit_garch_st_train(eps):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='skewt')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    nu_key = 'eta' if 'eta' in p.index else 'nu'
    cv = np.asarray(res.conditional_volatility)
    return {'omega':float(p['omega']),'alpha':float(p['alpha[1]']),
            'beta':float(p['beta[1]']),'nu':float(p[nu_key]),'lambda':float(p['lambda']),
            'last_vol':float(cv[-1]),'last_eps':float(eps[-1])}

def fit_jd_train(eps):
    from scipy.optimize import minimize
    from scipy.special import gammaln, logsumexp
    s0 = float(np.std(eps))+1e-8
    def nll(theta):
        log_s, log_l, mu_j, log_sj = theta
        sigma = np.exp(log_s); lam = np.exp(log_l); sJ = np.exp(log_sj)
        K = 10; ks = np.arange(K+1, dtype=float)
        log_pk = -lam + ks*np.log(lam+1e-300) - gammaln(ks+1)
        var_k = sigma**2 + ks*sJ**2; mean_k = ks*mu_j
        diff = eps[:,None] - mean_k
        log_g = -0.5*np.log(2*np.pi*var_k) - 0.5*diff**2/var_k
        return -logsumexp(log_pk + log_g, axis=1).sum()
    x0 = [np.log(s0), np.log(0.05), 0.0, np.log(s0)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(nll, x0, method='Nelder-Mead',
                       options={'maxiter':10000})
    return {'sigma':float(np.exp(res.x[0])),'lambda':float(np.exp(res.x[1])),
            'mu_J':float(res.x[2]),'sigma_J':float(np.exp(res.x[3]))}

def fit_rs_train(eps):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            mod = MarkovRegression(eps, k_regimes=2, trend='n', switching_variance=True)
            res = mod.fit(disp=False, em_iter=10, maxiter=200)
            sig0 = float(np.sqrt(res.params['sigma2[0]']))
            sig1 = float(np.sqrt(res.params['sigma2[1]']))
            p00 = float(res.params['p[0->0]']); p11 = float(res.params['p[1->1]'])
            try:
                f = res.filtered_marginal_probabilities
                pi1_init = float(f.iloc[-1,1] if hasattr(f,'iloc') else f[-1,1])
            except:
                pi1_init = (1-p00)/(2-p00-p11)
            return {'sigma_0':sig0,'sigma_1':sig1,'p00':p00,'p11':p11,'pi1_init':pi1_init}
        except:
            med = np.median(np.abs(eps))
            return {'sigma_0':float(np.std(eps[np.abs(eps)<=med])+1e-6),
                    'sigma_1':float(np.std(eps[np.abs(eps)>med])+1e-6),
                    'p00':0.95,'p11':0.85,'pi1_init':0.5}

def fit_fhs_train(eps):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am = arch_model(eps, mean='Zero', vol='GARCH', p=1, q=1, dist='normal')
        res = am.fit(disp='off', show_warning=False)
    p = res.params
    cv = np.asarray(res.conditional_volatility)
    z_pool = eps/cv
    return {'omega':float(p['omega']),'alpha':float(p['alpha[1]']),'beta':float(p['beta[1]']),
            'last_vol':float(cv[-1]),'last_eps':float(eps[-1]),'z_pool':z_pool}

def fit_knn_boot_train(eps):
    W = 100
    pre_n = len(eps)-1
    feat = np.zeros((pre_n,3))
    last = W-1
    I = np.arange(W-1)[:,None]; K = np.arange(W-1)[None,:]
    valid = K>I
    denom = (last-I).astype(float); numer = (K-I).astype(float)
    with np.errstate(divide='ignore',invalid='ignore'):
        frac = np.where(valid, numer/denom, 0.0)
    for i in range(pre_n):
        start = max(0, i+1-W)
        w = eps[start:i+1]
        if len(w) < W: w = np.concatenate([np.zeros(W-len(w)), w])
        y = w
        line = y[I]+(y[last]-y[I])*frac
        blk = valid & (y[K]>=line)
        nbr = np.where(~blk.any(axis=1))[0]
        if len(nbr)==0:
            tp = np.array([2.,1.])
        else:
            d = last - nbr
            tp = np.array([float(len(nbr)), float(np.max(d))])
        feat[i] = [eps[i]**2, tp[0], tp[1]]
    fm = feat.mean(0); fs = feat.std(0)+1e-8
    fn = (feat-fm)/fs
    return {'eps_pool':eps.copy(),'feat':feat,'fn':fn,'fm':fm,'fs':fs,'W':W,'k':10,'pre':{'I':I,'K':K,'valid':valid,'frac':frac,'last':last}}


# ===========================================================================
# PIT functions (HO)
# ===========================================================================

def _project_garch(omega, a, b, eps_test, last_vol, last_eps):
    T = len(eps_test); cv = np.empty(T)
    s2 = last_vol**2; ep = last_eps
    for t in range(T):
        s2 = omega + a*ep**2 + b*s2
        cv[t] = np.sqrt(s2)
        ep = eps_test[t]
    return cv

def pit_garch_g_ho(eps_test, p):
    cv = _project_garch(p['omega'], p['alpha'], p['beta'], eps_test, p['last_vol'], p['last_eps'])
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        pit[t] = float(np.clip(norm.cdf(eps_test[t]/cv[t]), 1e-9, 1-1e-9))
    return pit

def pit_garch_st_ho(eps_test, p):
    from scipy.stats import t as student_t
    from scipy.special import gammaln
    cv = _project_garch(p['omega'], p['alpha'], p['beta'], eps_test, p['last_vol'], p['last_eps'])
    nu = p['nu']; lam = p['lambda']
    rng_ = np.random.default_rng(123)
    c = float(np.exp(gammaln((nu+1)/2.) - gammaln(nu/2.)) / np.sqrt(np.pi*(nu-2)))
    a = 4*lam*c*(nu-2)/(nu-1)
    b = np.sqrt(1 + 3*lam**2 - a**2)
    u = rng_.uniform(size=50000)
    z_t_samp = student_t.rvs(df=nu, size=50000, random_state=rng_)
    sample = np.empty(50000)
    mask_lo = u < (1-lam)/2; sc = np.sqrt((nu-2)/nu)
    sample[mask_lo]  = (1/b) * (sc*z_t_samp[mask_lo]  * (1-lam) - a)
    sample[~mask_lo] = (1/b) * (sc*z_t_samp[~mask_lo] * (1+lam) - a)
    sample.sort()
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        z = eps_test[t]/cv[t]
        rank = float(np.searchsorted(sample, z, side='right'))/len(sample)
        pit[t] = float(np.clip(rank, 1e-9, 1-1e-9))
    return pit

def pit_jd_ho(eps_test, p):
    from scipy.special import gammaln, logsumexp
    sigma = p['sigma']; lam = p['lambda']; mu_J = p['mu_J']; sJ = p['sigma_J']
    K = 30; ks = np.arange(K+1, dtype=float)
    log_pk = -lam + ks*np.log(lam+1e-300) - gammaln(ks+1)
    var_k = sigma**2 + ks*sJ**2; sd_k = np.sqrt(var_k); mean_k = ks*mu_J
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        cdf_k = norm.cdf((eps_test[t] - mean_k)/sd_k)
        pit[t] = float(np.clip(float(np.sum(np.exp(log_pk)*cdf_k)), 1e-9, 1-1e-9))
    return pit

def pit_rs_ho(eps_test, p):
    s0=p['sigma_0']; s1=p['sigma_1']; p00=p['p00']; p11=p['p11']
    pi1 = float(p['pi1_init'])
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        e = eps_test[t]
        v = pi1*norm.cdf(e/s1) + (1-pi1)*norm.cdf(e/s0)
        pit[t] = float(np.clip(v, 1e-9, 1-1e-9))
        pi1 = pi1*p11 + (1-pi1)*(1-p00)
    return pit

def pit_fhs_ho(eps_test, p):
    cv = _project_garch(p['omega'], p['alpha'], p['beta'], eps_test, p['last_vol'], p['last_eps'])
    z_pool = np.asarray(p['z_pool']).copy(); z_pool.sort()
    n_pool = len(z_pool)
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        z = eps_test[t]/cv[t]
        rank = float(np.searchsorted(z_pool, z, side='right'))/n_pool
        pit[t] = float(np.clip(rank, 1e-9, 1-1e-9))
    return pit

def _knn(q, F, k):
    d = np.sqrt(((F - q) ** 2).sum(axis=1))
    return np.argsort(d)[:k]

def _nvg_features_eps(window, pre):
    y = window; last = pre['last']
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk = pre['valid'] & (y[pre['K']] >= line)
    nbr = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0: return np.array([2., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.max(d))])

def pit_knn_boot_ho(eps_test, p, eps_train, k_fit=10):
    pre = p['pre']; W = p['W']
    fn = p['fn']; fm = p['fm']; fs = p['fs']; eps_pool = p['eps_pool']
    n_pool = len(fn)
    win = eps_train[-W:].copy()
    T = len(eps_test); pit = np.empty(T)
    for t in range(T):
        ec = win[-1]
        tp = _nvg_features_eps(win, pre)
        f = np.array([ec**2, tp[0], tp[1]])
        fn_ = (f-fm)/fs
        nn = _knn(fn_, fn[:n_pool], k_fit)
        succ = eps_pool[nn+1]; succ_sorted = np.sort(succ)
        e = eps_test[t]
        rank = float(np.searchsorted(succ_sorted, e, side='right'))/k_fit
        pit[t] = float(np.clip(rank, 1e-9, 1-1e-9))
        win = np.roll(win, -1); win[-1] = e
    return pit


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


def main():
    cli = _minio()
    os.makedirs(LOCAL_OUT_DIR, exist_ok=True)
    rows = []
    for market in MARKETS:
        eps_full = _dl(cli, DATA_PFX + f'{market}_eps.npy')
        T = len(eps_full); T_train = int(HOLDOUT_FRAC*T)
        eps_train = eps_full[:T_train]; eps_test = eps_full[T_train:]
        print(f'\n[{market}] T={T}')

        fits = {
            'GARCH-G': fit_garch_g_train(eps_train),
            'GARCH-ST': fit_garch_st_train(eps_train),
            'JD':       fit_jd_train(eps_train),
            'RS':       fit_rs_train(eps_train),
            'FHS':      fit_fhs_train(eps_train),
            'KNN-BOOT': fit_knn_boot_train(eps_train),
        }
        pits = {
            'GARCH-G':  pit_garch_g_ho(eps_test, fits['GARCH-G']),
            'GARCH-ST': pit_garch_st_ho(eps_test, fits['GARCH-ST']),
            'JD':       pit_jd_ho(eps_test, fits['JD']),
            'RS':       pit_rs_ho(eps_test, fits['RS']),
            'FHS':      pit_fhs_ho(eps_test, fits['FHS']),
            'KNN-BOOT': pit_knn_boot_ho(eps_test, fits['KNN-BOOT'], eps_train),
        }
        for name, pit in pits.items():
            ks_s, ks_p = kstest(pit, 'uniform')
            row = {'market':market, 'model':name, 'ks':float(ks_s), 'ks_p':float(ks_p)}
            for H in LAGS:
                Q, p_val = _lb_at(pit-0.5, H)
                row[f'LB_{H}'] = Q
                row[f'LB_{H}_p'] = p_val
                row[f'LB_{H}_pass'] = Q < float(chi2.ppf(0.95, H))
            rows.append(row)
            crit5 = float(chi2.ppf(0.95, 5))
            crit10 = float(chi2.ppf(0.95, 10))
            ks_crit = 1.36/np.sqrt(len(pit))
            print(f'  {name:>10}: KS={ks_s:.4f}({"OK" if ks_s<ks_crit else "..":>3}) LB(5)={row["LB_5"]:>6.1f}({"OK" if row["LB_5"]<crit5 else "..":>3}) LB(10)={row["LB_10"]:>6.1f}({"OK" if row["LB_10"]<crit10 else "..":>3})')

    df = pd.DataFrame(rows)
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    local_path = os.path.join(LOCAL_OUT_DIR, 'bench_lb_multilag.csv')
    with open(local_path, 'wb') as f:
        f.write(csv_bytes)
    try:
        _ul(cli, csv_bytes, OUT_PFX+'bench_lb_multilag.csv', 'text/csv')
        print(f'\nSaved {len(rows)} rows -> MinIO + {local_path}')
    except Exception as e:
        print(f'\nSaved {len(rows)} rows -> {local_path} (MinIO upload failed: {e})')


if __name__=='__main__':
    main()
