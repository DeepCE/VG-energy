"""PSV pure NVG-aggregate test (no deg, no maxdist).

Checks whether any pure-NVG setup matches AGG-Z = (z, deg, maxdist) on PSV.

Candidate setups:

  Z-DRIFT     : (z, z_bar_N)        signed pointwise + signed drift aggregate
  Z-SKEW      : (z, skew_N)         signed pointwise + local skewness
  Z-MAG       : (z, z2_bar_N)       signed pointwise + magnitude aggregate
  Z-KURT      : (z, kurt_N)         signed pointwise + local kurtosis
  DRIFT-MAG   : (z_bar_N, z2_bar_N) pure aggregate signed + magnitude
  DRIFT-SKEW  : (z_bar_N, skew_N)   pure aggregate signed + local skewness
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
OUT_PFX  = config.output_prefix() + 'psv_pure_nvg/'
W_ROLL = 100; N_LAGS = 30; N_SIM = 200; CHUNK = 32; BATCH = 25; HOLDOUT_FRAC = 0.7
MARKET = 'PSV'
SEEDS = [42, 100, 200, 300, 400]
VARIANTS = ['Z-DRIFT', 'Z-SKEW', 'Z-MAG', 'Z-KURT', 'DRIFT-MAG', 'DRIFT-SKEW']
K_VALUES = [10, 15, 20]
LAGS = [1, 3, 5, 7, 10, 14]

def _minio(): return config.minio_client()
def _dl(c, k): return np.load(io.BytesIO(c.get_object(BUCKET, k).read()))
def _ul(c, d, k, ct='application/octet-stream'):
    c.put_object(BUCKET, k, io.BytesIO(d), length=len(d), content_type=ct)

def _sas_logpdf(x,ell,eps,delta):
    z=x/ell; w=delta*np.arcsinh(z)-eps; v=np.sinh(w)
    return -0.5*np.log(2*np.pi)-0.5*v**2+np.log(delta)+np.log(np.cosh(w))-0.5*np.log(1+z**2)-np.log(ell)
def _sas_cdf(x,ell,eps,delta): return norm.cdf(np.sinh(delta*np.arcsinh(x/ell)-eps))
def _sample_sas(ell,eps,delta,rng_): return ell*np.sinh((np.arcsinh(rng_.standard_normal())+eps)/delta)
def _fit_sas(succ,ell_floor=None):
    from scipy.optimize import minimize
    fb=(float(np.std(succ))+1e-6,0.0,0.9)
    if len(succ)<4: return fb
    def nl(p):
        ell=np.exp(p[0]); eps=p[1]; delta=np.exp(p[2])+0.1
        try:
            ll=_sas_logpdf(succ,ell,eps,delta)
            return -float(ll.sum()) if np.all(np.isfinite(ll)) else 1e10
        except: return 1e10
    ell0=float(np.std(succ))+1e-6
    x0=[np.log(ell0),float(np.clip(np.mean(succ)/ell0,-1.5,1.5)),np.log(max(0.7,1e-4))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=minimize(nl,x0,method='Nelder-Mead',options={'maxiter':1000})
    if res.fun>0.9e10: return fb
    ell_fit=float(np.exp(res.x[0]))
    if ell_floor is not None: ell_fit=max(ell_fit,ell_floor)
    return (ell_fit,float(np.clip(res.x[1],-3,3)),float(np.exp(res.x[2])+0.1))

def _knn(q,F,k):
    d=np.sqrt(((F-q)**2).sum(axis=1)); return np.argsort(d)[:k]

def _make_pre(W):
    last=W-1; I=np.arange(W-1)[:,None]; K=np.arange(W-1)[None,:]; valid=K>I
    denom=(last-I).astype(float); numer=(K-I).astype(float)
    with np.errstate(divide='ignore',invalid='ignore'):
        frac=np.where(valid,numer/denom,0.0)
    return {'I':I,'K':K,'valid':valid,'frac':frac,'last':last}
PRE_W=_make_pre(W_ROLL)

def _nvg_nbr_idx(window,pre):
    y=window; last=pre['last']
    line=y[pre['I']]+(y[last]-y[pre['I']])*pre['frac']
    blk=pre['valid']&(y[pre['K']]>=line)
    return np.where(~blk.any(axis=1))[0]

def _agg_stats(window,pre):
    nbr=_nvg_nbr_idx(window,pre)
    if len(nbr)<4:
        return {'z2_bar':float(window[-1]**2),'kurt':3.0,'skew':0.0,'z_bar':0.0}
    v=window[nbr]
    z2_bar=float(np.mean(v**2)); z_bar=float(np.mean(v))
    m=v.mean(); dev=v-m
    m2=float(np.mean(dev**2))
    if m2>1e-12:
        m3=float(np.mean(dev**3)); m4=float(np.mean(dev**4))
        skew=m3/(m2**1.5); kurt=m4/(m2**2)
    else: skew=0.0; kurt=3.0
    return {'z2_bar':z2_bar,'z_bar':z_bar,'kurt':float(kurt),'skew':float(skew)}

def _build_feat(window,ec_z,variant):
    agg=_agg_stats(window,PRE_W)
    if variant=='Z-DRIFT':    return np.array([ec_z,agg['z_bar']])
    if variant=='Z-SKEW':     return np.array([ec_z,agg['skew']])
    if variant=='Z-MAG':      return np.array([ec_z,agg['z2_bar']])
    if variant=='Z-KURT':     return np.array([ec_z,agg['kurt']])
    if variant=='DRIFT-MAG':  return np.array([agg['z_bar'],agg['z2_bar']])
    if variant=='DRIFT-SKEW': return np.array([agg['z_bar'],agg['skew']])
    raise ValueError(variant)

def _build_pool(target,variant):
    n=len(target)-1; rows=[]
    for i in range(n):
        start=max(0,i+1-W_ROLL); w=target[start:i+1]
        if len(w)<W_ROLL: w=np.concatenate([np.zeros(W_ROLL-len(w)),w])
        rows.append(_build_feat(w,target[i],variant))
    return np.array(rows,dtype=float)

def _acf_c(x,nlags):
    xc=x-x.mean(); n=len(xc); c0=float(np.dot(xc,xc))/n
    if c0==0: return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k],xc[k:]))/(n*c0) for k in range(1,nlags+1)])
def _acf_sq(x,nl=30): return _acf_c(x**2,nl)
def _acf_abs(x,nl=30): return _acf_c(np.abs(x),nl)

def cov_extra(am_sq,am_abs,mom,obs):
    o_std=float(pd.Series(obs).std()); o_sk=float(pd.Series(obs).skew()); o_k=float(pd.Series(obs).kurt())+3.0
    o_sq=_acf_sq(obs,N_LAGS); o_abs=_acf_abs(obs,N_LAGS)
    def _b(a,o): return float(np.percentile(a,5))<=o<=float(np.percentile(a,95))
    p5s=np.percentile(am_sq,5,axis=0); p9s=np.percentile(am_sq,95,axis=0)
    p5a=np.percentile(am_abs,5,axis=0); p9a=np.percentile(am_abs,95,axis=0)
    return {'std':_b(mom[:,0],o_std),'skew':_b(mom[:,1],o_sk),'kurt':_b(mom[:,2],o_k),
            'acf1':_b(am_sq[:,0],float(o_sq[0])),
            'bcov_sq':float(np.mean((o_sq>=p5s)&(o_sq<=p9s))),
            'bcov_abs':float(np.mean((o_abs>=p5a)&(o_abs<=p9a))),
            'mae_sq':float(np.mean(np.abs(np.median(am_sq,axis=0)-o_sq)))}

def _lb_at(x,H):
    x=np.asarray(x)-np.mean(x); n=len(x); c0=float(np.dot(x,x))/n
    if c0<=0: return float('nan'),float('nan')
    Q=0.0
    for k in range(1,H+1):
        if n-k<=0: break
        rk=float(np.dot(x[:-k],x[k:]))/(n*c0); Q+=rk**2/(n-k)
    Q*=n*(n+2)
    return float(Q),float(1.0-chi2.cdf(Q,df=H))

@ray.remote(num_cpus=1)
def pc_chunk(idx,tgt,fn,kfit,ell_f):
    n=len(tgt)-1; cp=np.zeros((len(idx),3)); cp[:,0]=np.std(tgt); cp[:,2]=0.9
    for ki,i in enumerate(idx):
        nn=_knn(fn[i],fn[:n],kfit+1); nn=nn[nn!=i][:kfit]; v=nn[nn<n]
        if len(v)<4: continue
        cp[ki]=list(_fit_sas(tgt[v+1],ell_floor=ell_f))
    return idx,cp

@ray.remote(num_cpus=1)
def sim(seeds,p,T,variant):
    om,a,b=p['omega'],p['a_g'],p['b_g']; sp=p['sas']; fm=p['fm']; fs=p['fs']; fnv=p['fn_train']
    npool=len(sp); zw=p['zw'].copy(); lv=p['lv']; le=p['le']
    B=len(seeds); ams=np.empty((B,N_LAGS)); ama=np.empty((B,N_LAGS)); mm=np.empty((B,3))
    for bi,s in enumerate(seeds):
        rng=np.random.default_rng(int(s))
        s2=lv**2; ep=le; w=zw.copy(); es=np.empty(T)
        for t in range(T):
            ec=w[-1]; f=_build_feat(w,ec,variant); fn_=(f-fm)/fs
            j=int(_knn(fn_,fnv[:npool],1)[0])
            zn=float(_sample_sas(*sp[j],rng_=rng))
            s2=om+a*ep**2+b*s2; sig=np.sqrt(s2)
            en=sig*zn; ep=en; es[t]=en
            w=np.roll(w,-1); w[-1]=zn
        ams[bi]=_acf_sq(es,N_LAGS); ama[bi]=_acf_abs(es,N_LAGS)
        ser=pd.Series(es); mm[bi]=[ser.std(),ser.skew(),float(ser.kurt())+3]
    return ams,ama,mm

def fit_mod(eps,variant,kfit):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        am=arch_model(eps,mean='Zero',vol='GARCH',p=1,q=1,dist='normal')
        r=am.fit(disp='off',show_warning=False)
    pp=r.params
    om=float(pp['omega']); a=float(pp['alpha[1]']); b=float(pp['beta[1]'])
    cv=np.asarray(r.conditional_volatility); z=eps/cv; lv=float(cv[-1])
    feat=_build_pool(z,variant); fm=feat.mean(0); fs=feat.std(0)+1e-8; fn=(feat-fm)/fs
    n=len(z)-1; ell_f=0.05*float(np.std(z))
    chunks=[list(range(i,min(i+CHUNK,n))) for i in range(0,n,CHUNK)]
    sp=np.zeros((n,3)); sp[:,0]=np.std(z); sp[:,2]=0.9
    for idx,cp in ray.get([pc_chunk.remote(ch,z,fn,kfit,ell_f) for ch in chunks]):
        for ki,i in enumerate(idx): sp[i]=cp[ki]
    return {'omega':om,'a_g':a,'b_g':b,'sas':sp,'fm':fm,'fs':fs,'fn_train':fn,
            'lv':lv,'le':float(eps[-1]),'zw':z[-W_ROLL:].copy()}

def pit(eps_t,p,eps_tr,variant):
    om,a,b=p['omega'],p['a_g'],p['b_g']; sp=p['sas']; fm=p['fm']; fs=p['fs']; fnt=p['fn_train']
    npool=len(sp); lv=p['lv']; le=float(eps_tr[-1]); zw=p['zw'].copy(); T=len(eps_t)
    P=np.empty(T); s2=lv**2; ep=le
    for t in range(T):
        s2=om+a*ep**2+b*s2; sig=np.sqrt(s2)
        ec=zw[-1]; f=_build_feat(zw,ec,variant); fn_=(f-fm)/fs
        j=int(_knn(fn_,fnt[:npool],1)[0])
        ell,eps_p,delta=sp[j]
        zt=eps_t[t]/sig
        P[t]=float(np.clip(_sas_cdf(zt,ell,eps_p,delta),1e-9,1-1e-9))
        ep=eps_t[t]; zw=np.roll(zw,-1); zw[-1]=zt
    return P

def main():
    ray.init(address='auto'); cli=_minio()
    eps_full=_dl(cli,DATA_PFX+f'{MARKET}_eps.npy')
    T=len(eps_full); Ttr=int(HOLDOUT_FRAC*T)
    eps_tr=eps_full[:Ttr]; eps_te=eps_full[Ttr:]; Tte=len(eps_te)
    print(f'[{MARKET}] T={T} train={Ttr} test={Tte}')
    rows=[]
    for var in VARIANTS:
      for kfit in K_VALUES:
        ts=time.time()
        f_full=fit_mod(eps_full,var,kfit)
        f_tr=fit_mod(eps_tr,var,kfit)
        pit_=pit(eps_te,f_tr,eps_tr,var)
        ks,_=kstest(pit_,'uniform')
        r={'variant':var,'k':kfit,'ks':float(ks)}
        for H in LAGS:
            Q,_=_lb_at(pit_-0.5,H); r[f'LB_{H}']=Q
            r[f'LB_{H}_pass']=Q<float(chi2.ppf(0.95,H))
        # Cells multi-seed
        cell_ins=[]; cell_hos=[]; bcs=[]; bcas=[]
        for sd in SEEDS:
            si=list(range(sd,sd+N_SIM)); bts=[si[b*BATCH:(b+1)*BATCH] for b in range((N_SIM+BATCH-1)//BATCH)]
            al=[],[],[]
            al_sq,al_abs,ml=[],[],[]
            for ams,ama,mm in ray.get([sim.remote(b,f_full,T,var) for b in bts]):
                al_sq.append(ams); al_abs.append(ama); ml.append(mm)
            ci=cov_extra(np.vstack(al_sq),np.vstack(al_abs),np.vstack(ml),eps_full)
            sh=list(range(sd+N_SIM,sd+2*N_SIM)); bts=[sh[b*BATCH:(b+1)*BATCH] for b in range((N_SIM+BATCH-1)//BATCH)]
            al_sq,al_abs,ml=[],[],[]
            for ams,ama,mm in ray.get([sim.remote(b,f_tr,Tte,var) for b in bts]):
                al_sq.append(ams); al_abs.append(ama); ml.append(mm)
            ch=cov_extra(np.vstack(al_sq),np.vstack(al_abs),np.vstack(ml),eps_te)
            in_s=sum([ci['std'],ci['skew'],ci['kurt'],ci['acf1']])
            ho_s=sum([ch['std'],ch['skew'],ch['kurt'],ch['acf1']])
            cell_ins.append(in_s); cell_hos.append(ho_s); bcs.append(ch['bcov_sq']); bcas.append(ch['bcov_abs'])
        r['cells_in']=float(np.mean(cell_ins)); r['cells_ho']=float(np.mean(cell_hos))
        r['bcov_ho_sq']=float(np.mean(bcs)); r['bcov_ho_abs']=float(np.mean(bcas))
        rows.append(r)
        crit5=float(chi2.ppf(0.95,5))
        print(f'  {var:>10} k={kfit:>2}: KS={ks:.4f}  LB5={r["LB_5"]:>5.1f}{"OK" if r["LB_5"]<crit5 else "..":>3}  LB10={r["LB_10"]:>5.1f}  cells_in={r["cells_in"]:.1f}/4 cells_ho={r["cells_ho"]:.1f}/4  bcov_ho_abs={r["bcov_ho_abs"]:.2f}  ({time.time()-ts:.1f}s)')
    df=pd.DataFrame(rows)
    _ul(cli,df.to_csv(index=False).encode('utf-8'),OUT_PFX+'pure_nvg.csv','text/csv')
    print(f'Saved {len(rows)} rows')

if __name__=='__main__':
    main()
