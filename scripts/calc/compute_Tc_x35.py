#!/usr/bin/python3
"""T_c(x) from the zero-compressibility criterion, x=log(kFn aF) on the
100-point x35 grid.  For each x,T:
  * locate the post-jump local minimum of N(mu)/n_tot (the jump is the largest
    |dN| in a mu scan),
  * refine its position by a damped Gauss-Newton iteration on dN/dmu = 0,
  * bisect T so that N at that minimum equals n_tot (N_norm = 1).
Stops at the chosen last grid x with a jump (x=2.8434, index 86).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, time, warnings
from multiprocessing import Pool
import numpy as np
warnings.filterwarnings('ignore')
HERE = _bootstrap.DATA
sys.path.insert(0, HERE); sys.path.insert(0,_bootstrap.ROOT)
import sweep_grid_ext as E

GRID=os.path.join(HERE,'out/final100_bcs_x35/grid.npz')
OUT=os.path.join(HERE,'out/figs_q2/Tc_localmin_x35.npz')
XMAX_INDEX=86          # x=2.843434..., chosen last x with a jump
HALF=1.5; NSCAN=61
G=np.load(GRID); X=G['x']; MU=G['mu'][1]; ST=G['st'][1]

def N_of(eb,T,muf):
    dev,a=E.eval_bcs(eb,2.0/T,muf/2.0,True)
    return (dev+1.0)**2 if np.isfinite(dev) else np.nan

def m_post(eb,T,mufc):
    xs=np.linspace(mufc-HALF,mufc+HALF,NSCAN)
    ns=np.array([N_of(eb,T,m) for m in xs])
    d=np.abs(np.diff(ns)); d[~np.isfinite(d)]=0.0
    j=int(np.argmax(d)); seg=ns[j+1:]
    if not np.isfinite(seg).any():
        return np.nan,np.nan
    k=int(np.nanargmin(seg))
    mu0=float(xs[j+1+k]); n0=float(seg[k])
    # Gauss-Newton refinement of dN/dmu=0, seeded by the post-jump minimum.
    h=1e-3*max(0.5,eb)
    mu=mu0; ncur=n0; ok=False
    for _ in range(4):
        np_=N_of(eb,T,mu+h); nm=N_of(eb,T,mu-h)
        if not (np.isfinite(np_) and np.isfinite(nm)):
            break
        g=(np_-nm)/(2.0*h)
        gp=(np_-2.0*ncur+nm)/(h*h)
        if not np.isfinite(gp) or gp<=1e-12:
            break
        if abs(g)<1e-5:
            ok=True; break
        step=float(np.clip(-g/gp, -0.05*max(0.5,eb), 0.05*max(0.5,eb)))
        mu_new=mu+step
        nnew=N_of(eb,T,mu_new)
        if not np.isfinite(nnew) or not (0.5*n0 < nnew < 1.5*n0+0.1):
            break
        mu=mu_new; ncur=nnew
        if abs(step)<1e-8:
            ok=True; break
    if ok and np.isfinite(ncur) and ncur>0:
        return float(mu),float(ncur)
    return mu0,n0

def solve(i):
    x=float(X[i]); eb=float(np.exp(E.C-2.0*x))
    ok=np.where(ST[:,i]==0)[0]
    mufc=float(2.0*np.median(MU[ok,i])) if len(ok) else 1.0
    tr=[]
    def f(T):
        m,v=m_post(eb,T,mufc); tr.append((T,m,v))
        return (v-1.0) if np.isfinite(v) else np.nan
    lo,hi=0.02,0.30
    flo,fhi=f(lo),f(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi) and flo*fhi<=0.0):
        ts=np.linspace(0.02,0.30,15); fs=[f(t) for t in ts]
        br=None
        for a,b,fa,fb in zip(ts[:-1],ts[1:],fs[:-1],fs[1:]):
            if np.isfinite(fa) and np.isfinite(fb) and fa*fb<=0.0:
                br=(a,b); break
        if br is None:
            return i,x,np.nan,mufc,np.nan,len(tr)
        lo,hi=br
    for _ in range(24):
        mid=0.5*(lo+hi); fm=f(mid)
        if not np.isfinite(fm):
            hi=mid; continue
        if fm<0: lo=mid
        else: hi=mid
    Tc=0.5*(lo+hi); mu,v=m_post(eb,Tc,mufc)
    return i,x,Tc,mufc,mu,len(tr)+1

if __name__=='__main__':
    t0=time.time(); ncol=XMAX_INDEX+1
    Tc=np.full(ncol,np.nan); mufc=np.full(ncol,np.nan); mustar=np.full(ncol,np.nan)
    nev=np.zeros(ncol,dtype=int)
    with Pool(12) as pool:
        for n,(i,x,tc,mc,ms,ne) in enumerate(pool.imap_unordered(solve,range(ncol)),1):
            Tc[i]=tc; mufc[i]=mc; mustar[i]=ms; nev[i]=ne
            if n%5==0:
                np.savez(OUT,x=X[:ncol],Tc=Tc,mufc=mufc,mu_star=mustar,n_eval=nev)
                print(f'{n}/{ncol} x={x:+.4f} Tc={tc:.5f} dt={time.time()-t0:.0f}s',flush=True)
    np.savez(OUT,x=X[:ncol],Tc=Tc,mufc=mufc,mu_star=mustar,n_eval=nev)
    print('saved',OUT)
    print('finite',np.isfinite(Tc).sum(),'/',ncol)
    print('x  Tc')
    for x,tc,ms in zip(X[:ncol],Tc,mustar):
        print(f'{x:+.4f}  {tc:.6f}  {ms:.6f}')
