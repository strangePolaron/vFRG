#!/usr/bin/env python3
"""Maxwell equal-area criterion for the becShift switch.

At fixed (x,T), with both N=1 crossings present:
  mu_L : crossing on the thermal branch (mu < mu_bec)
  mu_R : crossing on the BEC branch  (mu > mu_bec)
area  A(x,T) = integral_{mu_L}^{mu_R} [N(mu)/n_tot - 1] dmu
              = positive area (before switch) + negative area (after switch).
T_M(x) solves A(x,T)=0  (equal areas above and below the target line N=1
across the becShift switch).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import sys, os, time
import numpy as np
from scipy.optimize import brentq
HERE = _bootstrap.DATA_EDGE
if HERE not in sys.path: sys.path.insert(0,HERE)
import edge_lib as L

def Neval(eb,T,mu):
    r=L.evaluate(eb,T,mu)
    return r['N'] if r['valid'] else np.nan

def Neval_retry(eb,T,mu,scale):
    """try nearby offsets if a micro-hole returns NaN or absurd value."""
    n=Neval(eb,T,mu)
    if np.isfinite(n): return n
    for s in (+1, -1):
        for k in (2e-5,5e-5,1e-4,3e-4,1e-3,3e-3):
            nn=Neval(eb,T,mu+s*k*scale)
            if np.isfinite(nn): return nn
    return np.nan

def _bisect_mid(fun,a,fa,b,fb,xtol,scale):
    """bisection with NaN/hole skipping at the midpoint."""
    if fa==0: return a
    if fb==0: return b
    for _ in range(90):
        if b-a<xtol: break
        m=0.5*(a+b); fm=np.nan
        for frac in (0.5,0.45,0.55,0.4,0.6,0.35,0.65,0.3,0.7):
            mm=a+frac*(b-a)
            fm=fun(mm)
            if np.isfinite(fm): m=mm; break
        if not np.isfinite(fm): break
        if (fm-1.0)*(fa-1.0)<=0:
            b,fb=m,fm
        else:
            a,fa=m,fm
    return 0.5*(a+b)

def find_left_crossing(eb,T,mu_edge,scale):
    """N=1 on thermal branch below the switch."""
    h=mu_edge-2e-4*scale
    step=max(1e-3,0.01*scale)
    fa=Neval(eb,T,h); tries=0
    while (not np.isfinite(fa)) or fa>1.0:
        h-=step; fa=Neval(eb,T,h); step*=1.35; tries+=1
        if tries>150: raise RuntimeError('no left N=1 crossing')
    if fa==1.0: return h
    hi=mu_edge-2e-4*scale
    fhi=Neval(eb,T,hi); k=0
    while (not np.isfinite(fhi)) or fhi<=1.0:
        hi-=1e-5*scale; fhi=Neval(eb,T,hi); k+=1
        if k>200: raise RuntimeError('no valid left >1 endpoint')
    return _bisect_mid(lambda m: Neval_retry(eb,T,m,scale),h,fa,hi,fhi,1e-8,scale)

def find_right_crossing(eb,T,mu_edge,scale,Nright):
    """first N=1 crossing on BEC branch above the switch.
    Works whether Nright<1 (rising) or >1 (falling into a dip)."""
    lo=mu_edge+2e-4*scale
    flo=Neval(eb,T,lo); k=0
    while not np.isfinite(flo):
        lo+=2e-4*scale; flo=Neval(eb,T,lo); k+=1
        if k>200: raise RuntimeError('no valid right start')
    step=max(1e-3,0.01*scale)
    h=lo; fh=flo; tries=0
    while (not np.isfinite(fh)) or (fh-1.0)*(flo-1.0)>0:
        h+=step; fh=Neval_retry(eb,T,h,scale); step*=1.15; tries+=1
        if tries>200: raise RuntimeError('no right N=1 crossing')
    return _bisect_mid(lambda m: Neval_retry(eb,T,m,scale),lo,flo,h,fh,1e-8,scale)

def area_integral(eb,T,muL,muR,mu_lo,mu_hi,nquad=12,scale=1.0):
    xg,wg=np.polynomial.legendre.leggauss(nquad)
    A=0.0
    for (a,b) in [(muL,mu_lo),(mu_hi,muR)]:
        if b<=a: continue
        mid=0.5*(a+b); half=0.5*(b-a)
        vals=[]
        for xx in xg:
            mu=mid+half*xx
            vals.append(Neval_retry(eb,T,mu,scale))
        vals=np.array(vals,float)
        good=np.isfinite(vals)
        if good.sum()==0: continue
        # integrate (N-1); for missing nodes treat as nan -> use available weighted (rare)
        A+=half*np.sum(wg[good]*(vals[good]-1.0))
    return A

def maxwell_area(x,T,mu_guess,nquad=12,ret_info=False):
    eb=L.eb_of(x); scale=max(1.0,abs(mu_guess))
    rb=L.refine_bec2(eb,T,mu_guess)
    mub=rb['mu']; mu_lo=rb['lo']; mu_hi=rb['hi']
    Nl=rb['N_left']; Nr=rb['N_right']
    info=dict(T=float(T),mu_bec=float(mub),N_left=float(Nl),N_right=float(Nr),
              bec_left_valid=rb['valid_left'],bec_right_valid=rb['valid_right'])
    try:
        muL=find_left_crossing(eb,T,mu_lo,scale)
        muR=find_right_crossing(eb,T,mu_hi,scale,Nr)
        A=area_integral(eb,T,muL,muR,mu_lo,mu_hi,nquad=nquad,scale=scale)
        info.update(mu_left=float(muL),mu_right=float(muR),area=float(A),ok=True,
                    two_crossings=True)
    except Exception as e:
        info.update(ok=False,error=repr(e),area=np.nan,two_crossings=False)
    if ret_info: return info
    return info['area']
