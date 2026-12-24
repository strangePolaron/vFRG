#!/usr/bin/env python3
"""Parallel scan of Maxwell equal-area temperatures T_M(x).
Starts from T just below T_bec(x) (or the jump point at x=0.25), scans down
in steps of a quarter of the [T_Al,T_bec] gap until the area becomes negative,
then solves A(x,T)=0 with Brent's method.
Output: maxwell_results.json (list of per-x dicts) and maxwell_scan.log."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import sys, os, json, time, traceback
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
HERE = _bootstrap.DATA_EDGE
if HERE not in sys.path: sys.path.insert(0,HERE)
import maxwell_lib as M

SPECS=[
 # x, T_al, T_bec_hi, mu_bec_guess, tag
 (-0.25, 0.388181, 0.833926, -0.614903, 'xm0.25'),
 (-0.10, 0.288369, 0.758664, -0.151035, 'xm0.10'),
 ( 0.00, 0.237128, 0.682598,  0.111394, 'x0.00'),
 ( 0.25, 0.279601, 0.423280,  0.191500, 'x0.25'),
 ( 0.50, 0.249318, 0.436548,  0.544292, 'x0.50'),
 ( 0.70, 0.264354, 0.419854,  0.756822, 'x0.70'),
 ( 0.90, 0.264896, 0.380251,  0.865846, 'x0.90'),
 ( 1.00, 0.260310, 0.358008,  0.900977, 'x1.00'),
 ( 1.20, 0.244566, 0.312633,  0.946587, 'x1.20'),
 ( 1.50, 0.211332, 0.248604,  0.980001, 'x1.50'),
 ( 2.00, 0.150118, 0.161983,  0.996420, 'x2.00'),
 ( 2.50, 0.098460, 0.101769,  0.999366, 'x2.50'),
 ( 3.00, 0.061845, 0.062708,  0.999918, 'x3.00'),
]

def solve_one(spec):
    x,Tal,Tbec,g0,tag=spec
    log=[]
    cache={'g':g0}
    t00=time.time()
    def ev(T,nquad=10):
        t0=time.time()
        r=M.maxwell_area(x,float(T),cache['g'],nquad=nquad,ret_info=True)
        if r.get('ok') and np.isfinite(r['area']):
            cache['g']=r['mu_bec']
        log.append(dict(T=float(T),ok=bool(r.get('ok')),area=None if not np.isfinite(r.get('area',np.nan)) else float(r['area']),
                        mu_bec=r.get('mu_bec'),mu_left=r.get('mu_left'),mu_right=r.get('mu_right'),
                        N_left=r.get('N_left'),N_right=r.get('N_right'),error=r.get('error'),dt=time.time()-t0))
        print(f"[{tag}] T={T:.6f} ok={r.get('ok')} A={r.get('area')} mub={r.get('mu_bec')} "
              f"muL={r.get('mu_left')} muR={r.get('mu_right')} dt={time.time()-t0:.1f}s {r.get('error','')}",flush=True)
        return r
    out=dict(x=x,T_al=Tal,T_bec=Tbec,tag=tag,ok=False,log=log,dt=0.0)
    try:
        # start just below the bec-edge root where the two crossings exist
        hi_T=Tbec - max(2e-5, 0.002*(Tbec-Tal))
        rhi=ev(hi_T)
        tries=0
        while (not rhi.get('ok') or not np.isfinite(rhi.get('area',np.nan)) or rhi['area']<=0) and tries<4:
            hi_T = hi_T + 0.5*(Tbec-hi_T) if hi_T<Tbec else hi_T
            hi_T = min(hi_T, Tbec - max(1e-5, 1e-4*(Tbec-Tal)))
            rhi=ev(hi_T); tries+=1
        if not (rhi.get('ok') and rhi['area']>0):
            out.update(error='no positive high endpoint',recs=[dict(r) for r in log]); out['dt']=time.time()-t00; return out
        gap=Tbec-Tal
        step=max(5e-5,0.25*gap)
        lo_T=None
        cur_hi=hi_T
        for k in range(1,15):
            Ttry=cur_hi-step
            if Ttry<=Tal+1e-6:
                step*=0.5
                if step<1e-5: break
                continue
            rr=ev(Ttry)
            if rr.get('ok') and np.isfinite(rr.get('area',np.nan)) and rr['area']<0:
                lo_T=Ttry; break
            elif rr.get('ok') and np.isfinite(rr.get('area',np.nan)) and rr['area']>0:
                cur_hi=Ttry
                step*=1.15
            else:
                # failure: halve step and retry from cur_hi
                step*=0.5
                if step<1e-5: break
                continue
        if lo_T is None:
            out.update(error='no negative endpoint found',recs=[dict(r) for r in log]); out['dt']=time.time()-t00; return out
        cache2={'g':cache['g']}
        def F(T):
            r=M.maxwell_area(x,float(T),cache2['g'],nquad=10,ret_info=True)
            if r.get('ok') and np.isfinite(r['area']):
                cache2['g']=r['mu_bec']
                print(f"[{tag}] F(T={T:.6f}) A={r['area']:.6e} mub={r['mu_bec']:.6f} muL={r.get('mu_left')} muR={r.get('mu_right')}",flush=True)
                return r['area']
            print(f"[{tag}] F(T={T:.6f}) FAILED {r.get('error','')}",flush=True)
            raise RuntimeError('area eval failed inside brentq')
        Tr=brentq(F,lo_T,cur_hi,xtol=5e-4,rtol=1e-5,maxiter=30)
        rr=M.maxwell_area(x,float(Tr),cache2['g'],nquad=10,ret_info=True)
        out.update(ok=True,T_M=float(Tr),lo_T=float(lo_T),hi_T=float(cur_hi),final=rr,n_F=len(log)+1)
    except Exception as e:
        out.update(error=repr(e),traceback=traceback.format_exc())
    out['dt']=time.time()-t00
    return out

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--only',default=None)
    ap.add_argument('--out',default=os.path.join(HERE,'maxwell_results.json'))
    ap.add_argument('--procs',type=int,default=12)
    a=ap.parse_args()
    specs=[s for s in SPECS if (a.only is None or s[4] in a.only.split(','))]
    t0=time.time()
    if len(specs)==1:
        results=[solve_one(specs[0])]
    else:
        with Pool(processes=min(a.procs,len(specs))) as pool:
            results=pool.map(solve_one,specs,chunksize=1)
    print(f"all done {time.time()-t0:.0f}s",flush=True)
    with open(a.out,'w') as f: json.dump(results,f,indent=1,default=float)
    for r in results:
        print(r['tag'],r.get('ok'),r.get('T_M'),r.get('error'))
