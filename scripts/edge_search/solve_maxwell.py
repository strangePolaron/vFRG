#!/usr/bin/env python3
"""Solve T_M(x) from Maxwell equal-area criterion across the becShift switch.
Usage: python solve_maxwell.py --x 1.2 --lo 0.244566 --hi 0.312633 --guess 0.9466 --nquad 10
Writes one json line to stdout; --out appends to json file under lock by caller."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import sys, os, json, time, argparse
import numpy as np
from scipy.optimize import brentq
HERE = _bootstrap.DATA_EDGE
sys.path.insert(0,HERE)
import maxwell_lib as M

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--x',type=float,required=True)
    ap.add_argument('--lo',type=float,required=True)
    ap.add_argument('--hi',type=float,required=True)
    ap.add_argument('--guess',type=float,required=True)
    ap.add_argument('--nquad',type=int,default=10)
    ap.add_argument('--xtol',type=float,default=5e-4)
    a=ap.parse_args()
    cache={'g':a.guess}
    recs=[]
    def F(T):
        t0=time.time()
        r=M.maxwell_area(a.x,T,cache['g'],nquad=a.nquad,ret_info=True)
        if r.get('ok') and np.isfinite(r['area']):
            cache['g']=r['mu_bec']
        recs.append(r)
        print(f"  x={a.x:.4f} T={T:.6f} area={r.get('area')} ok={r.get('ok')} "
              f"mu_bec={r.get('mu_bec')} muL={r.get('mu_left')} muR={r.get('mu_right')} "
              f"dt={time.time()-t0:.1f}s {r.get('error','')}",file=sys.stderr,flush=True)
        if not (r.get('ok') and np.isfinite(r['area'])):
            raise RuntimeError(f"area eval failed at T={T}: {r.get('error')}")
        return r['area']
    t0=time.time(); out={'x':a.x,'lo':a.lo,'hi':a.hi,'ok':False}
    try:
        flo=F(a.lo); fhi=F(a.hi)
        if not np.isfinite(flo*fhi) or flo*fhi>0:
            out.update(error=f'no sign change: A(lo)={flo}, A(hi)={fhi}',recs=recs)
        else:
            Tr=brentq(F,a.lo,a.hi,xtol=a.xtol,rtol=1e-5,maxiter=30)
            rr=M.maxwell_area(a.x,Tr,cache['g'],nquad=a.nquad,ret_info=True)
            out.update(ok=True,T_M=float(Tr),final=rr,n_F=len(recs)+1,dt=time.time()-t0)
    except Exception as e:
        out.update(error=repr(e),recs=recs,dt=time.time()-t0)
    print(json.dumps(out,default=float))

if __name__=='__main__': main()
