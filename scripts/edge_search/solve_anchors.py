
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)
import sys, os, json, time, warnings
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings('ignore')
HERE = _bootstrap.DATA_EDGE; sys.path.insert(0,HERE)
import edge_lib as L
from scipy.optimize import brentq

def solve_one(spec):
    x, kind, Tlo, Thi, mulo, muhi = spec
    eb = L.eb_of(x)
    cache = {}
    recs = []
    def guess_for(T):
        if cache:
            lower=[q for q in cache if q <= T]
            if lower: return cache[max(lower)]
            return mulo
        return mulo
    def F(T):
        g = guess_for(T)
        if kind == 'al':
            r = L.find_al_edge4(eb, T, g)
            val = r['N_left'] - 1.0; mu = r['mu']
        else:
            r = L.refine_bec(eb, T, g)
            val = r['N_right'] - 1.0; mu = r['mu']
        cache[float(T)] = mu
        recs.append((T, mu, val))
        return val
    t0=time.time()
    try:
        Troot = brentq(F, Tlo, Thi, xtol=1e-5, rtol=1e-6, maxiter=60)
        # evaluate at root
        g = guess_for(Troot); 
        if kind=='al': r=L.find_al_edge4(eb,Troot,g)
        else: r=L.refine_bec(eb,Troot,g)
        out=dict(ok=True,x=x,kind=kind,T=float(Troot),mu=float(r['mu']),
                 N_left=float(r['N_left']),N_right=float(r['N_right']),
                 Tlo=Tlo,Thi=Thi,n_eval=len(recs),dt=time.time()-t0,
                 r_extras={k:(float(v) if isinstance(v,(int,float,np.floating)) else None) for k,v in r.items() if k in ('mu_lo_flag','mu_hi_flag','g0','slope','p0_mu','stB_frozen_first')})
    except Exception as e:
        out=dict(ok=False,x=x,kind=kind,err=repr(e),Tlo=Tlo,Thi=Thi,dt=time.time()-t0,
                 recs=[(float(a),float(b),float(c)) for a,b,c in recs])
    return out

if __name__=='__main__':
    specs=json.loads(sys.argv[1])
    nproc=min(12,len(specs))
    with Pool(nproc) as p:
        res=p.map(solve_one, specs, chunksize=1)
    for r in res:
        if r['ok']:
            print(f"[{r['kind']}] x={r['x']:+.4f} T={r['T']:.6f} mu={r['mu']:.6f} Nl={r['N_left']:.6f} Nr={r['N_right']:.6f} nev={r['n_eval']} dt={r['dt']:.1f}s extras={r['r_extras']}",flush=True)
        else:
            print(f"[{r['kind']}] x={r['x']:+.4f} FAIL {r['err']} nev={len(r.get('recs',[]))} dt={r['dt']:.1f}s",flush=True)
            for a,b,c in r.get('recs',[]): print(f'    T={a:.6f} mu={b:.6f} f={c:.6f}')
    out=os.path.join(HERE,'anchors_results.json')
    prev=[]
    if os.path.exists(out):
        prev=json.load(open(out))
    prev.extend(res)
    json.dump(prev,open(out,'w'),indent=1)
