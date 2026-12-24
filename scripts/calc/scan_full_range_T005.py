#!/usr/bin/python3

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)
import os, sys, numpy as np, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0,_bootstrap.ROOT)
import sweep_grid_ext as E
from bcs.keys import Key, key_index
from bcs import quantum
X0=1.2; EB=float(np.exp(E.C-2*X0)); T=0.05

def one(muf):
    dev,a=E.eval_bcs(EB, 2.0/T, muf/2.0, True)
    valid=bool(np.isfinite(dev)); N=float((dev+1.0)**2) if valid else np.nan
    bec=bool(getattr(a,'becShift',False)); alF=bool(getattr(a,'alFrozen',False))
    rho0=np.nan; al=np.nan; zm=np.nan; ratio=np.nan; status=-99
    if bec and a.solBEC is not None:
        status=int(a.solBEC.status); kb=a.ydata.keysUpd
        rho0=float(a.solBEC.y[key_index(kb,Key.RHO),-1])
        al=float(a.solBEC.y[key_index(kb,Key.ALL),-1])
        zm=float(a.solBEC.y[key_index(kb,Key.ZM),-1])
        if valid and zm>0:
            ratio=al*rho0/(zm*2.0*T)
    if not bec:
        rho0=0.0; ratio=0.0
    return (muf,N,rho0*2.0*np.pi,ratio,bec,alF,valid,status,rho0,al,zm)

if __name__=='__main__':
    base=np.arange(-0.25,1.0001,0.01)
    clusters=[np.arange(-0.060,-0.0099,0.0005),
              np.arange(0.195,0.2201,0.00025),
              np.arange(0.910,0.9601,0.0005)]
    extra=np.array([-0.030,-0.0295,-0.029,-0.0285,-0.028,0.204,0.205,0.206,
                    0.938,0.940,0.942,0.944,0.946,0.948])
    mu=np.unique(np.round(np.concatenate([base]+clusters+[extra]),6))
    print('tasks',len(mu),flush=True)
    with Pool(processes=min(8,os.cpu_count() or 4)) as p:
        res=list(p.imap_unordered(one,mu,chunksize=1))
    res.sort(key=lambda r:r[0])
    d={}
    d['mu_0.05']=np.array([r[0] for r in res]); d['N_0.05']=np.array([r[1] for r in res])
    d['rho0norm_0.05']=np.array([r[2] for r in res]); d['ratio_0.05']=np.array([r[3] for r in res])
    d['bec_0.05']=np.array([r[4] for r in res]); d['alFrozen_0.05']=np.array([r[5] for r in res])
    d['valid_0.05']=np.array([r[6] for r in res]); d['status_0.05']=np.array([r[7] for r in res])
    d['rho0_0.05']=np.array([r[8] for r in res]); d['al_0.05']=np.array([r[9] for r in res])
    d['zm_0.05']=np.array([r[10] for r in res])
    old=np.load('out/figs_q2/full_range_final.npz')
    out={k:old[k] for k in old.files}
    out.update(d)
    np.savez('out/figs_q2/full_range_final.npz',**out)
    print('valid',d['valid_0.05'].sum(),'/',len(mu),'bec',d['bec_0.05'].sum(),'alF',d['alFrozen_0.05'].sum(),flush=True)
    print('bec onset',d['mu_0.05'][d['bec_0.05']&d['valid_0.05']][0])
    idx=np.where(d['alFrozen_0.05']&d['valid_0.05'])[0]
    print('alF runs',d['mu_0.05'][idx[0]],d['mu_0.05'][idx[-1]])
    print('invalid mu',d['mu_0.05'][~d['valid_0.05']])
