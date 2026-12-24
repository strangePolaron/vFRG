#!/usr/bin/python3
"""Fig6 scans v2 (2026-12-21, after author request):
  * extend the mu_F/E_F range to 1.1 for T=0.1,0.13 and 0.05
  * add fine clusters around the stiffness emergence:
      T=0.1,0.13 : 0.755..0.775 step 0.0005  (alFrozen -> superfluid jump at 0.76->0.77)
      T=0.05     : 0.905..1.0   step 0.0005  (old 0.91..0.96 cluster extended to 1.0)
  * cure invalid points (BCS BEC-branch solBEC.status=-1 'step limit') by
    retrying with increasing ODE budget 300k/600k/1.2M
Everything else as scan_full_range_final.py / scan_full_range_T005.py.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, numpy as np, warnings
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, _bootstrap.ROOT)
import sweep_grid_ext as E
from bcs.keys import Key, key_index

X0 = 1.2; EB = float(np.exp(E.C - 2 * X0))
BUDGETS = (100000, 300000, 600000, 1200000)


def one(task):
    T, muf = task
    dev = np.nan; a = None; used = BUDGETS[0]
    for b in BUDGETS:
        used = b
        E.BCS_ODE_BUDGET = b
        dev, a = E.eval_bcs(EB, 2.0 / T, muf / 2.0, True)
        if np.isfinite(dev):
            break
    valid = bool(np.isfinite(dev)); N = float((dev + 1.0) ** 2) if valid else np.nan
    bec = bool(getattr(a, 'becShift', False)) if a is not None else False
    alF = bool(getattr(a, 'alFrozen', False)) if a is not None else False
    rho0 = np.nan; al = np.nan; zm = np.nan; ratio = np.nan; status = -99
    if a is not None and bec and a.solBEC is not None:
        status = int(a.solBEC.status); kb = a.ydata.keysUpd
        rho0 = float(a.solBEC.y[key_index(kb, Key.RHO), -1])
        al = float(a.solBEC.y[key_index(kb, Key.ALL), -1])
        zm = float(a.solBEC.y[key_index(kb, Key.ZM), -1])
        if valid and zm > 0:
            ratio = al * rho0 / (zm * 2.0 * T)
    if not bec:
        rho0 = 0.0; ratio = 0.0
    return (T, muf, N, rho0 * 2.0 * np.pi, ratio, bec, alF, valid, status, rho0, al, zm, used)


def grid_main():
    base = np.arange(-0.5, 1.1001, 0.01)
    clusters = [np.arange(0.105, 0.1201, 0.0005),
                np.arange(0.195, 0.2151, 0.0005),
                np.arange(0.365, 0.3801, 0.00025),
                np.arange(0.475, 0.4901, 0.00025),
                np.arange(0.495, 0.5251, 0.0005),
                np.arange(0.590, 0.6251, 0.0005),
                np.arange(0.755, 0.7751, 0.0005)]
    extra = np.array([0.1129,0.11295,0.112975,0.1130,0.113025,
                      0.2050,0.2075,0.2100,0.2125,
                      0.3748,0.374825,0.484,0.485,
                      0.500,0.510,0.515,0.520,0.600,0.605,0.610,0.615,0.620,
                      0.770])
    mu = np.unique(np.round(np.concatenate([base]+clusters+[extra]),6))
    return mu, (0.1, 0.13)


def grid_005():
    base = np.arange(-0.25, 1.1001, 0.01)
    clusters = [np.arange(-0.060, -0.0099, 0.0005),
                np.arange(0.195, 0.2201, 0.00025),
                np.arange(0.905, 1.0001, 0.0005)]
    extra = np.array([-0.030,-0.0295,-0.029,-0.0285,-0.028,0.204,0.205,0.206])
    mu = np.unique(np.round(np.concatenate([base]+clusters+[extra]),6))
    return mu, (0.05,)


if __name__ == '__main__':
    mu, Tlist = grid_main()
    mu5, _ = grid_005()
    tasks = [(T, float(m)) for T in Tlist for m in mu] + [(0.05, float(m)) for m in mu5]
    print('total tasks', len(tasks), flush=True)
    with Pool(processes=min(8, os.cpu_count() or 4)) as p:
        res = list(p.imap_unordered(one, tasks, chunksize=1))
    res.sort(key=lambda r: (r[0], r[1]))
    out = {}
    for T in (0.1, 0.13, 0.05):
        rr = [r for r in res if r[0] == T]
        muT = np.array([r[1] for r in rr]); N = np.array([r[2] for r in rr]); rho = np.array([r[3] for r in rr])
        ratio = np.array([r[4] for r in rr]); bec = np.array([r[5] for r in rr]); alF = np.array([r[6] for r in rr])
        valid = np.array([r[7] for r in rr]); status = np.array([r[8] for r in rr]); rho0 = np.array([r[9] for r in rr])
        al = np.array([r[10] for r in rr]); zm = np.array([r[11] for r in rr]); bud = np.array([r[12] for r in rr])
        out[f'mu_{T}'] = muT; out[f'N_{T}'] = N; out[f'rho0norm_{T}'] = rho; out[f'ratio_{T}'] = ratio
        out[f'bec_{T}'] = bec; out[f'alFrozen_{T}'] = alF; out[f'valid_{T}'] = valid; out[f'status_{T}'] = status
        out[f'rho0_{T}'] = rho0; out[f'al_{T}'] = al; out[f'zm_{T}'] = zm; out[f'budget_{T}'] = bud
        print(T, 'n', len(muT), 'valid', int(valid.sum()), 'bec', int(bec.sum()), 'alF', int(alF.sum()),
              'needing budget>100k', int((bud > 100000).sum()), flush=True)
        print('  invalid mu', muT[~valid], flush=True)
    np.savez('out/figs_q2/full_range_final_v2.npz', **out)
    print('saved out/figs_q2/full_range_final_v2.npz', flush=True)
