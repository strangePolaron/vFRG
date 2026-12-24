#!/usr/bin/env python3
"""Recompute the 18 anchor x values of the Fig.1 edge-hit temperature table
with the corrected bcs/fermion.py (Zm applied to dfac flow on the BEC branch).

Uses the same definitions as the original pipeline:
  T_Al  : N(mu -> mu_Al^-(T)) = 1 at the A_l-frozen edge (solve_anchors.solve_one 'al')
  T_bec : N(mu -> mu_bec^+(T)) = 1 after the becShift switch (solve_one 'bec');
          at x=0.25 the lower-branch local-minimum crossing (scan_curves.bec_dip_root)
  T_M   : Maxwell equal-area temperature (scan_curves.solve_max)
The bracket Tlo/Thi and mu guess come from the stored pre-fix records where
available, otherwise from the stored value +/-1 %.
Writes a new npz (anchor table) to edge_hit_temperatures_new.npz in this dir.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, json, time
import numpy as np
from multiprocessing import Pool

HERE = _bootstrap.DATA_EDGE
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import solve_anchors as S   # noqa: E402
import scan_curves as C     # noqa: E402
import edge_lib as L        # noqa: E402

OLD = os.path.join(HERE, 'edge_hit_temperatures.npz')
AR = os.path.join(HERE, 'anchors_results.json')


def find_bracket(A, kind, x, Tval):
    cand = [r for r in A if r.get('ok') and r['kind'] == kind
            and abs(r['x'] - x) < 1e-6 and abs(r['T'] - Tval) < 5e-4]
    if cand:
        r = cand[-1]
        return [float(r['Tlo']), float(r['Thi'])]
    return None


def work(job):
    typ = job['typ']
    x = job['x']
    Tlo, Thi, g = job['Tlo'], job['Thi'], job['g']
    t0 = time.time()
    try:
        if typ in ('al', 'bec'):
            r = S.solve_one((x, typ, Tlo, Thi, g, g))
            return job, r, time.time() - t0
        if typ == 'dip':
            eb = L.eb_of(x)
            r = C.bec_dip_root(eb, Tlo, Thi, g)
            r['ok'] = True
            r['x'] = x
            r['kind'] = 'dip'
            return job, r, time.time() - t0
        if typ == 'max':
            eb = L.eb_of(x)
            r = C.solve_max(eb, Tlo, Thi, g)
            r['ok'] = True
            r['x'] = x
            r['kind'] = 'max'
            return job, r, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return job, dict(ok=False, x=x, kind=typ, err=repr(e)), time.time() - t0


def main():
    d = np.load(OLD, allow_pickle=True)
    a = np.array(d['data'], float)
    cols = list(d['cols'])
    A = json.load(open(AR))
    jobs = []
    for i in range(a.shape[0]):
        x = float(a[i, 0])
        Ta = a[i, 1]
        if np.isfinite(Ta):
            br = find_bracket(A, 'al', x, Ta)
            if br is None:
                br = [max(1e-4, Ta * 0.99), Ta * 1.01]
            jobs.append(dict(i=i, typ='al', x=x, Tlo=br[0], Thi=br[1], g=float(a[i, 2])))
        Tb = a[i, 5]
        if np.isfinite(Tb):
            if abs(x - 0.25) < 1e-9:
                jobs.append(dict(i=i, typ='dip', x=x, Tlo=0.55, Thi=0.58, g=float(a[i, 6])))
            else:
                br = find_bracket(A, 'bec', x, Tb)
                if br is None:
                    br = [max(1e-4, Tb * 0.99), Tb * 1.01]
                jobs.append(dict(i=i, typ='bec', x=x, Tlo=br[0], Thi=br[1], g=float(a[i, 6])))
        Tm = a[i, 9]
        if np.isfinite(Tm):
            jobs.append(dict(i=i, typ='max', x=x, Tlo=Tm * 0.99, Thi=Tm * 1.01, g=float(a[i, 6])))

    print('anchor jobs:', len(jobs), flush=True)
    with Pool(min(12, len(jobs))) as p:
        res = p.map(work, jobs, chunksize=1)
    new = a.copy()
    report = []
    for job, r, dt in res:
        i = job['i']
        ok = bool(r.get('ok'))
        print(f"[{job['typ']:3s}] x={job['x']:+.2f} ok={ok} T={r.get('T')} mu={r.get('mu')} dt={dt:.0f}s "
              f"{'' if ok else r.get('err')}", flush=True)
        report.append(dict(job=job, result={k: v for k, v in r.items() if k != 'recs'}, ok=ok))
        if not ok:
            continue
        if job['typ'] == 'al':
            new[i, 1] = r['T']; new[i, 2] = r['mu']
            new[i, 3] = r.get('N_left', np.nan); new[i, 4] = r.get('N_right', np.nan)
        elif job['typ'] in ('bec', 'dip'):
            new[i, 5] = r['T']; new[i, 6] = r['mu']
            new[i, 7] = r.get('N_left', np.nan); new[i, 8] = r.get('N_right', np.nan)
        elif job['typ'] == 'max':
            new[i, 9] = r['T']
    np.savez(os.path.join(HERE, 'edge_hit_temperatures_new.npz'), cols=d['cols'],
             data=new, notes=d['notes'])
    json.dump(report, open(os.path.join(HERE, 'anchors_recompute_report.json'), 'w'), indent=1, default=str)
    print('wrote edge_hit_temperatures_new.npz')


if __name__ == '__main__':
    main()
