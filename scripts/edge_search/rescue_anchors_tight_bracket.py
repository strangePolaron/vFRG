#!/usr/bin/env python3
"""Rescue the Fig1 anchors that failed with the old bracket, using tighter
brackets around the stored T value (same root definitions, tol 1e-7).

Author: "all curves (QC jump, PC boundary, TM) need recalculation".
The failures were bracket endpoints where the flow returns an invalid point
(find_al_edge4 no seed) -- at x=-0.5 the flow is fine for T>=0.64 but fails
for T<=0.63, so the old [0.6,0.65] bracket cannot be used although the root
T_al=0.64205 exists.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, json, time
from multiprocessing import Pool
import numpy as np

HERE = _bootstrap.DATA_EDGE
sys.path.insert(0, HERE); sys.path.insert(0, _bootstrap.ROOT)
import solve_anchors as S
import scan_curves as C
import edge_lib as L

EPS = [5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2]


def work(job):
    typ = job['typ']; x = job['x']; g = job['g']
    i = job['i']
    d = np.load(os.path.join(HERE, 'edge_hit_temperatures.npz'))
    data = d['data']
    col = {'al': 1, 'bec': 5, 'dip': 5, 'max': 9}[typ]
    T0 = float(data[i, col])
    for eps in EPS:
        Tlo = T0 * (1 - eps); Thi = T0 * (1 + eps)
        try:
            if typ in ('al', 'bec'):
                r = S.solve_one((x, typ, Tlo, Thi, g, g))
            elif typ == 'max':
                eb = L.eb_of(x); r = C.solve_max(eb, Tlo, Thi, g); r['ok'] = True; r['x'] = x
            elif typ == 'dip':
                eb = L.eb_of(x); r = C.bec_dip_root(eb, Tlo, Thi, g); r['ok'] = True; r['x'] = x
        except Exception as e:  # noqa: BLE001
            r = dict(ok=False, err=repr(e))
        if r.get('ok'):
            r['eps'] = eps
            return job, r
    return job, dict(ok=False, err='all tight brackets failed')


def main():
    rep = json.load(open(os.path.join(HERE, 'anchors_recompute_report.json')))
    jobs = [e['job'] for e in rep if not e.get('ok')]
    print('rescue anchors:', len(jobs), [ (j['typ'], j['x']) for j in jobs], flush=True)
    with Pool(min(12, len(jobs))) as p:
        res = p.map(work, jobs, chunksize=1)
    d = np.load(os.path.join(HERE, 'edge_hit_temperatures.npz'), allow_pickle=True)
    new = np.array(d['data'], float)
    for job, r in res:
        print(f"rescue [{job['typ']}] x={job['x']:+.2f} ok={r.get('ok')} T={r.get('T')} eps={r.get('eps')} {'' if r.get('ok') else r.get('err')}", flush=True)
        if not r.get('ok'):
            continue
        i = job['i']
        if job['typ'] == 'al':
            new[i, 1] = r['T']; new[i, 2] = r['mu']; new[i, 3] = r.get('N_left', np.nan); new[i, 4] = r.get('N_right', np.nan)
        elif job['typ'] in ('bec', 'dip'):
            new[i, 5] = r['T']; new[i, 6] = r['mu']; new[i, 7] = r.get('N_left', np.nan); new[i, 8] = r.get('N_right', np.nan)
        elif job['typ'] == 'max':
            new[i, 9] = r['T']
        for e in rep:
            if e['job'] is job or (e['job']['i'] == i and e['job']['typ'] == job['typ']):
                e['ok'] = True; e['rescue_eps'] = r['eps']
        json.dump(rep, open(os.path.join(HERE, 'anchors_recompute_report.json'), 'w'), indent=1, default=str)
    np.savez(os.path.join(HERE, 'edge_hit_temperatures.npz'), cols=d['cols'], data=new, notes=d['notes'])
    print('updated anchor table')


if __name__ == '__main__':
    main()
