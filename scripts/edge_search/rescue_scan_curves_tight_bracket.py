#!/usr/bin/env python3
"""Rescue failed scan_curves kinds with tight brackets around the old T value.

Same root definitions, rtol=1e-7.  The old results (preZmfix backup) give T0;
the old brackets often have an endpoint where the flow fails, so a bracket
around T0 with eps in EPS is tried until the worker succeeds.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, json, time, copy
from multiprocessing import Pool

HERE = _bootstrap.DATA_EDGE
sys.path.insert(0, HERE); sys.path.insert(0, _bootstrap.ROOT)

PAIRS = [('spec_densify2.json', 'densify_results.json'),
         ('spec_densify3.json', 'densify3_results.json'),
         ('spec_green_fix.json', 'green_fix_results.json'),
         ('spec_mu0.json', 'mu0_results.json'),
         ('spec_mu0_hi2.json', 'mu0_hi2_results.json')]
EPS = [5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2]


def work(sp):
    import scan_curves as C
    try:
        return C.worker(sp)
    except Exception as e:  # noqa: BLE001
        return dict(x=sp[0], err=repr(e))


def main():
    for sf, rf in PAIRS:
        specs = json.load(open(os.path.join(HERE, sf)))
        res = json.load(open(os.path.join(HERE, rf)))
        old = json.load(open(os.path.join(HERE, '..', 'preZmfix_261221', 'edge_search', rf)))
        for i, (sp, r) in enumerate(zip(specs, res)):
            for k in sp[1]:
                if (r.get(k) or {}).get('ok'):
                    continue
                ov = old[i].get(k) if i < len(old) else None
                if not (ov and ov.get('ok')) or k == 'mu0':
                    continue
                T0 = float(ov['T'])
                for eps in EPS:
                    Tlo, Thi = T0 * (1 - eps), T0 * (1 + eps)
                    sp2 = copy.deepcopy(sp); sp2[1] = [k]
                    if k == 'bec':
                        g = sp[3]['bec']['T'][2]
                        sp2[3]['bec'] = {'T': [Tlo, Thi, g], 'kind': sp[3]['bec'].get('kind', 'right')}
                    elif k == 'max':
                        g = sp[3]['max'][2]
                        sp2[3]['max'] = [Tlo, Thi, g]
                    out = work(sp2)
                    v = out.get(k) or {}
                    if v.get('ok'):
                        v['rescue_eps'] = eps
                        print(f"rescue {rf} x={sp[0]:+.3f} {k}: ok T={v.get('T')} eps={eps}", flush=True)
                        res[i][k] = v
                        json.dump(res, open(os.path.join(HERE, rf), 'w'), indent=1, default=float)
                        break
                else:
                    print(f"rescue {rf} x={sp[0]:+.3f} {k}: all tight brackets failed", flush=True)
    print('done')


if __name__ == '__main__':
    main()
