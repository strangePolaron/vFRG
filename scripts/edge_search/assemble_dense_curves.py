#!/usr/bin/env python3
"""Assemble dense red/green curves and the new mu_bec=0 line from the scan
result files into a single table for the phase diagram."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import csv, json, os
import numpy as np
HERE = _bootstrap.DATA_EDGE

# original anchors
d = np.load(os.path.join(HERE, 'edge_hit_temperatures.npz'))
a = d['data']
red = {float(x): float(t) for x, t in zip(a[:, 0], a[:, 5]) if np.isfinite(t)}
green = {float(x): float(t) for x, t in zip(a[:, 0], a[:, 9]) if np.isfinite(t)}
tal = {float(x): float(t) for x, t in zip(a[:, 0], a[:, 1]) if np.isfinite(t)}

for f in ('densify_results.json', 'densify3_results.json'):
    for r in json.load(open(os.path.join(HERE, f))):
        x = float(r['x'])
        for k, dic in (('bec', red), ('max', green)):
            v = r.get(k) or {}
            if not v.get('ok'):
                continue
            # x=.45 red: keep the run whose right limit is 1 (densify_results)
            if k == 'bec' and x == 0.45 and f == 'densify3_results.json':
                continue
            dic[x] = float(v['T'])

for f in ('green_fix_results.json',):
    p = os.path.join(HERE, f)
    if os.path.exists(p):
        for r in json.load(open(p)):
            v = r.get('max') or {}
            if v.get('ok'):
                green[float(r['x'])] = float(v['T'])

# densified T_Al (FS-thermal dimer) points from solve_anchors runs
spec_p = os.path.join(HERE, 'spec_al_densify.json')
anch_p = os.path.join(HERE, 'anchors_results.json')
if os.path.exists(spec_p) and os.path.exists(anch_p):
    new_x = {float(sp[0]) for sp in json.load(open(spec_p))}
    latest = {}
    for r in json.load(open(anch_p)):
        if r.get('kind') == 'al' and r.get('ok') and float(r['x']) in new_x:
            nl = r.get('N_left')
            if nl is None or abs(nl - 1.0) > 1e-3:
                continue    # reject spurious roots whose edge density is not 1
            latest[float(r['x'])] = float(r['T'])   # later entries overwrite
    tal.update(latest)

# mu_bec=0 line
mu0 = {}
for f in ('mu0_results.json', 'mu0_hi2_results.json'):
    for r in json.load(open(os.path.join(HERE, f))):
        v = r.get('mu0') or {}
        if v.get('ok'):
            mu0[float(r['x'])] = dict(T=float(v['T']), mu=float(v['mu']),
                                      Nl=float(v['N_left']), Nr=float(v['N_right']))
# x=3 solved directly after the scan (brentq on mu_bec(T), 1e-3..1.8e-3)
mu0[3.0] = dict(T=0.0016676476600167838, mu=-3.700256347662932e-06,
                Nl=0.009390182929201041, Nr=0.0022934139284719246)

with open(os.path.join(HERE, 'mu_bec0_line.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['x', 'T_mu0', 'mu_bec', 'N_left', 'N_right'])
    for x in sorted(mu0):
        v = mu0[x]
        w.writerow([f'{x:.10f}', f'{v["T"]:.10f}', f'{v["mu"]:.6e}',
                    f'{v["Nl"]:.6f}', f'{v["Nr"]:.6f}'])

xs = sorted(set(tal) | set(red) | set(green) | set(mu0))
T_Al = np.array([tal.get(x, np.nan) for x in xs])
T_bec = np.array([red.get(x, np.nan) for x in xs])
T_M = np.array([green.get(x, np.nan) for x in xs])
T_mu0 = np.array([mu0[x]['T'] if x in mu0 else np.nan for x in xs])
np.savez(os.path.join(HERE, 'edge_hit_temperatures_dense.npz'),
         x=np.array(xs), T_Al=T_Al, T_bec=T_bec, T_maxwell=T_M, T_mu0=T_mu0)
with open(os.path.join(HERE, 'edge_hit_temperatures_dense.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['x', 'T_Al', 'T_bec', 'T_maxwell', 'T_mu0'])
    for i, x in enumerate(xs):
        w.writerow([f'{x:.10f}', f'{T_Al[i]:.10f}', f'{T_bec[i]:.10f}',
                    f'{T_M[i]:.10f}', f'{T_mu0[i]:.10f}'])
print(f'red {len(red)}  green {len(green)}  mu0 {len(mu0)}  union {len(xs)}')
print('green x:', ' '.join(f'{x:+.2f}' for x in sorted(green)))
print('missing green x in red-set:', [x for x in sorted(red) if x not in green and x >= -0.25])
