#!/usr/bin/python3
"""Retry bad cells of the x30 grid with several hints and dense scans.

Workers compute results only (no file writes); the parent installs them
serially, so parallel repairs of the same column cannot overwrite each other.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
HERE = _bootstrap.DATA
sys.path.insert(0, HERE)
sys.path.insert(0, _bootstrap.ROOT)

import sweep_grid_x30 as G  # noqa: E402
import sweep_grid_ext as E  # noqa: E402


def scan_window(f, lo_w, hi_w, n=81):
    """Rightmost stable root in a local window (dense scan + refine)."""
    mus = np.linspace(lo_w, hi_w, n)
    vals = np.array([f(float(x)) for x in mus])
    for i in range(n - 2, -1, -1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a < 0.0 < b:
            m, fm, ok = G._refine_fast(f, float(mus[i]), float(a), float(mus[i + 1]), float(b))
            if ok and np.isfinite(fm) and abs(fm) < G.DEV_TOL:
                return m
    return np.nan


def pack(i, j, m, a, reason):
    fields = dict(mu=float(m), lc=float(a.solThr.t[-1]),
                  bec=np.int8(int(a.becShift)),
                  rho=float(a.FinalRhoSF()) if a.becShift else 0.0,
                  rho0=np.nan, zmv=np.nan, zmin=np.nan)
    if a.becShift:
        kk = a.ydata.keysUpd
        fields["rho0"] = float(a.solBEC.y[kk.index("rho"), -1])
        fields["zmv"] = float(a.solBEC.y[kk.index("Zm"), -1]) if "Zm" in kk else 1.0
        fields["zmin"] = float(np.nanmin(a.solBEC.y[kk.index("Zm")]))
    return dict(i=int(i), j=int(j), status="repaired", mu=float(m), reason=reason,
                fields=fields)


def try_cell(i, j, outdir, slowdir, ts, xs):
    path = os.path.join(outdir, f"col_{i:03d}.npz")
    d = dict(np.load(path))
    if d["st"][j] == 0:
        return dict(i=int(i), j=int(j), status="already-ok", mu=np.nan, reason="", fields=None)
    x = float(xs[i])
    T = float(ts[j])
    eb = float(E.x_to_eb(x))
    lo, hi = G.bounds(eb)
    beta = 2.0 / T
    cache = {}

    def feval(m):
        key = float(m)
        if key not in cache:
            cache[key] = E.eval_bcs(eb, beta, key, True)
        return cache[key]

    def f(m):
        return feval(m)[0]

    # hints: neighbours in this column, Tc hint, and the slow-solver backup
    hints = []
    okj = np.where((d["st"] == 0) & np.isfinite(d["mu"]))[0]
    below = okj[okj < j]
    above = okj[okj > j]
    if len(below) and len(above):
        j0, j1 = below[-1], above[0]
        m0, m1 = float(d["mu"][j0]), float(d["mu"][j1])
        if ts[j1] != ts[j0]:
            hints.append(m0 + (m1 - m0) * (T - ts[j0]) / (ts[j1] - ts[j0]))
        hints += [m0, m1]
    elif len(below):
        hints.append(float(d["mu"][below[-1]]))
    elif len(above):
        hints.append(float(d["mu"][above[0]]))
    if np.isfinite(d.get("mu_star_hint", np.nan)):
        hints.append(float(d["mu_star_hint"]) / 2.0)
    if slowdir:
        sp = os.path.join(slowdir, f"col_{i:03d}.npz")
        if os.path.exists(sp):
            sd = np.load(sp)
            if sd["st"][j] == 0 and np.isfinite(sd["mu"][j]):
                hints.append(float(sd["mu"][j]))
    hint_list = []
    for h in hints:
        if np.isfinite(h):
            h = float(min(max(h, lo), hi))
            if h not in hint_list:
                hint_list.append(h)

    # 1) fast solver with each hint
    for h in hint_list:
        got, info = G.solve_point_rightmost(eb, T, h, lo, hi)
        if got is not None:
            return pack(i, j, got[0], got[1], f"solve-hint({h:.5g})")

    # 2) dense local windows around the hints
    centres = hint_list[:4] if hint_list else [0.5 * (lo + hi)]
    for c in centres:
        for w in (0.01, 0.03, 0.08, 0.2):
            m = scan_window(f, max(lo, c - w), min(hi, c + w), n=81)
            if np.isfinite(m):
                dev, a = E.eval_bcs(eb, beta, float(m), True)
                if a is not None and np.isfinite(dev) and abs(dev) < G.DEV_TOL:
                    return pack(i, j, float(m), a, f"local-scan({c:.5g}+-{w})")

    # 3) global dense scan
    m = scan_window(f, lo, hi, n=201)
    if np.isfinite(m):
        dev, a = E.eval_bcs(eb, beta, float(m), True)
        if a is not None and np.isfinite(dev) and abs(dev) < G.DEV_TOL:
            return pack(i, j, float(m), a, "global-scan")
    return dict(i=int(i), j=int(j), status="still-bad", mu=np.nan, reason="", fields=None)


def _run(task):
    return try_cell(*task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", nargs="?", default="out/final100_bcs_x30")
    ap.add_argument("--slowdir", default="out/final100_bcs_x30_slow")
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    g = np.load(os.path.join(a.outdir, "grid.npz"))
    xs, ts = g["x"], g["t"]
    if a.assemble_only:
        G.assemble(a.outdir, xs, ts, g["tc"])
        return
    bad_by_col = {}
    for i in range(len(xs)):
        d = np.load(os.path.join(a.outdir, f"col_{i:03d}.npz"))
        bj = np.where(d["st"] != 0)[0]
        if len(bj):
            bad_by_col[i] = bj.tolist()
    bad_cells = [(i, j) for i, bj in bad_by_col.items() for j in bj]
    print(f"bad cells in column files: {len(bad_cells)} in {len(bad_by_col)} columns "
          f"{sorted(bad_by_col)}", flush=True)
    t0 = time.time()
    tasks = [(i, j, a.outdir, a.slowdir, ts, xs) for i, j in bad_cells]
    repro = []
    with Pool(min(a.nproc, max(1, len(tasks)))) as p:
        for res in p.imap_unordered(_run, tasks, chunksize=1):
            print(f"col {res['i']} j {res['j']} T={ts[res['j']]:.5f} x={xs[res['i']]:+.4f} "
                  f"-> {res['status']} mu={res['mu']:.6f} {res['reason']} "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
            if res["status"] == "repaired":
                repro.append(res)
    # serial install (one writer per column)
    by_col = {}
    for res in repro:
        by_col.setdefault(res["i"], []).append(res)
    for i, lst in by_col.items():
        fp = os.path.join(a.outdir, f"col_{i:03d}.npz")
        d = dict(np.load(fp))
        for res in lst:
            j = res["j"]
            for k, v in res["fields"].items():
                d[k][j] = v
            d["st"][j] = 0
            d["path"][j] = 2
        np.savez(fp, **d)
        bad_j = np.where(d["st"] != 0)[0]
        fbad = os.path.join(a.outdir, f"bad_{i:03d}.txt")
        if len(bad_j):
            with open(fbad, "w") as fh:
                for jj in bad_j:
                    fh.write(f"{ts[jj]:.10g},{float(d['x']):.10g},"
                             f"{float(np.exp(float(d['x']))):.10g}\n")
        elif os.path.exists(fbad):
            os.remove(fbad)
    G.assemble(a.outdir, xs, ts, g["tc"])
    gg = np.load(os.path.join(a.outdir, "grid.npz"))
    st = gg["st"][1]
    print("remaining bad cells:", int((st != 0).sum()), flush=True)
    for j, i in np.argwhere(st != 0):
        print(f"  x={xs[i]:+.6f} T={ts[j]:.8f} aF={np.exp(xs[i]):.6f}", flush=True)


if __name__ == "__main__":
    main()
