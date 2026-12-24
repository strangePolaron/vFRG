#!/usr/bin/env python3
"""Parallel scan of three per-x temperatures used by the phase diagram:

  mu0   : T where the becShift switch sits at mu_F = 0,  mu_bec(T) = 0
  bec   : Pure-FS emergence, T where the BEC-branch crossing N=1 exists
          (right-limit at the switch; where the right limit jumps over 1,
          the lower-branch local-minimum crossing, as at x = 0.25)
  max   : Maxwell equal-area temperature across the switch

Each worker takes one x and runs the three solves with warm-started guesses.
Output: json list, one dict per x.

usage: python scan_curves.py --xs 0.1 0.2 --kinds mu0 bec max --out f.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq, minimize_scalar

warnings.filterwarnings("ignore")
HERE = _bootstrap.DATA_EDGE
sys.path.insert(0, HERE)
import edge_lib as L          # noqa: E402
import maxwell_lib as M       # noqa: E402


def edge(eb, T, g):
    return L.refine_bec2(eb, T, g)


def bec_right_root(eb, Tlo, Thi, g):
    """right-limit N(mu_bec^+) = 1 on the smooth (non-jump) branch."""
    cache = {"g": g}

    def f(T):
        r = edge(eb, T, cache["g"])
        cache["g"] = r["mu"]
        return r["N_right"] - 1.0

    Tr = brentq(f, Tlo, Thi, xtol=1e-5, rtol=1e-6, maxiter=40)
    r = edge(eb, Tr, cache["g"])
    return dict(T=float(Tr), mu=float(r["mu"]), N_left=float(r["N_left"]),
                N_right=float(r["N_right"]), kind="right-limit")


def bec_dip_root(eb, Tlo, Thi, g):
    """lower-branch local minimum of N reaches 1 (used in the jump band)."""
    cache = {"g": g}

    def f(T):
        r = edge(eb, T, cache["g"])
        cache["g"] = r["mu"]
        hi = r["hi"]

        def N(mu, T=T):
            rr = L.evaluate(eb, T, float(mu))
            return rr["N"] if rr["valid"] else np.nan
        xs = np.linspace(hi + 2e-3, 1.8, 90)
        ys = np.array([N(m) for m in xs])
        if not np.isfinite(ys).any():
            return np.nan
        k = int(np.nanargmin(ys))
        a = xs[max(0, k - 2)]; b = xs[min(len(xs) - 1, k + 2)]
        res = minimize_scalar(N, bounds=(a, b), method="bounded",
                              options={"xatol": 1e-5})
        f.last = (float(res.x), float(res.fun))
        return float(res.fun) - 1.0

    f.last = (np.nan, np.nan)
    Tr = brentq(f, Tlo, Thi, xtol=1e-5, rtol=1e-6, maxiter=40)
    r = edge(eb, Tr, cache["g"])
    return dict(T=float(Tr), mu=float(r["mu"]), N_left=float(r["N_left"]),
                N_right=float(r["N_right"]), mu_min=f.last[0], N_min=f.last[1],
                kind="dip-minimum")


def solve_max(eb, Tlo, Thi, g, nquad=10):
    cache = {"g": g}

    # maxwell_area needs x only for eb; bypass by passing x=None path: use eb directly
    def F2(T):
        r = _maxwell_area_eb(eb, T, cache["g"], nquad)
        if r.get("ok") and np.isfinite(r["area"]):
            cache["g"] = r["mu_bec"]
            return r["area"]
        raise RuntimeError(f"area eval failed at T={T}: {r.get('error')}")

    Tr = brentq(F2, Tlo, Thi, xtol=5e-4, rtol=1e-5, maxiter=30)
    r = _maxwell_area_eb(eb, Tr, cache["g"], nquad)
    return dict(T=float(Tr), mu=float(r["mu_bec"]), N_left=float(r["N_left"]),
                N_right=float(r["N_right"]), mu_left=float(r["mu_left"]),
                mu_right=float(r["mu_right"]), area=float(r["area"]))


def _maxwell_area_eb(eb, T, g, nquad=10):
    scale = max(1.0, abs(g))
    rb = L.refine_bec2(eb, T, g)
    info = dict(T=float(T), mu_bec=float(rb["mu"]), N_left=float(rb["N_left"]),
                N_right=float(rb["N_right"]))
    try:
        muL = M.find_left_crossing(eb, T, rb["lo"], scale)
        muR = M.find_right_crossing(eb, T, rb["hi"], scale, rb["N_right"])
        A = M.area_integral(eb, T, muL, muR, rb["lo"], rb["hi"], nquad=nquad, scale=scale)
        info.update(mu_left=float(muL), mu_right=float(muR), area=float(A), ok=True)
    except Exception as e:  # noqa: BLE001
        info.update(ok=False, error=repr(e), area=np.nan)
    return info


def worker(spec):
    x, kinds, seeds, brackets = spec
    eb = L.eb_of(x)
    out = dict(x=x)
    for k in kinds:
        t0 = time.time()
        try:
            if k == "mu0":
                g, T0 = seeds["mu0"]
                cache_seed = {"g": g, "T0": T0}
                # inline the seed for solve_mu0
                def solve(T0=T0, g=g):
                    cache = {"g": g}
                    def f(T):
                        r = edge(eb, T, cache["g"]); cache["g"] = r["mu"]; return r["mu"]
                    f0 = f(T0); T1 = T0; f1 = f0
                    step = 0.01 if f0 < 0 else -0.01
                    for _ in range(80):
                        T1 = T1 + step; f1 = f(T1)
                        if f0 * f1 <= 0: break
                        T0, f0 = T1, f1; step *= 1.3
                    else:
                        raise RuntimeError("no mu_bec sign change")
                    Tr = brentq(f, min(T0, T1), max(T0, T1), xtol=1e-5, rtol=1e-6, maxiter=40)
                    r = edge(eb, Tr, cache["g"])
                    return dict(T=float(Tr), mu=float(r["mu"]), N_left=float(r["N_left"]),
                                N_right=float(r["N_right"]))
                out[k] = solve()
            elif k == "bec":
                kind = brackets["bec"].get("kind", "right")
                Tlo, Thi, g = brackets["bec"]["T"]
                if kind == "dip":
                    out[k] = bec_dip_root(eb, Tlo, Thi, g)
                else:
                    out[k] = bec_right_root(eb, Tlo, Thi, g)
            elif k == "max":
                Tlo, Thi, g = brackets["max"]
                out[k] = solve_max(eb, Tlo, Thi, g)
            out[k]["dt"] = round(time.time() - t0, 1)
            out[k]["ok"] = True
        except Exception as e:  # noqa: BLE001
            out[k] = dict(ok=False, error=repr(e), tb=traceback.format_exc()[-800:],
                          dt=round(time.time() - t0, 1))
        print(f"[x={x:+.3f}] {k}: {json.dumps(out[k], default=float)[:300]}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="json list of [x, kinds, seeds, brackets]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    specs = json.loads(open(a.spec).read())
    t0 = time.time()
    with Pool(min(a.procs, len(specs))) as p:
        res = p.map(worker, specs, chunksize=1)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(f"done {time.time()-t0:.0f}s -> {a.out}", flush=True)
    for r in res:
        print(r["x"], {k: (v.get("T") if isinstance(v, dict) else v) for k, v in r.items() if k != "x"})
