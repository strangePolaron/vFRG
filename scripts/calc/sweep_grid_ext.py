#!/usr/bin/python3
"""Phase-diagram sweep (A_{l,k->0} over log(k a) x T) for the BCS action (Zm off / on)
and the BEC action, with temperature continuation of the chemical potential.

Why not the stock findMu bracket: on the BCS side the bracket end mu = 10 n pi / m
lies in a region where the Zm-on flow collapses to NaN; FinalNum then reports 0 and
the "bracket straddles a root" test fails even though N(mu) is smooth and monotonic
around the root (checked at x = 1.5, 2.0 for T = 1e-4 .. 0.01). Here the root is
bracketed locally around the warm-start hint; a flow that returns NaN or hits the
RHS budget is treated as INVALID, never as N = 0. Fallbacks: walk the other way,
then a NaN-aware wide scan. No physics parameter is touched.

Usage
    sweep_grid.py bcs <outdir> [--nx N --ny N --tmin T0 --tmax T1 --xmin --xmax --nproc P]
                         [--zm-only --base <previous grid.npz>]   (Zm-off rows copied from --base)
    sweep_grid.py bec <outdir> [--nx N --ny N --tmin T0 --tmax T1 --xmin --xmax --nproc P]
For mode bcs every column stores both Zm switches (rows 0 = off, 1 = on).

Conventions (project's, unchanged)
    x = log(k a):  eb = exp(2(ln2 - gamma) - 2x)      (BCS: k_F a_F, BEC: k_n a_B)
    BCS: beta = 2/T with T in units of E_F = k_F^2/2m = 1/2,  n = 1/(2 pi), cutoff 200
    BEC: T = m T / k_n^2 = 1/beta (m = 1, k_n^2 = 1), n = 1/(4 pi), eb >= 20

Per column <outdir>/col_XXX.npz (arrays over T, plus (2, NY) for bcs):
    mu   chemical potential root
    rho  A_{l,k->0} = FinalRhoSF() (0 in the normal phase and where the BEC branch
         terminates by event)
    bec  1 if the thermal flow reached the BEC branch
    lc   log(Lambda/k_c), Thouless scale where the thermal flow stopped (20 = never)
    st   0 ok | 2 no density root (|dev|>10%) | 4 invalid flow at root | 5 stiff: best valid point with 5%<|dev|<=10%
    path 0 bracketed around warm hint | 1 wide scan
    zmin minimum of Zm along the BEC flow (Zm on only)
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

import os
import numpy as np
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", _os.path.join(_bootstrap.ROOT, ".mplcache"))

PROJECT = _bootstrap.ROOT
sys.path.insert(0, PROJECT)

import BCSna as bcs  # noqa: E402
import BECna as bec  # noqa: E402

C = 2.0 * (np.log(2.0) - np.euler_gamma)
GAM = np.euler_gamma
# BCS side
BCS_NT, BCS_CUT, BCS_MF = 1.0 / (2.0 * np.pi), 200.0, 1.0
# the corrected-Zm BEC branch needs >2e4 RHS evaluations at high T; 5e3 fails with status -1
BCS_ODE_BUDGET = 100000
# BEC side
BEC_NT, BEC_M = 1.0 / (4.0 * np.pi), 1.0


def x_to_eb(x):
    return float(np.exp(C - 2.0 * x))


# ----------------------------------------------------------------------------
# one flow -> (dev = sqrt(N / n) - 1, info dict); dev = NaN when the flow is invalid
# ----------------------------------------------------------------------------
GORKOV = bool(int(os.environ.get("VFRG_GORKOV", "0")))


def eval_bcs(eb, beta, mu, zm):
    try:
        a = bcs.BCSAction(eb, beta, mu, BCS_CUT, BCS_MF, zmSwitch=zm,
                          gorkovSwitch=GORKOV, max_ode_steps=BCS_ODE_BUDGET)
    except Exception:  # noqa: BLE001
        return np.nan, None
    ok_thr = bool(np.isfinite(a.solThr.y).all()) and int(a.solThr.status) in (0, 1)
    ok_bec = (not a.becShift) or (
        bool(np.isfinite(a.solBEC.y).all()) and int(a.solBEC.status) in (0, 1))
    if not (ok_thr and ok_bec):
        return np.nan, a
    n = a.FinalNum()
    if not np.isfinite(n):
        return np.nan, a
    return float(np.sqrt(max(n, 0.0) / BCS_NT) - 1.0), a


def eval_bec(eb, beta, mu):
    try:
        a = bec.BECAction(eb, beta, mu, BEC_M)
    except Exception:  # noqa: BLE001
        return np.nan, None
    if a.sol is None or not np.isfinite(a.sol.y).all() or int(a.sol.status) not in (0, 1):
        return np.nan, a
    n = a.FinalNum()
    if not np.isfinite(n):
        return np.nan, a
    return float(np.sqrt(max(n, 0.0) / BEC_NT) - 1.0), a


# ----------------------------------------------------------------------------
# NaN-aware root finding on a monotone-in-mu density
# ----------------------------------------------------------------------------
class _nan(Exception):
    pass


def bisect_nan(f, lo, flo, hi, fhi, xtol):
    """Bisection that treats NaN as a hole: shrinks toward the smaller-|dev| side and
    returns the best VALID (mu, dev) seen."""
    best = (lo, flo) if abs(flo) < abs(fhi) else (hi, fhi)
    holes = 0
    for _ in range(80):
        if hi - lo < xtol:
            break
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if not np.isfinite(fm):
            holes += 1
            if abs(flo) < abs(fhi):
                hi = mid
            else:
                lo = mid
            continue
        if abs(fm) < abs(best[1]):
            best = (mid, fm)
        if abs(fm) < 1e-9:
            return mid, 0
        if flo * fm <= 0.0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return best[0], holes


def refine(f, lo, flo, hi, fhi, xtol):
    """brentq when the bracket is clean, NaN-aware bisection otherwise."""
    def g(m):
        v = f(m)
        if not np.isfinite(v):
            raise _nan
        return v
    try:
        return brentq(g, lo, hi, xtol=xtol, rtol=1e-12, maxiter=200), 0
    except (_nan, ValueError, RuntimeError):
        return bisect_nan(f, lo, flo, hi, fhi, xtol)


def solve_mu(f, hint, lo, hi, xtol=1e-6):
    """Return (mu, path, holes). path 0 = around hint, 1 = wide scan, 2 = none.
    Walk/scan skip invalid (NaN) mu and bracket between the nearest VALID points."""
    if hint is not None and np.isfinite(hint):
        hint = float(min(max(hint, lo), hi))
        fh = f(hint)
        if np.isfinite(fh):
            if abs(fh) < 1e-6:
                return hint, 0, 0
            primary = +1.0 if fh < 0 else -1.0        # N increases with mu
            for sgn in (primary, -primary):
                a_, fa = hint, fh
                step = 0.01
                while step <= 2.0 * (hi - lo):
                    b_ = float(min(max(hint + sgn * step, lo), hi))
                    fb = f(b_)
                    if np.isfinite(fb):
                        if fa * fb <= 0.0:
                            l_, h_ = sorted((a_, b_))
                            fl_, fh_ = (fa, fb) if a_ <= b_ else (fb, fa)
                            m, holes = refine(f, l_, fl_, h_, fh_, xtol)
                            return m, 0, holes
                        a_, fa = b_, fb
                    if b_ in (lo, hi):
                        break
                    step *= 2.0
    pts = np.unique(np.concatenate([lo + np.arange(0.0, 1.0, 0.01), np.linspace(lo, hi, 80)]))
    pts = pts[(pts >= lo) & (pts <= hi)]
    vals = np.array([f(p) for p in pts])
    fin = np.isfinite(vals)
    for i in range(len(pts) - 1):
        if fin[i] and abs(vals[i]) < 1e-6:
            return float(pts[i]), 1, 0
    # consecutive VALID points, skipping NaN holes between them
    idx = np.where(fin)[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if vals[i] * vals[j] <= 0.0:
            m, holes = refine(f, pts[i], vals[i], pts[j], vals[j], xtol)
            return m, 1, holes
    return np.nan, 2, 0


# ----------------------------------------------------------------------------
# BCS column
# ----------------------------------------------------------------------------
def bcs_column(args):
    """T sweep per column with warm starts: (1) previous-T mu in the same row, (2) the
    Zm-off solution at the same T as the Zm-on hint, (3) a repair pass from the nearest
    converged T.  Every solve uses solve_mu's local bracket around the hint."""
    i, xs, ts, outdir, zms = args
    t0 = time.time()
    eb = x_to_eb(xs[i])
    lo, hi = -0.5 * eb + 1e-7, 10.0 * BCS_NT * np.pi / BCS_MF
    ny = len(ts)
    nz = len(zms)
    mu = np.full((nz, ny), np.nan)
    rho = np.full((nz, ny), np.nan)
    bec_ = np.zeros((nz, ny), dtype=np.int8)
    lc = np.full((nz, ny), np.nan)
    st = np.zeros((nz, ny), dtype=np.int8)
    path = np.zeros((nz, ny), dtype=np.int8)
    zmin = np.full((nz, ny), np.nan)

    def solve_point(k, zm, j, hint):
        beta = 2.0 / ts[j]
        f = lambda m, beta=beta, zm=zm: eval_bcs(eb, beta, m, zm)[0]
        m, p, holes = solve_mu(f, hint, lo, hi)
        path[k, j] = p
        if not np.isfinite(m):
            st[k, j] = 2
            return None
        dev, a = eval_bcs(eb, beta, m, zm)
        if a is None or not np.isfinite(dev):
            st[k, j] = 4
            return None
        mu[k, j] = m
        lc[k, j] = float(a.solThr.t[-1])
        bec_[k, j] = int(a.becShift)
        rho[k, j] = float(a.FinalRhoSF()) if a.becShift else 0.0
        if abs(dev) > 0.10:
            st[k, j] = 2
            rho[k, j] = np.nan
            return None
        if abs(dev) > 0.05:
            st[k, j] = 5          # root inside a stiff/NaN window: best valid point
            return None
        st[k, j] = 0
        if zm and a.becShift:
            zi = list(a.ydata.keysUpd).index("Zm")
            zmin[k, j] = float(np.nanmin(a.solBEC.y[zi]))
        return m

    # pass 1: temperature continuation inside each row (zm=0 row first)
    for k, zm in enumerate(zms):
        hint = None
        for j in range(ny):
            hint = solve_point(k, zm, j, hint)

    # pass 2: cross-switch warm start at fixed T (Zm-off mu is an excellent hint for Zm-on)
    if nz == 2:
        for k in (0, 1):
            other = 1 - k
            for j in range(ny):
                if st[k, j] == 0:
                    continue
                solve_point(k, zms[k], j, mu[other, j] if np.isfinite(mu[other, j]) else None)

    # pass 3: repair from the nearest converged temperature in the same row
    for k in range(nz):
        good = np.where((st[k, :] == 0) & np.isfinite(mu[k, :]))[0]
        if len(good) == 0:
            continue
        for j in range(ny):
            if st[k, j] == 0:
                continue
            jn = good[np.argmin(abs(good - j))]
            solve_point(k, zms[k], j, mu[k, jn])

    np.savez(os.path.join(outdir, f"col_{i:03d}.npz"), mu=mu, rho=rho, bec=bec_, lc=lc, st=st, path=path, zmin=zmin,
             zm=np.array(zms, dtype=np.int8))
    return i, st, path, time.time() - t0


# ----------------------------------------------------------------------------
# BEC column
# ----------------------------------------------------------------------------
def bec_column(args):
    i, xs, ts, outdir = args
    t0 = time.time()
    eb = float(np.exp(C - 2.0 * xs[i]))
    assert eb * BEC_M > 100.0, "BECAction needs m*eb > cutoff^2 = 100"
    lo, hi = eb * 1e-30, eb * 1e-1
    ny = len(ts)
    mu = np.full(ny, np.nan)
    rho = np.full(ny, np.nan)
    st = np.zeros(ny, dtype=np.int8)
    path = np.zeros(ny, dtype=np.int8)
    hint = None
    for j in range(ny):
        beta = 1.0 / ts[j]
        f = lambda m, beta=beta: eval_bec(eb, beta, m)[0]
        m, p, holes = solve_mu(f, hint, lo, hi)
        path[j] = p
        if not np.isfinite(m):
            st[j] = 2
            hint = None
            continue
        dev, a = eval_bec(eb, beta, m)
        if a is None or not np.isfinite(dev):
            st[j] = 4
            hint = None
            continue
        mu[j] = m
        rho[j] = float(a.FinalRhoSF())
        if abs(dev) > 0.10:
            st[j] = 2
            rho[j] = np.nan
            hint = None
            continue
        if abs(dev) > 0.05:
            st[j] = 5
            hint = None
            continue
        hint = m
    np.savez(os.path.join(outdir, f"col_{i:03d}.npz"), mu=mu, rho=rho, st=st, path=path)
    return i, st[None, :], path[None, :], time.time() - t0


# ----------------------------------------------------------------------------
def assemble(mode, outdir, xs, ts, base=None):
    nx, ny = len(xs), len(ts)
    files = [os.path.join(outdir, f"col_{i:03d}.npz") for i in range(nx)]
    have = [os.path.exists(f) for f in files]
    if mode == "bcs":
        out = {k: np.full((2, nx, ny), np.nan) for k in ("mu", "rho", "lc", "zmin")}
        out["bec"] = np.zeros((2, nx, ny), dtype=np.int8)
        out["st"] = np.full((2, nx, ny), -1, dtype=np.int8)
        out["path"] = np.zeros((2, nx, ny), dtype=np.int8)
        done = np.zeros(2, dtype=bool)   # zm rows recomputed here
        for i, f in enumerate(files):
            if have[i]:
                d = np.load(f)
                zms = d["zm"] if "zm" in d else np.array([0, 1], dtype=np.int8)
                for r, z in enumerate(zms):
                    for k in out:
                        out[k][int(z), i, :] = d[k][r]
                    done[int(z)] = True
        for k in ("mu", "rho", "lc", "zmin"):
            out[k] = out[k].transpose(0, 2, 1)  # (zm, T, x)
        for k in ("bec", "st", "path"):
            out[k] = out[k].transpose(0, 2, 1)
        if base is not None:          # rows not recomputed here come from a previous grid (zm, T, x)
            b = np.load(base)
            for k in out:
                for z in (0, 1):
                    if not done[z]:
                        out[k][z] = b[k][z]
            print(f"rows taken from base {base}: zm={[z for z in (0, 1) if not done[z]]}", flush=True)
        out["x"], out["t"] = xs, ts
        np.savez(os.path.join(outdir, "grid.npz"), **out)
        return sum(have), out["st"]
    out = {k: np.full((nx, ny), np.nan) for k in ("mu", "rho")}
    out["st"] = np.full((nx, ny), -1, dtype=np.int8)
    out["path"] = np.zeros((nx, ny), dtype=np.int8)
    for i, f in enumerate(files):
        if have[i]:
            d = np.load(f)
            for k in out:
                out[k][i, :] = d[k]
    for k in ("mu", "rho"):
        out[k] = out[k].T
    out["st"] = out["st"].T
    out["path"] = out["path"].T
    out["x"], out["t"] = xs, ts
    np.savez(os.path.join(outdir, "grid.npz"), **out)
    return sum(have), out["st"][None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bcs", "bec"])
    ap.add_argument("outdir")
    ap.add_argument("--nx", type=int, default=100)
    ap.add_argument("--ny", type=int, default=100)
    ap.add_argument("--tmin", type=float, required=True)
    ap.add_argument("--tmax", type=float, required=True)
    ap.add_argument("--xmin", type=float, default=None)
    ap.add_argument("--xmax", type=float, default=None)
    ap.add_argument("--nproc", type=int, default=10)
    ap.add_argument("--zm-only", action="store_true",
                    help="bcs: recompute only the Zm-on rows; Zm-off rows are copied from --base")
    ap.add_argument("--base", default=None, help="previous bcs grid.npz supplying the rows not recomputed")
    a = ap.parse_args()
    zms = [True] if (a.mode == "bcs" and a.zm_only) else [False, True]
    if a.mode == "bcs":
        a.xmin = -1.5 if a.xmin is None else a.xmin
        a.xmax = 2.0 if a.xmax is None else a.xmax
    else:
        a.xmin = -12.0 if a.xmin is None else a.xmin
        a.xmax = -4.0 if a.xmax is None else a.xmax
    xs = np.linspace(a.xmin, a.xmax, a.nx)
    ts = np.linspace(a.tmin, a.tmax, a.ny)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "params.txt"), "w") as fh:
        fh.write(f"mode {a.mode}\nnx {a.nx}\nny {a.ny}\nxmin {a.xmin}\nxmax {a.xmax}\n"
                 f"tmin {a.tmin}\ntmax {a.tmax}\n")
    todo = [i for i in range(a.nx) if not os.path.exists(os.path.join(a.outdir, f"col_{i:03d}.npz"))]
    print(f"[{a.mode}] {a.nx} x {a.ny}, x in [{a.xmin},{a.xmax}], T in [{a.tmin},{a.tmax}]; "
          f"{len(todo)} columns to do", flush=True)
    t0 = time.time()
    if todo:
        col = bcs_column if a.mode == "bcs" else bec_column
        tasks = [(i, xs, ts, a.outdir, zms) if a.mode == "bcs" else (i, xs, ts, a.outdir) for i in todo]
        with Pool(min(a.nproc, len(todo))) as pool:
            for n, (i, st, path, dt) in enumerate(pool.imap_unordered(col, tasks), 1):
                el = time.time() - t0
                cnt = np.bincount(st.ravel(), minlength=6).tolist()
                pc = np.bincount(path.ravel(), minlength=3).tolist()
                print(f"{n}/{len(todo)} col {i:3d} x={xs[i]:+7.3f} st(ok,noroot,-,inval,stiff)={cnt} "
                      f"path(hint,wide,none)={pc} dt {dt:.0f}s elapsed {el:.0f}s "
                      f"eta {el / n * (len(todo) - n):.0f}s", flush=True)
    n, st = assemble(a.mode, a.outdir, xs, ts, base=a.base)
    print(f"assembled {n}/{a.nx} columns -> {a.outdir}/grid.npz ; status counts {np.bincount(st.ravel(), minlength=6).tolist()}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
