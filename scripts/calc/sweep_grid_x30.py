#!/usr/bin/python3
"""Fig7_q2 grid with x = log(k_{F,n} a_F) extended to [-1.5, 3.0].

100 x 100 grid, T in [1e-4, 0.225] (same T range as Fig7_q2), Zm on only.

Rules (author, 2026-12-16):
  * For x <= 2.8434 use Tc(x) from out/figs_q2/Tc_localmin_x35.npz.
      - T > Tc(x): normal phase assigned directly, A_l = 0 (the lowest value
        on both panels c and d).
      - T <= Tc(x): solve N(mu) = n_tot on the rightmost solution (largest-mu
        root on the stable dN/dmu > 0 branch, i.e. the superfluid/vortex phase).
  * For x > 2.8434: normal run (N(mu) is monotonic there).
  * Any point where a valid root still cannot be found is recorded as a
    bad point (T, x, a_F = exp(x)).
Only the Zm-on row (zm index 1) is computed; row 0 stays NaN with st = -1.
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

import sweep_grid_ext as E  # noqa: E402
from sweep_grid_ext import BCS_NT, eval_bcs  # noqa: E402

TC_FILE = os.path.join(HERE, "out/figs_q2/Tc_localmin_x35.npz")
X_TC_END = 2.8434343434  # last x in Tc_x35
DEV_TOL = 1.0e-4
FTOL = 2.0e-5


def bounds(eb):
    return -0.5 * eb + 1e-7, 10.0 * BCS_NT * np.pi


def _refine_fast(f, a, fa, b, fb, ftol=FTOL, maxiter=25):
    """Safeguarded secant on a sign-change bracket a<b. Returns (m, fm, ok)."""
    if a > b:
        a, b, fa, fb = b, a, fb, fa
    for _ in range(maxiter):
        if abs(fa) <= ftol:
            return a, fa, True
        if abs(fb) <= ftol:
            return b, fb, True
        if b - a <= 1e-7:
            break
        denom = fb - fa
        m = b - fb * (b - a) / denom if denom != 0.0 else 0.5 * (a + b)
        if not (a < m < b) or abs(m - a) < 1e-13 or abs(b - m) < 1e-13:
            m = 0.5 * (a + b)
        fm = f(m)
        if not np.isfinite(fm):
            m = 0.5 * (a + b)
            fm = f(m)
            if not np.isfinite(fm):
                found = False
                for frac in (0.25, 0.75, 0.125, 0.875, 0.375, 0.625):
                    mm = a + frac * (b - a)
                    ff = f(mm)
                    if np.isfinite(ff):
                        m, fm = mm, ff
                        found = True
                        break
                if not found:
                    break
        if fa * fm <= 0.0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    if abs(fa) <= abs(fb):
        return a, fa, bool(abs(fa) <= DEV_TOL)
    return b, fb, bool(abs(fb) <= DEV_TOL)


def _walk_bracket(f, h, fh, lo, hi):
    """Bracketing sign change near h. Returns (a, fa, b, fb), a<b, fa*fb<=0."""
    if np.isfinite(fh):
        prim = 1.0 if fh < 0 else -1.0
        for sgn in (prim, -prim):
            a, fa = h, fh
            step = 0.01
            while step <= 2.0 * (hi - lo):
                b = float(min(max(h + sgn * step, lo), hi))
                fb = f(b)
                if np.isfinite(fb):
                    if fa * fb <= 0.0:
                        if a <= b:
                            return a, fa, b, fb
                        return b, fb, a, fa
                    a, fa = b, fb
                if b in (lo, hi):
                    break
                step *= 2.0
    return None


def _move_up_to_stable(f, a, fa, b, fb, lo, hi):
    """From an unstable bracket (fa>0>fb, a<b), walk up to the next stable one."""
    cur, fcur = b, fb
    width = max(b - a, 1e-3)
    step = max(0.005, 1.5 * width)
    for _ in range(60):
        if cur >= hi:
            break
        nxt = float(min(hi, cur + step))
        fn = f(nxt)
        if np.isfinite(fn):
            if fcur * fn <= 0.0:
                if fcur <= 0.0 <= fn:
                    return cur, fcur, nxt, fn
                return None       # another unstable crossing: keep walking
            cur, fcur = nxt, fn
        step *= 1.5
    return None


def _scan_rightmost(f, lo, hi, n=61):
    """Uniform scan; refine every stable bracket; return the rightmost root."""
    mus = np.linspace(lo, hi, n)
    vals = np.array([f(float(x)) for x in mus])
    brackets = []
    for i in range(n - 1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a < 0.0 < b:
            brackets.append((float(mus[i]), float(a), float(mus[i + 1]), float(b)))
    for br in reversed(brackets):       # rightmost first
        m, fm, ok = _refine_fast(f, *br)
        if ok and np.isfinite(fm) and abs(fm) < DEV_TOL:
            return m
    return np.nan


def solve_point_rightmost(eb, T, hint, lo, hi):
    """Rightmost stable root of N(mu)=n_tot at this (x,T)."""
    beta = 2.0 / T
    cache = {}

    def feval(m):
        key = float(m)
        if key not in cache:
            cache[key] = eval_bcs(eb, beta, key, True)
        return cache[key]

    def f(m):
        return feval(m)[0]

    h = None if hint is None or not np.isfinite(hint) else float(min(max(hint, lo), hi))
    br = None
    if h is not None:
        fh = f(h)
        br = _walk_bracket(f, h, fh, lo, hi)
    p = 0
    m = np.nan
    if br is not None:
        a, fa, b, fb = br
        if fa < 0.0 < fb:                      # stable bracket
            m, fm, ok = _refine_fast(f, a, fa, b, fb)
            if not ok or not np.isfinite(fm) or abs(fm) >= DEV_TOL:
                m = np.nan
        elif fa > 0.0 > fb:                    # unstable bracket: walk up
            br2 = _move_up_to_stable(f, a, fa, b, fb, lo, hi)
            if br2 is not None:
                m, fm, ok = _refine_fast(f, *br2)
                if not ok or not np.isfinite(fm) or abs(fm) >= DEV_TOL:
                    m = np.nan
            p = 1
        elif fa == 0.0:
            m = a
        elif fb == 0.0:
            m = b
    if not np.isfinite(m):
        m2 = _scan_rightmost(f, lo, hi, n=61)
        if np.isfinite(m2):
            m, p = m2, 2
    if not np.isfinite(m):
        return None, dict(st=2, path=int(p), reason="no-root")
    dev, a = feval(float(m))
    if a is None or not np.isfinite(dev) or abs(dev) >= DEV_TOL:
        if not np.isfinite(dev):
            return None, dict(st=4, path=int(p), reason="invalid-flow")
        return None, dict(st=2, path=int(p), reason="stiff")
    return (float(m), a), dict(st=0, path=int(p), reason=None)


# ----------------------------------------------------------------------------
def get_tc(xs):
    d = np.load(TC_FILE)
    tx, tcv, tms = d["x"], d["Tc"], d["mu_star"]
    tc = np.full(len(xs), np.nan)
    ms = np.full(len(xs), np.nan)
    for i, x in enumerate(xs):
        if x <= X_TC_END + 1e-12:
            tc[i] = float(np.interp(x, tx, tcv))
            ms[i] = float(np.interp(x, tx, tms))
    return tc, ms


def _predict(T, roots):
    """Linear T extrapolation from the last two successful roots."""
    if len(roots) >= 2:
        (T1, m1), (T2, m2) = roots[-2], roots[-1]
        if T2 != T1:
            return m2 + (m2 - m1) * (T - T2) / (T2 - T1)
    if roots:
        return roots[-1][1]
    return None


def column(args):
    i, xs, ts, outdir, tc_arr, ms_arr = args
    t0 = time.time()
    x = float(xs[i])
    eb = float(E.x_to_eb(x))
    lo, hi = bounds(eb)
    ny = len(ts)
    mu = np.full(ny, np.nan)
    rho = np.full(ny, np.nan)
    rho0 = np.full(ny, np.nan)
    zmv = np.full(ny, np.nan)
    lc = np.full(ny, np.nan)
    zmin = np.full(ny, np.nan)
    bec = np.zeros(ny, dtype=np.int8)
    st = np.zeros(ny, dtype=np.int8)
    path = np.zeros(ny, dtype=np.int8)
    bad = []
    tc = float(tc_arr[i])
    ms = float(ms_arr[i])

    if np.isfinite(tc):      # x <= 2.8434 : Tc cutoff
        jmax = int(np.searchsorted(ts, tc, side="right")) - 1
        if jmax < ny - 1:
            sl = slice(jmax + 1, ny)
            mu[sl] = np.nan
            rho[sl] = 0.0
            rho0[sl] = 0.0
            zmv[sl] = 1.0
            bec[sl] = 0
            st[sl] = 0
            path[sl] = 0
        roots = []
        if np.isfinite(ms):
            roots.append((ts[jmax] + 1e-9, ms / 2.0))  # Tc hint
        for j in range(jmax, -1, -1):
            hint = _predict(float(ts[j]), roots)
            got, info = solve_point_rightmost(eb, float(ts[j]), hint, lo, hi)
            st[j] = info["st"]
            path[j] = info["path"]
            if got is None:
                bad.append((float(ts[j]), x, float(np.exp(x)), info["reason"]))
                continue
            m, a = got
            mu[j] = m
            lc[j] = float(a.solThr.t[-1])
            bec[j] = int(a.becShift)
            rho[j] = float(a.FinalRhoSF()) if a.becShift else 0.0
            if a.becShift:
                kk = a.ydata.keysUpd
                rho0[j] = float(a.solBEC.y[kk.index("rho"), -1])
                zmv[j] = float(a.solBEC.y[kk.index("Zm"), -1]) if "Zm" in kk else 1.0
                if st[j] == 0:
                    zi = kk.index("Zm")
                    zmin[j] = float(np.nanmin(a.solBEC.y[zi]))
            if st[j] == 0:
                roots.append((float(ts[j]), m))
    else:                    # x > 2.8434 : normal run (N(mu) monotonic)
        roots = [(float(ts[-1]) + 1e-9, 0.5)]
        for j in range(ny - 1, -1, -1):
            hint = _predict(float(ts[j]), roots)
            got, info = solve_point_rightmost(eb, float(ts[j]), hint, lo, hi)
            st[j] = info["st"]
            path[j] = info["path"]
            if got is None:
                bad.append((float(ts[j]), x, float(np.exp(x)), info["reason"]))
                continue
            m, a = got
            mu[j] = m
            lc[j] = float(a.solThr.t[-1])
            bec[j] = int(a.becShift)
            rho[j] = float(a.FinalRhoSF()) if a.becShift else 0.0
            if a.becShift:
                kk = a.ydata.keysUpd
                rho0[j] = float(a.solBEC.y[kk.index("rho"), -1])
                zmv[j] = float(a.solBEC.y[kk.index("Zm"), -1]) if "Zm" in kk else 1.0
                if st[j] == 0:
                    zi = kk.index("Zm")
                    zmin[j] = float(np.nanmin(a.solBEC.y[zi]))
            if st[j] == 0:
                roots.append((float(ts[j]), m))

    np.savez(os.path.join(outdir, f"col_{i:03d}.npz"),
             mu=mu, rho=rho, rho0=rho0, zmv=zmv, lc=lc, zmin=zmin,
             bec=bec, st=st, path=path, zm=np.array([1], dtype=np.int8),
             x=np.float64(x), tc=np.float64(tc), mu_star_hint=np.float64(ms))
    fbad = os.path.join(outdir, f"bad_{i:03d}.txt")
    if bad:
        with open(fbad, "w") as fh:
            for T, xx, aF, reason in bad:
                fh.write(f"{T:.10g},{xx:.10g},{aF:.10g},{reason}\n")
    elif os.path.exists(fbad):
        os.remove(fbad)
    return i, st, path, time.time() - t0, len(bad), x


def assemble(outdir, xs, ts, tc_arr):
    nx, ny = len(xs), len(ts)
    fields = ("mu", "rho", "rho0", "zmv", "lc", "zmin")
    out = {k: np.full((2, nx, ny), np.nan) for k in fields}
    out["bec"] = np.zeros((2, nx, ny), dtype=np.int8)
    out["st"] = np.full((2, nx, ny), -1, dtype=np.int8)
    out["path"] = np.zeros((2, nx, ny), dtype=np.int8)
    have = 0
    for i in range(nx):
        f = os.path.join(outdir, f"col_{i:03d}.npz")
        if not os.path.exists(f):
            continue
        have += 1
        d = np.load(f)
        r = 1
        for k in fields:
            out[k][r, i, :] = d[k]
        for k in ("bec", "st", "path"):
            out[k][r, i, :] = d[k]
    for k in fields:
        out[k] = out[k].transpose(0, 2, 1)
    for k in ("bec", "st", "path"):
        out[k] = out[k].transpose(0, 2, 1)
    out["x"], out["t"], out["tc"] = xs, ts, tc_arr
    np.savez(os.path.join(outdir, "grid.npz"), **out)
    print(f"assembled {have}/{nx} columns -> {outdir}/grid.npz", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--nx", type=int, default=100)
    ap.add_argument("--ny", type=int, default=100)
    ap.add_argument("--xmin", type=float, default=-1.5)
    ap.add_argument("--xmax", type=float, default=3.0)
    ap.add_argument("--tmin", type=float, default=1e-4)
    ap.add_argument("--tmax", type=float, default=0.225)
    ap.add_argument("--nproc", type=int, default=12)
    ap.add_argument("--cols", default=None,
                    help="comma-separated column indices only (test mode)")
    ap.add_argument("--force", action="store_true", help="recompute existing columns")
    ap.add_argument("--assemble-only", action="store_true")
    a = ap.parse_args()
    xs = np.linspace(a.xmin, a.xmax, a.nx)
    ts = np.linspace(a.tmin, a.tmax, a.ny)
    tc_arr, ms_arr = get_tc(xs)
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "params.txt"), "w") as fh:
        fh.write(f"mode bcs (rightmost-root rule)\nnx {a.nx}\nny {a.ny}\n"
                 f"xmin {a.xmin}\nxmax {a.xmax}\ntmin {a.tmin}\ntmax {a.tmax}\n"
                 f"Tc source {TC_FILE}\nX_TC_END {X_TC_END}\n")
    if a.assemble_only:
        assemble(a.outdir, xs, ts, tc_arr)
        return
    if a.cols:
        todo = [int(v) for v in a.cols.split(",")]
    else:
        todo = [i for i in range(a.nx)
                if a.force or not os.path.exists(os.path.join(a.outdir, f"col_{i:03d}.npz"))]
    print(f"[x30] {a.nx} x {a.ny}, x in [{a.xmin},{a.xmax}], T in [{a.tmin},{a.tmax}]; "
          f"{len(todo)} columns to do; {int(np.isfinite(tc_arr).sum())} Tc columns",
          flush=True)
    t0 = time.time()
    if todo:
        tasks = [(i, xs, ts, a.outdir, tc_arr, ms_arr) for i in todo]
        with Pool(min(a.nproc, len(todo))) as pool:
            for n, (i, st, path, dt, nbad, x) in enumerate(pool.imap_unordered(column, tasks), 1):
                print(f"{n}/{len(todo)} col {i:3d} x={x:+7.3f} "
                      f"st(ok,noroot,...)= {np.bincount(st.ravel(), minlength=8).tolist()} "
                      f"bad={nbad} dt {dt:.0f}s elapsed {time.time()-t0:.0f}s", flush=True)
    if not a.cols:
        assemble(a.outdir, xs, ts, tc_arr)
    print("done", flush=True)


if __name__ == "__main__":
    main()
