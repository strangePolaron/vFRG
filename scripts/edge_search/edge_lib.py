#!/usr/bin/env python3
"""Edge locators and edge-hit temperature solvers for N_tot(mu; x, T).

Conventions: muf = mu_F / E_F = 2 * mu_code (E_F = 1/2).
x = log(k_{F,n} a_F), eb = exp(C - 2x).
N = (dev + 1)^2 = N_tot / n_tot.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os, sys, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = _bootstrap.DATA_EDGE
ROOT = _bootstrap.ROOT
if ROOT not in sys.path: sys.path.insert(0, ROOT)
if os.path.dirname(HERE) not in sys.path: sys.path.insert(0, os.path.dirname(HERE))
import sweep_grid_ext as E
from bcs import quantum
AL_FLOOR = quantum.AL_FLOOR
C = E.C

def eb_of(x): return float(np.exp(C - 2.0 * x))

def evaluate(eb, T, muf):
    dev, a = E.eval_bcs(eb, 2.0 / T, float(muf) / 2.0, True)
    valid = bool(np.isfinite(dev))
    N = float((dev + 1.0) ** 2) if valid else np.nan
    rec = dict(muf=float(muf), N=N, valid=valid,
               bec=bool(getattr(a, 'becShift', False)),
               al=bool(getattr(a, 'alFrozen', False)),
               stT=int(a.solThr.status) if a is not None else -99,
               stB=int(a.solBEC.status) if (a is not None and getattr(a, 'becShift', False)) else -99,
               all_end=np.nan, a=a)
    if a is not None and getattr(a, 'becShift', False):
        try:
            keys = a.ydata.keysUpd
            rec['all_end'] = float(a.solBEC.y[keys.index('all'), -1])
        except Exception:
            pass
    return rec

def _walk_bracket(pred, eb, T, g0, step0, mlo, mhi, want_from_false=True, maxsteps=80):
    """Return (lo_rec, hi_rec) with pred(lo)=False, pred(hi)=True (for a rising
    False->True transition in muf)."""
    f = evaluate(eb, T, g0)
    if f['bec' if pred == 'bec' else 'al']:
        hi, fhi = f, f
        step = step0
        h = g0
        for _ in range(maxsteps):
            h = max(mlo, h - step)
            fh = evaluate(eb, T, h)
            if not fh['bec' if pred == 'bec' else 'al']:
                return fh, hi
            hi, fhi = fh, fh
            if h <= mlo: break
            step *= 1.5
        raise RuntimeError(f'no False below g0={g0} for {pred}')
    else:
        lo, flo = f, f
        step = step0
        h = g0
        for _ in range(maxsteps):
            h = min(mhi, h + step)
            fh = evaluate(eb, T, h)
            if fh['bec' if pred == 'bec' else 'al']:
                return lo, fh
            lo, flo = fh, fh
            if h >= mhi: break
            step *= 1.5
        raise RuntimeError(f'no True above g0={g0} for {pred}')

def refine_bec(eb, T, guess, tol=2e-5, mlo=None, mhi=None, step0=None, maxit=80):
    """Locate the becShift switch mu (False->True in mu). Return dict."""
    if mlo is None: mlo = -eb - 1.0
    if mhi is None: mhi = 10.0
    if step0 is None: step0 = max(2e-4, 0.005 * max(1.0, abs(guess)))
    lo, hi = _walk_bracket('bec', eb, T, guess, step0, mlo, mhi)
    flo, fhi = lo, hi
    for _ in range(maxit):
        if hi['muf'] - lo['muf'] <= tol: break
        mid = 0.5 * (lo['muf'] + hi['muf'])
        fm = evaluate(eb, T, mid)
        if fm['bec']: hi, fhi = fm, fm
        else: lo, flo = fm, fm
    # obtain valid N on both sides by nudging inward if needed
    return dict(mu=0.5*(lo['muf']+hi['muf']),
                lo=lo['muf'], hi=hi['muf'],
                N_left=flo['N'], N_right=fhi['N'],
                valid_left=flo['valid'], valid_right=fhi['valid'],
                bec_left=flo['bec'], bec_right=fhi['bec'],
                stT_left=flo['stT'], stB_left=flo['stB'],
                stT_right=fhi['stT'], stB_right=fhi['stB'],
                n_eval=1)

def find_al_edge_smooth(eb, T, guess, tol_g=2e-7, maxit=30, verbose=False):
    """Locate the left (lower-mu) edge of the A_l-frozen region.

    The edge is where the unfrozen-BEC endpoint A_l(l=20) reaches AL_FLOOR.
    On the unfrozen side g(mu)=A_l_end(mu)-AL_FLOOR > 0 decreases smoothly to 0
    at the edge; the frozen branch has A_l pinned ~ AL_FLOOR.  We walk down
    from `guess` to a valid unfrozen point, then use the local slope of g to
    extrapolate to g=0.  Returns dict with mu_edge, N_edge (extrapolated),
    N_left, N_right (evaluated valid frozen point above edge if any).
    """
    scale = max(1.0, abs(guess))
    step = max(1e-4, 2e-3 * scale)
    # 1) get a valid unfrozen point below the edge with finite all_end > floor
    h = float(guess)
    p0 = None
    for k in range(120):
        rec = evaluate(eb, T, h)
        if (not rec['al']) and rec['valid'] and np.isfinite(rec['all_end']) and rec['all_end'] > AL_FLOOR:
            p0 = rec; break
        h -= step
        if k > 30: step *= 1.5
    if p0 is None:
        raise RuntimeError(f'find_al_edge_smooth: no valid unfrozen point below guess={guess}')
    # 2) choose a second valid unfrozen point further below with g>0
    g0 = p0['all_end'] - AL_FLOOR
    d = max(1e-5, 3e-4 * scale)
    p1 = None
    for _ in range(40):
        rec = evaluate(eb, T, p0['muf'] - d)
        if (not rec['al']) and rec['valid'] and np.isfinite(rec['all_end']) and rec['all_end'] > AL_FLOOR:
            g1 = rec['all_end'] - AL_FLOOR
            if g1 > g0 + 1e-9:
                p1 = rec; break
        d *= 0.5
    if p1 is None:
        raise RuntimeError('find_al_edge_smooth: no slope point')
    # root of chord g(mu)=0; possibly iterate once
    mu_edge = p0['muf'] + g0 * (p0['muf'] - p1['muf']) / (p0['all_end'] - p1['all_end'])
    N_edge = p0['N'] + (p1['N'] - p0['N']) * (mu_edge - p0['muf']) / (p1['muf'] - p0['muf'])
    # Newton refinement using local slope from p0,p1
    for it in range(maxit):
        g_at = None
        # evaluate at a point just below mu_edge to update the line
        dm = max(2e-5, 5e-5 * scale)
        rec = evaluate(eb, T, mu_edge - dm)
        if (not rec['al']) and rec['valid'] and np.isfinite(rec['all_end']) and rec['all_end'] > AL_FLOOR:
            slope = (p0['all_end'] - p1['all_end']) / (p0['muf'] - p1['muf'])  # dA/dmu <0
            gnew = rec['all_end'] - AL_FLOOR
            new_edge = rec['muf'] - gnew / slope
            Nnew = rec['N'] + (p0['N'] - p1['N']) / (p0['muf'] - p1['muf']) * (new_edge - rec['muf'])
            if abs(new_edge - mu_edge) < tol_g * 100:
                mu_edge, N_edge = new_edge, Nnew
                break
            p1 = p0; p0 = rec; mu_edge, N_edge = new_edge, Nnew
        else:
            # point is frozen or invalid: shrink probe distance
            # keep the extrapolated edge but refine using a nearer valid point
            dtry = dm
            ok = False
            for _ in range(20):
                dtry *= 0.5
                rr = evaluate(eb, T, mu_edge - dtry)
                if (not rr['al']) and rr['valid'] and np.isfinite(rr['all_end']) and rr['all_end'] > AL_FLOOR:
                    slope = (p0['all_end'] - p1['all_end']) / (p0['muf'] - p1['muf'])
                    gnew = rr['all_end'] - AL_FLOOR
                    new_edge = rr['muf'] - gnew / slope
                    Nnew = rr['N'] + (p0['N'] - p1['N']) / (p0['muf'] - p1['muf']) * (new_edge - rr['muf'])
                    p1 = p0; p0 = rr; mu_edge, N_edge = new_edge, Nnew
                    ok = True; break
            if not ok:
                break
    # 3) find a valid frozen point just above the edge for the right-limit check
    N_right = np.nan; mu_fr = np.nan; stB_fr = -99
    d = max(2e-5, 5e-5 * scale)
    for k in range(80):
        rec = evaluate(eb, T, mu_edge + d)
        if rec['al'] and rec['valid']:
            N_right = rec['N']; mu_fr = rec['muf']; stB_fr = rec['stB']; break
        d *= 1.25
    return dict(mu=mu_edge, N_left=N_edge, N_right=N_right, mu_frozen_first=mu_fr,
                stB_frozen_first=stB_fr, N_at_frozen_first=N_right)

# ---------------------------------------------------------------------------
def find_T_bec(x, Tlo, Thi, mu_guess, tol_T=2e-5, verbose=False):
    """Bisection/secant for T where N(mu_bec^+(T); x,T) = 1 (right limit)."""
    eb = eb_of(x)
    cache = {}
    def F(T, guess):
        if T not in cache:
            r = refine_bec(eb, T, guess)
            cache[T] = r
        return cache[T]
    f_lo = F(Tlo, mu_guess)['N_right'] - 1.0
    f_hi = F(Thi, mu_guess)['N_right'] - 1.0
    a, b = Tlo, Thi
    fa, fb = f_lo, f_hi
    for _ in range(80):
        if b - a < tol_T: break
        # secant with bisection safeguard
        m = 0.5 * (a + b)
        if fb != fa:
            ms = b - fb * (b - a) / (fb - fa)
            if a + 0.1*(b-a) < ms < b - 0.1*(b-a):
                m = ms
        fm = F(m, mu_guess)['N_right'] - 1.0
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    r = F(0.5*(a+b), mu_guess)
    return dict(T=0.5*(a+b), mu=r['mu'], N_right=r['N_right'], N_left=r['N_left'],
                bracket=(a,b), n_eval=len(cache))

def find_T_al(x, Tlo, Thi, mu_guess, tol_T=2e-5, verbose=False):
    """Bisection/secant for T where N(mu_Al^-(T); x,T) = 1 (left limit)."""
    eb = eb_of(x)
    cache = {}
    def F(T, guess):
        if T not in cache:
            r = find_al_edge_smooth(eb, T, guess)
            cache[T] = r
        return cache[T]
    f_lo = F(Tlo, mu_guess)['N_left'] - 1.0
    f_hi = F(Thi, mu_guess)['N_left'] - 1.0
    a, b = Tlo, Thi
    fa, fb = f_lo, f_hi
    for _ in range(80):
        if b - a < tol_T: break
        m = 0.5 * (a + b)
        if fb != fa:
            ms = b - fb * (b - a) / (fb - fa)
            if a + 0.1*(b-a) < ms < b - 0.1*(b-a):
                m = ms
        fm = F(m, mu_guess)['N_left'] - 1.0
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    r = F(0.5*(a+b), mu_guess)
    return dict(T=0.5*(a+b), mu=r['mu'], N_left=r['N_left'], N_right=r['N_right'],
                bracket=(a,b), n_eval=len(cache))

def find_al_edge(eb, T, guess, tol_mu=1e-4, mlo=None, mhi=None, step0=None, verbose=False):
    """Robust left edge of the A_l-frozen region.

    (1) boolean bisection on the alFrozen flag (invalid points count as False)
        down to tol_mu; (2) from the last False point walk DOWN in small steps
        to the nearest valid unfrozen point; (3) estimate the edge from the
        linear root of g(mu)=A_l_end(mu)-AL_FLOOR using two nearby valid
        unfrozen points; (4) extrapolate N to that edge; (5) find the first
        valid frozen point above the edge for N_right.
    """
    if mlo is None: mlo = -eb - 1.0
    if mhi is None: mhi = 10.0
    if step0 is None: step0 = max(2e-4, 0.005 * max(1.0, abs(guess)))
    lo, hi = _walk_bracket('al', eb, T, guess, step0, mlo, mhi)
    for _ in range(80):
        if hi['muf'] - lo['muf'] <= tol_mu: break
        mid = 0.5 * (lo['muf'] + hi['muf'])
        fm = evaluate(eb, T, mid)
        if fm['al']: hi = fm
        else: lo = fm
    # walk down from lo to nearest valid unfrozen point
    scale = max(1.0, abs(guess))
    d = max(5e-5, 1e-4 * scale)
    p0 = None
    h = lo['muf']
    for k in range(200):
        r = evaluate(eb, T, h)
        if (not r['al']) and r['valid'] and np.isfinite(r['all_end']) and r['all_end'] > AL_FLOOR:
            p0 = r; break
        h -= d
        if k > 20: d *= 1.3
    if p0 is None:
        raise RuntimeError(f'find_al_edge: no valid unfrozen point below lo={lo["muf"]}')
    # second valid point below, with larger g
    g0 = p0['all_end'] - AL_FLOOR
    d2 = max(2e-5, 3e-5 * scale)
    p1 = None
    for _ in range(60):
        r = evaluate(eb, T, p0['muf'] - d2)
        if (not r['al']) and r['valid'] and np.isfinite(r['all_end']) and r['all_end'] > AL_FLOOR:
            p1 = r; break
        d2 *= 0.5
    if p1 is None:
        mu_edge = p0['muf']; N_edge = p0['N']; slope = np.nan
    else:
        slope = (p0['all_end'] - p1['all_end']) / (p0['muf'] - p1['muf'])  # dA/dmu < 0
        mu_edge = p0['muf'] - g0 / slope
        N_edge = p0['N'] + (p1['N'] - p0['N']) * (mu_edge - p0['muf']) / (p1['muf'] - p0['muf'])
    # first valid frozen point above edge
    N_right = np.nan; mu_fr = np.nan; stB_fr = -99
    dd = max(5e-5, 1e-4 * scale)
    for _ in range(100):
        r = evaluate(eb, T, mu_edge + dd)
        if r['al'] and r['valid']:
            N_right = r['N']; mu_fr = r['muf']; stB_fr = r['stB']; break
        dd *= 1.2
    return dict(mu=mu_edge, N_left=N_edge, N_right=N_right, mu_frozen_first=mu_fr,
                stB_frozen_first=stB_fr, N_at_frozen_first=N_right,
                mu_lo_flag=lo['muf'], mu_hi_flag=hi['muf'], g0=g0, slope=slope,
                p0_mu=p0['muf'], p0_A=p0['all_end'], p0_N=p0['N'])

def _is_valid_unfrozen(r):
    return (r['valid'] and r['bec'] and (not r['al']) and np.isfinite(r['all_end'])
            and r['all_end'] > AL_FLOOR)

def find_al_edge2(eb, T, guess, verbose=False):
    """Improved left edge of A_l-frozen region.

    Find any valid unfrozen point (walking down from guess if necessary), then
    iterate: local slope of A_l_end gives predicted edge mu_pred; move to a
    valid unfrozen point closer to mu_pred; repeat.  Finally extrapolate N to
    the edge with the local slope of N.
    """
    scale = max(1.0, abs(guess))
    # --- get valid unfrozen point
    r = evaluate(eb, T, guess)
    if not _is_valid_unfrozen(r):
        step = max(1e-4, 5e-4 * scale)
        h = guess
        ok = False
        for k in range(200):
            h -= step
            r = evaluate(eb, T, h)
            if _is_valid_unfrozen(r):
                ok = True; break
            if k % 8 == 7: step *= 1.6
        if not ok:
            raise RuntimeError(f'find_al_edge2: no valid unfrozen point below guess={guess}')
    p = r
    mu_pred = np.nan; slope = np.nan; lo_flag = np.nan
    for it in range(12):
        mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
        # robust local slope using a point below
        h = max(1e-3, 2e-3 * max(1.0, abs(mu_p)))
        ph = None
        for _ in range(30):
            rr = evaluate(eb, T, mu_p - h)
            if _is_valid_unfrozen(rr):
                ph = rr; break
            h *= 0.5
        if ph is None or ph['muf'] == mu_p:
            # fall back to tiny h
            ph = evaluate(eb, T, mu_p - max(1e-5, 1e-4*scale))
        slope = (p['all_end'] - ph['all_end']) / (p['muf'] - ph['muf'])  # dA/dmu < 0 expected
        if not np.isfinite(slope) or slope >= 0:
            raise RuntimeError(f'find_al_edge2: bad slope {slope} at mu={mu_p}')
        mu_pred = mu_p - g / slope   # g>0, slope<0 -> mu_pred>mu_p
        dist = mu_pred - mu_p
        if verbose:
            print(f'   iter {it}: p.mu={mu_p:.6f} g={g:.3e} slope={slope:.3e} pred={mu_pred:.6f} dist={dist:.2e}',flush=True)
        if dist <= max(2e-5, 2e-5 * scale):
            break
        # try to move to a valid unfrozen point closer to the predicted edge
        fracs = [0.9, 0.75, 0.6, 0.45, 0.3, 0.2, 0.12, 0.06, 0.03]
        moved = None
        for fr in fracs:
            mt = mu_p + fr * dist
            rt = evaluate(eb, T, mt)
            if _is_valid_unfrozen(rt) and (rt['all_end'] - AL_FLOOR) > 0:
                moved = rt; break
        if moved is None:
            break
        if moved['muf'] - mu_p < 1e-7:
            break
        p = moved
    # final N extrapolation using local N slope
    mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
    h = max(1e-3, 2e-3 * max(1.0, abs(mu_p)))
    ph = None
    for _ in range(30):
        rr = evaluate(eb, T, mu_p - h)
        if _is_valid_unfrozen(rr):
            ph = rr; break
        h *= 0.5
    if ph is None:
        ph = evaluate(eb, T, mu_p - max(1e-5, 1e-4*scale))
    slope_N = (p['N'] - ph['N']) / (p['muf'] - ph['muf'])
    N_edge = p['N'] + slope_N * (mu_pred - mu_p)
    # first valid frozen point above edge (for diagnostics)
    N_right = np.nan; mu_fr = np.nan; stB_fr = -99
    dd = max(1e-4, 2e-4*scale)
    for _ in range(120):
        rr = evaluate(eb, T, mu_pred + dd)
        if rr['al'] and rr['valid']:
            N_right = rr['N']; mu_fr = rr['muf']; stB_fr = rr['stB']; break
        dd *= 1.2
    return dict(mu=float(mu_pred), N_left=float(N_edge), N_right=float(N_right),
                mu_frozen_first=float(mu_fr), stB_frozen_first=int(stB_fr),
                slope_A=float(slope), g_at_p=float(g), mu_p=float(mu_p), N_p=float(p['N']),
                p0_mu=float(mu_p), p0_N=float(p['N']), p0_A=float(p['all_end']))

def find_al_edge3(eb, T, guess, tol_flag=2e-4, verbose=False):
    """Left edge of the alFrozen region with a safe search strategy:
    1) flag bracket + bisection to get an upper bound near the boundary;
    2) binary search downward for the largest-mu valid unfrozen point
       (invalid holes and frozen points count as 'not unfrozen');
    3) local Newton/extrapolation iteration to the A_l=AL_FLOOR crossing.
    """
    mlo = -eb - 1.0; mhi = 10.0
    step0 = max(2e-4, 0.004 * max(1.0, abs(guess)))
    lo, hi = _walk_bracket('al', eb, T, guess, step0, mlo, mhi)
    for _ in range(80):
        if hi['muf'] - lo['muf'] <= tol_flag: break
        mid = 0.5 * (lo['muf'] + hi['muf'])
        fm = evaluate(eb, T, mid)
        if fm['al']: hi = fm
        else: lo = fm
    # find any valid unfrozen point below lo by walking down
    h = lo['muf']; step = max(1e-4, 3e-4*max(1.0, abs(guess)))
    p_low = None
    for k in range(150):
        rr = evaluate(eb, T, h)
        if _is_valid_unfrozen(rr):
            p_low = rr; break
        h -= step
        if k % 12 == 11: step *= 1.5
    if p_low is None:
        raise RuntimeError(f'find_al_edge3: no valid unfrozen point below {lo["muf"]}')
    # binary search for largest valid unfrozen mu between p_low and lo (flag False side)
    a = p_low['muf']; b = lo['muf']
    pbest = p_low
    for _ in range(60):
        if b - a <= max(5e-5, 1e-4*max(1.0, abs(guess))): break
        mid = 0.5 * (a + b)
        rm = evaluate(eb, T, mid)
        if _is_valid_unfrozen(rm):
            a = mid; pbest = rm
        else:
            b = mid
    p = pbest
    mu_pred = np.nan; slope = np.nan
    for it in range(15):
        mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
        h = max(1e-3, 1.5e-3 * max(1.0, abs(mu_p)))
        ph = None
        for _ in range(30):
            rr = evaluate(eb, T, mu_p - h)
            if _is_valid_unfrozen(rr):
                ph = rr; break
            h *= 0.5
        if ph is None:
            ph = evaluate(eb, T, mu_p - max(1e-5, 1e-4*max(1.0, abs(mu_p))))
        slope = (p['all_end'] - ph['all_end']) / (p['muf'] - ph['muf'])
        if not np.isfinite(slope) or slope >= 0:
            raise RuntimeError(f'find_al_edge3: bad slope {slope} at mu={mu_p}')
        mu_pred = mu_p - g / slope
        dist = mu_pred - mu_p
        if verbose:
            print(f'   it{it}: p={mu_p:.6f} g={g:.2e} slope={slope:.2e} pred={mu_pred:.6f} dist={dist:.2e}',flush=True)
        if dist <= max(2e-5, 2e-5*max(1.0, abs(mu_pred))):
            break
        # move to a valid unfrozen point closer to predicted edge (fraction of dist)
        moved = None
        for fr in (0.85, 0.65, 0.45, 0.3, 0.2, 0.12, 0.06, 0.03):
            mt = mu_p + fr * dist
            rt = evaluate(eb, T, mt)
            if _is_valid_unfrozen(rt):
                moved = rt; break
        if moved is None or moved['muf'] - mu_p < 1e-8:
            break
        p = moved
    mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
    h = max(1e-3, 1.5e-3 * max(1.0, abs(mu_p)))
    ph = None
    for _ in range(30):
        rr = evaluate(eb, T, mu_p - h)
        if _is_valid_unfrozen(rr):
            ph = rr; break
        h *= 0.5
    if ph is None:
        ph = evaluate(eb, T, mu_p - max(1e-5, 1e-4*max(1.0, abs(mu_p))))
    slope_N = (p['N'] - ph['N']) / (p['muf'] - ph['muf'])
    N_edge = p['N'] + slope_N * (mu_pred - mu_p)
    N_right = np.nan; mu_fr = np.nan; stB_fr = -99
    dd = max(1e-4, 2e-4*max(1.0, abs(mu_pred)))
    for _ in range(150):
        rr = evaluate(eb, T, mu_pred + dd)
        if rr['al'] and rr['valid']:
            N_right = rr['N']; mu_fr = rr['muf']; stB_fr = rr['stB']; break
        dd *= 1.2
    return dict(mu=float(mu_pred), N_left=float(N_edge), N_right=float(N_right),
                mu_frozen_first=float(mu_fr), stB_frozen_first=int(stB_fr),
                slope_A=float(slope), g_at_p=float(g), mu_p=float(mu_p), N_p=float(p['N']),
                p0_mu=float(mu_p), p0_N=float(p['N']), p0_A=float(p['all_end']))

def find_al_edge4(eb, T, guess, tol_flag=2e-4, verbose=False):
    """Robust left edge with seed point + flag upper bound + binary search +
    local Newton refinement (replaces earlier variants)."""
    def valid_unf(r): return _is_valid_unfrozen(r)
    scale = max(1.0, abs(guess))
    r0 = evaluate(eb, T, guess)
    seed = r0 if valid_unf(r0) else None
    if seed is None:
        h = guess; step = max(1e-4, 5e-4*scale); cap = max(1e-3, 2e-3*scale)
        if not r0['bec']:
            # below the becShift switch: locate the switch and start just above it
            rb = refine_bec2(eb, T, guess)
            h = rb['hi']
            step = max(1e-5, 1e-4*scale)
            for k in range(120):
                rr = evaluate(eb, T, h)
                if valid_unf(rr):
                    seed = rr; break
                h += step
        else:
            for k in range(400):
                h -= step
                rr = evaluate(eb, T, h)
                if valid_unf(rr):
                    seed = rr; break
                step = min(step*1.25, cap)
        if seed is None:
            raise RuntimeError(f'find_al_edge4: no valid unfrozen seed near guess={guess}')
    # upper bound from flag bracket
    step0 = max(2e-4, 0.004 * scale)
    lo, hi = _walk_bracket('al', eb, T, seed['muf'] if not seed['al'] else guess, step0, -eb-1.0, 10.0)
    # lo is flag-False point (might be invalid); bracket bisection for a tight upper bound
    for _ in range(80):
        if hi['muf'] - lo['muf'] <= tol_flag: break
        mid = 0.5*(lo['muf']+hi['muf'])
        fm = evaluate(eb, T, mid)
        if fm['al']: hi = fm
        else: lo = fm
    # binary search largest valid-unfrozen mu in [seed.mu, lo.muf]
    a = seed['muf']; b = max(lo['muf'], a + 1e-6); pbest = seed
    for _ in range(50):
        if b - a <= max(3e-5, 5e-5*scale): break
        mid = 0.5*(a+b)
        rm = evaluate(eb, T, mid)
        if valid_unf(rm):
            a = mid; pbest = rm
        else:
            b = mid
    p = pbest
    mu_pred = np.nan; slope = np.nan
    for it in range(15):
        mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
        h = max(1e-3, 1.5e-3*max(1.0,abs(mu_p)))
        ph = None
        for _ in range(30):
            rr = evaluate(eb, T, mu_p - h)
            if valid_unf(rr): ph = rr; break
            h *= 0.5
        if ph is None:
            ph = evaluate(eb, T, mu_p - max(1e-5, 1e-4*scale))
        slope = (p['all_end'] - ph['all_end'])/(p['muf'] - ph['muf'])
        if not np.isfinite(slope) or slope >= 0:
            raise RuntimeError(f'find_al_edge4: bad slope {slope} at mu={mu_p}')
        mu_pred = mu_p - g/slope
        dist = mu_pred - mu_p
        if verbose: print(f'   it{it}: p={mu_p:.6f} g={g:.2e} slope={slope:.2e} pred={mu_pred:.6f} dist={dist:.2e}',flush=True)
        if dist <= max(2e-5, 2e-5*max(1.0,abs(mu_pred))): break
        moved = None
        for fr in (0.85,0.65,0.45,0.3,0.2,0.12,0.06,0.03):
            mt = mu_p + fr*dist
            rt = evaluate(eb, T, mt)
            if valid_unf(rt): moved = rt; break
        if moved is None or moved['muf'] - mu_p < 1e-8: break
        p = moved
    mu_p = p['muf']; g = p['all_end'] - AL_FLOOR
    h = max(1e-3, 1.5e-3*max(1.0,abs(mu_p)))
    ph = None
    for _ in range(30):
        rr = evaluate(eb, T, mu_p - h)
        if valid_unf(rr): ph = rr; break
        h *= 0.5
    if ph is None: ph = evaluate(eb, T, mu_p - max(1e-5,1e-4*scale))
    slope_N = (p['N'] - ph['N'])/(p['muf'] - ph['muf'])
    N_edge = p['N'] + slope_N*(mu_pred - mu_p)
    N_right = np.nan; mu_fr = np.nan; stB_fr = -99
    dd = max(1e-4, 2e-4*max(1.0,abs(mu_pred)))
    for _ in range(150):
        rr = evaluate(eb, T, mu_pred + dd)
        if rr['al'] and rr['valid']:
            N_right = rr['N']; mu_fr = rr['muf']; stB_fr = rr['stB']; break
        dd *= 1.2
    return dict(mu=float(mu_pred), N_left=float(N_edge), N_right=float(N_right),
                mu_frozen_first=float(mu_fr), stB_frozen_first=int(stB_fr),
                slope_A=float(slope), g_at_p=float(g), mu_p=float(mu_p), N_p=float(p['N']),
                p0_mu=float(mu_p), p0_N=float(p['N']), p0_A=float(p['all_end']))

def _bec_robust(eb, T, muf):
    """becShift flag that rejects isolated flicker True points: if bec True at
    muf, require True also at muf+eps and muf+3eps."""
    eps = max(2e-6, 2e-5 * max(1.0, abs(muf)))
    r = evaluate(eb, T, muf)
    if not r['bec']:
        return False, r
    for dd in (eps, 3*eps):
        rr = evaluate(eb, T, muf + dd)
        if not rr['bec']:
            return False, r
    return True, r

def refine_bec2(eb, T, guess, tol=2e-5, mlo=None, mhi=None, step0=None, maxit=100):
    """Locate the outer becShift switch (False -> stable True) in mu, with
    flicker-rejecting predicate.  Right limit is evaluated at the first
    stable-True point above the boundary."""
    if mlo is None: mlo = -eb - 1.0
    if mhi is None: mhi = 10.0
    if step0 is None: step0 = max(2e-4, 0.005 * max(1.0, abs(guess)))
    r0 = evaluate(eb, T, guess)
    b0 = r0['bec']
    if b0:
        ok, r0 = _bec_robust(eb, T, guess); b0 = ok
    if b0:
        hi, fhi = guess, r0
        step = step0; h = guess
        found_lo = False
        for _ in range(120):
            h = max(mlo, h - step)
            ok, rr = _bec_robust(eb, T, h)
            if not ok:
                lo, flo = h, rr; found_lo = True; break
            hi, fhi = h, rr
            if h <= mlo: break
            step *= 1.5
        if not found_lo:
            raise RuntimeError(f'refine_bec2: no stable False below guess={guess}')
    else:
        lo, flo = guess, r0
        step = step0; h = guess
        found_hi = False
        for _ in range(120):
            h = min(mhi, h + step)
            ok, rr = _bec_robust(eb, T, h)
            if ok:
                hi, fhi = h, rr; found_hi = True; break
            lo, flo = h, rr
            if h >= mhi: break
            step *= 1.5
        if not found_hi:
            raise RuntimeError(f'refine_bec2: no stable True above guess={guess}')
    # bisection
    for _ in range(maxit):
        if hi - lo <= tol: break
        mid = 0.5 * (lo + hi)
        ok, rm = _bec_robust(eb, T, mid)
        if ok: hi, fhi = mid, rm
        else: lo, flo = mid, rm
    # right-limit N: evaluate just above hi on the stable branch (hi already robust-True)
    # find valid values on both sides
    rl, rr = flo['N'], fhi['N']
    return dict(mu=0.5*(lo+hi), lo=lo, hi=hi, N_left=rl, N_right=rr,
                valid_left=flo['valid'], valid_right=fhi['valid'],
                bec_left=flo['bec'], bec_right=fhi['bec'],
                stT_left=flo['stT'], stB_left=flo['stB'],
                stT_right=fhi['stT'], stB_right=fhi['stB'])
