"""Root-finding helpers for chemical potential bisection."""

from __future__ import annotations

import scipy.optimize as optm


def bisect_with_guess(
    func,
    lo: float,
    hi: float,
    xtol: float,
    mu_guess: float | None = None,
    on_bracket_fail=None,
) -> float:
    """Bisect on [lo, hi], optionally narrowing the bracket around mu_guess."""
    lo_eval = func(lo)
    hi_eval = func(hi)

    if mu_guess is not None:
        mu_guess = min(max(float(mu_guess), lo), hi)
        mid_eval = func(mu_guess)
        if abs(mid_eval) <= xtol:
            return mu_guess
        if lo_eval * mid_eval <= 0.0:
            hi = mu_guess
            hi_eval = mid_eval
        elif mid_eval * hi_eval <= 0.0:
            lo = mu_guess
            lo_eval = mid_eval

    if lo_eval * hi_eval > 0.0:
        if on_bracket_fail is not None:
            on_bracket_fail(lo, hi, lo_eval, hi_eval)
        raise ValueError("Bisection bracket does not straddle a root")

    return optm.root_scalar(func, method="bisect", bracket=[lo, hi], xtol=xtol).root


# ---------------------------------------------------------------------------
# Density-constraint root finder (warm start, NaN-safe, compressibility check)
# ---------------------------------------------------------------------------
import numpy as np

_NAN_ERR = ValueError("non-finite residual")


def _safe(func, m):
    """Evaluate func, turning every failure into NaN."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            v = float(func(m))
        except Exception:                                   # noqa: BLE001
            return float("nan")
    return v if np.isfinite(v) else float("nan")


def refine(func, a, fa, b, fb, xtol=1e-6):
    """brentq when the bracket is clean, NaN-aware bisection otherwise."""
    try:
        return float(optm.brentq(lambda x: _safe(func, x), a, b, xtol=xtol)), 0
    except Exception:                                       # noqa: BLE001
        lo, hi, flo, fhi = min(a, b), max(a, b), fa, fb
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            fm = _safe(func, mid)
            if not np.isfinite(fm):
                lo = mid
                continue
            if abs(fm) < xtol or abs(hi - lo) < xtol:
                return mid, 0
            if flo * fm <= 0.0:
                hi, fhi = mid, fm
            else:
                lo, flo = mid, fm
        return 0.5 * (lo + hi), 0


def compressibility(func, m, dmu):
    """d(dev)/dmu at m; dev = sqrt(N/n)-1 so its sign is that of dN/dmu."""
    fp, fm = _safe(func, m + dmu), _safe(func, m - dmu)
    if not (np.isfinite(fp) and np.isfinite(fm)):
        return float("nan")
    return (fp - fm) / (2.0 * dmu)


def solve_local(func, hint, lo, hi, span):
    """Bracket of half width span around hint, widened 4x, then a bounded walk.

    Returns (mu, path, holes) with path 0 = bracket, 2 = nothing found.
    """
    if hint is None or not np.isfinite(hint):
        hint = 0.5 * (lo + hi)
    h = float(min(max(hint, lo), hi))
    fh = _safe(func, h)
    if np.isfinite(fh) and abs(fh) < 1e-6:
        return h, 0, 0
    if span is None or not np.isfinite(span) or span <= 0.0:
        span = 0.25 * (hi - lo)
    for s in (span, 4.0 * span, 16.0 * span, 64.0 * span):
        a_, b_ = max(lo, h - s), min(hi, h + s)
        if b_ <= a_:
            break
        fa, fb = _safe(func, a_), _safe(func, b_)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0.0:
            m, holes = refine(func, a_, fa, b_, fb, 1e-6)
            return m, 0, holes
    # bounded geometric walk outward before giving up
    a_, fa = h, fh
    step = span
    for _ in range(12):
        b_ = min(hi, a_ + step)
        if b_ <= a_:
            break
        fb = _safe(func, b_)
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0.0:
            m, holes = refine(func, a_, fa, b_, fb, 1e-6)
            return m, 0, holes
        a_, fa = b_, fb
        step *= 1.8
    return float("nan"), 2, 0


def advance_to_stable(func, m0, lo, hi, dmu, step0=None):
    """From an unstable-branch root, walk mu upward to the next root.

    A non-monotone N(mu) can give a root with dN/dmu < 0; raising mu moves off
    that branch and the next sign change is the stable root.  NaN if none.
    """
    m = float(m0)
    step = step0 if step0 else 0.02 * (hi - lo)
    for _ in range(80):
        k = compressibility(func, m, dmu)
        if np.isfinite(k) and k > 0.0:
            return m
        a, fa = m, _safe(func, m)
        moved = False
        while a < hi:
            b = min(hi, a + step)
            fb = _safe(func, b)
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0.0:
                m, _ = refine(func, a, fa, b, fb, 1e-6)
                moved = True
                break
            a, fa = b, fb
            step *= 1.5
        if not moved:
            return float("nan")
    return float("nan")


def scan_positive(func, lo, hi, dmu, n=13):
    """All sign changes on a coarse grid; the first root with dN/dmu > 0."""
    mus = np.linspace(lo, hi, n)
    vals = np.array([_safe(func, m) for m in mus])
    for i in range(n - 1):
        if not (np.isfinite(vals[i]) and np.isfinite(vals[i + 1])):
            continue
        if vals[i] * vals[i + 1] > 0.0:
            continue
        m, _ = refine(func, mus[i], vals[i], mus[i + 1], vals[i + 1], 1e-6)
        if np.isfinite(m) and compressibility(func, m, dmu) > 0.0:
            return m
    return float("nan")


def find_mu(func, lo, hi, hint=None, span=None, xtol=1e-6, dev_tol=5e-2,
            require_positive=True, scan=True, n_scan=13):
    """Sweep-grade root finder for the density constraint.

    Order: local bracket around the hint -> (if the compressibility is wrong)
    upward walk to the next stable root -> uniform scan.  Returns
    (mu, dev, path); path 0 local, 1 walk/scan, 2 = no acceptable root (NaN).
    """
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return float("nan"), float("nan"), 2
    dmu = max(1e-4 * (hi - lo), 1e-6)

    def good(mu):
        if not np.isfinite(mu):
            return False
        dev = _safe(func, mu)
        if not (np.isfinite(dev) and abs(dev) < dev_tol):
            return False
        if require_positive:
            k = compressibility(func, mu, dmu)
            if not (np.isfinite(k) and k > 0.0):
                return False
        return True

    m, path, _ = solve_local(func, hint, lo, hi, span)
    if not good(m) and scan:
        if np.isfinite(m):
            cand = advance_to_stable(func, m, lo, hi, dmu)
            m2 = cand if good(cand) else float("nan")
        else:
            m2 = float("nan")
        if not np.isfinite(m2):
            m2 = scan_positive(func, lo, hi, dmu, n=n_scan)
        m, path = m2, 1
    if not good(m):
        return float("nan"), float("nan"), 2
    return float(m), _safe(func, m), path
