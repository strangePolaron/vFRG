#!/usr/bin/python3
"""Phase-diagram figures Fig. 2 (BEC) and Fig. 3 (BCS, Zm off / Zm on) from the
100 x 100 grids written by sweep_grid.py, in the layout requested on 2026-12-03.

Layout (canvas 1050 x 984 pt: the submitted Fig. 2/Fig. 3 geometry was 1003 x 984 pt;
the extra 47 pt holds the rotated colourbar label):
  * (a), (b): same width and height (345 x 339 pt), top row reaching down to just
    above the "(c)" tag; the height leaves room for the legend. (b)'s right edge is
    aligned with the colourbar's right edge (920 pt); the 95 pt gap between (a) and
    (b) keeps (b)'s y tick labels clear of (a)'s right edge.
  * (c): A_{l,k} map below, drawn with imshow(nearest) so the rasterised PDF has no
    hairline seams between cells. NaN (no density root) is light grey.
  * Colourbar at the right of (c) carrying the label A_{l,k} = rho_s / rho_{0,k},
    rotated like a y label; no title above (c).
  * Tags "(a) +", "(b) ×", "(c)" sit just above their frames; the symbols are bold
    (the × via a 2.2 pt path stroke, TNR Bold has no bold ×).
  * + / × markers on (c) at a fixed fraction of the T axis on either side of the
    transition, at the x of the flow panels. BCS: (a)+ superfluid (below Tc),
    (b)× normal (above Tc). BEC: (a)+ normal (above Tc), (b)× superfluid (below
    Tc) -- the side assignment of the previous figures is kept.

Usage
    make_phase_figs.py <grid.npz> <fig2|fig3off|fig3on|fig4off|fig4on> [--frac 0.05] [--out DIR]
                       [--xmark -0.2306] [--no-flows] [--ntot <ntot grid>] [--cw 1088]

Fig. 4 (fig4off / fig4on): (a) mu_F/eps_B over (log k_F a_F, T/E_F) inside the superfluid
phase of the 100x100 BCS grid, 0 elsewhere, clipped colour scale [-0.5, 0.5] with the
author's tick labels "-0.5 / 0 or nonSF / >=0.5"; (b) n_tot/(m eps_B) over (mu_F/eps_B,
T/eps_B) at eps_B = E_F (log k_F a_F = +0.116), as in the previous Fig. 4, from sweep_ntot.py. Titles of the previous figure are the colourbar
labels; panels the size of (c) in Figs. 2/3, colourbars aligned.
Records Tc, the + / × temperatures, and for the BCS flows the Thouless matching
scale k_c^2/(2 m_F) and chemical potential in <out>/<name>_points.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)


import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", _os.path.join(_bootstrap.ROOT, ".mplcache"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams  # noqa: E402

HERE = _bootstrap.DATA
PROJECT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PROJECT)
sys.path.insert(0, HERE)

import BCSna as bcs  # noqa: E402
import BECna as bec  # noqa: E402
import sweep_grid as S  # noqa: E402

C_EB = 2.0 * (np.log(2.0) - np.euler_gamma)   # x = log(k a)  <->  eps_B = exp(C_EB - 2 x)

# ---------------------------------------------------------------- geometry (pt)
S_ = 4.37
FONT = 36.0
LABEL_PT = 35.0
LW = 2.0
CW, CH = 1050.0, 984.0          # canvas (pt): 1003 of the submitted figures + room for the colourbar label
W, H = CW / 72.0, CH / 72.0
VMAX_BCS = 1.25                 # A_l reaches 1.23 on the 4fada0a grids
XA0, XA1 = 135.0, 480.0          # (a)
XB0, XB1 = 575.0, 920.0          # (b): right edge == colourbar right edge
YAB0, YAB1 = 552.0, 891.0        # top row: 339 pt tall; x-label ink ends at ~468 pt, 15 pt above the (c) frame
XC0, XC1, YC0, YC1 = 135.0, 893.0, 106.0, 452.0   # (c)
CB0, CB1 = 902.0, 920.0          # colourbar
TAG_DY = 9.0                     # pt above the frame for the tags
THIN_GAP = 5.0                   # pt between ")" and the symbol

rcParams.update({
    "font.family": "Times New Roman",
    "font.size": FONT,
    "mathtext.fontset": "cm",
    "axes.linewidth": LW,
    "xtick.major.width": LW, "ytick.major.width": LW,
    "xtick.major.size": 2.0 * S_, "ytick.major.size": 2.0 * S_,
    "xtick.labelsize": FONT, "ytick.labelsize": FONT,
    "axes.labelsize": FONT, "axes.titlesize": FONT, "legend.fontsize": FONT,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def frame():
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([XA0 / CW, YAB0 / CH, (XA1 - XA0) / CW, (YAB1 - YAB0) / CH])
    axb = fig.add_axes([XB0 / CW, YAB0 / CH, (XB1 - XB0) / CW, (YAB1 - YAB0) / CH])
    axc = fig.add_axes([XC0 / CW, YC0 / CH, (XC1 - XC0) / CW, (YC1 - YC0) / CH])
    cax = fig.add_axes([CB0 / CW, YC0 / CH, (CB1 - CB0) / CW, (YC1 - YC0) / CH])
    return fig, axa, axb, axc, cax


def tag(fig, ax, head, sym=None):
    """Bold '(a)' with an optional bold '+' / '×' after a thin gap, just above
    the frame's top-left corner; both on one text baseline."""
    r = fig.canvas.get_renderer()
    kw = dict(xy=(0.0, 1.0), xycoords="axes fraction", textcoords="offset points",
              fontsize=LABEL_PT, fontweight="bold", ha="left", va="baseline",
              annotation_clip=False)
    t = ax.annotate(head, xytext=(0.0, TAG_DY), **kw)
    if sym is None:
        return t
    w_pt = t.get_window_extent(r).width * 72.0 / fig.dpi
    s = ax.annotate(sym, xytext=(w_pt + THIN_GAP, TAG_DY), **kw)
    if sym == "\u00d7":
        s.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black")])
    return s


def style(ax):
    ax.tick_params(pad=6.5)
    for sp in ax.spines.values():
        sp.set_linewidth(LW)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, name)
    fig.savefig(base + ".pdf", dpi=600)
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    print("wrote", base + ".pdf/.png", flush=True)


# ---------------------------------------------------------------- flows
def draw_bcs_flow(ax, T, zm, mu_hint, legend=True):
    x = -0.5 * np.log(2.0) - np.euler_gamma + np.log(2.0)
    eb, beta = 2.0, 2.0 / T
    lo, hi = -0.5 * eb + 1e-7, 10.0 * S.BCS_NT * np.pi / S.BCS_MF
    f = lambda m: S.eval_bcs(eb, beta, m, zm)[0]  # noqa: E731
    mu, path, _ = S.solve_mu(f, mu_hint, lo, hi)
    if not np.isfinite(mu):
        raise RuntimeError(f"no density root at T={T:.5f} zm={zm}")
    act = bcs.BCSAction(eb, beta, mu, S.BCS_CUT, S.BCS_MF, zmSwitch=zm)
    tk, yk = act.solThr.t, act.solThr.y
    tb, yb = act.solBEC.t, act.solBEC.y
    kt, kb = list(act.solThrKeys), list(act.ydata.keysUpd)
    eb0 = yk[kt.index("eb"), 0]
    series = [
        (tb, 2.0 * np.pi * yb[kb.index("rho")], r"$\rho_{0,k}/n_{\rm tot}$"),
        (tb, yb[kb.index("avv")], r"$A_{v,k}$"),
        (tb, yb[kb.index("all")], r"$A_{l,k}$"),
        (tb, yb[kb.index("g1")], r"$y_k$"),
        (tk, yk[kt.index("eb")] / eb0, r"$\epsilon_B/\epsilon_B(k{=}\Lambda)$"),
    ]
    for i, (xx, v, lab) in enumerate(series):
        ax.plot(xx, v, lw=0.9 * S_, color=f"C{i}", label=lab)
    ax.set_xlabel(r"$\log(\Lambda/k)$")
    style(ax)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper left", frameon=False,
                  handlelength=1.2, handletextpad=0.4, labelspacing=0.15,
                  borderpad=0.05, fontsize=FONT)
    lc = float(act.solThr.t[-1])
    kc = S.BCS_CUT * np.exp(-lc)
    info = dict(T=T, beta=beta, mu=float(mu), becShift=int(act.becShift),
                rho_s=float(act.FinalRhoSF()), lc=lc, kc=float(kc),
                kc2_over_2m=float(kc**2 / (2.0 * S.BCS_MF)),
                kc2_over_2m_over_EF=float(kc**2 / (2.0 * S.BCS_MF) / 0.5),
                mu_over_EF=float(2.0 * mu), BECstatus=int(act.solBEC.status) if act.becShift else None,
                thr_nfev=int(getattr(act.solThr, "nfev", -1)),
                bec_nfev=int(getattr(act.solBEC, "nfev", -1)) if act.becShift else None)
    return info, mu


def draw_bec_flow(ax, T, legend=True, yticks=None):
    eb = 10000.0
    mu = bec.findMu(S.BEC_NT, eb, 1.0 / T, S.BEC_M)
    act = bec.BECAction(eb, 1.0 / T, mu, S.BEC_M)
    t, y = act.sol.t, act.sol.y
    k = list(act.ydata.keysUpd)
    g0 = y[k.index("g"), 0]
    series = [
        (t, y[k.index("g")] / g0, r"$g/g(k=\Lambda)$"),
        (t, 4.0 * np.pi * y[k.index("rho")], r"$\rho_{0,k}/n$"),
        (t, y[k.index("avv")], r"$A_{v,k}$"),
        (t, y[k.index("all")], r"$A_{l,k}$"),
        (t, y[k.index("g1")], r"$y_k$"),
    ]
    for i, (xx, v, lab) in enumerate(series):
        ax.plot(xx, v, lw=0.9 * S_, color=f"C{i}", label=lab)
    ax.set_xlabel(r"$\log(\Lambda/k)$")
    if yticks is not None:
        ax.set_yticks(yticks)
    style(ax)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper left", frameon=False,
                  handlelength=1.2, handletextpad=0.4, labelspacing=0.15,
                  borderpad=0.05, fontsize=FONT)
    return dict(T=T, mu=float(mu), rho_s=float(act.FinalRhoSF()))


# ---------------------------------------------------------------- transition
def bcs_superfluid(T, zm, mu_hint, xtol=1e-6):
    """(rho_s > 0, mu) at x = xmark; mu continued from mu_hint."""
    eb, beta = 2.0, 2.0 / T
    lo, hi = -0.5 * eb + 1e-7, 10.0 * S.BCS_NT * np.pi / S.BCS_MF
    f = lambda m: S.eval_bcs(eb, beta, m, zm)[0]  # noqa: E731
    mu, _, _ = S.solve_mu(f, mu_hint, lo, hi, xtol=xtol)
    if not np.isfinite(mu):
        return None, mu_hint
    a = bcs.BCSAction(eb, beta, mu, S.BCS_CUT, S.BCS_MF, zmSwitch=zm)
    return bool(a.becShift and a.FinalRhoSF() > 1e-6), mu


def bec_superfluid(T, _=None, __=None):
    mu = bec.findMu(S.BEC_NT, 10000.0, 1.0 / T, S.BEC_M)
    return bool(bec.BECAction(10000.0, 1.0 / T, mu, S.BEC_M).FinalRhoSF() > 1e-6), mu


def find_tc(sf, tlo, thi, hint=None, hint_fn=None, tol=1e-5):
    """Bisect the superfluid -> normal boundary in T (superfluid below).
    hint_fn(T) gives a fresh mu guess from the grid at every step."""
    a, hint = sf(tlo, hint)
    b, hint2 = sf(thi, hint_fn(thi) if hint_fn else hint)
    if not a or b:
        raise RuntimeError(f"bracket fails: superfluid at Tlo={tlo}: {a}, at Thi={thi}: {b}")
    for _ in range(30):
        mid = 0.5 * (tlo + thi)
        m, hint = sf(mid, hint_fn(mid) if hint_fn else hint)
        if m:
            tlo = mid
        else:
            thi = mid
        if thi - tlo < tol:
            break
    return 0.5 * (tlo + thi), hint


def grid_tc(x, t, al, xmark, thresh=1e-3):
    """Boundary Tc at the xmark column read from the stored grid stiffness.

    The figure plots the grid's rho, so the markers must be consistent with that
    same data. Re-solving a fresh flow (bec_superfluid) is unreliable here: the
    normal-phase flow leaves a tiny residual stiffness (~2e-4) that exceeds the
    1e-6 superfluid threshold, so find_tc cannot bracket. Read the superfluid ->
    normal crossing directly from the grid column instead.
    """
    i = int(np.argmin(np.abs(x - xmark)))
    col = al[:, i]                      # grid rho is (T, x)
    sf = col > thresh
    if not sf[0]:
        raise RuntimeError(f"grid column x={x[i]:+.3f} already normal at lowest T")
    nm = np.where(~sf)[0]
    if len(nm) == 0:
        raise RuntimeError(f"grid column x={x[i]:+.3f} superfluid at all T; extend the T range")
    j = int(nm[0])                      # first normal T (grid is superfluid below)
    t0, t1 = float(t[j - 1]), float(t[j])
    r0, r1 = float(col[j - 1]), float(col[j])
    if r0 == r1:
        return 0.5 * (t0 + t1)
    return t0 + (t1 - t0) * (r0 - thresh) / (r0 - r1)


# ---------------------------------------------------------------- maps
def draw_map(fig, ax, cax, x, t, al, vmin, vmax, xlabel, ylabel, yticks, xticks,
             cblabel=r"$A_{l,k}=\rho_s/\rho_{0,k}$"):
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    dx, dt = x[1] - x[0], t[1] - t[0]
    ext = [x[0] - dx / 2, x[-1] + dx / 2, t[0] - dt / 2, t[-1] + dt / 2]
    c = ax.imshow(al, origin="lower", extent=ext, interpolation="nearest",
                  cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", rasterized=True)
    ax.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
    ax.set_ylim(max(0.0, t[0] - dt / 2), t[-1] + dt / 2)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style(ax)
    cb = fig.colorbar(c, cax=cax)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=2.0 * S_, pad=6.5, labelsize=FONT)
    ticks = [0.25 * k for k in range(int(np.floor(vmax / 0.25 + 1e-9)) + 1)]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{v:.2f}" for v in ticks])
    cb.set_label(cblabel, fontsize=FONT, labelpad=7.0)
    return c


def markers(ax, xm, T_plus, T_cross):
    ax.plot([xm], [T_plus], "w+", ms=3.5 * S_, mew=1.4 * LW, zorder=5)
    ax.plot([xm], [T_cross], "kx", ms=3.0 * S_, mew=1.4 * LW, zorder=5)


# ---------------------------------------------------------------- figures
def fig3(grid_npz, zm, frac, out, name, xmark, flows=True):
    g = np.load(grid_npz)
    x, t = g["x"], g["t"]
    k = 1 if zm else 0
    al = g["rho"][k].copy()
    tlo, thi = float(t[0]), float(t[-1])
    # transition at xmark, mu continued from the nearest grid point
    i0 = int(np.argmin(np.abs(x - xmark)))
    col = g["mu"][k][:, i0]
    ok = np.isfinite(col)
    hint_fn = (lambda T: float(np.interp(T, t[ok], col[ok]))) if ok.sum() >= 2 else None
    tc, hint = find_tc(lambda T, h: bcs_superfluid(T, zm, h, xtol=1e-5), tlo, thi,
                       hint_fn(tlo) if hint_fn else None, hint_fn)
    hint = hint_fn(tc) if hint_fn else hint
    d = frac * (thi - tlo)
    T_a, T_b = tc + d, tc - d          # (a)+ normal (above Tc), (b)× superfluid (below Tc)
    print(f"[{name}] Tc({xmark:+.4f}) = {tc:.5f}   T_a(+) = {T_a:.5f}   T_b(×) = {T_b:.5f}   d = {d:.5f}", flush=True)

    fig, axa, axb, axc, cax = frame()
    # Thouless matching scale and mu at the lowest grid temperature (nearest column to xmark)
    jl = int(np.argmin(np.abs(t - t[0])))
    lc_lo, mu_lo = float(g["lc"][k][jl, i0]), float(g["mu"][k][jl, i0])
    kc_lo = S.BCS_CUT * np.exp(-lc_lo) if np.isfinite(lc_lo) else float("nan")
    pts = dict(xmark=xmark, Tc=tc, d=d, T_a=T_a, T_b=T_b, frac=frac, zm=bool(zm), tgrid=[tlo, thi],
               grid_lowest_T=dict(T=tlo, x=float(x[i0]), lc=lc_lo, kc=kc_lo,
                                  kc2_over_2m=kc_lo**2 / 2.0, kc2_over_2m_over_EF=kc_lo**2,
                                  mu=mu_lo, mu_over_EF=2.0 * mu_lo, rho_s=float(g["rho"][k][jl, i0])))
    print(f"[{name}] lowest grid T={tlo:.1e} (x={x[i0]:+.3f}): lc={lc_lo:.4f} kc={kc_lo:.4f} "
          f"kc^2/2m={kc_lo**2 / 2.0:.5f} (/EF {kc_lo**2:.5f}) mu={mu_lo:+.5f} (/EF {2.0 * mu_lo:+.5f})", flush=True)
    if flows:
        inf_b, m_b = draw_bcs_flow(axb, T_b, zm, hint, legend=False)   # superfluid, ×
        inf_a, m_a = draw_bcs_flow(axa, T_a, zm, m_b, legend=True)    # normal, +, legend
        pts["a"], pts["b"] = inf_a, inf_b
        print(f"[{name}] (a)+ T={T_a:.5f} NORMAL: rho_s={inf_a['rho_s']:.4f} bec={inf_a['becShift']} "
              f"lc={inf_a['lc']:.4f} mu={inf_a['mu']:+.5f} (/EF {inf_a['mu_over_EF']:+.5f})", flush=True)
        print(f"[{name}] (b)× T={T_b:.5f} SUPERFLUID: rho_s={inf_b['rho_s']:.4f} bec={inf_b['becShift']} "
              f"lc={inf_b['lc']:.4f} kc={inf_b['kc']:.4f} kc^2/2m={inf_b['kc2_over_2m']:.5f} "
              f"(/EF {inf_b['kc2_over_2m_over_EF']:.5f}) mu={inf_b['mu']:+.5f} (/EF {inf_b['mu_over_EF']:+.5f})", flush=True)
        tag(fig, axa, "(a)", "+")
        tag(fig, axb, "(b)", "\u00d7")
    draw_map(fig, axc, cax, x, t, al, 0.0, VMAX_BCS, r"$\log(k_{F,n} a_F)$", r"$T/E_F$",
             [0.0, 0.02, 0.04, 0.06], [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    markers(axc, xmark, T_a, T_b)
    tag(fig, axc, "(c)")
    save(fig, out, name)
    with open(os.path.join(out, name + "_points.json"), "w") as fh:
        json.dump(pts, fh, indent=1)


def fig2(grid_npz, frac, out, name, xmark, flows=True):
    g = np.load(grid_npz)
    x, t = g["x"], g["t"]
    al = g["rho"].copy()
    tlo, thi = float(t[0]), float(t[-1])
    tc = grid_tc(x, t, al, xmark)
    d = frac * (thi - tlo)
    T_a, T_b = tc + d, tc - d          # (a)+ normal, (b)× superfluid
    print(f"[{name}] Tc({xmark:+.4f}) = {tc:.5f}   T_a(+) = {T_a:.5f}   T_b(×) = {T_b:.5f}   d = {d:.5f}", flush=True)

    fig, axa, axb, axc, cax = frame()
    pts = dict(xmark=xmark, Tc=tc, d=d, T_a=T_a, T_b=T_b, frac=frac, tgrid=[tlo, thi])
    if flows:
        pts["a"] = draw_bec_flow(axa, T_a, legend=True, yticks=[0.0, 2.0, 4.0, 6.0])
        pts["b"] = draw_bec_flow(axb, T_b, legend=False)
        print(f"[{name}] (a)+ T={T_a:.5f}: rho_s={pts['a']['rho_s']:.4f} mu={pts['a']['mu']:.5f} | "
              f"(b)× T={T_b:.5f}: rho_s={pts['b']['rho_s']:.4f} mu={pts['b']['mu']:.5f}", flush=True)
        tag(fig, axa, "(a)", "+")
        tag(fig, axb, "(b)", "\u00d7")
    vmin, vmax = float(np.nanmin(al)), float(np.nanmax(al))
    # G2 units (k_n retired): horizontal axis ln(1/(n a_{2D}^2)) with n = k_n^2/(4 pi), so u = ln(4 pi) - 2 x;
    # temperature in units of 2 pi n/m = k_n^2/(2 m), so T_new = 2 T.  Dashed line: Prokof'ev-Ruebenacker-Svistunov,
    # n_c = (m T_c / 2 pi) ln(xi hbar^2 / m U), xi = 380, with U = g_0 = bare coupling at the ultraviolet cutoff
    # Lambda = 10 k_n of the bosonic flow: m U = 2 pi / ln(2 e^-gamma / (a_{2D} Lambda))  ->  T_c = 1/ln(380/(m U)).
    gam = np.euler_gamma; LAM = 10.0
    u = np.log(4.0 * np.pi) - 2.0 * x; tn = 2.0 * t
    draw_map(fig, axc, cax, u, tn, al, vmin, vmax, r"$\ln(1/(n a_{2D}^2))$", r"$T/(2\pi n/m)$",
             [0.1, 0.15, 0.2, 0.25], [24, 20, 16, 12])
    tcfunc = lambda xb: 1.0 / np.log(380.0 / (2.0 * np.pi / np.log(2.0 * np.exp(-gam) / (LAM * np.exp(xb)))))  # noqa: E731
    us = np.linspace(u[0], u[-1], 101)
    axc.plot(us, [tcfunc(-0.5 * (v - np.log(4.0 * np.pi))) for v in us], "k--", lw=LW, zorder=4)
    print(f"[{name}] PRS dashed line (2pi n/m units) at x=-12,-8,-4: "
          f"{[round(tcfunc(v), 4) for v in (-12, -8, -4)]}; FRG Tc at xmark = {2*tc:.4f}; u(xmark) = {np.log(4*np.pi) - 2*xmark:.3f}", flush=True)
    markers(axc, np.log(4.0 * np.pi) - 2.0 * xmark, 2.0 * T_a, 2.0 * T_b)
    tag(fig, axc, "(c)")
    save(fig, out, name)
    with open(os.path.join(out, name + "_points.json"), "w") as fh:
        json.dump(pts, fh, indent=1)



# ---------------------------------------------------------------- Fig. 4: mu map + n_tot map
def frame4(cw):
    """Two stacked map panels the size of (c) in Figs. 2/3, colourbars aligned."""
    fig = plt.figure(figsize=(cw / 72.0, CH / 72.0))
    axa = fig.add_axes([XC0 / cw, 545.0 / CH, (XC1 - XC0) / cw, 346.0 / CH])
    caxa = fig.add_axes([CB0 / cw, 545.0 / CH, (CB1 - CB0) / cw, 346.0 / CH])
    axb = fig.add_axes([XC0 / cw, 109.0 / CH, (XC1 - XC0) / cw, 346.0 / CH])
    caxb = fig.add_axes([CB0 / cw, 109.0 / CH, (CB1 - CB0) / cw, 346.0 / CH])
    return fig, axa, caxa, axb, caxb


def _cbar(fig, c, cax, label, ticks, ticklabels):
    cb = fig.colorbar(c, cax=cax)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=2.0 * S_, pad=6.5, labelsize=FONT)
    cb.set_ticks(ticks)
    cb.set_ticklabels(ticklabels)
    cb.set_label(label, fontsize=FONT, labelpad=7.0)
    return cb


def fig4(grid_bcs, grid_ntot, zm, out, name, cw):
    g = np.load(grid_bcs)
    x, t = g["x"], g["t"]
    k = 1 if zm else 0
    mu, rho, st = g["mu"][k], g["rho"][k], g["st"][k]
    eb = np.exp(C_EB - 2.0 * x)
    # mu_F/eps_B inside the superfluid phase (valid density root, A_l > 0); 0 elsewhere
    sf = np.isfinite(mu) & (np.nan_to_num(rho) > 1e-6) & np.isin(st, (0, 5))
    mueb = np.where(sf, mu / eb[None, :], 0.0)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    fig, axa, caxa, axb, caxb = frame4(cw)
    dx, dt = x[1] - x[0], t[1] - t[0]
    ca = axa.imshow(mueb, origin="lower", extent=[x[0] - dx / 2, x[-1] + dx / 2, t[0] - dt / 2, t[-1] + dt / 2],
                    interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=0.5, aspect="auto", rasterized=True)
    axa.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
    axa.set_ylim(max(0.0, t[0] - dt / 2), t[-1] + dt / 2)
    axa.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    axa.set_yticks([0.0, 0.02, 0.04, 0.06])
    axa.set_xlabel(r"$\log(k_{F,n} a_F)$")
    axa.set_ylabel(r"$T/E_F$")
    style(axa)
    _cbar(fig, ca, caxa, r"$\mu_F/\epsilon_B$", [-0.5, 0.0, 0.5], [r"$-0.5$", "0 or\nnonSF", r"$\geq 0.5$"])
    tag(fig, axa, "(a)")

    n = np.load(grid_ntot)
    mu_n, t_n, ntot = n["mu"], n["t"], n["ntot"]
    vmax = float(np.nanmax(ntot))
    dmu, dtn = mu_n[1] - mu_n[0], t_n[1] - t_n[0]
    cbm = axb.imshow(ntot, origin="lower", extent=[mu_n[0] - dmu / 2, mu_n[-1] + dmu / 2, t_n[0] - dtn / 2, t_n[-1] + dtn / 2],
                     interpolation="nearest", cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto", rasterized=True)
    axb.set_xlim(mu_n[0] - dmu / 2, mu_n[-1] + dmu / 2)
    axb.set_ylim(max(0.0, t_n[0] - dtn / 2), t_n[-1] + dtn / 2)
    axb.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    axb.set_yticks([0.0, 0.01, 0.02, 0.03])
    axb.set_xlabel(r"$\mu_F/\epsilon_B$")
    axb.set_ylabel(r"$T/\epsilon_B$")
    style(axb)
    ticks = [round(0.2 * i, 1) for i in range(int(np.floor(vmax / 0.2 + 1e-9)) + 1)]
    _cbar(fig, cbm, caxb, r"$n_{\rm tot}/(m\epsilon_B)$", ticks, [f"{v:.1f}" for v in ticks])
    tag(fig, axb, "(b)")
    save(fig, out, name)
    info = dict(zm=bool(zm), sf_cells=int(sf.sum()), mueb_sf_range=[float(mueb[sf].min()), float(mueb[sf].max())],
                mueb_clipped_below=int((mueb[sf] <= -0.5).sum()), mueb_clipped_above=int((mueb[sf] >= 0.5).sum()),
                ntot_grid=[grid_ntot], ntot_range=[float(np.nanmin(ntot)), vmax], ntot_invalid=int(np.isnan(ntot).sum()),
                ntot_status=np.bincount(n["st"].ravel(), minlength=3).tolist())
    with open(os.path.join(out, name + "_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[{name}] superfluid cells {sf.sum()}; mu/eps_B there in [{info['mueb_sf_range'][0]:.3f},{info['mueb_sf_range'][1]:.2f}] "
          f"(clipped at -0.5: {info['mueb_clipped_below']}, at +0.5: {info['mueb_clipped_above']}); "
          f"n_tot in [{info['ntot_range'][0]:.4f},{vmax:.4f}] ({grid_ntot})", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("kind", choices=["fig2", "fig3off", "fig3on", "fig4off", "fig4on"])
    ap.add_argument("--ntot", default=os.path.join(HERE, "out", "final100_ntot", "grid.npz"),
                    help="n_tot grid for fig4 (fig4on appends _zm unless given)")
    ap.add_argument("--cw", type=float, default=1088.0, help="canvas width (pt) for fig4 (right margin = left margin, 15.6 pt)")
    ap.add_argument("--frac", type=float, default=0.05, help="marker distance as a fraction of the T axis")
    ap.add_argument("--out", default=os.path.join(HERE, "figs"))
    ap.add_argument("--xmark", type=float, default=None)
    ap.add_argument("--no-flows", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.kind == "fig2":
        fig2(a.grid, a.frac, a.out, "Fig2_BEC", -4.4892 if a.xmark is None else a.xmark, flows=not a.no_flows)
    elif a.kind == "fig3off":
        fig3(a.grid, False, a.frac, a.out, "Fig3_BCS_ZMoff", -0.2306 if a.xmark is None else a.xmark, flows=not a.no_flows)
    elif a.kind == "fig3on":
        fig3(a.grid, True, a.frac, a.out, "Fig3_BCS_ZMon", -0.2306 if a.xmark is None else a.xmark, flows=not a.no_flows)
    elif a.kind == "fig4off":
        fig4(a.grid, a.ntot, False, a.out, "Fig4_BCS_ZMoff", a.cw)
    else:
        fig4(a.grid, a.ntot, True, a.out, "Fig4_BCS_ZMon", a.cw)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
