#!/usr/bin/python3
"""Fig. 7 (four panels) on the q^2-corrected 100x100 grid.

Same layout, fonts and markers as fig7_4panel.py, with two changes:
  (c) is the dimensionless stiffness 2 rho_s/(Z_m n_tot) = 2 A_l rho_0/(Z_m n_tot)
      (n_tot = k_F^2/(2 pi) = 1/(2 pi); m_F = 1 is absorbed in the units)
      instead of A_l;
  (d) is computed from the same grid: 4 pi A_l rho_0 (= 2 rho_s/n_tot in the
      original convention), no separate panel-d pass needed because rho_0 is
      stored in the grid.

Cell classes (same rule as plot_panel_c_stiff.py):
    st == 0, bec == 1  -> the value
    st == 0, bec == 0  -> 0 (measured normal phase)
    st == 2 above the column's highest stiffness-bearing T -> 0 (normal phase)
    anything else      -> NaN (grey)

usage
    fig7_4panel_q2.py [--grid ...] [--out ...] [--name ...] [--xmark -0.2306]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import argparse
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _bootstrap.ROOT)
import make_phase_figs as M          # noqa: E402
import sweep_grid_ext as S           # noqa: E402  (100k-step budget, Gorkov off)
import BCSna as bcs                  # noqa: E402

NF = 1.0 / (2.0 * np.pi)             # n_tot = k_F^2/(2 pi)
MF = 1.0
ODE_BUDGET = 100000


def nice_step(vmax, n=6):
    if not np.isfinite(vmax) or vmax <= 0:
        return 1.0
    raw = vmax / n
    mag = 10.0 ** np.floor(np.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= m * mag:
            return m * mag
    return 10.0 * mag


def draw_map(fig, ax, cax, x, t, arr, vmin, vmax, xlabel, ylabel, yticks, xticks,
             cblabel, step=None, norm=None, ticks=None):
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    dx, dt = x[1] - x[0], t[1] - t[0]
    ext = [x[0] - dx / 2, x[-1] + dx / 2, t[0] - dt / 2, t[-1] + dt / 2]
    if norm is None:
        c = ax.imshow(arr, origin="lower", extent=ext, interpolation="nearest",
                      cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", rasterized=True)
    else:
        c = ax.imshow(arr, origin="lower", extent=ext, interpolation="nearest",
                      cmap=cmap, norm=norm, aspect="auto", rasterized=True)
    ax.set_xlim(x[0] - dx / 2, x[-1] + dx / 2)
    ax.set_ylim(max(0.0, t[0] - dt / 2), t[-1] + dt / 2)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    M.style(ax)
    cb = fig.colorbar(c, cax=cax)
    cb.outline.set_linewidth(M.LW)
    cb.ax.tick_params(width=M.LW, length=2.0 * M.S_, pad=6.5, labelsize=M.FONT)
    if ticks is None:
        st = step if step else nice_step(vmax)
        ticks = np.arange(0.0, vmax + 1e-9, st)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{v:g}" for v in ticks])
    cb.set_label(cblabel, fontsize=M.FONT, labelpad=7.0)
    return c


def draw_flow(ax, T, zm, mu_hint, legend=True, xmark=-0.2306, cutoff_freeze=False):
    """Same five curves as make_phase_figs.draw_bcs_flow, with the ODE budget."""
    x = -0.5 * np.log(2.0) - np.euler_gamma + np.log(2.0)   # xmark = -0.2306 <-> eb = 2
    eb, beta = 2.0, 2.0 / T
    lo, hi = -0.5 * eb + 1e-7, 10.0 * S.BCS_NT * np.pi / S.BCS_MF
    f = lambda m: S.eval_bcs(eb, beta, m, zm)[0]            # noqa: E731
    mu, path, _ = S.solve_mu(f, mu_hint, lo, hi)
    if not np.isfinite(mu):
        raise RuntimeError(f"no density root at T={T:.5f} zm={zm}")
    act = bcs.BCSAction(eb, beta, mu, S.BCS_CUT, S.BCS_MF, zmSwitch=zm,
                        max_ode_steps=ODE_BUDGET)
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
        ax.plot(xx, v, lw=0.9 * M.S_, color=f"C{i}", label=lab)
    if cutoff_freeze:
        # cut panel (a) at the x where A_l reaches its frozen plateau
        xa, va = series[2][0], series[2][1]
        vf = float(va[-1])
        tol = 1.0e-3 * max(abs(vf), 1.0e-30)
        bad = np.where(np.abs(va - vf) > tol)[0]
        j = int(bad[-1]) + 1 if len(bad) else 0
        xcut = float(xa[min(j, len(xa) - 1)])
        ax.set_xlim(0.0, xcut)
        ax.set_xticks([0.0, 5.0])
        ax.set_ylim(0.0, 5.0)
        ax.set_yticks([0.0, 1.0, 5.0])
        print(f"[cutoff] A_l frozen at log(Lambda/k) = {xcut:.4f}", flush=True)
    ax.set_xlabel(r"$\log(\Lambda/k)$")
    M.style(ax)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper left", frameon=False,
                  handlelength=1.2, handletextpad=0.4, labelspacing=0.15,
                  borderpad=0.05, fontsize=M.FONT)
    return dict(T=T, mu=float(mu), rho_s=float(act.FinalRhoSF()), becShift=int(act.becShift)), mu


def build(grid_npz, out, name, xmark=-0.2306, frac=0.05, zm=True, flows=True,
          vmax_d=None, vmax_c=None, keys_npz=None, panel_e="none", zm_filled=None,
          panel_f="none", overlay_nobec=False, tc_overlay=None, c_vcenter=None):
    g = np.load(grid_npz)
    x, t = g["x"], g["t"]
    k = 1 if zm else 0
    al = g["rho"][k].copy()
    rho0 = g["rho0"][k]
    zmv = g["zmv"][k] if "zmv" in g.files else g["zmin"][k]
    bec = g["bec"][k]
    st = g["st"][k]

    # ---- panel (c) value and the normal-phase mask --------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 2.0 * al * rho0 / (zmv * NF)
    val = np.where(np.isfinite(al) & np.isfinite(rho0) & np.isfinite(zmv) & (zmv > 0),
                   val, np.nan)
    normal = (st == 0) & (bec == 0)
    for i in range(len(x)):
        col = (st[:, i] == 0) & (bec[:, i] == 1) & (np.nan_to_num(al[:, i]) > 0)
        ttop = float(t[col].max()) if col.any() else -np.inf
        normal[:, i] |= (st[:, i] == 2) & (t > ttop)
    val_c = np.where(normal, 0.0, val)

    # ---- panel (d): 4 pi A_l rho_0 (original convention) --------------
    D = 4.0 * np.pi * al * rho0
    D = np.where(normal, 0.0, D)
    D = np.where(np.isfinite(D) | (st == 0), D, 0.0)

    # ---- panel (e): Z_m (default) or the healing length -----------------
    #  Zm: the value frozen at the end of the BEC flow (grid["zmv"]), shown
    #      wherever a BEC flow existed (st == 0, bec == 1), grey elsewhere.
    #  xi = (2 m_eff g rho_0 A_v)^(-1/2), m_eff = m_b Z_m = 2 m_F Z_m, only
    #      on the superfluid cells (flow status == 0).
    arr_e, lab_e, step_e = None, None, None
    if panel_e == "zm":
        if zm_filled and os.path.exists(zm_filled):
            zd = np.load(zm_filled)
            arr_e = np.where(np.isfinite(zd["zm_all"]), zd["zm_all"], np.nan)
            print(f"[{name}] panel (e): Zm from {zm_filled} "
                  f"({int(np.isfinite(arr_e).sum())} cells, "
                  f"{int(np.isfinite(arr_e).sum()) - int(np.isfinite(zmv).sum())} filled)",
                  flush=True)
        else:
            arr_e = np.where(np.isfinite(zmv), zmv, np.nan)
        lab_e, step_e = r"$Z_m$", None
    elif panel_e == "xi" and keys_npz and os.path.exists(keys_npz):
        kd = np.load(keys_npz)
        gk, rk, avk = kd["g"], kd["rho"], kd["avv"]
        zmk, stat = kd["Zm"], kd["status"]
        prod = 2.0 * (2.0 * zmk) * gk * rk * avk
        with np.errstate(divide="ignore", invalid="ignore"):
            arr_e = np.where(prod > 0, np.sqrt(1.0 / prod), np.nan)
        arr_e = np.where(stat == 0, arr_e, np.nan)
        lab_e, step_e = r"$k_{F,n}\xi$", 1.0

    # ---- transition at xmark (same as fig7_4panel) --------------------
    tlo, thi = float(t[0]), float(t[-1])
    i0 = int(np.argmin(np.abs(x - xmark)))
    col = g["mu"][k][:, i0]
    ok = np.isfinite(col)
    hint_fn = (lambda T: float(np.interp(T, t[ok], col[ok]))) if ok.sum() >= 2 else None
    tc, hint = M.find_tc(lambda T, h: M.bcs_superfluid(T, zm, h, xtol=1e-5), tlo, thi,
                         hint_fn(tlo) if hint_fn else None, hint_fn)
    d = frac * (thi - tlo)
    T_a, T_b = tc + d, tc - d
    print(f"[{name}] Tc({xmark:+.4f}) = {tc:.5f}   T_a = {T_a:.5f}   T_b = {T_b:.5f}", flush=True)

    # (a),(b) on top; (c), (d) and any requested (e)/(f) stacked vertically below,
    # full width, each with the panel/colourbar style of Fig7_q2_full.pdf.
    # 100 pt separates panel frames so each x label clears the next tag.
    n_extra = (1 if (panel_e and panel_e != "none") else 0) + \
              (1 if (panel_f and panel_f != "none") else 0)
    nfull = 2 + n_extra                      # full-width panels below the top row
    CW = 1050.0
    yrow = lambda k: 100.0 + 430.0 * k       # row k from the bottom
    CH = yrow(nfull) + 330.0 + 60.0
    fig = plt.figure(figsize=(CW / 72.0, CH / 72.0))
    axa = fig.add_axes([135.0 / CW, yrow(nfull) / CH, 345.0 / CW, 330.0 / CH])
    axb = fig.add_axes([575.0 / CW, yrow(nfull) / CH, 345.0 / CW, 330.0 / CH])
    axc = fig.add_axes([135.0 / CW, yrow(nfull - 1) / CH, 758.0 / CW, 330.0 / CH])
    caxc = fig.add_axes([902.0 / CW, yrow(nfull - 1) / CH, 18.0 / CW, 330.0 / CH])
    axd = fig.add_axes([135.0 / CW, yrow(nfull - 2) / CH, 758.0 / CW, 330.0 / CH])
    caxd = fig.add_axes([902.0 / CW, yrow(nfull - 2) / CH, 18.0 / CW, 330.0 / CH])
    axe = fig.add_axes([135.0 / CW, yrow(nfull - 3) / CH, 758.0 / CW, 330.0 / CH]) \
        if nfull >= 3 else None
    caxe = fig.add_axes([902.0 / CW, yrow(nfull - 3) / CH, 18.0 / CW, 330.0 / CH]) \
        if nfull >= 3 else None
    axf = fig.add_axes([135.0 / CW, yrow(nfull - 4) / CH, 758.0 / CW, 330.0 / CH]) \
        if nfull >= 4 else None
    caxf = fig.add_axes([902.0 / CW, yrow(nfull - 4) / CH, 18.0 / CW, 330.0 / CH]) \
        if nfull >= 4 else None

    pts = dict(xmark=xmark, Tc=tc, d=d, T_a=T_a, T_b=T_b, frac=frac, zm=bool(zm))
    if flows:
        inf_b, m_b = draw_flow(axb, T_b, zm, hint, legend=False)
        axb.set_xlim(0.0, 20.0)
        axb.set_ylim(0.0, axb.get_ylim()[1])
        inf_a, m_a = draw_flow(axa, T_a, zm, m_b, legend=True,
                               cutoff_freeze=True)
        pts["a"], pts["b"] = inf_a, inf_b
        M.tag(fig, axa, "(a)", "+")
        M.tag(fig, axb, "(b)", "\u00d7")
    yticks = [0.0, 0.05, 0.10, 0.15, 0.20]
    # ticks every 0.5 across the grid x range (inclusive of the end points)
    _lo = 0.5 * np.ceil(float(x[0]) * 2.0 - 1e-9)
    _hi = 0.5 * np.floor(float(x[-1]) * 2.0 + 1e-9)
    xticks = np.arange(_lo, _hi + 0.25, 0.5)

    # ---- panel (c) -----------------------------------------------------
    vmax_c = vmax_c or float(np.ceil(np.nanmax(val_c)))
    if c_vcenter is not None:
        # Piecewise-linear colour scale: [0, c_vcenter] -> lower half of
        # RdBu (white at c_vcenter), [c_vcenter, vmax_c] -> upper half.
        from matplotlib.colors import TwoSlopeNorm
        norm_c = TwoSlopeNorm(vcenter=c_vcenter, vmin=0.0, vmax=vmax_c)
        ticks_c = [0.0, 1.0, 2.0, 10.0, 20.0]
        draw_map(fig, axc, caxc, x, t, val_c, 0.0, vmax_c,
                 r"$\log(k_{F,n} a_F)$", r"$T/E_F$", yticks, xticks,
                 cblabel=r"$2A_{l,k}\rho_{0,k}/(Z_m n_{\rm tot})$", norm=norm_c,
                 ticks=ticks_c)
    else:
        draw_map(fig, axc, caxc, x, t, val_c, 0.0, vmax_c,
                 r"$\log(k_{F,n} a_F)$", r"$T/E_F$", yticks, xticks,
                 cblabel=r"$2A_{l,k}\rho_{0,k}/(Z_m n_{\rm tot})$", step=None)
    # ---- Tc(x) overlay (dashed curve with a wider white halo) ----------
    if tc_overlay is not None:
        td = np.load(tc_overlay)
        tx, tval = td["x"], td["Tc"]
        tm = np.isfinite(tval)
        axc.plot(tx[tm], tval[tm], "-", color="white", lw=5.0,
                 solid_capstyle="round", zorder=3)
        axc.plot(tx[tm], tval[tm], "--", color="#1f6fbf", lw=2.0,
                 dashes=(5.5, 3.0), zorder=4)
    M.markers(axc, xmark, T_a, T_b)
    M.tag(fig, axc, "(c)")

    # ---- overlay on (c): region where the flow never enters the BEC action ----
    # bec_flow = 1 where the flow switched to the condensate branch, 0 where it
    # stayed thermal.  The grid holds bec only for the cells where a BEC flow
    # started; the rest comes from the filled pass (zm_filled.npz["bec_new"]).
    if overlay_nobec and zm_filled and os.path.exists(zm_filled):
        zd = np.load(zm_filled)
        if "bec_new" in zd.files:
            have = np.isfinite(zmv)
            bec_flow = np.where(have, bec.astype(float), zd["bec_new"].astype(float))
            bec_flow = np.where(bec_flow < 0, np.nan, bec_flow)
            if np.isfinite(bec_flow).all():
                from scipy.ndimage import uniform_filter
                sm = uniform_filter(bec_flow, size=9, mode="nearest")
                np.savez(os.path.join(out, name + "_bec_region.npz"),
                         x=x, t=t, bec=bec_flow, smooth=sm)
                axc.contourf(x, t, sm, levels=[-0.1, 0.5], colors="none",
                             hatches=["////"], zorder=3)
                axc.contour(x, t, sm, levels=[0.5], colors="k", linewidths=1.2,
                            zorder=4)
                print(f"[{name}] no-BEC-action region: {int((bec_flow == 0).sum())} "
                      f"raw cells, {int((sm < 0.5).sum())} after 9x9 smoothing",
                      flush=True)

    # ---- panel (d) -----------------------------------------------------
    # colour bar spans the full data range, rounded up to the next 0.25 tick
    if vmax_d is None:
        vmax_d = float(np.ceil(np.nanmax(D) / 0.25) * 0.25)
    print(f"[{name}] panel (d): max {np.nanmax(D):.4f} -> vmax {vmax_d:g}", flush=True)
    draw_map(fig, axd, caxd, x, t, D, 0.0, vmax_d,
             r"$\log(k_{F,n} a_F)$", r"$T/E_F$", yticks, xticks,
             cblabel=r"$2A_{l,k}\rho_{0,k}/n_{\rm tot}$", step=0.25)
    if tc_overlay is not None:
        td = np.load(tc_overlay)
        tx, tval = td["x"], td["Tc"]
        tm = np.isfinite(tval)
        axd.plot(tx[tm], tval[tm], "-", color="white", lw=5.0,
                 solid_capstyle="round", zorder=3)
        axd.plot(tx[tm], tval[tm], "--", color="#1f6fbf", lw=2.0,
                 dashes=(5.5, 3.0), zorder=4)
    M.markers(axd, xmark, T_a, T_b)
    M.tag(fig, axd, "(d)")

    # ---- panel (e) -----------------------------------------------------
    if arr_e is not None and axe is not None:
        mx_e = float(np.nanmax(arr_e))
        # Zm reaches 1.00001 by round-off: do not let it push the range to 2
        vmax_e = float(np.ceil(mx_e - 1e-3)) if mx_e > 0 else 1.0
        print(f"[{name}] panel (e) {lab_e}: max {np.nanmax(arr_e):.3f} -> vmax {vmax_e:g}"
              f"  ({int(np.isfinite(arr_e).sum())} cells)", flush=True)
        draw_map(fig, axe, caxe, x, t, arr_e, 0.0, vmax_e,
                 r"$\log(k_{F,n} a_F)$", r"$T/E_F$", yticks, xticks,
                 cblabel=lab_e, step=step_e)
        M.markers(axe, xmark, T_a, T_b)
        M.tag(fig, axe, "(e)")

    # ---- panel (f): chemical potential at fixed n_tot over the (c) plane ----
    if panel_f and panel_f != "none" and axf is not None:
        mu_all = g["mu"][k].copy()
        if zm_filled and os.path.exists(zm_filled):
            zd = np.load(zm_filled)
            if "mu_all" in zd.files:
                mu_all = zd["mu_all"]
        # 2 m_F mu a_F^2, with a_F = exp(x)/k_{F,n} and k_{F,n} = m_F = 1
        arr_f = 2.0 * MF * mu_all * np.exp(2.0 * x)[None, :]
        from matplotlib.colors import TwoSlopeNorm
        vmin_f = float(np.nanmin(arr_f))
        vmax_f = float(np.nanmax(arr_f))
        norm_f = TwoSlopeNorm(vcenter=0.0, vmin=vmin_f, vmax=vmax_f)
        print(f"[{name}] panel (f): mu/E_F {vmin_f:.3f}..{vmax_f:.3f}", flush=True)
        draw_map(fig, axf, caxf, x, t, arr_f, vmin_f, vmax_f,
                 r"$\log(k_{F,n} a_F)$", r"$T/E_F$", yticks, xticks,
                 cblabel=r"$2m_F\mu a_F^2$", norm=norm_f,
                 ticks=[-1, 0, 10, 20, 30, 40, 50])
        M.markers(axf, xmark, T_a, T_b)
        M.tag(fig, axf, "(f)")
    axc.figure.text(0, 0, "")
    M.save(fig, out, name)
    with open(os.path.join(out, name + "_points.json"), "w") as fh:
        json.dump(pts, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="out/final100_bcs_q2_warm/grid.npz")
    ap.add_argument("--out", default="out/figs_q2")
    ap.add_argument("--name", default="Fig7_q2")
    ap.add_argument("--xmark", type=float, default=-0.2306)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--no-flows", action="store_true")
    ap.add_argument("--vmax-d", type=float, default=None,
                    help="default: the data maximum rounded up to the next 0.25")
    ap.add_argument("--vmax-c", type=float, default=None)
    ap.add_argument("--keys", default="out/stiffness_data/flow_state_keys.npz",
                    help="flow endpoint keys (g, avv, Zm, status) for panel (e)")
    ap.add_argument("--panel-e", choices=["zm", "xi", "none"], default="none",
                    help="panel (e): Z_m, the healing length, or none (default)")
    ap.add_argument("--zm-filled", default="out/stiffness_data/zm_filled.npz",
                    help="filled Zm map (zm_all) from fill_zm.py; omitted if missing")
    ap.add_argument("--panel-f", choices=["mu", "none"], default="none",
                    help="panel (f): 2 m_F mu a_F^2 over the (c) plane, or none (default)")
    ap.add_argument("--overlay-nobec", action="store_true",
                    help="hatch the no-BEC-action region on panel (c)")
    ap.add_argument("--tc-overlay", default=None,
                    help="npz with x and Tc (Tc_localmin_x35.npz) to overlay "
                         "as a dashed curve with a white halo on (c) and (d)")
    ap.add_argument("--c-vcenter", type=float, default=None,
                    help="piecewise-linear colour scale for (c), white at this value")
    a = ap.parse_args()
    build(a.grid, a.out, a.name, a.xmark, a.frac, True, not a.no_flows,
          a.vmax_d, a.vmax_c, a.keys, a.panel_e, a.zm_filled, a.panel_f,
          a.overlay_nobec, a.tc_overlay, a.c_vcenter)
