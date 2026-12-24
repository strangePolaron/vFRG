#!/usr/bin/python3
"""Extract the dark-red (value 0) / superfluid (value > 0) boundary of panel (c).

Panel (c) of Fig. 7 is val_c = 2 rho_s / (Z_m n_tot) on the x30 grid, with
val_c = 0 in the normal phase (dark red).  The plotted map has zero also in
cells with st=0, bec=1 but A_l=0; the extracted boundary is the boundary of
the rendered zero mask val_c == 0 (what the eye sees as dark red).

Outputs (default out/figs_q2_x30):
  PanelC_phase_boundary.npz  -- x, t, val_c, zero mask, contour polyline(s),
                                per-column transition temperatures
  PanelC_phase_boundary.csv  -- x, T_low, T_reenter, T_top, n_zero_nonnormal
  PanelC_phase_boundary_check.pdf/.png -- diagnostic plot
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import argparse
import os
import sys

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", _os.path.join(_bootstrap.ROOT, ".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = _bootstrap.DATA


def compute_val_c(grid_npz):
    g = np.load(grid_npz)
    x, t = g["x"], g["t"]
    k = 1
    al = g["rho"][k].copy()
    rho0 = g["rho0"][k]
    zmv = g["zmv"][k]
    bec = g["bec"][k]
    st = g["st"][k]
    NF = 1.0 / (2.0 * np.pi)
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
    return x, t, val_c, normal, st, bec, al


def column_transitions(t, pos):
    """Boundary temperatures between pos>0 and pos==0, scanning T upward."""
    b = []
    for j in range(len(t) - 1):
        if pos[j] != pos[j + 1]:
            b.append((0.5 * (t[j] + t[j + 1]), "pos->0" if pos[j] else "0->pos"))
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="out/final100_bcs_x30/grid.npz")
    ap.add_argument("--out", default="out/figs_q2_x30")
    ap.add_argument("--name", default="PanelC_phase_boundary")
    a = ap.parse_args()

    x, t, val_c, normal, st, bec, al = compute_val_c(a.grid)
    pos = val_c > 0
    zero_nonnormal = (val_c == 0) & ~normal
    print(f"val_c: {np.isfinite(val_c).sum()} finite cells, {int((val_c == 0).sum())} zero, "
          f"{int(zero_nonnormal.sum())} zero but not normal (st=0,bec=1,A_l=0)")

    # contour of the binary superfluid mask at 0.5 (x,t are cell centers)
    fig0, ax0 = plt.subplots()
    cs = ax0.contour(x, t, pos.astype(float), levels=[0.5])
    segs = [np.asarray(s) for s in cs.allsegs[0]]
    plt.close(fig0)
    print(f"contour segments: {len(segs)}; "
          + ", ".join(f"{len(s)} pts (x {s[:,0].min():.3f}..{s[:,0].max():.3f}, "
                      f"T {s[:,1].min():.4f}..{s[:,1].max():.4f})" for s in segs))

    # per-column transitions
    T_low = np.full(len(x), np.nan)
    T_reenter = np.full(len(x), np.nan)
    T_top = np.full(len(x), np.nan)
    T_normal = np.full(len(x), np.nan)
    rows = []
    for i in range(len(x)):
        tr = column_transitions(t, pos[:, i])
        if tr:
            T_low[i] = tr[0][0]
            T_top[i] = tr[-1][0]
            re = [v for v, k in tr if k == "0->pos"]
            if re:
                T_reenter[i] = re[0]
        # boundary of the normal-phase mask (st==0,bec==0 or bad above ttop)
        for j in range(len(t) - 1):
            if (not normal[j, i]) and normal[j + 1, i]:
                T_normal[i] = 0.5 * (t[j] + t[j + 1])
                break
        rows.append((x[i], T_low[i], T_reenter[i], T_top[i],
                     T_normal[i], int(zero_nonnormal[:, i].sum())))

    out = a.out
    os.makedirs(out, exist_ok=True)
    npz = os.path.join(out, a.name + ".npz")
    np.savez(npz, x=x, t=t, val_c=val_c, superfluid=pos, zero_nonnormal=zero_nonnormal,
             T_low=T_low, T_reenter=T_reenter, T_top=T_top, T_normal=T_normal,
             contour_0=segs[0] if segs else np.empty((0, 2)),
             n_contours=len(segs))
    csv = os.path.join(out, a.name + ".csv")
    with open(csv, "w") as fh:
        fh.write("x,T_low,T_reenter,T_top,T_normal,n_zero_nonnormal\n")
        for r in rows:
            fh.write(f"{r[0]:.10f},{r[1]:.10f},{r[2]:.10f},{r[3]:.10f},"
                     f"{r[4]:.10f},{r[5]}\n")
    print(f"wrote {npz} and {csv}")

    # diagnostic plot (same panel-c map, nonlinear colour scale, boundary + Tc)
    from matplotlib.colors import TwoSlopeNorm
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("0.85")
    fig, ax = plt.subplots(figsize=(11.0, 4.6), layout="constrained")
    dx, dt = x[1] - x[0], t[1] - t[0]
    ext = [x[0] - dx / 2, x[-1] + dx / 2, t[0] - dt / 2, t[-1] + dt / 2]
    vmax_c = float(np.ceil(np.nanmax(val_c)))
    im = ax.imshow(val_c, origin="lower", extent=ext, interpolation="nearest",
                   cmap=cmap, norm=TwoSlopeNorm(vcenter=2.0, vmin=0.0, vmax=vmax_c),
                   aspect="auto")
    for s in segs:
        ax.plot(s[:, 0], s[:, 1], "-", color="k", lw=1.4, label="dark-red boundary")
    td = np.load("out/figs_q2/Tc_localmin_x35.npz")
    tx, tval = td["x"], td["Tc"]
    tm = np.isfinite(tval)
    ax.plot(tx[tm], tval[tm], "--", color="#1f6fbf", lw=1.6, label=r"$T_c(x)$ (x35)")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel(r"$\log(k_{F,n} a_F)$")
    ax.set_ylabel(r"$T/E_F$")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"$2\rho_s/(Z_m n_{\rm tot})$")
    cb.set_ticks([0, 1, 2, 10, 20])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for sp in ax.spines.values():
        sp.set_linewidth(1.0)
    ax.tick_params(direction="out", length=3.0, width=1.0)
    fig.savefig(os.path.join(out, a.name + "_check.pdf"))
    fig.savefig(os.path.join(out, a.name + "_check.png"), dpi=200,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {a.name}_check.pdf/.png")


if __name__ == "__main__":
    main()
