#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["matplotlib", "numpy"]
# ///
"""Render the four phase-diagram panels of Figs. 2 and 3 at a fixed typographic
size (7 pt everywhere, 0.5 pt frames and ticks), from the pickles in Results/.

  Fig 2(a)  BEC phase diagram      Results/bec.pickle
  Fig 3(a)  BCS phase diagram      Results/bcs-effixed.pickle
  Fig 3(b)  mu/eps_B map           Results/bcs-mu-effixed.pickle
  Fig 4     n_tot/(m eps_B) map    Results/bcs-ntot-effixed.pickle

Every panel keeps the content of the original (same colormap, markers, title,
colorbar) and differs only in typography and in the reduced tick density that
7 pt text allows.  Pass --size NAME to render one panel, default renders all
those whose pickle exists.
"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib import rcParams

FONT_PT = 7.0
LW = 0.5
TICK_LEN = 2.0
RESULTS = Path("Results")

# final sizes (inches) of each panel in the composed figures
SIZES = {
    "Fig2a_BEC_phase": (2.00, 1.64),
    "Fig3a_BCS_phase": (1.70, 1.42),
    "Fig3b_BCS_mu": (1.70, 1.42),
    "Fig4_BCS_ntot": (3.40, 2.87),
}

rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": FONT_PT,
        "mathtext.fontset": "cm",
        "axes.linewidth": LW,
        "xtick.major.width": LW,
        "ytick.major.width": LW,
        "xtick.major.size": TICK_LEN,
        "ytick.major.size": TICK_LEN,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "axes.titlesize": FONT_PT,
        "figure.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
GAMMA = np.euler_gamma
K_F = 1.0
M_F = 1.0


def _finish(fig, ax, name):
    OUTDIR = RESULTS / "phase-panels"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    base = OUTDIR / name
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".png")
    plt.close(fig)
    print(f"wrote {base}.pdf")


def _style_axes(ax):
    ax.tick_params(pad=1.5, width=LW)
    for sp in ax.spines.values():
        sp.set_linewidth(LW)


def _colorbar(fig, c, ax, ticks=None, ticklabels=None, cax=None):
    if cax is not None:
        cb = fig.colorbar(c, cax=cax)
    else:
        cb = fig.colorbar(c, ax=ax, pad=0.02, fraction=0.06)
    cb.solids.set_edgecolor("face")
    cb.solids.set_rasterized(True)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=TICK_LEN, pad=1.5, labelsize=FONT_PT)
    if ticks is not None:
        cb.set_ticks(ticks)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    return cb


def draw_fig2a(fig, ax, cax=None):
    d = pickle.load(open(RESULTS / "bec.pickle", "rb"))
    rho, eb, tc = d["rhosf"], d["eb"], d["Tc"]
    x = -0.5 * np.log(eb) - GAMMA + np.log(2.0)
    y = tc
    tcfunc = lambda lk: 1.0 / 2.0 / (
        np.log((380.0 / (4.0 * np.pi)) * 2.0 * (np.log(2.0) - GAMMA + np.log(4.0 * np.pi) / 2.0 - lk))
    )
    xs = np.linspace(x.min(), x.max(), 101)
    ax.plot(xs, [tcfunc(v) for v in xs], "k--", lw=LW)
    rhog = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    c = ax.pcolormesh(x, y, rhog, shading="nearest", cmap="RdBu", vmin=np.min(rhog), vmax=np.max(rhog),
                      rasterized=True)
    ax.plot([-4.4892], [0.1111], "kx", ms=3.0)
    ax.plot([-4.4892], [0.1250], "w+", ms=3.5)
    ax.set_xlabel(r"$\log(k_n a_B)$")
    ax.set_ylabel(r"$mT/k_n^2$")
    ax.set_title(r"$A_{l,k}=\rho_s/\rho_{0,k}$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    _colorbar(fig, c, ax, cax=cax)
    _style_axes(ax)


def _bcs_xy(eb, tc):
    x = -0.5 * np.log(eb * (M_F / K_F**2)) - GAMMA + np.log(2.0)
    y = (2.0 * M_F / K_F**2) * tc
    return x, y


def draw_fig3a(fig, ax, cax=None):
    d = pickle.load(open(RESULTS / "bcs-effixed.pickle", "rb"))
    rho, eb, tc = d["rhosf"], d["eb"], d["Tc"]
    x, y = _bcs_xy(eb, tc)
    rhog = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    c = ax.pcolormesh(x, y, rhog, shading="nearest", cmap="RdBu", vmin=np.min(rhog), vmax=np.max(rhog),
                      rasterized=True)
    ax.plot([-0.2306], [0.0333], "kx", ms=3.0)
    ax.plot([-0.2306], [0.0364], "w+", ms=3.5)
    ax.set_xlabel(r"$\log(k_F a_F)$")
    ax.set_ylabel(r"$T/E_F$")
    ax.set_title(r"$A_{l,k}=\rho_s/\rho_{0,k}$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    _colorbar(fig, c, ax, cax=cax)
    _style_axes(ax)


def draw_fig3b(fig, ax, cax=None):
    d = pickle.load(open(RESULTS / "bcs-mu-effixed.pickle", "rb"))
    mug, eb, tc = d["mui"], d["eb"], d["Tc"]
    x, y = _bcs_xy(eb, tc)
    mug = np.nan_to_num(mug, nan=0.0, posinf=0.0, neginf=0.0)
    rng = max(abs(np.min(mug)), 0.5)
    c = ax.pcolormesh(x, y, mug, shading="nearest", cmap="RdBu", vmin=-rng, vmax=rng, rasterized=True)
    ax.set_xlabel(r"$\log(k_F a_F)$")
    ax.set_ylabel(r"$T/E_F$")
    ax.set_title(r"$\mu_F/\epsilon_B$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    cb = _colorbar(fig, c, ax, ticks=[-0.5, 0.0, 0.5], cax=cax)
    cb.set_ticklabels([r"$-$0.5", "0 or\nnonSF", r"$\geq$0.5"])
    _style_axes(ax)


def draw_fig4(fig, ax, cax=None):
    d = pickle.load(open(RESULTS / "bcs-ntot-effixed.pickle", "rb"))
    ntot, mu, tc = d["Ntot_i"], d["mu"], d["Tc"]
    ntot = np.nan_to_num(ntot, nan=0.0, posinf=0.0, neginf=0.0) / K_F**2
    c = ax.pcolormesh(mu, (M_F / K_F**2) * tc, ntot, shading="nearest", cmap="RdBu",
                      vmin=np.min(ntot), vmax=np.max(ntot), rasterized=True)
    ax.set_xlabel(r"$\mu_F/\epsilon_B$")
    ax.set_ylabel(r"$T/\epsilon_B$")
    ax.set_title(r"$n_{\rm tot}/(m\epsilon_B)$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    _colorbar(fig, c, ax, cax=cax)
    _style_axes(ax)


def _standalone(name, draw):
    w, h = SIZES[name]
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
    draw(fig, ax)
    _finish(fig, ax, name)


PANELS = {
    "Fig2a_BEC_phase": lambda: _standalone("Fig2a_BEC_phase", draw_fig2a),
    "Fig3a_BCS_phase": lambda: _standalone("Fig3a_BCS_phase", draw_fig3a),
    "Fig3b_BCS_mu": lambda: _standalone("Fig3b_BCS_mu", draw_fig3b),
    "Fig4_BCS_ntot": lambda: _standalone("Fig4_BCS_ntot", draw_fig4),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(PANELS)
    for n in names:
        try:
            PANELS[n]()
        except FileNotFoundError as ex:
            print(f"skip {n}: {ex}")
