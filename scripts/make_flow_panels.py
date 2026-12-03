#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["matplotlib", "numpy", "scipy"]
# ///
"""Regenerate the four RG-flow panels of Figs. 2(b,c) and 3(c,d) at a fixed
typographic size, for insertion into the composed figures.

Panels, at the parameters of the published panels:
  Fig 2(b)  BEC, T = 0.1250 kn^2/m
  Fig 2(c)  BEC, T = 0.1111 kn^2/m
  Fig 3(c)  BCS, T = 0.0333 kn^2/2mF
  Fig 3(d)  BCS, T = 0.0364 kn^2/2mF

The panels are drawn at PANEL_W x PANEL_H inches with every text element at
FONT_PT points; pasted at a different width W the effective text size is
FONT_PT * W / PANEL_W.

NOTE ON THE PHYSICS.  The panels use bcs.kt.KT as it stands, with the initial
fugacity g_n = iota^{n^2 pi/K} / (4 sqrt(3) iota^2) of commit 35b295b.  The
shipped panels were drawn with g = 1/(sqrt(3) iota^2), four times the packing
limit.  With the current value neither pair straddles the transition: the BEC
points T = 0.1250 and 0.1111 both end normal, the boundary lying between 0.100
and 0.103, and the BCS points T = 0.0333 and 0.0364 both end superfluid, with
A_{l,k} = 1.083 and 1.067.  The temperatures of panels (c) and (d) therefore
have to be chosen again.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

PANEL_W, PANEL_H, FONT_PT = 1.55, 1.18, 7.0
OUTDIR = Path("Results")

from BCSna import BCSAction, findMu as bcs_findMu  # noqa: E402
from BECna import BECAction, findMu as bec_findMu  # noqa: E402

rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": FONT_PT,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "axes.labelsize": FONT_PT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _finish(fig, name):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    base = OUTDIR / name
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".png", dpi=600)
    plt.close(fig)
    print(f"wrote {base}.pdf")


def _decorate(ax, legend=True):
    ax.set_xlabel(r"$\log(\Lambda/k)$")
    ax.tick_params(pad=1.5)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="upper left",
            frameon=False,
            handlelength=1.2,
            handletextpad=0.4,
            labelspacing=0.15,
            borderpad=0.05,
            fontsize=FONT_PT,
        )


def draw_bec_flow(ax, beta, legend=True):
    mu = bec_findMu(1.0 / (4.0 * np.pi), 10000.0, beta, 1.0)
    act = BECAction(10000.0, beta, mu, 1.0)
    t, y = act.sol.t, act.sol.y
    k = list(act.ydata.keysUpd)
    g0 = y[k.index("g"), 0]
    series = [
        (t, y[k.index("g")] / g0, r"$g/g(k=\Lambda)$"),
        (t, 4.0 * np.pi * y[k.index("rho")], r"$\rho_{0,k}/n_{\rm tot}$"),
        (t, y[k.index("avv")], r"$A_{v,k}$"),
        (t, y[k.index("all")], r"$A_{l,k}$"),
        (t, y[k.index("g1")], r"$y_k$"),
    ]
    for i, (xx, v, lab) in enumerate(series):
        ax.plot(xx, v, lw=0.9, color=f"C{i}", label=lab)
    _decorate(ax, legend)
    return act


def draw_bcs_flow(ax, beta, legend=True):
    mu = bcs_findMu(1.0 / (2.0 * np.pi), 2.0, beta, 200.0, 1.0)
    act = BCSAction(2.0, beta, mu, 200.0, 1.0)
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
        ax.plot(xx, v, lw=0.9, color=f"C{i}", label=lab)
    _decorate(ax, legend)
    return act


def bec_panel(beta, name, legend=True):
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H), layout="constrained")
    act = draw_bec_flow(ax, beta, legend=legend)
    _finish(fig, name)
    print(f"  {name}: FinalRhoSF={act.FinalRhoSF():.4f} FinalNum={act.FinalNum():.6f}")


def bcs_panel(beta, name, legend=True):
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H), layout="constrained")
    act = draw_bcs_flow(ax, beta, legend=legend)
    _finish(fig, name)
    print(f"  {name}: FinalRhoSF={act.FinalRhoSF():.4f} FinalNum={act.FinalNum():.6f}")


if __name__ == "__main__":
    bec_panel(8.0, "Fig2b_BEC_normal_T0.1250")
    bec_panel(9.0, "Fig2c_BEC_superfluid_T0.1111", legend=False)
    bcs_panel(60.0, "Fig3c_BCS_superfluid_T0.0333", legend=False)
    bcs_panel(55.0, "Fig3d_BCS_normal_T0.0364")
