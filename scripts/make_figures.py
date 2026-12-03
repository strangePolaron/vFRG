#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["matplotlib", "numpy", "scipy"]
# ///
"""Assemble Figs. 2, 3 and 4 by plotting every panel directly into one
matplotlib figure, so the layout (frame widths, equal heights) is exact and
every text element is 7 pt by construction.

Fig 2: (a) BEC phase diagram on the left, the full height of (b) and (c);
       (b) normal flow, (c) superfluid flow stacked on the right.
Fig 3: (a) BCS phase diagram on the left, the full height of (b) and (c);
       (b) normal flow [old (d)], (c) superfluid flow [old (c)].
Fig 4: (a) mu/eps_B map [old Fig. 3(b)] and (b) n_tot map [old Fig. 4],
       side by side.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_flow_panels as flow  # noqa: E402
import make_phase_panels as phase  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Results" / "composed"

rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 7.0,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

LABEL_PT = 8.0


def tag(ax, text):
    ax.annotate(text, xy=(0.0, 1.0), xycoords="axes fraction",
                xytext=(0, 11), textcoords="offset points",
                fontsize=LABEL_PT, fontweight="bold", ha="left", va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / name
    fig.savefig(str(base) + ".pdf")
    fig.savefig(str(base) + ".png", dpi=600)
    plt.close(fig)
    print(f"wrote {base}.pdf")


def _stacked(layout_h, draw_a, draw_left, draw_right, name):
    """(a) across the top spanning the width of (b)+(c) (colorbar included);
    (b) and (c) side by side underneath, (b) the normal phase (+) and (c) the
    superfluid one (x).  Positions are in inches so the frames align exactly."""
    W, H = 3.46, layout_h
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([0.62 / W, 1.95 / H, 2.41 / W, 1.10 / H])
    cax = fig.add_axes([3.06 / W, 1.95 / H, 0.055 / W, 1.10 / H])
    draw_a(fig, axa, cax)
    axa.xaxis.set_major_locator(MaxNLocator(nbins=6))
    tag(axa, "(a)")
    axl = fig.add_axes([0.62 / W, 0.55 / H, 1.15 / W, 0.85 / H])
    draw_left(axl)
    tag(axl, "(b)")
    axr = fig.add_axes([1.965 / W, 0.55 / H, 1.15 / W, 0.85 / H])
    draw_right(axr)
    tag(axr, "(c)")
    save(fig, name)


def fig2():
    _stacked(
        3.35,
        lambda fig, ax, cax: phase.draw_fig2a(fig, ax, cax),
        lambda ax: flow.draw_bec_flow(ax, 8.0, legend=True),
        lambda ax: flow.draw_bec_flow(ax, 9.0, legend=False),
        "Fig2_BEC",
    )


def fig3():
    _stacked(
        3.35,
        lambda fig, ax, cax: phase.draw_fig3a(fig, ax, cax),
        lambda ax: flow.draw_bcs_flow(ax, 55.0, legend=True),   # old (d), normal
        lambda ax: flow.draw_bcs_flow(ax, 60.0, legend=False),  # old (c), superfluid
        "Fig3_BCS",
    )


def fig4():
    """(a) mu/eps_B above, (b) n_tot below, both with the aspect of Fig. 2(a)
    and Fig. 3(a); the two colorbars are aligned on the same x."""
    W, H = 3.46, 3.35
    fig = plt.figure(figsize=(W, H))
    axa = fig.add_axes([0.62 / W, 1.95 / H, 2.41 / W, 1.10 / H])
    caxa = fig.add_axes([3.06 / W, 1.95 / H, 0.055 / W, 1.10 / H])
    phase.draw_fig3b(fig, axa, caxa)  # mu/eps_B
    axa.xaxis.set_major_locator(MaxNLocator(nbins=6))
    tag(axa, "(a)")
    axb = fig.add_axes([0.62 / W, 0.38 / H, 2.41 / W, 1.10 / H])
    caxb = fig.add_axes([3.06 / W, 0.38 / H, 0.055 / W, 1.10 / H])
    phase.draw_fig4(fig, axb, caxb)  # n_tot
    axb.xaxis.set_major_locator(MaxNLocator(nbins=6))
    tag(axb, "(b)")
    save(fig, "Fig4_ntot")


if __name__ == "__main__":
    which = sys.argv[1:] or ["2", "3", "4"]
    if "2" in which:
        fig2()
    if "3" in which:
        fig3()
    if "4" in which:
        fig4()
