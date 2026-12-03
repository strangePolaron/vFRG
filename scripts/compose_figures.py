#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["matplotlib", "pillow"]
# ///
"""Assemble Figs. 2, 3 and 4 from the panels rendered by
make_phase_panels.py and make_composite_panels.py, keeping the original
layout and adding the (a), (b), (c), (d) labels in Times.

The panels are placed at their exact physical size (no scaling), so every
text element stays at 7 pt; the panel images are 600 dpi rasters, the labels
are vector text.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "Results" / "composed"

rcParams.update(
    {
        "font.family": "Times New Roman",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

LABEL_PT = 8.0


def panel(fig, png, x, y, w, h, W, H):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.imshow(mpimg.imread(png), aspect="auto", interpolation="antialiased")
    ax.set_axis_off()


def label(fig, x, y, W, H, text):
    fig.text(x / W, y / H, text, fontsize=LABEL_PT, fontweight="bold",
             ha="left", va="bottom")


def save(fig, name):
    out = ROOT / "Results" / "composed" / name
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=600)
    plt.close(fig)
    print(f"wrote {out}.pdf")


def fig2():
    W, H = 3.40, 2.36
    fig = plt.figure(figsize=(W, H), dpi=600)
    panel(fig, C / "fig2/Fig2a_BEC_phase.png", 0.00, 0.06, 2.00, 1.64, W, H)
    panel(fig, C / "fig2/Fig2b_BEC_normal_T0.1250.png", 2.10, 1.20, 1.30, 1.00, W, H)
    panel(fig, C / "fig2/Fig2c_BEC_superfluid_T0.1111.png", 2.10, 0.04, 1.30, 1.00, W, H)
    label(fig, 0.00, 1.72, W, H, "(a)")
    label(fig, 2.10, 2.22, W, H, "(b)")
    label(fig, 2.10, 1.06, W, H, "(c)")
    save(fig, "Fig2_BEC")


def fig3():
    W, H = 3.46, 3.12
    fig = plt.figure(figsize=(W, H), dpi=600)
    panel(fig, C / "fig3/Fig3a_BCS_phase.png", 0.00, 1.56, 1.70, 1.42, W, H)
    panel(fig, C / "fig3/Fig3b_BCS_mu.png", 1.76, 1.56, 1.70, 1.42, W, H)
    panel(fig, C / "fig3/Fig3c_BCS_superfluid_T0.0333.png", 0.00, 0.00, 1.70, 1.42, W, H)
    panel(fig, C / "fig3/Fig3d_BCS_normal_T0.0364.png", 1.76, 0.00, 1.70, 1.42, W, H)
    label(fig, 0.00, 3.00, W, H, "(a)")
    label(fig, 1.76, 3.00, W, H, "(b)")
    label(fig, 0.00, 1.44, W, H, "(c)")
    label(fig, 1.76, 1.44, W, H, "(d)")
    save(fig, "Fig3_BCS")


def fig4():
    W, H = 3.40, 2.87
    fig = plt.figure(figsize=(W, H), dpi=600)
    panel(fig, C / "fig4/Fig4_BCS_ntot.png", 0.00, 0.00, 3.40, 2.87, W, H)
    save(fig, "Fig4_ntot")


if __name__ == "__main__":
    which = sys.argv[1:] or ["2", "3", "4"]
    if "2" in which:
        fig2()
    if "3" in which:
        fig3()
    if "4" in which:
        fig4()
