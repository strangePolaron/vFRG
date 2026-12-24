"""Minimal demo: plot a stiffness phase map from an existing manuscript grid.

Reads Results/phase100/out/final100_bcs_x30/grid.npz (Z_m-on row) and renders the
superfluid stiffness A_l over log(k_F a_F) x T. Shows the plot-from-data step; the
manuscript figures add the BKT / quasi-condensate overlays on top of this.
Run:  .venv/bin/python scripts/demo/demo_plot.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import _bootstrap  # noqa: E402,F401

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = np.load(os.path.join(_bootstrap.DATA, "out", "final100_bcs_x30", "grid.npz"))
rho = g["rho"][1]                      # Z_m-on row, shape (T, x)
x, t = g["x"], g["t"]

fig, ax = plt.subplots(figsize=(5.0, 4.0))
im = ax.pcolormesh(x, t, rho, shading="auto", cmap="viridis")
ax.set_xlabel(r"$\log(k_{F,n} a_F)$")
ax.set_ylabel(r"$T/E_F$")
fig.colorbar(im, ax=ax, label=r"$A_{l,k\to0}$ ($Z_m$ on)")
fig.tight_layout()
out = os.path.join(_bootstrap.DATA, "out", "_demo_plot.png")
fig.savefig(out, dpi=150)
print("saved", out)