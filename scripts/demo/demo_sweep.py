"""Minimal demo: run a tiny BEC phase-diagram sweep with the production code.

Calls scripts/calc/sweep_grid.py (the same entry point used for the manuscript
grids) on a 4x4 grid and writes grid.npz. This is the data-calculation step; the
full manuscript grids are 100x100. Run:
    .venv/bin/python scripts/demo/demo_sweep.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import _bootstrap  # noqa: E402,F401

import os
import subprocess
import sys

outdir = os.path.join(_bootstrap.DATA, "out", "_demo_bec_tiny")
cmd = [sys.executable,
       os.path.join(_bootstrap.ROOT, "scripts", "calc", "sweep_grid.py"),
       "bec", outdir,
       "--nx", "4", "--ny", "4",
       "--tmin", "0.05", "--tmax", "0.15",
       "--xmin", "-8", "--xmax", "-4", "--nproc", "4"]
print("running:", " ".join(cmd))
subprocess.run(cmd, check=True)
print("tiny grid written to:", os.path.join(outdir, "grid.npz"))