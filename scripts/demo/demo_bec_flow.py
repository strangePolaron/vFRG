"""Minimal demo: one BEC-side vFRG flow at fixed coupling and temperature.

Reuses the production calculator (scripts/calc/sweep_grid.py): solve the density
root mu, then read the infrared superfluid stiffness A_{l,k->0} = FinalRhoSF().
Run:  .venv/bin/python scripts/demo/demo_bec_flow.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import _bootstrap  # noqa: E402,F401

import numpy as np
import sweep_grid as G

x, T = -5.0, 0.05                      # x = log(k_n a_B);  T = m T / k_n^2
eb = G.x_to_eb(x)                      # eb = exp(C - 2x),  C = 2(ln2 - gamma)
beta = 1.0 / T                         # BEC convention: beta = 1/T
lo, hi = eb * 1e-30, eb * 1e-1         # BEC density-root bracket (as in bec_column)

f = lambda m: G.eval_bec(eb, beta, m)[0]
mu, path, holes = G.solve_mu(f, None, lo, hi)
dev, a = G.eval_bec(eb, beta, mu)

print(f"BEC flow: x={x}, T={T}, eb={eb:.4g}")
print(f"  density root mu={mu:.6g}  (sqrt(N/n)-1={dev:.2e}, path={path})")
print(f"  N={a.FinalNum():.6g}  (target n={G.BEC_NT:.6g})")
print(f"  superfluid stiffness A_l = FinalRhoSF() = {a.FinalRhoSF():.6g}")
print("  -> finite A_l: superfluid;  A_l=0: normal (vortices unbound)")