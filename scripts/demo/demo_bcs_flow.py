"""Minimal demo: one BCS-side vFRG flow at fixed coupling and temperature.

Reuses scripts/calc/sweep_grid.py (eval_bcs + solve_mu). Zm switch off here; set
zm=True to include the Cooper-pair mass renormalization. BCS convention: beta=2/T
with T in units of E_F. Run:  .venv/bin/python scripts/demo/demo_bcs_flow.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import _bootstrap  # noqa: E402,F401

import numpy as np
import sweep_grid as G

x, T, zm = 0.0, 0.02, False            # x = log(k_F a_F);  T in units of E_F
eb = G.x_to_eb(x)
beta = 2.0 / T                         # BCS convention: beta = 2/T
lo, hi = -0.5 * eb + 1e-7, 10.0 * G.BCS_NT * np.pi / G.BCS_MF

f = lambda m: G.eval_bcs(eb, beta, m, zm)[0]
mu, path, holes = G.solve_mu(f, None, lo, hi)
dev, a = G.eval_bcs(eb, beta, mu, zm)

print(f"BCS flow: x={x}, T={T}, Zm={zm}")
print(f"  density root mu={mu:.6g}  (sqrt(N/n)-1={dev:.2e}, path={path})")
print(f"  N={a.FinalNum():.6g}  (target n={G.BCS_NT:.6g})")
print(f"  superfluid stiffness A_l = FinalRhoSF() = {a.FinalRhoSF():.6g}")