# plot-run-script — untracked code needed to regenerate Fig. 1 and Fig. 3–6

Copied 2026-12-21 from `Results/phase100/` (and `Results/phase100/edge_search/`).
These files are NOT in the git tree; the tracked physics core (`bcs/`, `BCSna.py`,
`BECna.py`) stays in the repo root and is imported via the hardcoded
`ROOT = /Users/chenx825/Documents/vFRG` in `edge_search/edge_lib.py` (and the
`sys.path.insert(0, PROJECT)` lines in the top-level scripts). Sibling imports
resolve inside this folder because the `edge_search/` subfolder is preserved.

Run with the project venv: `/Users/chenx825/Documents/vFRG/.venv/bin/python`
(numpy/scipy/matplotlib). Set `MPLCONFIGDIR` to a writable dir if needed.
Data `.npz`/`.json` inputs are NOT copied here; they live under
`Results/phase100/out/...` and `Results/phase100/edge_search/...`.

## What the rescue scripts do
After the `bcs/fermion.py` Zm-dfac fix, several Fig. 1 root solves failed because
the *bracket endpoints* (taken from pre-fix records) land where the corrected flow
returns an invalid point (`find_al_edge4: no valid unfrozen seed`, or brentq
"f(a) and f(b) must have different signs") — the root itself still exists near the
old temperature. The rescue scripts re-solve each failed root with progressively
**tighter brackets** `T0*(1±eps)` centred on the stored pre-fix value `T0`
(eps = 5e-4 … 2e-2), same definitions and tol 1e-7, and write the recovered value back:
- `edge_search/rescue_anchors_tight_bracket.py` → the 18-x anchor table
  `edge_hit_temperatures.npz` (T_Al / T_bec / T_M). Recovered 10 of 11 failures
  (all except T_M at x=3.0).
- `edge_search/rescue_scan_curves_tight_bracket.py` → the densified `*_results.json`
  (bec / max / mu0 at extra x). Recovered e.g. T_bec(0.45).

## Per-figure pipeline (data → plot)
Shared flow evaluator: `sweep_grid_ext.py` (eval_bcs; ODE budget retries).

- **Fig. 1** (phase diagram, `edge_hit_temperatures.pdf`):
  1. `sweep_grid_x30.py` → `out/final100_bcs_x30/grid.npz` (100×100); `repair_bad_x30.py` cures bad cells.
  2. `compute_Tc_x35.py` (literal largest-|dN|) and `compute_Tc_x35_robust.py` (alFrozen-onset) → `out/figs_q2/Tc_localmin_x35.npz` (final = robust except idx 19,27,42 literal).
  3. `extract_panel_c_boundary.py` → `PanelC_phase_boundary.npz` (BKT boundary).
  4. anchors: `edge_search/recompute_anchors_after_fix.py` (+ `solve_anchors.py`, `scan_curves.py`, `edge_lib.py`, `maxwell_lib.py`), then the two rescue scripts → `edge_hit_temperatures.npz`.
  5. `edge_search/assemble_dense_curves.py` → `edge_hit_temperatures_dense.npz`.
  6. `edge_search/build_edge_hit_final.py` → Fig. 1 pdf/png.
- **Fig. 3** (Bose gas, `fig2` in `make_phase_figs.py`): needs a BEC grid from `sweep_grid.py`; `make_phase_figs.py` draws flows + A_l map + Prokof'ev MC line.
- **Fig. 4** (`fig7_4panel_q2.py`): reads `out/final100_bcs_x30/grid.npz` + `--tc-overlay out/figs_q2/Tc_localmin_x35.npz`; uses `make_phase_figs.py` + `sweep_grid_ext.py`.
- **Fig. 5** (`plot_Fig5a_mu_piecewise.py --all-cells`): reads grid + `extract_panel_c_boundary.py`.
- **Fig. 6** (`plot_full_range_final_linear.py`): reads `out/figs_q2/full_range_final.npz`, produced by `scan_full_range_final.py` (T=0.1,0.13), `scan_full_range_T005.py` (T=0.05), or the combined `scan_full_range_final_v2.py` (mu→1.1, fine onset clusters, ODE-budget retries).
