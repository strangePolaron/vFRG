# scripts — tidied run / plot / demo code

All runnable code lives here, organised by use. Paths are resolved by
`_bootstrap.py` against the workspace root, so nothing hardcodes an absolute
location. Data stays in `Results/phase100/` (grids under `out/`, Fig. 1 edge data
under `edge_search/`); importing `_bootstrap` chdir's there so legacy relative
`out/...` paths keep working.

Run everything with the project venv:

    .venv/bin/python scripts/<folder>/<script>.py ...

## Layout

    scripts/
      _bootstrap.py        shared path setup (ROOT, DATA, sys.path, MPLCONFIGDIR, cwd)
      demo/                minimal runnable examples (start here)
      calc/                data calculation: sweeps, Tc, boundary, full-range scans
      plot/                figure plotting from the calculated data
      edge_search/         Fig. 1 edge / anchor pipeline (self-contained subfolder)

`calc/` is self-contained; `plot/` and `edge_search/` import from `calc/`
(`_bootstrap` puts all folders on `sys.path`). The physics core is the repo-root
`bcs/` package (with the `BCSna.py` / `BECna.py` shims).

## Demos (minimal, run in seconds)

    .venv/bin/python scripts/demo/demo_bec_flow.py    # one BEC flow -> stiffness
    .venv/bin/python scripts/demo/demo_bcs_flow.py    # one BCS flow -> stiffness
    .venv/bin/python scripts/demo/demo_sweep.py       # tiny 4x4 BEC grid -> grid.npz
    .venv/bin/python scripts/demo/demo_plot.py        # stiffness phase map from a grid

Demo outputs go to `Results/phase100/out/_demo_*` (not manuscript data).

## Per-figure pipeline (data -> plot)

Shared flow evaluator: `calc/sweep_grid_ext.py` (`eval_bcs`, ODE-budget retries).

- **Fig. 1** (phase diagram):
  1. `calc/sweep_grid_x30.py` -> `out/final100_bcs_x30/grid.npz` (100x100);
     `calc/repair_bad_x30.py` cures bad cells.
  2. `calc/compute_Tc_x35.py` (literal) and `calc/compute_Tc_x35_robust.py`
     (alFrozen-onset) -> `out/figs_q2/Tc_localmin_x35.npz`.
  3. `calc/extract_panel_c_boundary.py` -> `PanelC_phase_boundary.npz` (BKT boundary).
  4. anchors: `edge_search/recompute_anchors_after_fix.py` (+ `solve_anchors.py`,
     `scan_curves.py`, `edge_lib.py`, `maxwell_lib.py`), then the two rescue scripts
     -> `edge_hit_temperatures.npz`.
  5. `edge_search/assemble_dense_curves.py` -> `edge_hit_temperatures_dense.npz`.
  6. `edge_search/build_edge_hit_final.py` -> Fig. 1 pdf/png.
- **Fig. 3** (Bose gas): `plot/make_phase_figs.py <bec grid> fig2`. Needs a BEC grid
  from `calc/sweep_grid.py bec` whose T-range spans the transition.
- **Fig. 4**: `plot/fig7_4panel_q2.py --grid out/final100_bcs_x30/grid.npz
  --tc-overlay out/figs_q2/Tc_localmin_x35.npz --out out/figs_q2`.
- **Fig. 5**: `plot/plot_Fig5a_mu_piecewise.py --all-cells`.
- **Fig. 6**: `plot/plot_full_range_final_linear.py` reads
  `out/figs_q2/full_range_final.npz`, produced by `calc/scan_full_range_final.py`,
  `calc/scan_full_range_T005.py`, or `calc/scan_full_range_final_v2.py`.

## Notes

- The rescue scripts (`edge_search/rescue_*`) re-solve failed roots with tighter
  brackets; `rescue_scan_curves_tight_bracket.py` also reads the archived
  `preZmfix_261221/` records (restore from the `.nosync` archive if needed).
- `make_phase_figs.py fig2` (Bose gas) requires a BEC grid whose temperature range
  brackets the superfluid->normal transition; the kept low-T `final100_bec` grid
  (T=0.04-0.14) does not, so re-sweep with a wider T-range to regenerate Fig. 3.