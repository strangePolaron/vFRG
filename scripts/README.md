# scripts: runs, sweeps, and figures

Runnable analysis code for the vFRG project. The physics core is the repository-root `bcs/` package (also available through the root shims `BCSna.py`, `BECna.py`, ...). This folder holds:

```
scripts/
  _bootstrap.py     shared path setup (ROOT, DATA, sys.path, MPLCONFIGDIR, cwd)
  demo/             minimal runnable examples (start here)
  calc/             data calculation: sweeps, Tc, boundary, full-range scans
  plot/             figures drawn from stored data
  edge_search/      Fig. 1 edge / Maxwell equal-area pipeline
```

## Running scripts and paths

Run from the repository root with the project environment:

```bash
.venv/bin/python scripts/<folder>/<script>.py [args]
```

Every script imports `_bootstrap.py`, which

- defines `ROOT` (repository root), `DATA` (`Results/phase100`), `DATA_EDGE` (`Results/phase100/edge_search`);
- puts `ROOT` and the `calc/`, `plot/`, `edge_search/` folders on `sys.path`, so `import sweep_grid_ext`, `import edge_lib`, `import bcs` work across folders;
- sets `MPLCONFIGDIR` to `<ROOT>/.mplcache`;
- changes the working directory to `Results/phase100/`.

Relative paths inside the scripts (such as `out/figs_q2/...`) therefore resolve inside `Results/phase100/`, not inside the folder that contains the script. The replay shell script `Results/phase100/edge_search/run_fig1_recompute.sh` is not covered by `_bootstrap.py` and contains machine-specific absolute paths; edit them before using it on another machine.

## Demos

```bash
.venv/bin/python scripts/demo/demo_bec_flow.py    # one BEC flow -> density root and A_l
.venv/bin/python scripts/demo/demo_bcs_flow.py    # one BCS flow -> density root and A_l
.venv/bin/python scripts/demo/demo_sweep.py       # tiny 4x4 BEC grid -> out/_demo_bec_tiny/grid.npz
.venv/bin/python scripts/demo/demo_plot.py        # stiffness map from an existing grid
```

Demo outputs go to `Results/phase100/out/_demo_*` and are not manuscript data. `demo_plot.py` reads `out/final100_bcs_x30/grid.npz`; build it with the Fig. 4 grid step below if it is absent.

## Sweeps (`calc/`)

### Generic sweep: `sweep_grid.py`

```text
sweep_grid.py bcs <outdir> [--nx N --ny N --tmin T0 --tmax T1 --xmin --xmax --nproc P]
                           [--zm-only --base <previous grid.npz>]
sweep_grid.py bec <outdir> [--nx N --ny N --tmin T0 --tmax T1 --xmin --xmax --nproc P]
```

- `bcs` mode stores both $Z_m$ switches per point: row 0 off, row 1 on. Arrays are shaped `(2, ny)`; `bec` mode is a single row.
- `rho` is $A_{l,k\to0} = \mathrm{FinalRhoSF()}$ (0 in the normal phase and where the BEC branch ends by event).
- `--zm-only --base <previous grid.npz>` keeps the $Z_m$-off row from a previous grid and recomputes only the $Z_m$-on row.
- Conventions are those of the root README ($x = \log(k a)$, $\epsilon_B = \exp[2(\ln 2 - \gamma) - 2x]$; BCS $\beta = 2/T$ with $T$ in units of $E_F$ and $\Lambda = 200$; BEC $\beta = 1/T$ with $T$ in units of $k_n^2/m$ and $\Lambda = 10$).

Each sweep directory contains:

| File | Content |
|---|---|
| `col_XXX.npz` | per-column arrays over $T$: `mu`, `rho`, `bec`, `lc`, `st`, `path`, `zmin` |
| `params.txt` | mode and grid extent |
| `grid.npz` | assembled `x`, `t`, and two-dimensional arrays |

Column-array meanings (from the `sweep_grid.py` docstring):

- `mu`: chemical potential root;
- `rho`: $A_{l,k\to0}$ from `FinalRhoSF()`;
- `bec`: 1 if the thermal flow reached the BEC branch;
- `lc`: $\log(\Lambda/k_c)$, the Thouless scale where the thermal flow stopped (20 if it never stopped early);
- `st`: 0 ok, 2 no density root ($|\text{dev}| > 10\%$), 4 invalid flow at the root, 5 stiff point with $5\% < |\text{dev}| \le 10\%$; where $\text{dev} = \sqrt{N/n_\text{tot}} - 1$;
- `path`: 0 bracketed around the warm-start hint, 1 wide scan;
- `zmin`: minimum of $Z_m$ along the BEC flow ($Z_m$-on row only).

### Sweep-grade evaluator: `sweep_grid_ext.py`

Same command line as `sweep_grid.py`. Its `eval_bcs` is the shared evaluator imported by the Tc, Fig. 1, and full-range scripts. It raises the BCS RHS budget to `BCS_ODE_BUDGET = 100000` and reads `VFRG_GORKOV` from the environment (default `0`; set `VFRG_GORKOV=1` to include the Gorkov correction).

### Grid builders

- `sweep_grid_x30.py <outdir>` — Fig. 4 grid: $Z_m$-on only, defaults $x \in [-1.5, 3.0]$, $T \in [10^{-4}, 0.225]$, $100\times100$, rightmost-root rule; reads the Tc values from `out/figs_q2/Tc_localmin_x35.npz` (`X_TC_END` $= 2.8434\ldots$).
- `repair_bad_x30.py [outdir] [--slowdir ...] [--nproc P] [--assemble-only]` — retries bad cells of the x30 grid with several hints and dense scans.
- The kept grids under `Results/phase100/out/` are `final100_bcs_x30` ($x \in [-1.5, 3.0]$), `final100_bcs_q2_warm` ($x \in [-1.5, 2.0]$), `final100_bcs_x35` ($x \in [-1.5, 3.5]$), and `final100_bec` ($x \in [-12, -4]$, $T \in [0.04, 0.14]$); all three BCS grids cover $T \in [10^{-4}, 0.225]$.

## Per-figure pipeline (data to plot)

### Fig. 1 (phase diagram: edge-hit temperatures and Maxwell line)

1. Grid: `calc/sweep_grid_x30.py` -> `out/final100_bcs_x30/grid.npz`; cure bad cells with `calc/repair_bad_x30.py`.
2. Tc map: `calc/compute_Tc_x35.py` (literal largest-jump criterion) writes `out/figs_q2/Tc_localmin_x35.npz`; `calc/compute_Tc_x35_robust.py` (onset of the $A_l$-frozen band) writes `out/figs_q2/Tc_localmin_x35_robust.npz`. The final overlay `out/figs_q2/Tc_localmin_x35.npz` is composed from both: robust values with three columns replaced by literal values; see `Results/phase100/robust_Tc_choice.md`.
3. Panel C boundary: `calc/extract_panel_c_boundary.py [--grid ...] [--out ...] [--name ...]` -> `PanelC_phase_boundary.npz`, `.csv`, and diagnostic `.pdf/.png` (default output `out/figs_q2_x30`; `build_edge_hit_final.py` reads the copy in `out/fig-for-prep/`).
4. Anchors: `edge_search/recompute_anchors_after_fix.py` (writes `edge_hit_temperatures_new.npz`) with `solve_anchors.py`, `scan_curves.py`, `edge_lib.py`, `maxwell_lib.py`; `rescue_anchors_tight_bracket.py` and `rescue_scan_curves_tight_bracket.py` re-solve failed roots with tighter brackets. The shell script `Results/phase100/edge_search/run_fig1_recompute.sh` replays the whole recompute sequence and moves the new table into `edge_hit_temperatures.npz`.
5. Dense curves: `edge_search/assemble_dense_curves.py` -> `edge_hit_temperatures_dense.npz/.csv` and `mu_bec0_line.csv`.
6. Figure: `edge_search/build_edge_hit_final.py` -> `edge_hit_temperatures.pdf/.png` (plus copies in `out/fig-for-prep/`).

The definitions behind the edge temperatures ($T_{A_l}$, $T_\text{bec}$, $T_M$, $T_{\mu=0}$) and the column layout are documented in `Results/phase100/edge_search/README_edge_hit.md`.

### Fig. 3 (BEC flows and stiffness map)

`plot/make_phase_figs.py <bec grid> fig2` renders the BEC phase-diagram figure (`Fig2_BEC.pdf/.png`). It needs a BEC grid whose $T$ range brackets the superfluid-to-normal transition; re-sweep with `calc/sweep_grid.py bec` to obtain one. The kept low-$T$ `out/final100_bec` grid spans $T \in [0.04, 0.14]$ only.

### Fig. 4 (BCS flows and stiffness maps)

`plot/fig7_4panel_q2.py --grid out/final100_bcs_x30/grid.npz --tc-overlay out/figs_q2/Tc_localmin_x35.npz --out out/figs_q2` renders the four-panel figure (internal name `Fig7_q2`; script default grid is `out/final100_bcs_q2_warm/grid.npz`, default output `out/figs_q2`). Optional panels: `--panel-e {zm,xi,none}`, `--panel-f {mu,none}`, `--overlay-nobec`, `--no-flows`.

The stiffness-panel inputs and their provenance are described in `Results/phase100/out/stiffness_data/README.txt`.

### Fig. 5 (chemical potential map)

`plot/plot_Fig5a_mu_piecewise.py` reads `out/final100_bcs_x30/grid.npz` and writes to `out/fig-for-prep/`. Pass `--all-cells` to include the normal phase in the mask.

### Fig. 6 (density, quasi-condensate, and stiffness versus $\mu_F$)

- Data: `calc/scan_full_range_final.py` and `calc/scan_full_range_T005.py` write `out/figs_q2/full_range_final.npz`; `calc/scan_full_range_final_v2.py` writes `out/figs_q2/full_range_final_v2.npz` (extended $\mu_F/E_F$ range and fine clusters around the stiffness onset).
- Plot: `plot/plot_full_range_final_linear.py` reads `out/figs_q2/full_range_final.npz` and writes `out/figs_q2/N_vs_mu_x1.2_T010_T013_final_quantities_linear.pdf/.png`.

## Notes

- The BCS sweeps do not use the stock `bcs_findMu` bracket: a NaN-aware, warm-started root finder is used instead (`sweep_grid.py` docstring explains why).
- `make_phase_figs.py` also accepts `fig3off`/`fig3on` (BCS phase diagram, $Z_m$ off/on) and `fig4off`/`fig4on` (BCS chemical-potential map, $Z_m$ off/on).
- Figure scripts named `fig7_*` keep their original internal names; they produce the manuscript's Fig. 4.
- The rescue scripts read the archived `preZmfix_261221/` records when present (restore from the `.nosync` archive if needed).
