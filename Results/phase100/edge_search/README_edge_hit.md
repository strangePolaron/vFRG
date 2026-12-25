# Edge-hit temperatures for $N_\text{tot}(\mu_F; x, T) = n_\text{tot}$

Temperature curves of the Fig. 1 phase diagram, computed from the BCS flow as the temperature at which the normalized density $N = N_\text{tot}/n_\text{tot}$ reaches 1 at a phase-switch edge.

Conventions: $x = \log(k_{F,n} a_F)$, $\mu_F/E_F = 2\mu_\text{code}$, $N = N_\text{tot}/n_\text{tot} = (\text{dev}+1)^2$, $n_\text{tot} = k_{F,n}^2/(2\pi)$. Everything is evaluated with `sweep_grid_ext.eval_bcs(eb(T=0), 2/T, muF/2, True)`.

## Definitions

- **$A_l$-frozen left edge $\mu_{A_l}(T)$**: the onset where `alFrozen` switches on, equivalently where the endpoint $A_l(l=20)$ of the unfrozen-BEC flow reaches `AL_FLOOR` $= 2\times10^{-4}$ (`bcs/quantum.py`). In practice `find_al_edge4` extrapolates $A_l(l=20) - \text{AL\_FLOOR}$ linearly to zero from the last valid unfrozen points, because the `alFrozen` flag itself can have an invalid or hole band just above the onset. $T_{A_l}(x)$ solves $N(\mu_{A_l}^-(T); x, T) = 1$ (left-hand limit).
- **`becShift` switch $\mu_\text{bec}(T)$**: the first jump of the thermal flow onto the `solThr.status == 1` BEC branch at $l = 20$ (`becShift` flag). The edge value is the **right-hand limit** $N(\mu_\text{bec}^+(T))$ (value immediately after the switch), confirmed by the author. $T_\text{bec}(x)$ solves $N(\mu_\text{bec}^+(T); x, T) = 1$.
- $N_\text{edge}$ is evaluated using the local linear slope of $N(\mu)$ at the edge; the target accuracy is better than $10^{-3}$ relative (most points hit $1 \pm 10^{-5}$).

## Search algorithm

1. Locate $\mu_{A_l}(T)$: check the flag bracket, binary-search the largest valid unfrozen point below the flag boundary, then run a local Newton iteration on $g(\mu) = A_l^\text{end}(\mu) - \text{AL\_FLOOR}$.
2. Locate $\mu_\text{bec}(T)$: bisection on the `becShift` flag with a flicker guard (a True point must remain True at $\mu + \epsilon$ and $\mu + 3\epsilon$).
3. Solve $F(T) = N_\text{edge}(T) - 1 = 0$ with Brent's method; warm-start each $T$ evaluation with the edge position found at the nearest lower $T$.
4. `edge_lib.py` holds the edge locators (`find_al_edge4`, `refine_bec2`) and the evaluation wrapper (`evaluate`, `eb_of`); `scan_curves.py` and `solve_anchors.py` drive the root searches.

## Maxwell equal-area curve $T_M(x)$

At fixed $(x, T)$ locate the thermal-branch crossing $\mu_L$ ($N = 1$, $\mu < \mu_\text{bec}$), the switch $\mu_\text{bec}$, and the BEC-branch crossing $\mu_R$ ($N = 1$, $\mu > \mu_\text{bec}$), and define the equal-area count

$$ A(x, T) = \int_{\mu_L}^{\mu_\text{bec}^-} [N(\mu) - 1]\,\mathrm{d}\mu + \int_{\mu_\text{bec}^+}^{\mu_R} [N(\mu) - 1]\,\mathrm{d}\mu . $$

$T_M(x)$ solves $A(x, T) = 0$, i.e. equal areas above and below the target line $N = 1$ across the `becShift` switch. The two-endpoint bracket lies between $N_\text{left} = 1$ and $N_\text{right} = 1$ at the bec edge. Computed with Gauss–Legendre quadrature ($n_\text{quad} = 10$ per side) and Brent root finding in temperature at tolerance $5\times10^{-4}$ (meets the requested $10^{-3}\,E_F$).

$T_M(x)$ exists for $x \ge -0.25$, where the high-$T$ bec branch is present; entries for $x < -0.25$ are blank.

## Data files

| File | Content |
|---|---|
| `edge_hit_temperatures.npz` | **Authoritative anchor table** (recomputed 2026-12-21): arrays `cols`, `data` (18 rows $\times$ 10 columns), `notes` |
| `edge_hit_temperatures.csv` | Earlier anchor snapshot with the same columns plus `note`; it was not regenerated after the 2026-12-21 recompute, so a few values differ from the npz (for example $T_{A_l}$ at $x = 0.25$) |
| `edge_hit_temperatures_dense.npz`, `.csv` | Dense curves (2026-12-19): columns `x`, `T_Al`, `T_bec`, `T_maxwell`, `T_mu0` (39 $x$ points) |
| `mu_bec0_line.csv` | $\mu_F = 0$ line at the becShift switch: `x`, `T_mu0`, `mu_bec`, `N_left`, `N_right` |
| `maxwell_equal_area.csv` | `x`, `T_maxwell`, `note` |
| `edge_hit_temperatures.pdf`, `.png` | Fig. 1 diagram (also copied to `out/fig-for-prep/`) |

Anchor columns of the npz: `x, T_al, mu_al, N_left_al, N_right_al_firstfrozen, T_bec, mu_bec, N_left_bec, N_right_bec, T_maxwell` (chemical potentials in units of $E_F$). The CSV carries the same ten columns plus `note`.

## Current anchor values

Taken from `edge_hit_temperatures.npz`; all temperatures in units of $E_F$. The last column is the `becShift` drop $N_\text{left} - N_\text{right}$.

| $x$ | $T_{A_l}$ | $\mu_{A_l}$ | $T_\text{bec}$ | $\mu_\text{bec}$ | $T_M$ | $N_\text{left} - N_\text{right}$ |
|---|---|---|---|---|---|---|
| -0.25 | 0.388110 | 0.958185 | 0.835027 | -0.612654 | 0.714544 | 2.808 |
| -0.10 | 0.288306 | 0.982975 | 0.758661 | -0.151041 | 0.624571 | 2.808 |
| 0.00 | 0.237066 | 0.990057 | 0.682566 | 0.111004 | 0.568493 | 2.945 |
| 0.25 | 0.278974 | 0.983885 | 0.567304 | 0.489849 | 0.414362 | 1.547 |
| 0.50 | 0.248354 | 0.991667 | 0.437350 | 0.546553 | 0.399791 | 0.7826 |
| 0.70 | 0.263651 | 0.991211 | 0.419920 | 0.757061 | 0.394780 | 0.4414 |
| 0.90 | 0.264450 | 0.992033 | 0.380158 | 0.865492 | 0.363253 | 0.2658 |
| 1.00 | 0.259958 | 0.992869 | 0.357942 | 0.900687 | 0.344442 | 0.2061 |
| 1.20 | 0.244346 | 0.994894 | 0.312624 | 0.946565 | 0.304672 | 0.1238 |
| 1.50 | 0.211225 | 0.997560 | 0.248604 | 0.979981 | 0.245294 | 0.05566 |
| 2.00 | 0.150088 | 0.999491 | 0.161985 | 0.996452 | 0.161521 | 0.0138 |
| 2.50 | 0.098452 | 0.999732 | 0.101769 | 0.999357 | 0.101638 | 0.003211 |
| 3.00 | 0.061841 | 0.999744 | 0.062708 | 0.999917 | 0.062696 | 0.0007187 |

At $x = 1.2$: $T_{A_l} = 0.244346$, $T_\text{bec} = 0.312624$; a continuous $N = 1$ crossing exists between the two edges for $0.244346 < T/E_F < 0.312624$ (at $T = 0.3$ the crossing is at $\mu_F \approx 0.9808$).

## Caveats and special points

- **Absent high-$T$ bec branch.** For $x \le -0.5$ (rows $x = -1.5, \dots, -0.5$ of the npz) the notes read "T_bec high-T branch absent": the high-temperature `becShift` right-limit stays above 1 in the tested range, so $T_\text{bec}$ and $T_M$ are blank. A steep low-$T$ switch event near $T \sim 0.08$–$0.10$ is present but its right-limit value is dominated by boundary-layer numerics and does not correspond to the smooth upper branch.
- **Special point at $x = 0.25$.** In the original anchor scan the `becShift` edge jumped discontinuously over 1: $N_\text{right}$ ran from $0.6797$ to $1.4333$ between $T = 0.42329$ and $0.42330$, with jump temperature about $0.423295$. Because no continuous root exists at the edge, the table uses the lower-branch (post-internal-drop) local-minimum $N = 1$ crossing instead: $T_\text{cr}/E_F = 0.567304$, $\mu_F/E_F = 0.489849$. At this temperature the edge values are $\mu_\text{bec} = 0.489849$, $N_\text{left} = 2.91081$, $N_\text{right} = 1.36336$; the crossing is at the dip minimum, not at the edge value 1. Earlier versions of the figure marked the jump point $(0.25, 0.423295)$ with a red cross; the current red curve connects smoothly through $(0.25, 0.567304)$.
- **Curves converge at large $x$.** Along the $T_\text{bec}$ branch the `becShift` drop $N_\text{left} - N_\text{right}$ shrinks from about 2.9 at $x = 0$ to $7.19\times10^{-4}$ at $x = 3.0$, below the $10^{-3}$ tolerance for $x \gtrsim 2.9$. The $T_{A_l}$ and $T_\text{bec}$ curves also converge (gap about $0.0119$ at $x = 2.0$, $0.0033$ at $x = 2.5$, $0.00087$ at $x = 3.0$); within the requested range they do not cross, the jumps simply become tiny. The same holds for $T_M$: at $x = 3.0$ it agrees with $T_\text{bec}$ to $1.2\times10^{-5}$ (bracket $[0.062683, 0.062708]$, width $2.5\times10^{-5}$).
- **$x = 0.25$ and the Maxwell curve.** $T_M(0.25) = 0.414362$, below the old jump point; the $T_M$ curve does not terminate at that cross.

## Dense curves (2026-12-19)

- The blue solid $T_{A_l}$ ("FS-thermal dimer") line was replaced in the diagram by the `becShift` $\mu_F = 0$ line: for each $x$, $T_{\mu 0}$ solves $\mu_\text{bec}(T) = 0$ at the becShift switch. It is drawn as a blue dashed line with square markers.
- The red (Pure-FS emergence) and green (FS-thermal Cooper / Maxwell) curves are sampled more densely than the original 13 anchors. Data: `edge_hit_temperatures_dense.csv/.npz` (columns `x, T_Al, T_bec, T_maxwell, T_mu0`) and `mu_bec0_line.csv` (`x, T_mu0, mu_bec, N_left, N_right`).
- The gray/light-red background regions are unchanged: they still use the underlying $T_{A_l}$ boundary, which is no longer drawn as a line.

## Scripts

The Python scripts in the table live in `scripts/edge_search/`; run them with `.venv/bin/python` from the repository root (each imports `scripts/_bootstrap.py`, which changes the working directory to `Results/phase100/`). The pipeline order is summarized in `scripts/README.md`.

| Script | Role |
|---|---|
| `edge_lib.py` | edge locators (`find_al_edge4`, `refine_bec2`) and the evaluation wrapper |
| `maxwell_lib.py` | Maxwell equal-area helpers (`maxwell_area`, crossings, quadrature) |
| `solve_anchors.py` | solve anchor jobs from a JSON spec on the command line; appends to `anchors_results.json` |
| `scan_curves.py --spec <json> --out <json>` | scan/densify curves (`densify*`, `green_fix*`, `mu0*` result files) |
| `recompute_anchors_after_fix.py` | recompute the 18 anchors with the corrected `bcs/fermion.py`; writes `edge_hit_temperatures_new.npz` and `anchors_recompute_report.json` |
| `rescue_anchors_tight_bracket.py` | re-solve failed anchors with tighter brackets; updates `edge_hit_temperatures.npz` and the report |
| `rescue_scan_curves_tight_bracket.py` | re-solve failed curve points with tighter brackets; updates the result JSON files |
| `run_maxwell_scan.py` | batch Maxwell scan; writes `maxwell_results.json` |
| `solve_maxwell.py` | single-point Maxwell solve (`--x --lo --hi --guess`) |
| `assemble_dense_curves.py` | assemble the dense curves and the $\mu_F = 0$ line from the scan results |
| `build_edge_hit_final.py` | render `edge_hit_temperatures.pdf/.png` and copy them to `out/fig-for-prep/` |

The replay shell script `run_fig1_recompute.sh` lives in this directory (`Results/phase100/edge_search/`), not in `scripts/edge_search/`; it contains machine-specific absolute paths and should be edited before use on another machine.
