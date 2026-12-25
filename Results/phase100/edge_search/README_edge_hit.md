# Edge-hit temperatures for N_tot(mu_F; x, T) = n_tot

Conventions: `x = log(k_{F,n} a_F)`, `muF = mu_F/E_F = 2*mu_code`,
`N = N_tot/n_tot = (dev+1)^2`, `n_tot = k_{F,n}^2/(2 pi)`.
Everything is evaluated with `sweep_grid_ext.eval_bcs(eb(T=0), 2/T, muF/2, True)`.

## Definitions used

* **A_l-frozen left edge `mu_Al(T)`** — onset where `alFrozen` switches on,
  equivalently where the endpoint `A_l(l=20)` of the unfrozen-BEC flow reaches
  `AL_FLOOR = 2e-4` (`bcs/quantum.py`).  In practice `find_al_edge4` extrapolates
  `A_l(l=20)-AL_FLOOR` linearly to zero from the last valid unfrozen points; the
  `alFrozen` flag itself can have an invalid/hole band just above the onset.
  `T_Al(x)` solves `N(mu_Al^-(T); x, T) = 1` (left-hand limit).
* **becShift switch `mu_bec(T)`** — first jump of the thermal flow onto the
  `solThr.status == 1` BEC branch at `l = 20` (`becShift` flag).  The requested
  edge value is the **right-hand limit** `N(mu_bec^+(T))` (value immediately
  after the switch) — confirmed by the author.  `T_bec(x)` solves
  `N(mu_bec^+(T); x, T) = 1`.
* `N_edge` is evaluated using the local linear slope of `N(mu)` at the edge;
  the target accuracy is better than `1e-3` relative (most points hit
  `1 +/- 1e-5`).

## Search algorithm

1. Locate `mu_Al(T)`: check flag bracket -> binary-search the largest valid
   unfrozen point below the flag boundary -> local Newton iteration using
   `g(mu)=A_l_end(mu)-AL_FLOOR`.
2. Locate `mu_bec(T)`: bisection on the `becShift` flag with a flicker guard
   (a True point must remain True at `mu + eps`, `mu + 3 eps`).
3. Solve `F(T)=N_edge(T)-1=0` with Brent's method; warm-start each `T`
   evaluation with the edge position found at the nearest lower `T`.
4. `edge_hit_search.py` exposes this as a CLI; `edge_lib.py` holds the robust
   edge locators (`find_al_edge4`, `refine_bec2`).

## Data (`edge_hit_temperatures.csv` / `.npz`)

Rows are at the computed anchor x values spanning -1.5 to 3.0; columns:
`x, T_al, mu_al, N_left_al, N_right_al_firstfrozen, T_bec, mu_bec,
N_left_bec, N_right_bec, note`.

Selected values:

| x | T_Al/E_F | mu_Al/E_F | T_bec/E_F | mu_bec/E_F | bec drop `N_left-N_right` |
|---|---|---|---|---|---|
| -0.25 | 0.388181 | 0.958445 | 0.833926 | -0.614903 | 2.8038 |
| -0.10 | 0.288369 | 0.983030 | 0.758664 | -0.151035 | 2.8084 |
| 0.00 | 0.237128 | 0.990250 | 0.682598 | 0.111394 | 2.9452 |
| 0.25 | 0.279601 | 0.983758 | jump | 0.191747 | — |
| 0.50 | 0.249318 | 0.991543 | 0.436548 | 0.544292 | 0.7863 |
| 0.70 | 0.264354 | 0.991107 | 0.419854 | 0.756822 | 0.4392 |
| 0.90 | 0.264896 | 0.991967 | 0.380251 | 0.865846 | 0.2651 |
| 1.00 | 0.260310 | 0.992819 | 0.358008 | 0.900977 | 0.2063 |
| 1.20 | 0.244566 | 0.994868 | 0.312633 | 0.946587 | 0.1232 |
| 1.50 | 0.211332 | 0.997554 | 0.248604 | 0.980001 | 0.0559 |
| 2.00 | 0.150118 | 0.999492 | 0.161983 | 0.996420 | 0.0138 |
| 2.50 | 0.098460 | 0.999730 | 0.101769 | 0.999366 | 0.00321 |
| 3.00 | 0.061845 | 0.999776 | 0.062708 | 0.999918 | 0.00072 |

At `x=1.2`: `T_Al=0.244566`, `T_bec=0.312633`; a continuous N=1 crossing
exists between the two edges for `0.244566 < T/E_F < 0.312633` (at `T=0.3`
the crossing is at `muF~0.9808`).

## Caveats / disappearance of jumps

* For `x < -0.25` the high-temperature `becShift` right-limit stays above 1
  up to `T=1.5` in the tested range (e.g. x=-0.5: N_right(1.0)=1.1965);
  `T_bec` in the table is therefore blank there.  A steep low-T switch event
  near `T ~ 0.08-0.10` is present but its right-limit value is dominated by
  the boundary-layer numerics and does not correspond to the smooth upper
  branch.
* At `x = 0.25` (and nearby `x ~ 0.1-0.35`) the right-hand limit jumps
  discontinuously over 1: at `x=0.25`, `N_right` jumps from `0.6797` to
  `1.4333` between `T=0.42329` and `T=0.42330` (two nested switches; fine
  scan confirms a real discontinuity at `mu ~ 0.19187` followed by
  `tB: 6.35 -> 5.79`).  No continuous root exists there; the jump temperature
  is ~`0.423295`.
* Along the `T_bec` branch the becShift drop `N_left - N_right` shrinks from
  ~2.9 at x=0 to `7.2e-4` at x=3.0, i.e. below the 1e-3 tolerance for
  `x >~ 2.9`.  The `T_Al` and `T_bec` curves also converge
  (gap ~0.012 at x=2, ~0.0033 at x=2.5, ~0.00086 at x=3); within the
  requested range they do not cross, the jumps simply become tiny.  At fixed
  `x=2.0` changing T to 0.25 already makes the bec step an upward step
  (`+0.011`), i.e. the "drop" changes sign.

## Files
* `edge_hit_search.py` — CLI search algorithm.
* `edge_lib.py` — edge locators + evaluation wrapper.
* `edge_hit_temperatures.csv`, `edge_hit_temperatures.npz` — data table.
* `edge_hit_temperatures.png` / `.pdf` — figure.
* `build_edge_table.py` — writes table + figure.

## Maxwell equal-area curve T_M(x)

Definition used (equal-area count across the becShift switch):
at fixed x,T locate mu_bec, the thermal-branch crossing mu_L (N=1, mu<mu_bec)
and the BEC-branch crossing mu_R (N=1, mu>mu_bec). Define
A(x,T) = int_{mu_L}^{mu_bec^-} [N(mu)-1] dmu + int_{mu_bec^+}^{mu_R} [N(mu)-1] dmu.
T_M(x) solves A=0. It requires both N=1 crossings (thermal and BEC branches);
the two-endpoint bracket is between N_left=1 and N_right=1 at the bec edge.
Computed with Gauss-Legendre quadrature (nquad=10 per side), Brent root
temperature tolerance 5e-4 (meets the requested 1e-3 E_F).

T_M values:
x=-0.25 0.714547; -0.10 0.624616; 0.00 0.568546; 0.25 0.414480;
0.50 0.399777; 0.70 0.394744; 0.90 0.363189; 1.00 0.344371;
1.20 0.304571; 1.50 0.245392; 2.00 0.161440; 2.50 0.101689; 3.00 0.062696
(bracket [0.062683,0.062708] width 2.5e-5 at x=3).

Critical boundary note: the red cross at x=0.25, T=0.423295 is marked in the
figure as the critical boundary/jump point and a dotted vertical guide is
drawn at x=0.25. The Maxwell curve at x=0.25 is 0.414480 (below the jump);
it does not terminate at the cross. The T_M curve exists for x>=-0.25 where
the high-T bec branch is present; entries for x<-0.25 are blank.

Files added: maxwell_lib.py, maxwell_probe.py, solve_maxwell.py,
run_maxwell_scan.py, maxwell_scan.log (all raw area evaluations),
maxwell_results.json, maxwell_equal_area.csv, build_edge_table_v2.py.
Combined data (blue/red/Maxwell) is in edge_hit_temperatures.csv/.npz;
updated plot edge_hit_temperatures.png/.pdf has blue T_Al, red T_bec,
green T_M and the critical-boundary cross.

## Update: red curve through x=0.25 (new critical temperature)

The old red cross at the jump point (0.25, 0.423295) was replaced by the
lower-branch (post-internal-drop) local-minimum N=1 crossing at
x=0.25: T_cr/E_F = 0.56730, mu_F/E_F = 0.65348 (N_min = 1.0000).
At this temperature the becShift edge values are mu_bec = 0.489834,
N_left = 2.910751, N_right = 1.365280 (so the edge value is not 1;
the crossing is at the dip minimum).  In edge_hit_temperatures.csv the
x=0.25 row now uses T_bec=0.567300 and the old jump-point values are kept
in the note.  The updated figure connects the red curve smoothly through
(0.25, 0.56730) and marks it as the new critical temperature; blue T_Al
and green Maxwell T_M curves are unchanged.

## Dense curves update (2026-12-19)
The blue solid T_Al (FS-thermal dimer) line has been replaced in the diagram by the
becShift mu_F=0 line: for each x, T_mu0 solves mu_bec(T)=0 at the bec shift switch.
Plotted as a blue dashed line with square markers (style of the old dimer line but dashed).
Red (Pure-FS emergence) and green (FS-thermal Cooper / Maxwell) curves are sampled more
densely than the original 13 anchors. Data: `edge_hit_temperatures_dense.csv/.npz`
(columns x, T_Al, T_bec, T_maxwell, T_mu0) and `mu_bec0_line.csv`
(x, T_mu0, mu_bec, N_left, N_right). The gray/light-red background regions are unchanged
(they still use the underlying T_Al boundary, which is no longer drawn as a line).
