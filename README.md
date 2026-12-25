# vFRG: Vortices Functional Renormalization Group

Python implementation of the vortices functional renormalization group for the two-dimensional Bose gas and the BEC–BCS crossover at fixed total density. The flow follows the superfluid fraction $A_{l,k}$, the quasi-condensate density $\rho_{0,k}$, the vortex fugacity $y_k$, and the fermion-pair (dimer) couplings as the momentum cutoff $\Lambda$ is lowered, and returns the total density, the infrared superfluid fraction, and the input data for the phase diagrams (BKT boundary, quasi-condensate onset, stiffness maps).

## Contents

- [What the Code Computes](#what-the-code-computes)
- [Requirements and Installation](#requirements-and-installation)
- [Quick Start](#quick-start)
- [Repository Layout](#repository-layout)
- [Physics Conventions](#physics-conventions)
- [BCS Track](#bcs-track)
- [BEC Track](#bec-track)
- [Library API](#library-api)
- [RG Sector Framework](#rg-sector-framework)
- [Adding a Coupling](#adding-a-coupling)
- [Root Shim Modules](#root-shim-modules)
- [Scripts, Data, and Figures](#scripts-data-and-figures)
- [Testing](#testing)
- [Design Invariants](#design-invariants)

## What the Code Computes

Two tracks share one package, `bcs/`:

| Track | Orchestrator | Physics |
|---|---|---|
| BCS | `BCSAction` (`bcs/bcs_action.py`) | Two-component fermions with a bosonic dimer field at fixed total density: fermion outer-layer flow and thermal boson flow, followed by an optional quantum vortex phase |
| BEC | `BECAction` (`bcs/bec_action.py`) | Pure two-dimensional Bose gas: a single quantum boson flow with the vortex sector |

Per flow:

| Quantity | Call | Returns |
|---|---|---|
| Total density (BCS track) | `BCSAction.FinalNum()` | $N_\text{tot}$ at the end of the flow (fermions plus bosons, spin factor 2) |
| Quasi-condensate density (BEC track) | `BECAction.FinalNum()` | $\rho_{0,k\to 0}$ at the end of the flow |
| Infrared superfluid fraction $A_{l,k\to 0}$ | `FinalRhoSF()` (both classes) | $A_l$ if the flow ends in the superfluid phase, $0$ otherwise |
| Chemical potential at fixed density | `bcs_findMu(...)`, `bec_findMu(...)` | Root of $N(\mu) = N_\text{target}$ |
| Phase diagram | `scripts/calc/sweep_grid*.py` | $A_l$ over a grid of $(x, T)$, stored as `grid.npz` |

The superfluid stiffness of the manuscript is built from $A_l$ and endpoint quantities: the plotted dimensionless stiffness is $2A_{l,k\to 0}\rho_{0,k\to 0}/(Z_m n_\text{tot})$.

## Requirements and Installation

- Python $\ge 3.14$ (`.python-version`).
- [uv](https://docs.astral.sh/uv/) for the environment. Dependencies: `numpy`, `scipy`, `matplotlib`, `tqdm`; `pytest` is the optional extra `dev`.

```bash
uv sync --extra dev
.venv/bin/python -c "import bcs"
```

All commands below run from the repository root with the project interpreter `.venv/bin/python`.

## Quick Start

Demo scripts (each imports `scripts/_bootstrap.py`, which resolves paths against the repository root, puts the script folders on `sys.path`, and changes the working directory to `Results/phase100/`):

```bash
.venv/bin/python scripts/demo/demo_bec_flow.py   # one BEC flow: density root and A_l
.venv/bin/python scripts/demo/demo_bcs_flow.py   # one BCS flow: density root and A_l
.venv/bin/python scripts/demo/demo_sweep.py      # tiny 4x4 BEC sweep -> Results/phase100/out/_demo_bec_tiny/grid.npz
.venv/bin/python scripts/demo/demo_plot.py       # stiffness map from Results/phase100/out/final100_bcs_x30/grid.npz
.venv/bin/python -m pytest tests/                # test suite
```

Demo outputs go to `Results/phase100/out/_demo_*` and are not manuscript data. A production $100\times100$ grid sweep takes hours; start from the demos and from `scripts/README.md`, which lists the production commands and the per-figure pipelines.

## Repository Layout

```
.
├── bcs/                       physics library
├── scripts/
│   ├── _bootstrap.py          shared path setup (ROOT, DATA, sys.path, cwd, MPLCONFIGDIR)
│   ├── demo/                  minimal runnable examples
│   ├── calc/                  grid sweeps, Tc, boundary, full-range scans
│   ├── plot/                  figure scripts (read stored data)
│   └── edge_search/           Fig. 1 edge and Maxwell equal-area pipeline
├── tests/                     pytest suite
├── Results/phase100/
│   ├── out/                   grids, column files, figures, stiffness_data/
│   └── edge_search/           edge-hit tables, scan JSON, Fig. 1 outputs
├── *.py (root)                backward-compatible shims
└── *.nb                       archived Mathematica notebooks
```

Package modules:

| Module | Role |
|---|---|
| `bcs/bcs_action.py` | `BCSAction`: thermal phase plus optional quantum phase; BCS `findMu` |
| `bcs/bec_action.py` | `BECAction`: single quantum boson flow; BEC `findMu` |
| `bcs/fermion.py` | `OuterBCSFermion`: outer-layer fermion flow ($\epsilon_f$, $g$, $h$, $\rho_F$, $Z_m$, `dfac`) |
| `bcs/thermal.py` | `ThermalBoson`: pre-condensation boson flow ($g$, $\epsilon_b$, $n_\text{thrm}$) and the condensation event |
| `bcs/quantum.py` | `QuantumAction`: quantum boson flow ($g$, $\rho$, $A_v$, $A_l$, $\iota$), healing length, termination events |
| `bcs/kt.py` | `KT`: Kosterlitz–Thouless vortex sector (`lutK`, $g_1$, ...); $g_1 = y_k$ is the vortex fugacity |
| `bcs/sector.py` | `CouplingSpec`, `RGSector`, `compose_sectors` |
| `bcs/state.py` | `RGState`: keyed coupling state and ODE-vector conversion |
| `bcs/merge_hooks.py` | post-merge corrections: $h$ renormalization, KT feed, frozen-$A_l$ mask |
| `bcs/keys.py` | `Key` enum and `key_index` |
| `bcs/distributions.py` | Fermi and Bose distribution functions `nF`, `nB` |
| `bcs/mu_root.py` | density-root helpers: warm-start bracket, walk, compressibility check |
| `bcs/mu_relax.py` | `findMu_relax_bcs`, `findMu_relax_bec`: relaxed secant root finding with branch recovery |
| `bcs/ode_integrate.py` | `solve_rg_ivp`, `solve_rg_ivp_switch`: LSODA with an RHS-evaluation budget |
| `bcs/ode_safe.py` | floor clamps, termination classification, validity checks |

## Physics Conventions

Established by `scripts/calc/sweep_grid.py`; use these when calling the library from new scripts.

- RG time $l = \log(\Lambda/k)$; the momentum shell is $k = \Lambda e^{-l}$.
- Binding energy from the coupling parameter: $\epsilon_B = \exp[2(\ln 2 - \gamma) - 2x]$, with $\gamma$ the Euler constant.
- **BCS track**: $x = \log(k_{F,n} a_F)$, $\beta = 2/T$ with $T$ in units of $E_F = k_{F,n}^2/(2m_F) = 1/2$ ($m_F = 1$, $k_{F,n} = 1$), total density $n_\text{tot} = k_{F,n}^2/(2\pi) = 1/(2\pi)$, cutoff $\Lambda = 200$, $h = 100$. The library chemical potential is $\mu$; the analysis scripts quote $\mu_F/E_F = 2\mu$.
- **BEC track**: $x = \log(k_n a_B)$, $\beta = 1/T$ where $T$ is the temperature in units of $k_n^2/m$ ($m = 1$, $k_n^2 = 1$), density $n = 1/(4\pi)$, cutoff $\Lambda = 10$.

## BCS Track

`BCSAction(eb0, beta, mu, cutoff, mf=1.0, h=100.0, max_ode_steps=None, zmSwitch=False, gorkovSwitch=False)` runs the flow at construction; observables read the stored solutions. The bare coupling is

$$ \frac{1}{g_0} = \frac{1}{\mathrm{bareInt}(\epsilon_{B,0}, m_f, \Lambda)} + \frac{\epsilon_{B,0}}{h^2}, \qquad \mathrm{bareInt}(\epsilon_B, m, \Lambda) = \left[\frac{m}{2\pi}\log\frac{\sqrt{m\epsilon_B}}{\sqrt{\Lambda^2 + m\epsilon_B}}\right]^{-1}. $$

### Flow Phases

Two stages, both LSODA with `rtol = atol = 1e-7`, `min_step = 1e-12`, $l \in [0, 20]$:

1. **Thermal phase** (`thrEqn`): sectors `OuterBCSFermion` and `ThermalBoson`, with the hook `make_h_renorm_hook_thr(h0)`. The event `ThrterminFunc` fires when $\max(-m g,\ \beta \epsilon_b/(m|g|)) + 10^{-4}$ crosses zero, where $m = m_b$ or $m_b Z_m$ when $Z_m$ flows. `becShift` is true when this event fired (`solThr.status == 1`) and the step-limit budget was not exhausted.
2. **Quantum phase** (`spfEqn`, only if `becShift`): `QuantumAction` is built from the terminal thermal state with $\rho_\text{init} = -\epsilon_b/g$, and the fermion propagators switch to BEC mode (`BECcritUpd(True)`). Sectors `[QuantumAction, OuterBCSFermion]`; hooks `[h_renorm_hook_bec, kt_hook_bec, frozen_mask_hook]`. Two terminal events: `BECterminFunc` (numerical floor on $A_v$ and $\rho$) and `ALfreezeFunc` ($A_l$ reaches `AL_FLOOR` $= 2\times10^{-4}$). When `ALfreezeFunc` fires, the integration restarts at that point in the frozen-$A_l$ limit: the small-$A_l$ RHS is used, $A_l$ is held fixed, and the vortex sector and $\iota$ are masked (`alFrozen = True`).

### Observables

- `FinalNum()` returns $2(\text{fermion number} + \text{boson number})$. On the condensed branch the boson number is the thermal `nthrm` at the end of the thermal phase plus $\max(\rho, 0)$; if the quantum integration ended by an event, the fermion number is completed from the last state by the analytic infrared terms. On the non-condensed branch, the thermal-boson number receives, when $Z_m$ flows (`zmSwitch=True`), the contribution of modes below $k_\text{end} = \Lambda e^{-l_\text{end}}$ with the renormalized dimer gap and mass.
- `FinalRhoSF()` returns $A_{l,k\to 0}$ if `becShift` is true, `solBEC.status == 0`, and the value exceeds `AL_FLOOR`; otherwise $0$.

## BEC Track

`BECAction(eb2boson0, beta, mu, m=1.0, max_ode_steps=None)`:

- cutoff hard-wired to $\Lambda = 10$; the constructor asserts $m\epsilon_{B,0} > \Lambda^2 = 100$;
- bare coupling $g_0 = [(m/2\pi)\log(\sqrt{m\epsilon_{B,0}}/\Lambda)]^{-1}$;
- initial condensate density $\rho_\text{init} = \max(\mu/g_0, 0)$;
- one `QuantumAction` with `KTSwitch=True`, composed with `kt_hook_bec`;
- LSODA on $l \in [0, 40]$ with the same tolerances; event `BECterminFunc` stops at the numerical floor (`BEC_TERM_FLOOR` $= 2\times10^{-5}$);
- `FinalNum()` returns the endpoint $\rho$; `FinalRhoSF()` returns the endpoint $A_{l,k\to 0}$, or $0$ when the flow is missing, stops at a floor, or ends with status $-1$.

## Library API

```python
from bcs import (
    BCSAction, BECAction,
    bcs_bareInt, bec_bareInt, bcs_findMu, bec_findMu,
    findMu_relax_bcs, findMu_relax_bec,
    RGState, RGSector, CouplingSpec, compose_sectors,
    Key, key_index, nB, nF, TerminationKind,
)
```

Root finders:

```python
bcs_findMu(targetNum, eb, beta, cutoff, mass, mu_guess=None,
           use_hint_cache=True, zmSwitch=False, gorkovSwitch=False)
bec_findMu(targetNum, ebBos, beta, mass, mu_guess=None, use_hint_cache=True)
```

- `bcs_findMu` brackets $\mu \in [-\epsilon_B/2 + 10^{-7},\ 10\,n_\text{target}\pi/m]$, uses `mu_root.find_mu` (local bracket around the hint, upward walk, coarse scan; a root counts only if the residual is small and the compressibility $dN/d\mu > 0$), and falls back to plain bisection. The module-level hint cache is keyed by $(eb, \Lambda, m, N_\text{target}, \mathrm{zmSwitch}, \mathrm{gorkovSwitch})$.
- `bec_findMu` brackets $\mu \in [\epsilon_B\times10^{-30},\ 0.1\epsilon_B]$ and bisects at tolerance $10^{-5}$; its hint cache is keyed by $(eb, m, N_\text{target})$.
- `findMu_relax_bcs` and `findMu_relax_bec` replace plain bisection with a relaxed secant iteration and branch recovery, under an evaluation budget (`RelaxLimits`, default `max_evals=25`).

Sweeps do not call the stock finders: for $Z_m$-on BCS flows the stock upper bracket can collapse to NaN, so `scripts/calc/sweep_grid.py` and `sweep_grid_ext.py` use their own NaN-aware, warm-started root finder. A flow that returns NaN or exhausts its ODE budget is treated as an invalid point, never as $N = 0$.

ODE budget: `max_ode_steps` caps RHS evaluations per `solve_ivp` call; the default is `DEFAULT_MAX_ODE_STEPS = 5000`. `sweep_grid_ext.py` raises it to `BCS_ODE_BUDGET = 100000` for the BCS sweeps, and `scan_full_range_final_v2.py` retries with $300\,000$, $600\,000$, and $1\,200\,000$. When the budget is exceeded, `step_limit_hit` is set and the solution is a truncated record, not a converged flow.

## RG Sector Framework

- `RGState` (`bcs/state.py`) stores coupling values in `_data` (a dict) and their ODE order in `_keys_upd`. `to_array()` and `update()` convert between the two representations; `add_by_key()` adds derivatives by name and raises on a key-set mismatch.
- `CouplingSpec(name, initial, key=None)` declares one coupling; `key` links it to a `Key` enum member.
- `RGSector` (`bcs/sector.py`) is the base class of every physics subsystem. Its constructor registers the sector's `CouplingSpec` tuple with the shared state, appending names to `_keys_upd` unless `append_keys=False`. `contribute(l, dy)` writes this sector's derivatives into a zeroed buffer; `contribute_post(l, dy)` receives the merged derivative and returns an optional correction.
- `compose_sectors(state, l, sectors, hooks=...)` loops over the sectors, merges their contributions with `add_by_key`, applies the hooks in order, then adds the `contribute_post` results, and returns the derivative vector.

Sector contribution summary:

| Sector | Module | Couplings | Derivatives written |
|---|---|---|---|
| `OuterBCSFermion` | `bcs/fermion.py` | `eb`, `ef`, `g`, `h`, `dfac`, `rhoF`, plus `Zm` when `zmSwitch=True` | fermion density, pairing, $h$, $Z_m$, `dfac`, `rhoF`, $\epsilon_f$ |
| `ThermalBoson` | `bcs/thermal.py` | `g`, `eb`, `nthrm` | $g$, $\epsilon_b$, $n_\text{thrm}$ with $n_B(\epsilon_k + \epsilon_b)$ |
| `QuantumAction` | `bcs/quantum.py` | `g`, `rho`, `avv`, `all`, `iota`, plus KT keys when `KTSwitch=True` | $\rho_{0,k}$, $g$, $A_v$, $A_l$, $\iota$; feeds the KT sector |
| `KT` | `bcs/kt.py` | `lutK`, $g_1, \dots, g_{n_\text{Max}}$ | the vortex coupling hierarchy |

The frozen-$A_l$ branch is internal to `QuantumAction`: once $A_l \le$ `AL_FLOOR`, the small-$A_l$ RHS is used, $dA_l/dl = 0$ is enforced by `frozen_mask_hook`, and the vortex sector is masked.

## Adding a Coupling

1. **Derive** the flow equation $\partial \zeta/\partial l$.
2. **Declare**: add `CouplingSpec("zeta", initial, Key.ZETA)` to the owning sector's `couplings` tuple in its `__init__`. Registration with the shared state is automatic.
3. **Flow**: write the derivative in the sector's `contribute(l, dy)`, for example `dy.data["zeta"] += ...`.
4. **Cross-sector terms**: if the derivative needs the merged result of other sectors, add it in `contribute_post()` or in a hook in `bcs/merge_hooks.py`, and pass the hook to `compose_sectors` from the orchestrator.
5. **Key enum** (`bcs/keys.py`): add an entry only if the orchestrator, an event, an observable, or a merge hook reads the coupling via `key_index(keys, Key.ZETA)`. A coupling used only inside one sector can stay a plain string (precedent: KT $g_1$).
6. **Tests**: add or extend a pytest case; `tests/test_sector.py` contains a minimal dummy-coupling example.

`compose_sectors` merges by key name, so a new coupling never has to match array positions in another derivative buffer. Keys appear in `_keys_upd` in the order the sectors are constructed.

## Root Shim Modules

| Root module | Re-exports |
|---|---|
| `BCSna.py` | `bcs.bcs_action` |
| `BECna.py` | `bcs.bec_action` |
| `outerBCS.py` | `bcs.fermion` |
| `thermBos.py` | `bcs.thermal` |
| `quantumBos.py` | `bcs.quantum` |
| `RigidBallRG.py` | `bcs.kt` |
| `parsey.py` | `bcs.state.RGState`, `parseData` |

New code should import from `bcs`. `main.py` is a placeholder. The Mathematica notebooks at the root (`newAnsatzG6-reduced.nb`, `p2Corr-recalc.nb`, `p2Correction.nb`) are not part of the Python flow.

## Scripts, Data, and Figures

- `scripts/README.md` — script layout, demo commands, sweep command line, and the per-figure data-to-plot pipeline.
- `Results/phase100/out/` — sweep directories (`grid.npz`, `col_XXX.npz`, `params.txt`), `figs_q2/`, `fig-for-prep/`, and `stiffness_data/`.
- `Results/phase100/edge_search/` — Fig. 1 tables (`edge_hit_temperatures*.npz` and `.csv`), scan JSON files, `mu_bec0_line.csv`, and `README_edge_hit.md` with the edge and Maxwell definitions.
- `Results/phase100/out/stiffness_data/README.txt` — provenance, column definitions, and masks for the stiffness-panel inputs.

Scripts resolve all paths through `scripts/_bootstrap.py`, which changes the working directory to `Results/phase100/`. Relative paths such as `out/...` inside the scripts are therefore relative to that directory, not to the repository root.

## Testing

```bash
.venv/bin/python -m pytest tests/
```

| Test file | Covers |
|---|---|
| `test_regression_bcs.py` | Fixed-parameter BCS flows: `becShift`, solution status, `FinalNum`, `FinalRhoSF`, `findMu` |
| `test_regression_bec.py` | Fixed-parameter BEC flows: status, `FinalNum`, `FinalRhoSF`, `findMu` |
| `test_findmu_warmstart.py` | `findMu` with and without a warm-start hint |
| `test_mu_root.py` | `bcs.mu_root.find_mu` bracket walk and root selection |
| `test_mu_relax.py` | Relaxed chemical-potential solvers |
| `test_ode_integrate.py` | RHS-budget wrapper |
| `test_ode_safe.py` | Clamp, termination classification, and validity helpers |
| `test_state_merge.py` | `add_by_key` ignores `_keys_upd` order |
| `test_sector.py` | Sector framework and a minimal dummy coupling |
| `test_distributions.py` | `nF`, `nB` numerical limits |

The regression tests encode stored numerical outputs; update them only when a physics or integration change is intended.

## Design Invariants

1. **Separate bare couplings.** `bcs_action.bareInt` and `bec_action.bareInt` are different functions; do not unify them.
2. **Merge by key.** Use `RGState.add_by_key` (through `compose_sectors`); never add derivative arrays positionally.
3. **One key, one owner.** Register a coupling in the sector whose `contribute` computes its derivative; a key that must be read by the orchestrator goes into `Key`.
4. **Recompute on every RHS call.** Momentum-scale and state-dependent quantities are recomputed from the current state inside each RHS call (`upd(l)`); they are not cached across calls.
5. **Invalid is not zero.** A non-finite flow or an exhausted ODE budget is an invalid point in the sweeps; only a physical normal-phase outcome sets $A_l = 0$.
6. **Frozen-$A_l$ regime.** The small-$A_l$ limit is part of the flow: $A_l$ stops at `AL_FLOOR`, its derivative is zeroed, and the vortex sector is masked.
7. **Root shims stay.** Root-level modules re-export from `bcs/` for backward compatibility.
