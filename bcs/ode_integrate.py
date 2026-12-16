"""RG flow ODE integration with a configurable RHS evaluation budget.

Each ``solve_ivp`` call in ``BECAction`` / ``BCSAction`` routes through
``solve_rg_ivp``, which stops integration when ``max_ode_steps`` RHS
evaluations are exceeded (default ``DEFAULT_MAX_ODE_STEPS`` = 5000).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import scipy.integrate as itg

DEFAULT_MAX_ODE_STEPS = 5000


class OdeStepLimitError(Exception):
    """RHS evaluation budget for one ``solve_ivp`` call exceeded."""

    def __init__(self, count: int):
        self.count = count
        super().__init__(f"ODE RHS limit exceeded ({count} evaluations)")


@dataclass(frozen=True)
class RgOdeResult:
    sol: Any
    step_limit_hit: bool
    nfev: int


class _CountingRhs:
    def __init__(self, fun: Callable, limit: int):
        self.fun = fun
        self.limit = limit
        self.count = 0
        self.last_t: float | None = None
        self.last_y: np.ndarray | None = None

    def __call__(self, t: float, y: np.ndarray) -> np.ndarray:
        self.count += 1
        if self.count > self.limit:
            raise OdeStepLimitError(self.count)
        out = self.fun(t, y)
        self.last_t = float(t)
        self.last_y = np.asarray(y, dtype=float).copy()
        return out


def _failed_solution(
    y0: np.ndarray,
    t0: float,
    counter: _CountingRhs,
    *,
    message: str = "step limit",
) -> SimpleNamespace:
    if counter.last_y is not None:
        y = counter.last_y.reshape(-1, 1)
        t = np.array([counter.last_t if counter.last_t is not None else t0], dtype=float)
    else:
        y = np.asarray(y0, dtype=float).reshape(-1, 1)
        t = np.array([t0], dtype=float)
    return SimpleNamespace(
        t=t,
        y=y,
        sol=None,
        t_events=None,
        y_events=None,
        nfev=counter.count,
        njev=0,
        nlu=0,
        status=-1,
        message=message,
        success=False,
    )


def solve_rg_ivp(
    fun: Callable,
    t_span: tuple[float, float],
    y0: np.ndarray | list[float],
    *,
    events=None,
    max_ode_steps: int = DEFAULT_MAX_ODE_STEPS,
    method: str = "LSODA",
    rtol: float = 1e-7,
    atol: float = 1e-7,
    min_step: float = 1e-12,
    **kwargs: Any,
) -> RgOdeResult:
    """Integrate an RG flow with a hard cap on RHS evaluations."""
    counter = _CountingRhs(fun, max_ode_steps)
    t_span = (float(t_span[0]), float(t_span[1]))
    y0_arr = np.asarray(y0, dtype=float)
    try:
        sol = itg.solve_ivp(
            counter,
            t_span,
            y0_arr,
            method=method,
            rtol=rtol,
            atol=atol,
            min_step=min_step,
            events=events,
            **kwargs,
        )
        nfev = int(getattr(sol, "nfev", counter.count))
        return RgOdeResult(sol=sol, step_limit_hit=False, nfev=nfev)
    except OdeStepLimitError:
        sol = _failed_solution(y0_arr, t_span[0], counter)
        return RgOdeResult(sol=sol, step_limit_hit=True, nfev=counter.count)


def solve_rg_ivp_switch(
    fun: Callable,
    t_span: tuple[float, float],
    y0: np.ndarray | list[float],
    *,
    events,
    switch_event_index: int,
    restart_events=None,
    switch_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    fallback_tol: float | None = None,
    max_ode_steps: int = DEFAULT_MAX_ODE_STEPS,
    method: str = "LSODA",
    rtol: float = 1e-7,
    atol: float = 1e-7,
    min_step: float = 1e-12,
    **kwargs: Any,
) -> RgOdeResult:
    """Integrate, then restart once when one designated event fires.

    The RHS is left untouched.  When ``events[switch_event_index]`` fires, the
    ending ``(t, y)`` of the first solve is used as the initial condition of a
    second solve with ``restart_events``.  This lets the RHS flip an internal
    branch flag (for example the frozen-A_l regime) without asking the
    integrator to step across the discontinuity.
    """
    first = solve_rg_ivp(
        fun,
        t_span,
        y0,
        events=events,
        max_ode_steps=max_ode_steps,
        method=method,
        rtol=rtol,
        atol=atol,
        min_step=min_step,
        **kwargs,
    )
    sol1 = first.sol
    t_events = getattr(sol1, "t_events", None)
    t_sw: float | None = None
    y_sw: np.ndarray | None = None
    if (
        t_events is not None
        and len(t_events) > switch_event_index
        and len(t_events[switch_event_index]) > 0
    ):
        t_sw = float(t_events[switch_event_index][0])
        y_sw = np.asarray(sol1.y_events[switch_event_index][0], dtype=float).copy()
    elif first.step_limit_hit and fallback_tol is not None:
        # The flow stalled just above the switch boundary without an accepted
        # event crossing.  If it is numerically on the boundary, treat it as
        # having reached the switch and restart from the last available state.
        t_end = float(sol1.t[-1])
        y_end = np.asarray(sol1.y[:, -1], dtype=float)
        ev = np.asarray(events[switch_event_index](t_end, y_end), dtype=float)
        if ev.size == 1 and np.isfinite(ev).all() and abs(float(ev.reshape(-1)[0])) <= fallback_tol:
            t_sw = t_end
            y_sw = y_end.copy()
    if t_sw is None or y_sw is None:
        return first
    if switch_transform is not None:
        y_sw = np.asarray(switch_transform(y_sw), dtype=float)
    second = solve_rg_ivp(
        fun,
        (t_sw, float(t_span[1])),
        y_sw,
        events=restart_events,
        max_ode_steps=max_ode_steps,
        method=method,
        rtol=rtol,
        atol=atol,
        min_step=min_step,
        **kwargs,
    )
    sol2 = second.sol
    sol = SimpleNamespace(
        t=np.concatenate([sol1.t[:-1], sol2.t]),
        y=np.concatenate([sol1.y[:, :-1], sol2.y], axis=1),
        status=sol2.status,
        message=getattr(sol2, "message", ""),
        t_events=[],
        y_events=[],
    )
    return RgOdeResult(
        sol=sol,
        step_limit_hit=second.step_limit_hit,
        nfev=first.nfev + second.nfev,
    )
