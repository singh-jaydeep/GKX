"""IMEX nonlinear solve policies.

The public nonlinear facade builds operators and diagnostics.  This module owns
the small, reusable fixed-point predictor and GMRES solve step used by cached
and diagnostic IMEX paths.
"""

from __future__ import annotations

import dataclasses
import os
import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass
from functools import partial
from solvax import KrylovSolution, gmres, linear_solve
from typing import Any, Callable, NamedTuple, Sequence, cast
from gkx.diagnostics_contract import CHAIN_RESIDUAL_GATE
from gkx.solvers.linear.implicit import (
    ImplicitSolveStats,
    _GmresStatus,
    _empty_implicit_solve_stats,
    _fold_implicit_solve_stats,
    _gmres_iteration_budget,
)
from gkx.solvers.nonlinear.explicit import (
    _SSPX3_ADT,
    _SSPX3_W1,
    _SSPX3_W2,
    _SSPX3_W3,
    cached_jit,
)

LinearRhsFn = Callable[..., tuple[jnp.ndarray, object]]
MatvecFn = Callable[[jnp.ndarray], jnp.ndarray]
FieldSolveFn = Callable[..., object]
NonlinearTermKernel = Callable[..., jnp.ndarray]
NonlinearTermFn = Callable[[jnp.ndarray], jnp.ndarray]
PreconditionerFn = Callable[[jnp.ndarray], jnp.ndarray]
ProjectFn = Callable[[jnp.ndarray], jnp.ndarray]
SolveStepFn = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
OperatorBuilderFn = Callable[..., Any]
DiagnosticFn = Callable[..., Any]
CollisionSplitFn = Callable[[jnp.ndarray, Any, jnp.ndarray, str], jnp.ndarray]
DiagnosticScanOutput = tuple[jnp.ndarray, tuple[Any, Any]]
CachedImexCarry = tuple[jnp.ndarray, ImplicitSolveStats]


def imex_fixed_point_guess(
    G_in: jnp.ndarray,
    G_rhs: jnp.ndarray,
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: Any,
    params: Any,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
) -> jnp.ndarray:
    """Build the fixed-point predictor used as the GMRES initial guess."""

    def body(_i, g):
        dG, _fields = linear_rhs_fn(
            g, cache, params, linear_cfg, external_phi=external_phi
        )
        g_next = G_rhs + dt_val * dG
        return (1.0 - implicit_relax) * g + implicit_relax * g_next

    return jax.lax.fori_loop(0, max(int(implicit_iters), 0), body, G_in)


def _imex_gmres_solver(
    G_in: jnp.ndarray,
    G_rhs: jnp.ndarray,
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None,
) -> Callable[[MatvecFn, jnp.ndarray], KrylovSolution]:
    """Return the predictor-seeded FGMRES solve shared by both IMEX step forms."""

    restart, max_restarts = _gmres_iteration_budget(implicit_maxiter, implicit_restart)

    G_guess = imex_fixed_point_guess(
        G_in,
        G_rhs,
        linear_rhs_fn=linear_rhs_fn,
        cache=cache,
        params=params,
        linear_cfg=linear_cfg,
        external_phi=external_phi,
        dt_val=dt_val,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
    )

    def solve(operator: MatvecFn, rhs: jnp.ndarray) -> KrylovSolution:
        return gmres(
            operator,
            rhs,
            x0=G_guess.reshape(-1),
            precond=precond_op,
            restart=restart,
            rtol=implicit_tol,
            atol=0.0,
            max_restarts=max_restarts,
        )

    return solve


def solve_imex_step(
    G_in: jnp.ndarray,
    G_rhs: jnp.ndarray,
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    matvec: MatvecFn,
    shape: tuple[int, ...],
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None = None,
) -> jnp.ndarray:
    """Solve one IMEX system with a predictor and an implicit solve VJP.

    The primal and transpose solves use the same tolerance-controlled FGMRES
    policy. Reverse mode differentiates the converged linear system through
    SOLVAX rather than tracing the dynamic Krylov stopping loop.
    ``implicit_maxiter`` counts iterations. This form returns only the state;
    :func:`solve_imex_step_with_stats` also returns the convergence summary.
    """

    gmres_solve = _imex_gmres_solver(
        G_in,
        G_rhs,
        linear_rhs_fn=linear_rhs_fn,
        cache=cache,
        params=params,
        linear_cfg=linear_cfg,
        external_phi=external_phi,
        dt_val=dt_val,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_restart=implicit_restart,
        precond_op=precond_op,
    )

    def solver(operator: MatvecFn, rhs: jnp.ndarray) -> jnp.ndarray:
        return gmres_solve(operator, rhs).x

    solution = linear_solve(matvec, G_rhs.reshape(-1), solver)
    return solution.reshape(shape)


def solve_imex_step_with_stats(
    G_in: jnp.ndarray,
    G_rhs: jnp.ndarray,
    stats: ImplicitSolveStats,
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    matvec: MatvecFn,
    shape: tuple[int, ...],
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None = None,
) -> tuple[jnp.ndarray, ImplicitSolveStats]:
    """Solve one IMEX system as :func:`solve_imex_step` and fold its status.

    SOLVAX's true residual, iteration count and converged flag leave
    ``linear_solve`` as auxiliary data, so reverse mode still differentiates
    the solved system and never the stopping loop.
    """

    gmres_solve = _imex_gmres_solver(
        G_in,
        G_rhs,
        linear_rhs_fn=linear_rhs_fn,
        cache=cache,
        params=params,
        linear_cfg=linear_cfg,
        external_phi=external_phi,
        dt_val=dt_val,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_restart=implicit_restart,
        precond_op=precond_op,
    )

    def solver(
        operator: MatvecFn, rhs: jnp.ndarray
    ) -> tuple[jnp.ndarray, _GmresStatus]:
        result = gmres_solve(operator, rhs)
        return result.x, _GmresStatus(
            result.residual_norm, result.iterations, result.converged
        )

    rhs_flat = G_rhs.reshape(-1)
    solution, info = linear_solve(matvec, rhs_flat, solver, has_aux=True)
    return solution.reshape(shape), _fold_implicit_solve_stats(stats, info, rhs_flat)


def make_imex_nonlinear_term(
    cache: object,
    params: object,
    term_cfg: object,
    *,
    real_dtype: object | None = None,
    external_phi: jnp.ndarray | float | None,
    compressed_real_fft: bool,
    laguerre_mode: str,
    fields_fn: FieldSolveFn,
    nonlinear_term_fn: NonlinearTermKernel,
    nonlinear_contribution_fn: NonlinearTermKernel | None = None,
) -> NonlinearTermFn:
    """Return the explicit nonlinear term closure used by IMEX scans."""

    extra_kwargs = (
        {}
        if nonlinear_contribution_fn is None
        else {"nonlinear_contribution_fn": nonlinear_contribution_fn}
    )

    def nonlinear_term(G_in: jnp.ndarray) -> jnp.ndarray:
        return nonlinear_term_fn(
            G_in,
            cache,
            params,
            term_cfg,
            real_dtype=real_dtype,
            external_phi=external_phi,
            compressed_real_fft=compressed_real_fft,
            laguerre_mode=laguerre_mode,
            fields_fn=fields_fn,
            **extra_kwargs,
        )

    return nonlinear_term


def _imex_solve_policy(
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    matvec: MatvecFn,
    shape: tuple[int, ...],
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None,
) -> dict[str, Any]:
    """Collect the solve keywords both IMEX step closures forward verbatim."""

    return {
        "linear_rhs_fn": linear_rhs_fn,
        "cache": cache,
        "params": params,
        "linear_cfg": linear_cfg,
        "external_phi": external_phi,
        "dt_val": dt_val,
        "implicit_iters": implicit_iters,
        "implicit_relax": implicit_relax,
        "matvec": matvec,
        "shape": shape,
        "implicit_tol": implicit_tol,
        "implicit_maxiter": implicit_maxiter,
        "implicit_restart": implicit_restart,
        "precond_op": precond_op,
    }


def make_imex_solve_step(
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    matvec: MatvecFn,
    shape: tuple[int, ...],
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None,
    solve_step_fn: Callable[..., jnp.ndarray] = solve_imex_step,
) -> SolveStepFn:
    """Return the GMRES solve-step closure used by IMEX scan policies."""

    policy = _imex_solve_policy(
        linear_rhs_fn=linear_rhs_fn,
        cache=cache,
        params=params,
        linear_cfg=linear_cfg,
        external_phi=external_phi,
        dt_val=dt_val,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        matvec=matvec,
        shape=shape,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_restart=implicit_restart,
        precond_op=precond_op,
    )

    def solve_step(G_in: jnp.ndarray, G_rhs: jnp.ndarray) -> jnp.ndarray:
        return solve_step_fn(G_in, G_rhs, **policy)

    return solve_step


def make_imex_solve_step_with_stats(
    *,
    linear_rhs_fn: LinearRhsFn,
    cache: object,
    params: object,
    linear_cfg: object,
    external_phi: jnp.ndarray | float | None,
    dt_val: jnp.ndarray,
    implicit_iters: int,
    implicit_relax: float,
    matvec: MatvecFn,
    shape: tuple[int, ...],
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
    precond_op: PreconditionerFn | None,
    solve_step_fn: Callable[..., tuple[jnp.ndarray, ImplicitSolveStats]] = (
        solve_imex_step_with_stats
    ),
) -> StatsSolveStepFn:
    """Return :func:`make_imex_solve_step`'s closure, threading solve status.

    The closure maps ``(state, rhs, stats)`` to ``(next state, stats)``, the
    same shape the implicit linear scan's step uses, so a diagnostic scan can
    carry its convergence channel without a host callback inside the scan.
    """

    policy = _imex_solve_policy(
        linear_rhs_fn=linear_rhs_fn,
        cache=cache,
        params=params,
        linear_cfg=linear_cfg,
        external_phi=external_phi,
        dt_val=dt_val,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        matvec=matvec,
        shape=shape,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_restart=implicit_restart,
        precond_op=precond_op,
    )

    def solve_step(
        G_in: jnp.ndarray, G_rhs: jnp.ndarray, stats: ImplicitSolveStats
    ) -> tuple[jnp.ndarray, ImplicitSolveStats]:
        return solve_step_fn(G_in, G_rhs, stats, **policy)

    return solve_step


def _resolve_imex_operator(
    *,
    implicit_operator: Any | None,
    G0: jnp.ndarray,
    cache: object,
    params: object,
    dt: float,
    linear_cfg: Any,
    implicit_preconditioner: str | None,
    compressed_real_fft: bool,
    build_operator_fn: OperatorBuilderFn,
    build_implicit_operator_fn: Callable[..., tuple[Any, ...]] | None,
) -> Any:
    """Build the implicit operator only when the caller did not provide one."""

    if implicit_operator is not None:
        return implicit_operator
    build_kwargs = {}
    if build_implicit_operator_fn is not None:
        build_kwargs["build_implicit_operator_fn"] = build_implicit_operator_fn
    return build_operator_fn(
        G0,
        cache,
        params,
        dt,
        terms=linear_cfg,
        implicit_preconditioner=implicit_preconditioner,
        compressed_real_fft=compressed_real_fft,
        **build_kwargs,
    )


def _state_for_imex_operator(
    G0: jnp.ndarray, implicit_operator: Any
) -> tuple[jnp.ndarray, tuple[int, ...], bool]:
    """Cast and shape the initial state to match the implicit operator."""

    shape = implicit_operator.shape
    squeeze_species = implicit_operator.squeeze_species
    G = jnp.asarray(G0, dtype=implicit_operator.state_dtype)
    if squeeze_species and G.ndim == len(shape) - 1:
        G = G[None, ...]
    if G.shape != shape:
        raise ValueError(
            f"implicit_operator shape mismatch: expected {shape}, got {tuple(G.shape)}"
        )
    return G, shape, squeeze_species


@dataclass(frozen=True)
class _CachedImexScanSetup:
    G: jnp.ndarray
    shape: tuple[int, ...]
    squeeze_species: bool
    dt_val: jnp.ndarray
    precond_op: PreconditionerFn | None
    matvec: MatvecFn


def _prepare_cached_imex_scan_setup(
    G0: jnp.ndarray,
    cache: object,
    params: object,
    dt: float,
    *,
    linear_cfg: Any,
    implicit_preconditioner: str | None,
    implicit_operator: Any | None,
    compressed_real_fft: bool,
    build_operator_fn: OperatorBuilderFn,
    build_implicit_operator_fn: Callable[..., tuple[Any, ...]] | None,
) -> _CachedImexScanSetup:
    """Resolve the implicit operator and initial state for cached IMEX scans."""

    operator = _resolve_imex_operator(
        implicit_operator=implicit_operator,
        G0=G0,
        cache=cache,
        params=params,
        dt=dt,
        linear_cfg=linear_cfg,
        implicit_preconditioner=implicit_preconditioner,
        compressed_real_fft=compressed_real_fft,
        build_operator_fn=build_operator_fn,
        build_implicit_operator_fn=build_implicit_operator_fn,
    )
    G, shape, squeeze_species = _state_for_imex_operator(G0, operator)
    return _CachedImexScanSetup(
        G=G,
        shape=shape,
        squeeze_species=squeeze_species,
        dt_val=operator.dt_val,
        precond_op=operator.precond_op,
        matvec=operator.matvec,
    )


def _make_cached_imex_scan_step(
    *,
    setup: _CachedImexScanSetup,
    cache: object,
    params: object,
    term_cfg: Any,
    linear_cfg: Any,
    linear_rhs_fn: LinearRhsFn,
    fields_fn: FieldSolveFn,
    nonlinear_term_fn: NonlinearTermKernel,
    nonlinear_contribution_fn: NonlinearTermKernel,
    external_phi: jnp.ndarray | float | None,
    compressed_real_fft: bool,
    laguerre_mode: str,
    implicit_iters: int,
    implicit_relax: float,
    implicit_tol: float,
    implicit_maxiter: int,
    implicit_restart: int,
) -> Callable[[CachedImexCarry, Any], tuple[CachedImexCarry, Any]]:
    """Build the cached IMEX scan body; the carry holds the solve status."""

    nonlinear_term = make_imex_nonlinear_term(
        cache,
        params,
        term_cfg,
        external_phi=external_phi,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        fields_fn=fields_fn,
        nonlinear_term_fn=nonlinear_term_fn,
        nonlinear_contribution_fn=nonlinear_contribution_fn,
    )

    def step(carry: CachedImexCarry, _unused: Any) -> tuple[CachedImexCarry, Any]:
        G_in, solve_stats = carry
        rhs = G_in + setup.dt_val * nonlinear_term(G_in)
        G_new, solve_stats = solve_imex_step_with_stats(
            G_in,
            rhs,
            solve_stats,
            linear_rhs_fn=linear_rhs_fn,
            cache=cache,
            params=params,
            linear_cfg=linear_cfg,
            external_phi=external_phi,
            dt_val=setup.dt_val,
            implicit_iters=implicit_iters,
            implicit_relax=implicit_relax,
            matvec=setup.matvec,
            shape=setup.shape,
            implicit_tol=implicit_tol,
            implicit_maxiter=implicit_maxiter,
            implicit_restart=implicit_restart,
            precond_op=setup.precond_op,
        )
        _dG_new, fields_new = linear_rhs_fn(
            G_new, cache, params, linear_cfg, external_phi=external_phi
        )
        return (G_new, solve_stats), fields_new

    return step


def _run_cached_imex_scan(
    setup: _CachedImexScanSetup,
    step: Callable[[CachedImexCarry, Any], tuple[CachedImexCarry, Any]],
    *,
    steps: int,
    checkpoint: bool,
) -> tuple[jnp.ndarray, Any, ImplicitSolveStats]:
    """Run the cached IMEX scan and restore single-species output rank."""

    step_fn = jax.checkpoint(step) if checkpoint else step
    carry0 = (setup.G, _empty_implicit_solve_stats(setup.G.dtype))
    (G_out, solve_stats), fields_t = jax.lax.scan(step_fn, carry0, None, length=steps)
    G_out = G_out[0] if setup.squeeze_species else G_out
    return G_out, fields_t, solve_stats


def integrate_cached_imex_scan(
    G0: jnp.ndarray,
    cache: object,
    params: object,
    dt: float,
    steps: int,
    *,
    term_cfg: Any,
    linear_cfg: Any,
    linear_rhs_fn: LinearRhsFn,
    build_operator_fn: OperatorBuilderFn,
    build_implicit_operator_fn: Callable[..., tuple[Any, ...]] | None = None,
    fields_fn: FieldSolveFn,
    nonlinear_term_fn: NonlinearTermKernel,
    nonlinear_contribution_fn: NonlinearTermKernel,
    checkpoint: bool = False,
    implicit_tol: float = 1.0e-6,
    implicit_maxiter: int = 200,
    implicit_iters: int = 3,
    implicit_relax: float = 0.7,
    implicit_restart: int = 20,
    implicit_preconditioner: str | None = None,
    implicit_operator: Any | None = None,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    external_phi: jnp.ndarray | float | None = None,
    show_progress: bool = False,
    return_solve_stats: bool = False,
) -> tuple[Any, ...]:
    """Run the cached IMEX nonlinear scan.

    The public facade injects field solves, operator construction, and RHS
    kernels so debug and monkeypatch seams stay outside this pure solver owner.
    Returns ``(G_out, fields_t)``, or ``(G_out, fields_t, stats)`` with
    ``return_solve_stats=True``; ``stats`` summarizes every GMRES solve.
    """

    del show_progress  # Progress belongs to diagnostics/runtime scans.
    setup = _prepare_cached_imex_scan_setup(
        G0,
        cache=cache,
        params=params,
        dt=dt,
        linear_cfg=linear_cfg,
        implicit_preconditioner=implicit_preconditioner,
        implicit_operator=implicit_operator,
        compressed_real_fft=compressed_real_fft,
        build_operator_fn=build_operator_fn,
        build_implicit_operator_fn=build_implicit_operator_fn,
    )
    step = _make_cached_imex_scan_step(
        setup=setup,
        cache=cache,
        params=params,
        term_cfg=term_cfg,
        linear_cfg=linear_cfg,
        linear_rhs_fn=linear_rhs_fn,
        fields_fn=fields_fn,
        nonlinear_term_fn=nonlinear_term_fn,
        nonlinear_contribution_fn=nonlinear_contribution_fn,
        external_phi=external_phi,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_restart=implicit_restart,
    )
    G_out, fields_t, solve_stats = _run_cached_imex_scan(
        setup, step, steps=steps, checkpoint=checkpoint
    )
    if return_solve_stats:
        return G_out, fields_t, solve_stats
    return G_out, fields_t


# --- Per-chain implicit linear operator (imex-ars3) ---------------------------
#
# Implicit linear operator per linked chain, for ``imex-ars3``.
#
# Kinetic-electron runs are step-limited by electron parallel streaming and the
# electromagnetic electron mode (|lambda| ~ 500-1500 against drift rates ~ 10),
# not by accuracy. Only the stiff part is implicit: parallel streaming with
# its dissipation (end damping, hypercollisions, hyperdiffusion) and the field
# response, L = S + U Q. It couples modes only along one (ky, kx) twist-shift
# chain; per chain, S is block-tridiagonal in Hermite with N x N blocks
# (N = links * Nz) and no species or Laguerre coupling, and Q is z-local
# (rank nf N). I - gamma dt S is factored by block Thomas, the fields enter
# by Woodbury. Every block is probed from the run's own RHS assembly, and one
# solve's residual certifies the structure. The electron mirror force is in
# S too (it set dt otherwise: |lambda| 57 against drifts ~3 at (4, 8)); it is
# z-local but couples l to l +- 1, so electron blocks are Nl N x Nl N.
# Drifts, the ion mirror and drive stay explicit with the bracket. Collisions
# are a local backward-Euler sub-step after each step (``_LocalCollisions``).
#
# The time step is an Ascher-Ruuth-Spiteri IMEX Runge-Kutta scheme: L-stable
# SDIRK with one diagonal coefficient for the linear part (one factorization
# per dt). Memory per chain is ~(Nm + 6) ns Nl N^2 complex entries against
# the dense (ns Nl Nm N)^2: 1.5 GB against 53 GB at 64x64x24, (Nl, Nm) =
# (4, 8).


_G3 = 0.4358665215
_B1 = -1.5 * _G3**2 + 4.0 * _G3 - 0.25
_B2 = 1.5 * _G3**2 - 5.0 * _G3 + 1.25
_GK = 1767732205903 / 4055673282236
_BK = (
    1471266399579 / 7840856788654,
    -4482444167858 / 7529755066697,
    11266239266428 / 11593286722821,
    _GK,
)
# (explicit A, implicit A, explicit b, implicit b, embedded b or None).
# Ascher-Ruuth-Spiteri 1997.
# ARS(3,4,3): third order, four explicit stages with an imaginary-axis
# interval, three RHS per step. (ARS(2,2,2) was removed: its RK2 explicit part
# has no imaginary-axis interval, so bracket advection is unstable at any dt.)
ARS_TABLEAUX: dict[str, Any] = {
    "imex-ars3": (
        (
            (0, 0, 0, 0),
            (_G3, 0, 0, 0),
            (0.3212788860, 0.3966543747, 0, 0),
            (-0.105858296, 0.5529291479, 0.5529291479, 0),
        ),
        (
            (0, 0, 0, 0),
            (0, _G3, 0, 0),
            (0, (1 - _G3) / 2, _G3, 0),
            (0, _B1, _B2, _G3),
        ),
        (0, _B1, _B2, _G3),
        (0, _B1, _B2, _G3),
        None,
    ),
    # Kennedy & Carpenter 2003, ARK3(2)4L[2]SA: the stability and cost of
    # ARS(3,4,3) (one more RHS) with an embedded second-order pair for dt
    # control. Shared b for both parts, ESDIRK implicit part.
    "imex-ark3": (
        (
            (0, 0, 0, 0),
            (2 * _GK, 0, 0, 0),
            (5535828885825 / 10492691773637, 788022342437 / 10882634858940, 0, 0),
            (
                6485989280629 / 16251701735622,
                -4246266847089 / 9704473918619,
                10755448449292 / 10357097424841,
                0,
            ),
        ),
        (
            (0, 0, 0, 0),
            (_GK, _GK, 0, 0),
            (2746238789719 / 10658868560708, -640167445237 / 6845629431997, _GK, 0),
            _BK,
        ),
        _BK,
        _BK,
        (
            2756255671327 / 12835298489170,
            -10771552573575 / 22201958757719,
            9247589265047 / 10645013368117,
            2193209047091 / 5459859503100,
        ),
    ),
}
IMEX_CHAIN_METHODS = frozenset(ARS_TABLEAUX)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["factors", "u", "w", "cap", "dr", "dc"],
    meta_fields=["ky", "kx"],
)
@dataclass(frozen=True)
class _ChainGroup:
    ky: tuple  # (chains, L) row indices (tuples: static in the pytree)
    kx: tuple  # (chains, L) column indices
    factors: Any  # per species group: (dinv, D, ladder scalars, mirror) of I - gdt S
    u: Any  # per species group: (chains, s, l, rows_m, N, nf*N), fields -> RHS rows
    w: Any  # per species group: (chains, nf, s, l, cols_m, N), moments -> fields
    cap: jnp.ndarray  # (chains, nf*N, nf*N): (Dr (I - gamma dt Q B^-1 U) Dc)^-1
    dr: jnp.ndarray  # (chains, nf*N) row equilibration
    dc: jnp.ndarray  # (chains, nf*N) column equilibration


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["groups", "dt", "on", "cfac"],
    meta_fields=[
        "shape",
        "scheme",
        "rows_m",
        "cols_m",
        "linear",
        "spec",
        "dims",
        "collisions",
    ],
)
@dataclass(frozen=True)
class ChainImplicitLinear:
    """Structured ``(I - gamma dt L)^{-1}`` for the stiff linear terms.

    ``L = S + U Q`` per twist-shift chain: ``S`` is streaming with its
    dissipation (block-tridiagonal in Hermite, an ``N x N`` block per
    ``(species, Laguerre)``, ``N = links * Nz``) and ``U Q`` the field
    response (``Q`` z-local, rank ``nf N``). ``I - gamma dt S`` is factored by
    block Thomas and the fields enter by Woodbury, so memory is
    ``O(ns Nl Nm N^2)`` per chain instead of ``O((ns Nl Nm N)^2)``. Species
    group by mirror and by moment count (``spec``, ``dims``): each group is
    factored at its own ``(Nl, Nm)`` and the zero-padded rows above it stay the
    identity, so the cost follows the counts the species actually keep.
    """

    groups: tuple[_ChainGroup, ...]
    shape: tuple[int, ...]
    dt: float
    scheme: str
    rows_m: tuple[int, ...]
    cols_m: tuple[int, ...]
    linear: Callable[[jnp.ndarray], jnp.ndarray]  # L G (stiff terms only)
    spec: tuple[tuple[int, ...], ...] = ((0,),)  # species groups of the factor
    dims: tuple[tuple[int, int], ...] = ()  # (Nl, Nm) kept by each group; () = all
    on: Any = None  # solved-row mask: refine each solve once (see ``solve``)
    cfac: Any = None  # collision sub-step factors at ``dt`` (``_LocalCollisions``)
    collisions: Any = None  # the local collision sub-step, or None (explicit)

    @property
    def nbytes(self) -> int:
        leaves = jax.tree_util.tree_leaves(
            [(g.factors, g.u, g.w, g.cap, g.dr, g.dc) for g in self.groups]
        )
        return sum(int(x.nbytes) for x in leaves)

    @property
    def gamma_dt(self) -> float:
        return ARS_TABLEAUX[self.scheme][1][1][1] * self.dt

    def _ix(self, x: jnp.ndarray) -> list[tuple]:
        """Per species group: the index of its ``(s, l, m)`` block in ``x``."""
        dims = self.dims or (tuple(x.shape[2:4]),) * len(self.spec)
        if len(dims) == 1 and dims[0] == x.shape[2:4]:
            return [(slice(None),) * 4]
        return [_ix(sp, *dm) for sp, dm in zip(self.spec, dims)]

    def _apply_inverse(self, g: _ChainGroup, x: jnp.ndarray) -> jnp.ndarray:
        ixs, rows, cols = self._ix(x), list(self.rows_m), list(self.cols_m)
        x0 = [_thomas_solve(f, x[i]) for f, i in zip(g.factors, ixs)]
        f: Any = sum(
            jnp.einsum("cfslmn,cslmn->cfn", w, v[:, :, :, cols], precision=_HI)
            for w, v in zip(g.w, x0)
        )
        y = g.dc * jnp.einsum(
            "cij,cj->ci", g.cap, g.dr * f.reshape(f.shape[0], -1), precision=_HI
        )
        out = x
        for fac, i, v, u in zip(g.factors, ixs, x0, g.u):
            uy = jnp.einsum("cslmni,ci->cslmn", u, y, precision=_HI)
            full = jnp.zeros_like(v).at[:, :, :, rows].set(uy)
            r = v + self.gamma_dt * _thomas_solve(fac, full)
            out = r if len(ixs) == 1 else out.at[i].set(r)
        return out

    def solve(self, R: jnp.ndarray) -> jnp.ndarray:
        """``(I - gamma dt L)^{-1} R`` on the chains (identity elsewhere).

        With ``on`` set, one step of iterative refinement (set at build when
        the check residual exceeds 1e-2; one step takes 3e-2 to 1e-5 and 0.8
        to 4e-3 at dt 0.2 and 0.8, 32x32, (4, 8), complex64).
        """
        y = self._solve(R)
        if self.on is None:
            return y
        return y - self._solve(self.on * (y - self.gamma_dt * self.linear(y) - R))

    def _solve(self, R: jnp.ndarray) -> jnp.ndarray:
        out = R
        for g in self.groups:
            ky, kx = np.asarray(g.ky), np.asarray(g.kx)
            x = _gather(ky, kx, R).astype(g.cap.dtype)
            out = _scatter(ky, kx, self._apply_inverse(g, x).astype(R.dtype), out)
        return out

    def collide(self, G: jnp.ndarray) -> jnp.ndarray:
        """One backward-Euler collision sub-step (identity when explicit)."""
        if self.collisions is None:
            return G
        return self.collisions.apply(G, self.cfac, self.dt)

    def ars_step(
        self,
        G: jnp.ndarray,
        dG: jnp.ndarray,
        rhs: Callable[[jnp.ndarray], jnp.ndarray],
        project: Callable[[jnp.ndarray], jnp.ndarray],
        *,
        with_error: bool = False,
    ) -> Any:
        """One IMEX step; ``dG = rhs(G)`` is the full (linear + bracket) RHS.

        Collisions given to the factor are not in ``rhs``: the step ends with
        their sub-step (Lie splitting). ``with_error`` also returns the
        embedded error estimate (schemes with an embedded pair only).
        """
        a_exp, a_imp, b_exp, b_imp, b_hat = ARS_TABLEAUX[self.scheme]
        dt, gam = self.dt, a_imp[1][1]
        # Stage 1 is explicit: dG minus the stiff linear terms, no further RHS.
        lin: list[Any] = [self.linear(G)]
        non: list[Any] = [dG - lin[0]]

        def comb(be, bi):  # dt sum_j (be_j non_j + bi_j lin_j), ARS3 bits kept
            return dt * sum(
                (be[j] * non[j] if be[j] else 0.0) + (bi[j] * lin[j] if bi[j] else 0.0)
                for j in range(len(be))
            )

        for i in range(1, len(b_exp)):
            r = G + dt * sum(a_exp[i][j] * non[j] for j in range(i))
            if any(a_imp[i][:i]):
                r = r + dt * sum(a_imp[i][j] * lin[j] for j in range(i) if a_imp[i][j])
            y = project(self.solve(r))
            lin.append((y - r) / (gam * dt))  # y = r + gamma dt L y
            non.append(rhs(y) - lin[i] if b_exp[i] or i + 1 < len(b_exp) else 0.0)
        G_new = self.collide(G + comb(b_exp, b_imp))
        if not with_error:
            return G_new
        d = [b - bh for b, bh in zip(b_imp, b_hat)]
        return G_new, comb(d, d)


def _ix(sp: tuple[int, ...], nl: int, nm: int) -> tuple:
    """Index of species ``sp`` at their first ``nl`` Laguerre, ``nm`` Hermite moments."""
    sl = tuple(range(sp[0], sp[-1] + 1)) == tuple(sp)
    return (
        slice(None),
        slice(sp[0], sp[-1] + 1) if sl else list(sp),
        slice(nl),
        slice(nm),
    )


def _gather(ky: np.ndarray, kx: np.ndarray, G: jnp.ndarray) -> jnp.ndarray:
    """``(s, l, m, ky, kx, z)`` -> ``(chains, s, l, m, links * z)``."""
    x = jnp.moveaxis(G[:, :, :, ky, kx, :], 3, 0)  # (c, s, l, m, L, z)
    return x.reshape(*x.shape[:4], -1)


def _scatter(ky, kx, X: jnp.ndarray, out: jnp.ndarray) -> jnp.ndarray:
    x = X.reshape(*X.shape[:4], ky.shape[1], out.shape[-1])
    return out.at[:, :, :, ky, kx, :].set(jnp.moveaxis(x, 0, 3))


def _chains(lin: Callable, shape: tuple[int, ...], modes: np.ndarray, dtype) -> list:
    """Connected sets of the linear operator among the ``(ky, kx)`` ``modes``."""
    rng = np.random.default_rng(0)
    parent = {(int(r), int(c)): (int(r), int(c)) for r, c in np.argwhere(modes)}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Modes at different ky never couple, so one probe per kx column finds the
    # kx links of every row at once.
    for j in np.nonzero(modes.any(axis=0))[0]:
        rows = np.nonzero(modes[:, j])[0]
        v = np.zeros(shape, dtype=complex)
        v[:, :, :, rows, j, :] = rng.normal(size=v[:, :, :, rows, j, :].shape)
        out = np.abs(np.asarray(lin(jnp.asarray(v, dtype=dtype)))).max(
            axis=(0, 1, 2, 5)
        )
        tol = 1e-9 * max(float(out.max()), 1e-300)
        for r in rows:
            for q in np.nonzero(out[r] > tol)[0]:
                if (int(r), int(q)) in parent:
                    parent[find((int(r), int(q)))] = find((int(r), int(j)))
    sets: dict = {}
    for mode in parent:
        sets.setdefault(find(mode), []).append(mode)
    return [sorted(c) for c in sets.values()]


# Full fp32 products: XLA otherwise lowers batched complex64 matmuls to TF32
# on Ampere, a 1e-3 error that the zonal A_par block (cond ~1e5) turns into
# an O(1) solve residual.
_HI = jax.lax.Precision.HIGHEST

# Probes evaluated per vmapped batch while building the factor: one probe is
# one RHS assembly, too small to fill a GPU alone.
_PROBE_BATCH = 8
_FACTORS: dict[Any, ChainImplicitLinear] = {}


def _mv(a: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("...ij,...j->...i", a, x, precision=_HI)


@jax.jit
def _thomas_factor(diag, d, a_lo, a_up, e_lo, e_up, gdt) -> tuple[Any, ...]:
    """Block Thomas over Hermite for ``I - gdt S``, a scan over ``m``.

    ``diag`` is the Laguerre-diagonal ``N x N`` block (``N = links * Nz``) per
    ``(chains, s, l, m)``; off-diagonal blocks are the chain's parallel-gradient
    matrix ``d`` times a Hermite-ladder scalar ``a_lo``/``a_up`` ``(c, s, l, m)``,
    plus, with ``e_lo``/``e_up`` ``(s, m, Nl, Nl, N)``, the z-local mirror force
    that couples ``l`` to ``l +- 1`` (one ``Nl N x Nl N`` inverse per ``(s, m)``,
    Nl x the memory). Stored: ``d``, the scalars, ``e`` and the Schur inverses
    (not LU: small batched triangular solves are launch-bound) stacked on ``m``.
    """
    c, ns, nl, nm, n, _ = diag.shape
    k = 1 if e_lo is None else nl
    eye_k = jnp.eye(k, dtype=diag.dtype)
    eye = jnp.eye(k * n, dtype=diag.dtype)

    def dense(blocks, e):  # (c, s, l, N, N) [+ e (s, k, k, N)] -> (c, s, b, kN, kN)
        x = blocks.reshape(c, ns, nl // k, k, n, n)
        x = jnp.einsum("csbkij,kq->csbkiqj", x, eye_k)
        if e is not None:
            x = (
                x
                + jnp.einsum("skqi,ij->skiqj", e, jnp.eye(n, dtype=x.dtype))[
                    None, :, None
                ]
            )
        return x.reshape(c, ns, nl // k, k * n, k * n)

    def mm(a, b):
        return jnp.matmul(a, b, precision=_HI)

    lo, up, el, eu = (
        jax.tree.map(lambda a, ax=ax: jnp.moveaxis(a, ax, 0), v)
        for v, ax in ((a_lo, 3), (a_up, 3), (e_lo, 1), (e_up, 1))
    )

    def back(t):  # the previous row's value (zero at m = 0)
        return jax.tree.map(
            lambda a: jnp.concatenate([jnp.zeros_like(a[:1]), a[:-1]]), t
        )

    def step(prev, row):  # prev is the inverse of row m - 1 (zero for m = 0)
        dg, a, a_p, e, e_p = row
        blk = eye - gdt * dense(dg, None)
        if k == 1:
            coef = gdt**2 * a * a_p
            blk = blk - coef[..., None, None] * mm(
                mm(d[:, :, None], prev), d[:, :, None]
            )
        else:
            blk = blk - gdt**2 * mm(
                mm(dense(a[..., None, None] * d[:, :, None], e), prev),
                dense(a_p[..., None, None] * d[:, :, None], e_p),
            )
        inv = jnp.linalg.inv(blk)
        return inv, inv

    zero = jnp.zeros((c, ns, nl // k, k * n, k * n), diag.dtype)
    _, dinv = jax.lax.scan(
        step, zero, (jnp.moveaxis(diag, 3, 0), lo, back(up), el, back(eu))
    )
    # Stored (c, i, m, s, b, j): the physical order XLA gives the inverses inside
    # the time-step loop, so passing them in is free instead of a full relayout copy.
    dinv = jnp.transpose(dinv, (1, 4, 0, 2, 3, 5))
    return dinv, d, -gdt * lo, -gdt * up, *jax.tree.map(lambda a: -gdt * a, (el, eu))


def _dense_blocks(blocks, e, k):
    """``(c, s, l, N, N)`` per-Laguerre blocks [+ the z-local mirror ``e`` ``(s, k, k, N)``]
    as dense ``(c, s, l // k, k N, k N)`` blocks (``k = 1``: no Laguerre coupling)."""
    c, ns, nl, n, _ = blocks.shape
    eye_k = jnp.eye(k, dtype=blocks.dtype)
    x = blocks.reshape(c, ns, nl // k, k, n, n)
    x = jnp.einsum("csbkij,kq->csbkiqj", x, eye_k)
    if e is not None:
        x = x + jnp.einsum("skqi,ij->skiqj", e, jnp.eye(n, dtype=x.dtype))[None, :, None]
    return x.reshape(c, ns, nl // k, k * n, k * n)


@jax.jit
def _bcr_factor(diag, d, a_lo, a_up, e_lo, e_up, gdt) -> tuple[Any, ...]:
    """Block cyclic reduction over Hermite for ``I - gdt S`` (the system ``_thomas_factor``
    factors): log2(Nm) levels of parallel eliminations instead of Nm sequential ones.

    Row ``m`` is ``L_m x_(m-1) + A_m x_m + U_m x_(m+1)`` with ``A_m = I - gdt diag_m`` and
    ``L_m``, ``U_m`` = ``-gdt (a D + e)`` (``a_lo``, ``e_lo`` and ``a_up``, ``e_up`` at row
    ``m``). Rows are padded to a power of two with identity rows. Each level eliminates the
    odd rows; it keeps their inverses and its ``L``, ``U`` (level 0 in the structured form,
    from ``d`` and the scalars, the coarser levels dense).
    """
    c, ns, nl, nm, n, _ = diag.shape
    k = 1 if e_lo is None else nl
    kn, b = k * n, nl // k
    eye = jnp.eye(kn, dtype=diag.dtype)
    size = 1 << max(1, int(np.ceil(np.log2(nm))))
    pad = size - nm

    def rows(f):  # (nm, ...) per row, padded with f's padding rule
        return f

    A = jnp.stack([eye - gdt * _dense_blocks(diag[:, :, :, m], None, k) for m in range(nm)])
    A = jnp.concatenate([A, jnp.broadcast_to(eye, (pad, *A.shape[1:]))]) if pad else A

    def coupling(a, e, m):  # -gdt (a D + e) at row m, dense
        em = None if e is None else e[:, m]
        return -gdt * _dense_blocks(a[:, :, :, m][..., None, None] * d[:, :, None], em, k)

    zero_blk = jnp.zeros_like(A[0])
    L = jnp.stack([coupling(a_lo, e_lo, m) for m in range(nm)] + [zero_blk] * pad)
    U = jnp.stack([coupling(a_up, e_up, m) for m in range(nm)] + [zero_blk] * pad)
    U = U.at[nm - 1].set(zero_blk)          # no row nm
    L = L.at[0].set(zero_blk)               # no row -1

    def mm(x, y):
        return jnp.matmul(x, y, precision=_HI)

    def shift_down(x):  # x[i] <- x[i - 1], zero at i = 0
        return jnp.concatenate([jnp.zeros_like(x[:1]), x[:-1]])

    levels = []
    while A.shape[0] > 1:
        inv = jnp.linalg.inv(A[1::2])                        # odd rows
        Le, Ue, Lo, Uo = L[0::2], U[0::2], L[1::2], U[1::2]
        alpha = mm(Le, shift_down(inv))                      # L_e A_(e-1)^-1
        gamma = mm(Ue, inv)                                  # U_e A_(e+1)^-1
        A_new = A[0::2] - mm(alpha, shift_down(Uo)) - mm(gamma, Lo)
        L_new = -mm(alpha, shift_down(Lo))
        U_new = -mm(gamma, Uo)
        levels.append((inv, L, U) if levels else (inv,))      # level 0: structured L, U
        A, L, U = A_new, L_new, U_new
    final = jnp.linalg.inv(A[0])
    structured = (d, -gdt * jnp.moveaxis(a_lo, 3, 0), -gdt * jnp.moveaxis(a_up, 3, 0),
                  None if e_lo is None else -gdt * jnp.moveaxis(e_lo, 1, 0),
                  None if e_up is None else -gdt * jnp.moveaxis(e_up, 1, 0))
    return (tuple(levels), final, structured)


def _bcr_solve(factors: tuple[Any, ...], x: jnp.ndarray) -> jnp.ndarray:
    """``_bcr_factor``'s solve for every chain of ``x`` ``(c, s, l, m, N)``."""
    levels, final, (d, lo, up, e_lo, e_up) = factors
    c, ns, nl, nm, n = x.shape
    kn = final.shape[-1]
    b = nl * n // kn
    size = levels[0][0].shape[0] * 2
    r = jnp.moveaxis(x, 3, 0).reshape(nm, c, ns, b, kn)
    if size > nm:
        r = jnp.concatenate([r, jnp.zeros((size - nm, *r.shape[1:]), r.dtype)])

    def mv(a, v):
        return jnp.einsum("...ij,...j->...i", a, v, precision=_HI)

    def pad_rows(a):  # per-row level-0 coefficients, padded with zero rows
        return a if a.shape[0] == size else jnp.concatenate(
            [a, jnp.zeros((size - a.shape[0], *a.shape[1:]), a.dtype)])

    lo0, up0 = pad_rows(lo), pad_rows(up)
    el0 = None if e_lo is None else pad_rows(e_lo)
    eu0 = None if e_up is None else pad_rows(e_up)
    up0 = up0.at[nm - 1].set(0)
    lo0 = lo0.at[0].set(0)
    if eu0 is not None:
        eu0 = eu0.at[nm - 1].set(0)
    if el0 is not None:
        el0 = el0.at[0].set(0)

    def structured(a, e, v, sel):  # (a D + e) v at level 0, rows ``sel``
        w = v.reshape(*v.shape[:3], nl, n)
        y = a[sel][..., None] * jnp.einsum("csij,rcslj->rcsli", d, w, precision=_HI)
        if e is not None:
            y = y + jnp.einsum("rskqn,rcsqn->rcskn", e[sel], w, precision=_HI)
        return y.reshape(v.shape)

    def shift_down(v):
        return jnp.concatenate([jnp.zeros_like(v[:1]), v[:-1]])

    def shift_up(v):
        return jnp.concatenate([v[1:], jnp.zeros_like(v[:1])])

    kept = []
    for j, level in enumerate(levels):
        inv = level[0]
        y = mv(inv, r[1::2])
        if j == 0:
            even = slice(0, size, 2)
            re = r[0::2] - structured(lo0, el0, shift_down(y), even) - structured(up0, eu0, y, even)
        else:
            _, L, U = level
            re = r[0::2] - mv(L[0::2], shift_down(y)) - mv(U[0::2], y)
        kept.append(y)
        r = re
    xs = mv(final, r[0])[None]
    for j in reversed(range(len(levels))):
        inv, y = levels[j][0], kept[j]
        if j == 0:
            odd = slice(1, size, 2)
            rhs = structured(lo0, el0, xs, odd) + structured(up0, eu0, shift_up(xs), odd)
        else:
            _, L, U = levels[j]
            rhs = mv(L[1::2], xs) + mv(U[1::2], shift_up(xs))
        xo = y - mv(inv, rhs)
        xs = jnp.stack([xs, xo], 1).reshape(2 * xs.shape[0], *xs.shape[1:])
    out = xs[:nm].reshape(nm, c, ns, nl, n)
    return jnp.moveaxis(out, 0, 3)


@partial(jax.tree_util.register_dataclass, data_fields=["sinv", "lo", "up"],
         meta_fields=["kinds", "gl"])
@dataclass(frozen=True)
class DenseChainFactor:
    """Block Thomas factor of ``I - gdt S`` over Hermite pairs ``M = m // 2``.

    For species whose implicit terms couple ``m`` to ``m +- 2`` (the magnetic
    drifts), ``S`` is block-tridiagonal in ``M`` with ``K x K`` blocks,
    ``K = 2 Nl N``, ordered ``(m parity, l, links * z)``. ``sinv`` holds the
    dense Schur inverses ``(Mn, c, s, K, K)``. ``lo``/``up`` hold the
    off-diagonal blocks of ``I - gdt S`` (row ``M`` from ``M - 1``/``M + 1``) as
    four parity sub-blocks each, stored by their ``kinds`` (``_compact``): an
    ``m +- 1`` sub-block is streaming (full in z within one ``l``) plus the
    z-local mirror, an ``m +- 2`` sub-block the z-local drift, ``m +- 3`` zero.
    """

    # Stored with the Hermite-pair axis first, the order the solve scans in:
    # moving it per solve copies the whole factor.
    sinv: jnp.ndarray
    lo: tuple
    up: tuple
    kinds: tuple  # ((4 lo kinds), (4 up kinds)) in "zero", "zlocal", "ldiag", "dense"
    gl: int


def _classify(x: np.ndarray, gl: int, tol: float) -> tuple[str, ...]:
    """Storage kind of each parity sub-block ``(pr, pc)`` of the host blocks ``x`` ``(c, s, Mn, K, K)``."""
    k = x.shape[-1]
    h, n = k // 2, k // (2 * gl)
    offz = ~np.eye(n, dtype=bool)[None, :, None, :]  # (1, n, 1, n): z != z'
    offl = ~np.eye(gl, dtype=bool)[:, None, :, None]  # (gl, 1, gl, 1): l != l'
    kinds = []
    for pr in (0, 1):
        for pc in (0, 1):
            a = np.abs(x[..., pr * h:(pr + 1) * h, pc * h:(pc + 1) * h]).reshape(
                *x.shape[:3], gl, n, gl, n).max((0, 1, 2))
            if a.max() <= tol:
                kinds.append("zero")
            elif (a * offz).max() <= tol:
                kinds.append("zlocal")
            elif (a * (offz & offl)).max() <= tol:
                kinds.append("ldiag")
            else:
                kinds.append("dense")
    return tuple(kinds)


@partial(jax.jit, static_argnames=("kinds", "gl"))
def _compact(x, kinds, gl):
    """The parity sub-blocks of ``x`` ``(c, s, Mn, K, K)`` in their ``kinds``' storage."""
    c, s, mn, k, _ = x.shape
    h, n = k // 2, k // (2 * gl)
    eye_l = jnp.eye(gl, dtype=bool)[:, :, None]
    out = []
    for kind, (pr, pc) in zip(kinds, ((0, 0), (0, 1), (1, 0), (1, 1))):
        sub = x[..., pr * h:(pr + 1) * h, pc * h:(pc + 1) * h]
        sub = sub.reshape(c, s, mn, gl, n, gl, n)
        zl = jnp.diagonal(sub, axis1=4, axis2=6)  # (c, s, Mn, gl, gl, n)
        if kind == "zero":
            out.append(())
        elif kind == "zlocal":
            out.append((zl,))
        elif kind == "ldiag":
            dd = jnp.moveaxis(jnp.diagonal(sub, axis1=3, axis2=5), -1, 3)  # (c, s, Mn, gl, n, n)
            out.append((dd, jnp.where(eye_l, 0, zl)))
        else:
            out.append((sub.reshape(c, s, mn, h, h),))
    return tuple(out)


def _capply(kinds, data, v, gl):
    """Off-diagonal block (``_compact`` storage, one Hermite pair row) times ``v`` ``(c, s, K)``."""
    c, s, k = v.shape
    n = k // (2 * gl)
    v4 = v.reshape(c, s, 2, gl, n)
    rows = []
    for pr in (0, 1):
        acc = jnp.zeros((c, s, gl, n), v.dtype)
        for pc in (0, 1):
            kind, d, vp = kinds[2 * pr + pc], data[2 * pr + pc], v4[:, :, pc]
            if kind in ("zlocal", "ldiag"):
                acc = acc + jnp.einsum("csabz,csbz->csaz", d[-1], vp, precision=_HI)
            if kind == "ldiag":
                acc = acc + jnp.einsum("csaij,csaj->csai", d[0], vp, precision=_HI)
            if kind == "dense":
                acc = acc + jnp.einsum(
                    "csij,csj->csi", d[0], vp.reshape(c, s, -1), precision=_HI
                ).reshape(c, s, gl, n)
        rows.append(acc)
    return jnp.stack(rows, 2).reshape(c, s, k)


@jax.jit
def _dense_factor(a, lo, up, gdt):
    """Schur inverses ``(c, s, Mn, K, K)`` and the off-diagonal blocks of ``I - gdt S``
    from the probed blocks ``a``, ``lo``, ``up`` of ``S`` ``(c, s, Mn, K, K)``."""
    eye = jnp.eye(a.shape[-1], dtype=a.dtype)
    lo, up = -gdt * lo, -gdt * up
    up_prev = jnp.concatenate([jnp.zeros_like(up[:, :, :1]), up[:, :, :-1]], 2)

    def step(prev, row):  # prev: the Schur inverse of row M - 1 (zero at M = 0)
        am, lm, um = row
        blk = eye - gdt * am - jnp.matmul(
            jnp.matmul(lm, prev, precision=_HI), um, precision=_HI)
        inv = jnp.linalg.inv(blk)
        return inv, inv

    rows = tuple(jnp.moveaxis(x, 2, 0) for x in (a, lo, up_prev))
    _, sinv = jax.lax.scan(step, jnp.zeros_like(rows[0][0]), rows)
    return jnp.moveaxis(sinv, 0, 2), lo, up


def _dense_kinds(blocks, gl: int) -> tuple:
    """``_classify`` of the host off-diagonal blocks ``(a, lo, up)``: once per build."""
    _a, lo_h, up_h = blocks
    tol = 1e-6 * max(float(np.abs(lo_h).max()), float(np.abs(up_h).max()), 1e-300)
    return (_classify(lo_h, gl, tol), _classify(up_h, gl, tol))


def _dense_factor_chunked(blocks, gl, kinds, gdt, chunk_bytes: float = 2e9) -> DenseChainFactor:
    """``DenseChainFactor`` over chain slices of the host blocks, into preallocated
    outputs: the dense off-diagonal blocks live only per slice."""
    a_h = blocks[0]
    c = a_h.shape[0]
    parts = np.array_split(
        np.arange(c), int(min(c, max(1, -(-sum(b.nbytes for b in blocks) // chunk_bytes)))))
    full = None
    for ix in parts:
        a, b = int(ix[0]), int(ix[-1]) + 1
        sinv, lo, up = _dense_factor(*[jnp.asarray(x[a:b]) for x in blocks], gdt)
        fac = (sinv, _compact(lo, kinds[0], gl), _compact(up, kinds[1], gl))
        del lo, up
        fac = jax.tree.map(lambda x: jnp.moveaxis(x, 2, 0), fac)  # (Mn, c, ...)
        if len(parts) == 1:
            return DenseChainFactor(*fac, kinds, gl)
        if full is None:
            full = jax.tree.map(
                lambda x: jnp.zeros((x.shape[0], c, *x.shape[2:]), x.dtype), fac)
        full = jax.tree.map(lambda f, x, a=a: _put(f, x, a, 1), full, fac)
    return DenseChainFactor(*full, kinds, gl)


def _dense_solve(fac: DenseChainFactor, x: jnp.ndarray) -> jnp.ndarray:
    """``DenseChainFactor`` solve for every chain of ``x`` ``(c, s, l, m, N)``."""
    c, ns, nl, nm, n = x.shape
    mn = fac.sinv.shape[0]
    xp = jnp.pad(x, ((0, 0),) * 3 + ((0, 2 * mn - nm), (0, 0)))
    xp = jnp.moveaxis(xp.reshape(c, ns, nl, mn, 2, n), 2, 4).reshape(c, ns, mn, -1)
    unroll = min(mn, int(os.environ.get("GKX_THOMAS_UNROLL", "1")))
    k_lo, k_up = fac.kinds

    def fwd(w, row):
        xm, sm, lm = row
        w = _mv(sm, xm - _capply(k_lo, lm, w, fac.gl))
        return w, w

    def bwd(y, row):
        wm, sm, um = row
        y = wm - _mv(sm, _capply(k_up, um, y, fac.gl))
        return y, y

    zero = jnp.zeros_like(xp[:, :, 0])
    xs = jnp.moveaxis(xp, 2, 0)  # the right-hand side is small: move it, not the factor
    _, w = jax.lax.scan(fwd, zero, (xs, fac.sinv, fac.lo), unroll=unroll)
    _, y = jax.lax.scan(bwd, zero, (w, fac.sinv, fac.up), reverse=True, unroll=unroll)
    y = jnp.moveaxis(y, 0, 2).reshape(c, ns, mn, 2, nl, n)
    return jnp.moveaxis(y, 4, 2).reshape(c, ns, nl, 2 * mn, n)[:, :, :, :nm]


def _thomas_solve(factors: tuple[Any, ...], x: jnp.ndarray) -> jnp.ndarray:
    """Block Thomas solve over Hermite for each chain of ``x`` ``(c, s, l, m, N)``.

    A factor whose chain axis has size 1 (a class of chains with one operator,
    ``_share_chain_classes``) is applied to every chain of ``x`` at once: one
    matrix times all the chains' vectors per block, instead of one matrix-vector
    product per chain.
    """
    if isinstance(factors, DenseChainFactor):
        return _dense_solve(factors, x)
    if len(factors) == 3:  # a block cyclic reduction factor (_bcr_factor)
        return _bcr_solve(factors, x)
    dinv, d, lo, up, e_lo, e_up = factors
    dinv = jnp.transpose(dinv, (2, 0, 3, 4, 1, 5))  # stored (c, i, m, s, b, j)
    c, ns, nl, nm, n = x.shape
    shape = (c, ns, dinv.shape[3], -1)
    shared = dinv.shape[1] == 1 and c > 1
    if shared:
        dinv, d, lo, up = dinv[:, 0], d[0], lo[:, 0], up[:, 0]

    def off(a, e, v):  # (a D + e) v, D shared over Laguerre
        if shared:
            y = a[None, ..., None] * jnp.einsum("sij,cslj->csli", d, v, precision=_HI)
        else:
            y = a[..., None] * jnp.einsum("csij,cslj->csli", d, v, precision=_HI)
        if e is not None:
            y = y + jnp.einsum("skqn,csqn->cskn", e, v, precision=_HI)
        return y

    def mv(dm, v):
        if shared:
            return jnp.einsum("sbij,csbj->csbi", dm, v, precision=_HI)
        return _mv(dm, v)

    def fwd(w, row):
        xm, dm, a, e = row
        w = mv(dm, (xm - off(a, e, w)).reshape(shape)).reshape(xm.shape)
        return w, w

    def bwd(o, row):
        wm, dm, a, e = row
        o = wm - mv(dm, off(a, e, o).reshape(shape)).reshape(wm.shape)
        return o, o

    zero = jnp.zeros((c, ns, nl, n), x.dtype)
    # Unrolling fuses several Hermite steps per kernel: the sweep is a chain of
    # small dependent steps, bound by their latency rather than by memory.
    unroll = int(os.environ.get("GKX_THOMAS_UNROLL", "1"))
    _, w = jax.lax.scan(fwd, zero, (jnp.moveaxis(x, 3, 0), dinv, lo, e_lo), unroll=unroll)
    _, out = jax.lax.scan(bwd, zero, (w, dinv, up, e_up), reverse=True, unroll=unroll)
    return jnp.moveaxis(out, 0, 3)


def _slots(a: jnp.ndarray, x: jnp.ndarray, act: Any = None) -> jnp.ndarray:
    """``a`` applied to every point's velocity slots: all ``ns Nl Nm``, or those ``act``."""
    a = a.astype(jnp.real(x).dtype)
    if act is None:
        return jnp.matmul(a, x.reshape(a.shape[0], -1), precision=_HI).reshape(x.shape)
    xs = x.reshape(int(np.prod(x.shape[:3])), -1)
    out = jnp.zeros_like(xs).at[act].set(jnp.matmul(a, xs[act], precision=_HI))
    return out.reshape(x.shape)


class _LocalCollisions:
    """Collisions as a local backward-Euler sub-step, ``y = (I - tau C_H)^{-1} x``.

    The collision operator acts on ``H = G + h(F)``: ``C_H = C + U_C Q`` with
    ``C`` the dense ``n x n`` velocity matrix (``n = ns Nl Nm``, one matrix at
    every point) and ``U_C = C h`` its response to the fields. It is not
    tridiagonal in Hermite (Landau couples ``m`` to ``m +- 2k``), so it cannot
    join the block-Thomas factor; it is local in ``(ky, kx, z)``, so the sub-step
    is a dense solve ``A = I - tau C`` plus a Woodbury correction of rank
    ``nf`` per point. ``w^T C_H = 0`` for the density, momentum and energy
    functionals, so the sub-step conserves them to rounding at any ``tau``.
    """

    def __init__(self, coll, fields, shape, dtype, moments=None) -> None:
        self.coll, self.fields, self.shape, self.dtype = coll, fields, shape, dtype
        ns, nl, nm, *_r = shape
        n, npts = ns * nl * nm, int(np.prod(shape[3:]))
        self.zero_f = zero_f = jnp.zeros_like(fields(jnp.zeros(shape, dtype)))
        # Slots a species keeps (the state is zero above its counts): ``C`` is
        # ``n_act x n_act``, not ``n x n``.
        keep = np.zeros((ns, nl, nm), bool)
        for i, (kl, km) in enumerate(moments or [(nl, nm)] * ns):
            keep[i, :kl, :km] = True
        slots = np.flatnonzero(keep)
        self.act = None if slots.size == n else slots
        na = slots.size

        def columns(i0):  # unit slot i0 + p at point p: column i0 + p of C at p
            j = i0 + jnp.arange(npts)
            at = jnp.zeros((n, npts), dtype).at[
                slots[jnp.minimum(j, na - 1)], jnp.arange(npts)
            ]
            return coll(at.set(j < na).reshape(shape), zero_f).reshape(n, npts)[slots]

        cols = jnp.concatenate([columns(i0) for i0 in range(0, na, npts)], 1)[:, :na]
        self.cmat = np.asarray(cols, np.complex128).real
        self.rho = float(np.abs(np.linalg.eigvals(self.cmat)).max())  # explicit bound
        rng = np.random.default_rng(0)  # the same matrix at every point?
        x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        x = jnp.asarray(x * keep[..., None, None, None], dtype)
        cx = _slots(jnp.asarray(self.cmat), x, self.act)
        err = float(jnp.abs(coll(x, zero_f) - cx).max())
        if not err <= 1e-5 * float(np.abs(self.cmat).max() * jnp.abs(x).max()):
            raise ValueError("the collision operator is not the same at every point")

    def factor(self, tau: float) -> tuple[jnp.ndarray, jnp.ndarray]:
        """``A^{-1}`` and the inverse capacitance ``(I - tau Q A^{-1} U_C)^{-1}``."""
        n, act = self.cmat.shape[0], self.act
        ainv = jnp.asarray(np.linalg.inv(np.eye(n) - tau * self.cmat))
        zero = jnp.zeros(self.shape, self.dtype)
        nf = self.zero_f.shape[0]
        m = jnp.stack(  # M[f, g] = Q A^-1 U_C e_g at every point
            [
                self.fields(
                    _slots(ainv, self.coll(zero, self.zero_f.at[g].set(1)), act)
                )
                for g in range(nf)
            ],
            1,
        )
        cap = jnp.eye(nf, dtype=m.dtype)[:, :, None, None, None] - tau * m
        return ainv, jnp.linalg.inv(jnp.moveaxis(cap, (0, 1), (-2, -1)))

    def apply(self, G: jnp.ndarray, factors: Any, tau: Any) -> jnp.ndarray:
        ainv, cap = factors
        z = _slots(ainv, G, self.act)
        f = jnp.einsum("yxzfg,gyxz->fyxz", cap, self.fields(z), precision=_HI)
        return z + tau * _slots(ainv, self.coll(jnp.zeros_like(G), f), self.act)


# Activate the local collision sub-step before the explicit collision
# stiffness rho(C) dt exceeds its configured safety threshold.
COLLISION_STIFFNESS = 2.0
# Bound collision splitting error separately: the embedded estimate does
# not include the local collision sub-step's splitting error.
COLLISION_DT_CAP = 5.0


def collisions_bind(
    collision_rhs, fields, shape, dtype, dt: float, moments=None
) -> bool:
    """True if explicit collisions would bound ``dt``: ``rho(C) dt`` past the limit."""
    try:
        loc = _LocalCollisions(
            cached_jit(collision_rhs), cached_jit(fields), shape, dtype, moments
        )
    except ValueError:  # not one matrix at every point: stays explicit
        return False
    return loc.rho * dt > COLLISION_STIFFNESS


def _unit(n: int, j: jnp.ndarray, dtype) -> jnp.ndarray:
    return jnp.where(jnp.arange(n) == j, 1.0, 0.0).astype(dtype)


def _probe_columns(idx, nz: int, make: Callable, probe: Callable, take: Callable, sizes=None):
    """Columns ``j < N_g`` of a probed operator for every chain group at once.

    Groups hold disjoint modes and their chains do not couple, so one probe
    state carries local impulse ``j`` in every group with ``N_g > j``:
    ``max N_g`` probes instead of ``sum N_g`` (3.5x fewer at 64x64x24).
    ``probe`` is one compiled, vmapped RHS, ``_PROBE_BATCH`` states per call;
    ``make(k, x, n, j)`` scatters a group's impulse into a state and
    ``take(k, x, out)`` gathers its response. Indices ``j >= n`` make zero
    impulses.
    """
    ns = sizes or [k.shape[1] * nz for k, _ in idx]

    def make_all(j):
        v = None
        for (k, x), n in zip(idx, ns):
            v = make(k, x, n, j, v)
        return v

    make_all = cached_jit(jax.vmap(make_all))
    takes = [cached_jit(jax.vmap(partial(take, k, x))) for k, x in idx]
    cols: list[Any] = [None] * len(idx)
    # An RHS assembly holds ~9 states of intermediates: 8 probes of a 64x64,
    # (8, 16) state asked for 10 GB. Fewer per call above 0.4 GB of states.
    one = jax.eval_shape(lambda j: probe(make_all(j)), jnp.arange(1))
    size = np.prod(one.shape) * one.dtype.itemsize
    batch = int(np.clip(4e8 // size, 1, _PROBE_BATCH))
    for j0 in range(0, max(ns), batch):
        out = probe(make_all(jnp.arange(j0, j0 + batch)))
        for g, n in enumerate(ns):
            if j0 < n:
                # Host-side, filled in place: all groups' blocks are ~3x the factor.
                got = jax.device_get(takes[g](out))
                if cols[g] is None:
                    cols[g] = jax.tree.map(
                        lambda a, n=n: np.empty((n, *a.shape[1:]), a.dtype), got
                    )
                k = min(batch, n - j0)
                for c, a in zip(jax.tree.leaves(cols[g]), jax.tree.leaves(got)):
                    c[j0 : j0 + k] = a[:k]
    return cols


def _probe_stiff_blocks(idx, probe_s, probe_u, zero, zero_f, act, rows_m, spec, dims):
    """Per chain and species group: ``(diag, D, a_lo, a_up)`` of ``S``, and ``U``.

    ``S`` is block-tridiagonal in m: sources three apart never share an output
    row, so three probe families (m mod 3) give every block. Off-diagonal
    blocks are a Hermite-ladder scalar times the chain's parallel-gradient
    matrix ``D`` (the ``m = 1 -> 0`` block: that family goes first), so only
    the diagonal blocks, ``D`` and the scalars stay on the host.
    """
    ns, nl, nm, *_r, nz = zero.shape
    dtype = zero.dtype
    host = [
        [
            (
                np.zeros((c, len(sp), gl, gm, n, n), dtype),
                np.zeros((c, len(sp), n, n), dtype),  # D
                *(np.zeros((c, len(sp), gl, gm), dtype) for _ in "ab"),
            )
            for sp, (gl, gm) in zip(spec, dims)
        ]
        for c, n in ((k.shape[0], k.shape[1] * nz) for k, _ in idx)
    ]
    for res in (1, 0, 2):
        src = np.arange(res, nm, 3)

        def make(k, x, n, j, v, src=src):
            e = jnp.zeros((k.shape[0], ns, nl, nm, n), dtype)
            e = e.at[:, :, :, src].set(_unit(n, j, dtype))
            return _scatter(k, x, e, zero if v is None else v)

        def take(k, x, out, src=src):
            got = _gather(k, x, out)
            pad = (  # each group at its own counts
                jnp.pad(got[_ix(sp, gl, gm)], ((0, 0),) * 3 + ((1, 1), (0, 0)))
                for sp, (gl, gm) in zip(spec, dims)
            )
            return tuple(
                tuple(p[:, :, :, src[src < gm] + 1 + d] for d in (1, 0, -1))
                for p, (_gl, gm) in zip(pad, dims)
            )

        for g, parts in enumerate(_probe_columns(idx, nz, make, probe_s, take)):
            for gi, ((lo, di, up), (dg, d, *a), (_, (_, gm))) in enumerate(
                zip(parts, host[g], zip(spec, dims))
            ):
                sg = src[src < gm]
                dg[:, :, :, sg] = np.moveaxis(di, 0, -1)
                if res == 1 and gm > 1:  # block (row 0 <- source 1, l = 0)
                    d[:] = np.moveaxis(up[:, :, :, 0, 0], 0, -1)
                dd = (np.abs(d) ** 2).sum((-2, -1))[:, :, None, None]
                dd = np.where(dd > 0, dd, 1.0)
                for ai, b, rows in zip(a, (lo, up), (sg + 1, sg - 1)):
                    ok = (rows >= 0) & (rows < gm)
                    num = np.einsum(
                        "csij,jcslmi->cslm", d.conj(), b, dtype=np.complex128
                    )
                    ai[:, :, :, rows[ok]] = (num / dd)[..., ok]
    u_parts = []
    for f in act:

        def make_u(k, x, n, j, v, f=f):
            fg = jnp.broadcast_to(_unit(n, j, dtype), (k.shape[0], n))
            v = zero_f if v is None else v
            return v.at[f, k, x, :].set(fg.reshape(k.shape[0], -1, nz))

        def take_u(k, x, out):
            got = _gather(k, x, out)[:, :, :, list(rows_m)]
            return tuple(got[_ix(sp, gl, nm)[:3]] for sp, (gl, _gm) in zip(spec, dims))

        u_parts.append(_probe_columns(idx, nz, make_u, probe_u, take_u))
    return [
        (
            host[g],
            [u[g] for u in u_parts],
        )
        for g in range(len(idx))
    ]


def _probe_dense_blocks(idx, probe_s, zero, sp, gl, gm):
    """Per chain group: the dense blocks ``(a, lo, up)`` of ``S`` for species ``sp``
    over Hermite pairs (``DenseChainFactor``), each ``(c, len(sp), Mn, K, K)``.

    ``S`` couples ``M`` to ``M +- 1`` only, so sources three pairs apart never share
    an output row: three probe families (``M mod 3``), ``K`` probes each.
    """
    ns, nl, nm, *_r, nz = zero.shape
    dtype, mn = zero.dtype, -(-gm // 2)
    sizes = [2 * gl * k.shape[1] * nz for k, _ in idx]
    host = [
        tuple(np.zeros((k.shape[0], len(sp), mn, kk, kk), dtype) for _ in range(3))
        for (k, _), kk in zip(idx, sizes)
    ]
    sl = slice(sp[0], sp[-1] + 1)
    for res in range(3):
        src = np.arange(res, mn, 3)

        def make(k, x, n, j, v, src=src):
            one = _unit(n, j, dtype).reshape(2, gl, -1)
            e = jnp.zeros((k.shape[0], ns, nl, nm, n // (2 * gl)), dtype)
            for par in (0, 1):
                ms = 2 * src + par
                ms = ms[ms < gm]
                if ms.size:
                    e = e.at[:, sl, :gl, ms, :].set(one[par][None, None, :, None, :])
            return _scatter(k, x, e, zero if v is None else v)

        def take(k, x, out, src=src):
            got = _gather(k, x, out)[:, sl, :gl, :gm]
            c, s, _, _, n = got.shape
            got = jnp.pad(got, ((0, 0),) * 3 + ((0, 2 * mn - gm), (0, 0)))
            got = jnp.moveaxis(got.reshape(c, s, gl, mn, 2, n), 2, 4).reshape(c, s, mn, -1)
            got = jnp.pad(got, ((0, 0), (0, 0), (1, 1), (0, 0)))
            return tuple(got[:, :, src + 1 + d] for d in (-1, 0, 1))

        for g, (up_c, a_c, lo_c) in enumerate(
            _probe_columns(idx, nz, make, probe_s, take, sizes)
        ):
            a, lo, up = host[g]
            a[:, :, src] = np.moveaxis(a_c, 0, -1)
            below = src + 1 < mn  # row M + 1 takes source M through its lower block
            lo[:, :, src[below] + 1] = np.moveaxis(lo_c, 0, -1)[:, :, below]
            above = src >= 1  # row M - 1 takes source M through its upper block
            up[:, :, src[above] - 1] = np.moveaxis(up_c, 0, -1)[:, :, above]
    return host


def _factor_chain_group(
    k, x, blocks, u_cols, zero, w_all, act, rows_m, cols_m, gdt, spec, dims, e_mirror,
    dense=None,
) -> tuple[_ChainGroup, Any]:
    """Assemble, factor and couple the probed blocks of one chain group.

    ``dense`` maps species-group indices to their ``_probe_dense_blocks`` blocks.
    """
    c, n = k.shape[0], k.shape[1] * zero.shape[-1]
    raw, us, ws = [], [], []
    for gi, (sp, (gl, gm)) in enumerate(zip(spec, dims)):
        e: Any = [None, None]
        if dense and gi in dense:
            raw.append((dense[gi], ("dense", gl, _dense_kinds(dense[gi], gl))))
        elif e_mirror is not None and sp[0] in e_mirror[0]:
            e = [
                jnp.tile(a[np.array(sp)][:, :gm, :gl, :gl], k.shape[1])
                for a in e_mirror[1:]
            ]
            raw.append((blocks[gi], e))
        else:
            raw.append((blocks[gi], e))
        u = jnp.moveaxis(jnp.stack([u[gi] for u in u_cols], -1), 0, -1)
        us.append(u.reshape(c, len(sp), gl, len(rows_m), n, -1))  # last axis (f, N)
        wq = w_all[np.array(sp)][:, :gl][:, :, list(cols_m)][:, :, :, act]
        wq = jnp.transpose(wq[:, :, :, :, k, x, :], (4, 3, 0, 1, 2, 5, 6))
        ws.append(wq.reshape(c, len(act), len(sp), gl, len(cols_m), n))
    return _refactor_group(
        _ChainGroup(
            _static(k), _static(x), (), tuple(us), tuple(ws), *[jnp.zeros(())] * 3
        ),
        tuple(raw),
        gdt,
        rows_m,
        cols_m,
        dims,
    ), tuple(raw)


@partial(jax.jit, donate_argnums=0, static_argnums=3)
def _put(full: jnp.ndarray, part: jnp.ndarray, i: int, axis: int) -> jnp.ndarray:
    return jax.lax.dynamic_update_slice_in_dim(full, part, i, axis)


def _factor_chunked(sel, e, gdt, chunk_bytes: float = 4e8):
    """``_thomas_factor`` over chain slices of the host blocks, into preallocated
    outputs: the peak is the factor plus one slice (10 GB for 7 GB at 64x64, (8, 16))."""
    c = sel[0].shape[0]
    parts = np.array_split(
        np.arange(c), int(min(c, max(1, -(-sum(b.nbytes for b in sel) // chunk_bytes))))
    )
    axes, full = (0, 0, 1, 1), cast(Any, None)  # chain axis of dinv, D, lo, up
    for ix in parts:
        a, b = int(ix[0]), int(ix[-1]) + 1
        fac = _thomas_factor(*[jnp.asarray(x[a:b]) for x in sel], *e, gdt)
        if len(parts) == 1:
            return fac
        if full is None:
            full = [
                jnp.zeros((*x.shape[:ax], c, *x.shape[ax + 1 :]), x.dtype)
                for x, ax in zip(fac, axes)
            ]
        full = [_put(f, x, a, ax) for f, x, ax in zip(full, fac, axes)]
    return (*full, *fac[4:])


def _refactor_group(g: _ChainGroup, raw, gdt, rows_m, cols_m, dims) -> _ChainGroup:
    solver = os.environ.get("GKX_CHAIN_SOLVER", "thomas")
    # "hybrid": cyclic reduction only for chains of more than one link, whose Thomas
    # sweep is latency-bound; single-link groups are bandwidth-bound and BCR's dense
    # coarse levels would multiply their memory.
    bcr = solver == "bcr" or (solver == "hybrid" and len(g.ky[0]) > 1)
    factors = tuple(
        _dense_factor_chunked(blocks, e[1], e[2], gdt) if isinstance(e, tuple)
        else _bcr_factor(*[jnp.asarray(x) for x in blocks], *e, gdt) if bcr
        else _factor_chunked(blocks, e, gdt)
        for blocks, e in raw
    )
    cap, dr, dc = _capacitance(factors, g.u, g.w, gdt, rows_m, cols_m, dims)
    return dataclasses.replace(g, factors=factors, cap=cap, dr=dr, dc=dc)


def refactor_chain_implicit_linear(
    op: ChainImplicitLinear, dt: float, *, free: bool = False
) -> Any:
    """``op`` at a new ``dt``: refactor from the probed blocks, no new probes.

    Same pytree structure, so a scan compiled for ``op`` reuses its executable.
    ``free`` releases ``op``'s device factors first (two copies do not fit at
    production size); ``op`` is unusable afterwards.
    """
    if free:
        _FACTORS.clear()  # the reuse cache may hold ``op``
        for g in op.groups:
            for a in jax.tree.leaves((g.factors, g.cap, g.dr, g.dc)):
                a.delete()
    raws = op.__dict__["_raw"]
    gdt = ARS_TABLEAUX[op.scheme][1][1][1] * float(dt)
    groups = tuple(
        _refactor_group(g, r, gdt, op.rows_m, op.cols_m, op.dims)
        for g, r in zip(op.groups, raws)
    )
    cfac = None if op.collisions is None else op.collisions.factor(float(dt))
    new = dataclasses.replace(op, groups=groups, dt=float(dt), cfac=cfac)
    for key in ("_raw", "_rhs", "_resid"):  # host-side extras, not pytree fields
        if key in op.__dict__:
            object.__setattr__(new, key, op.__dict__[key])
    return new


class ImexDtControl:
    """Chunk-level dt for the chain IMEX step (``fixed_dt = false``).

    Between chunks: ``dt = min(cfl 17 / w_nl, cfl 2.5 / rho, dt_err,
    dt_max)`` (``dt_max`` also stays below ``COLLISION_DT_CAP / rho(C)`` when
    collisions are a sub-step). ``rho`` is the spectral radius of the explicit linear remainder
    (drifts, ion mirror, drive) by Arnoldi at startup and 2.5 the measured
    ARK3/ARS3 interval on it (0.82 x 3.6); ``w_nl`` the bracket CFL rate of the
    current fields; 17 = 10 x 1.7: Cyclone KE 32x32 stays finite and within 2 SE of
    rk4-pi to 34 at beta 1e-4, 1e-3 and 0.015, and steps stop shrinking above 17; ``dt_err`` the embedded
    ARK3(2) estimate against ``rtol``: 1e-3 of the state per step, 2x the steps of
    1e-2, which put the saturated heat flux 6% above ``rk4-pi`` (three seeds,
    Cyclone KE 32x32x16, m_e/m_i 1/1836); 1e-3 is within 1% on the seed mean (docs/guidance.rst).
    The factor is rebuilt only when dt
    moves by more than 20% (down) or grows past 1.2x, and a non-finite chunk
    is rejected and redone at half the step.
    """

    def __init__(self, op, cfl_rate, *, dt_max, cfl=0.9, rtol=1e-3, iters=20):
        rhs, project = op.__dict__["_rhs"]
        self.cfl, self.rtol, self.dt_max = float(cfl), float(rtol), float(dt_max)
        if op.collisions is not None:  # the sub-step's splitting error is not in err
            self.dt_max = min(self.dt_max, COLLISION_DT_CAP / op.collisions.rho)

        def probe(op, G):
            G = project(G)  # a compact-mode step cuts the full-grid state here
            dG, fields = rhs(G)
            _, err = op.ars_step(G, dG, lambda s: rhs(s)[0], project, with_error=True)
            rel = jnp.linalg.norm(err) / (self.rtol * jnp.linalg.norm(G) + 1e-30)
            return rel, cfl_rate(fields)

        self._probe = cached_jit(probe)
        scale = 1.0e-8  # rhs(s v) / s is linear in v to O(s |v|^2)

        @cached_jit
        def remainder(op, v):  # on projected states: the ky < 0 rows are rebuilt
            v = project(v)
            return project(rhs(scale * v)[0] / scale - op.linear(v))

        rng = np.random.default_rng(0)
        shape = op.shape
        v = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
        q = [v / jnp.linalg.norm(v)]
        h = np.zeros((iters + 1, iters), complex)
        for j in range(iters):  # Arnoldi, as measured_streaming_frequency
            w = remainder(op, q[j].astype(op.groups[0].cap.dtype)).astype(q[j].dtype)
            for i, qi in enumerate(q):
                h[i, j] = complex(jnp.vdot(qi, w))
                w = w - h[i, j] * qi
            h[j + 1, j] = float(jnp.linalg.norm(w))
            q.append(w / max(h[j + 1, j], 1e-30))
        self.rho = float(np.abs(np.linalg.eigvals(h[:iters, :iters])).max())

    def propose(self, op, G) -> float:
        """Next dt from the state at the end of a chunk."""
        rel, w_nl = (float(x) for x in self._probe(op, G))
        dt = float(op.dt)
        dt_err = dt * min(1.5, max(0.5, 0.9 * max(rel, 1e-12) ** (-1.0 / 3.0)))
        dt_cfl = self.cfl * min(17.0 / max(w_nl, 1e-30), 2.5 / max(self.rho, 1e-30))
        self.last = dict(
            err=rel, bracket=w_nl, remainder=self.rho, dt_err=dt_err, dt_cfl=dt_cfl
        )
        return min(dt_err, dt_cfl, self.dt_max)

    def retune(self, op, dt: float):
        """``op`` at ``dt`` if it moved by more than 20%, else ``op``."""
        if dt < float(op.dt) / 1.2 or dt > 1.2 * float(op.dt):
            return refactor_chain_implicit_linear(op, dt, free=True)
        return op


def _static(a: np.ndarray) -> tuple:
    return tuple(map(tuple, np.asarray(a).tolist()))


@partial(jax.jit, static_argnames=("rows_m", "cols_m", "dims"))
def _capacitance(factors, u, wq, gdt, rows_m, cols_m, dims):
    """Equilibrated ``(I - gdt Q B^-1 U)^-1`` and its row/column scalings."""
    c, n, k = u[0].shape[0], u[0].shape[4], u[0].shape[-1]
    dtype = u[0].dtype

    def column(i):
        tot = 0.0
        for fac, ug, w, (_gl, gm) in zip(factors, u, wq, dims):
            ui = (
                jnp.zeros((c, *ug.shape[1:3], gm, n), dtype)
                .at[:, :, :, list(rows_m)]
                .set(ug[..., i])
            )
            y = _thomas_solve(fac, ui)[:, :, :, list(cols_m)]
            tot = tot + jnp.einsum("cfslmn,cslmn->cfn", w, y, precision=_HI)
        return tot.reshape(c, -1)

    qbu = jnp.moveaxis(
        jax.lax.map(column, jnp.arange(k), batch_size=_PROBE_BATCH), 0, -1
    )
    cap = jnp.eye(k, dtype=dtype) - gdt * qbu
    # Equilibrate before inverting: near-zonal chains carry field blocks four
    # orders apart (A_par against phi), cond 2e8 raw and ~1e3 balanced.
    dr = jnp.ones(cap.shape[:2], jnp.real(cap).dtype)
    dc = jnp.ones_like(dr)
    for _ in range(8):
        dr = dr / jnp.sqrt(jnp.abs(dr[:, :, None] * cap * dc[:, None]).max(2))
        dc = dc / jnp.sqrt(jnp.abs(dr[:, :, None] * cap * dc[:, None]).max(1))
    cap = jnp.linalg.inv(dr[:, :, None] * cap * dc[:, None])
    return cap, dr.astype(dtype), dc.astype(dtype)


def _share_chain_classes(idx, probed, nz: int, rate_tol: float):
    """Chains of one length that differ only by a small z-diagonal share one factor.

    Within each chain-length group, chains whose probed stiff blocks agree off the
    z-diagonal (``D``, the off-z-diagonal entries of the diagonal blocks and the
    ladder scalars, to 1e-6 of their largest entry) and whose z-diagonals agree
    within ``rate_tol`` (a rate, well below 1 / dt) form a class. Each class becomes
    its own group, factored once from its first chain; the other chains' z-diagonal
    difference ``delta`` is returned, to be taken out of the implicit operator and
    treated explicitly (hyperdiffusion is the chain-dependent part, at rates of
    order 1e-2 against 1e2-1e3 for streaming and end damping).

    Returns the new ``idx`` and ``probed`` and, per new group, ``(ky, kx, deltas)``
    with ``deltas`` per species group ``(chains, s, gl, gm, N)``.
    """
    new_idx, new_probed, remainders = [], [], []
    for (k, x), (s_parts, u_cols) in zip(idx, probed):
        c, n = k.shape[0], k.shape[1] * nz
        ii = np.arange(n)
        keys, zds = [], []
        for diag, d, a_lo, a_up in s_parts:
            off = diag.copy()
            off[..., ii, ii] = 0
            keys += [off.reshape(c, -1), d.reshape(c, -1), a_lo.reshape(c, -1),
                     a_up.reshape(c, -1)]
            zds.append(diag[..., ii, ii].reshape(c, -1))
        key, zd = np.concatenate(keys, 1), np.concatenate(zds, 1)
        tol_key = 1e-6 * max(float(np.abs(key).max()), 1e-300)
        reps: list[int] = []
        label = np.empty(c, int)
        for i in range(c):
            for r_i, r in enumerate(reps):
                if (np.abs(key[i] - key[r]).max() <= tol_key
                        and np.abs(zd[i] - zd[r]).max() <= rate_tol):
                    label[i] = r_i
                    break
            else:
                label[i] = len(reps)
                reps.append(i)
        for r_i, r in enumerate(reps):
            members = np.flatnonzero(label == r_i)
            new_idx.append((k[members], x[members]))
            parts = [tuple(a[r:r + 1] for a in part) for part in s_parts]
            cols = [tuple(a[:, members] for a in u_f) for u_f in u_cols]
            new_probed.append((parts, cols))
            deltas = tuple(
                np.ascontiguousarray(diag[members][..., ii, ii] - diag[r][None][..., ii, ii])
                for diag, *_ in s_parts)
            remainders.append((k[members], x[members], deltas))
    return new_idx, new_probed, remainders


def build_chain_implicit_linear(
    split_rhs: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    fields: Callable[[jnp.ndarray], jnp.ndarray],
    shape: tuple[int, ...],
    dt: float,
    *,
    modes: np.ndarray,
    scheme: str = "imex-ars3",
    dtype=jnp.complex64,
    check_tol: float | None = None,
    mirror_rhs: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray] | None = None,
    collision_rhs: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray] | None = None,
    moments: Sequence[tuple[int, int]] | None = None,
) -> ChainImplicitLinear:
    """Probe the stiff linear terms per chain and factor ``I - gamma dt L``.

    ``fields(G)`` is the linear field solve, stacked ``(nf, Nky, Nkx, Nz)``;
    ``split_rhs(G, F)`` the implicit terms' RHS of ``G`` with the fields ``F``
    imposed. ``L G = split_rhs(G, fields(G))``; ``S = split_rhs(., 0)`` and
    ``U = split_rhs(0, .)`` are probed separately, ``Q`` from unit moments.
    ``modes`` (``Nky x Nkx`` bool) selects what is solved: every ``ky >= 0``
    mode, dealiased or not (leaving dealiased-out modes explicit makes their
    stiff terms explicit). ``ky < 0`` rows pass through; the projector
    rebuilds them. ``mirror_rhs`` is the part of ``split_rhs`` that is the
    mirror force (species it is nonzero for get the ``Nl N`` blocks).
    ``collision_rhs(G, F)`` is the collision operator alone, same convention:
    given, every step ends with its local backward-Euler sub-step
    (:class:`_LocalCollisions`), so ``nu`` does not bound ``dt``; the caller
    then leaves collisions out of the explicit RHS. The factorization is
    checked by the residual of one solve. ``moments`` gives each species'
    ``(Nl, Nm)`` when the state is zero-padded above them: species factor, and
    the collision sub-step acts, at their own counts.
    """
    ns, nl, nm, _nky, _nkx, nz = shape
    split, fld = cached_jit(split_rhs), cached_jit(fields)
    coll = None if collision_rhs is None else cached_jit(collision_rhs)
    zero = jnp.zeros(shape, dtype)
    zero_f = jnp.zeros_like(fld(zero))
    # Graph digests cover geometry and parameters bitwise: same deck+dt, same factor.
    keyed: tuple[Any, ...] = (
        getattr(split, "key")(zero, zero_f),
        getattr(fld, "key")(zero),
    )
    if coll is not None:
        keyed += (getattr(coll, "key")(zero, zero_f),)
    bits = np.asarray(modes, bool).tobytes()
    counts = None if moments is None else tuple(map(tuple, moments))
    share = os.environ.get("GKX_SHARE_CHAIN_FACTORS", "0") == "1"
    drift = os.environ.get("GKX_IMPLICIT_DRIFT", "0") == "1"
    if share and drift:
        raise ValueError("GKX_SHARE_CHAIN_FACTORS and GKX_IMPLICIT_DRIFT do not combine")
    reuse = (
        None
        if None in keyed
        else (*keyed, shape, dt, scheme, dtype, check_tol, bits, counts, share, drift)
    )
    if reuse in _FACTORS:
        return _FACTORS[reuse]
    _FACTORS.clear()  # one factor alive at a time: it can fill the device

    def lin(v):
        return split(v, fld(v))

    # Q: the field solve is local in (ky, kx, z), so one unit moment per
    # (s, l, m) slot over every mode gives all of its weights.
    def unit_fields():
        return jax.lax.map(
            lambda i: fld(
                jnp.broadcast_to(
                    jnp.zeros(ns * nl * nm, dtype)
                    .at[i]
                    .set(1)
                    .reshape(ns, nl, nm, 1, 1, 1),
                    shape,
                )
            ),
            jnp.arange(ns * nl * nm),
        )

    w_all = cached_jit(unit_fields)()
    w_all = w_all.reshape(ns, nl, nm, *zero_f.shape)  # (s, l, m, nf, ky, kx, z)
    w_np = np.abs(np.asarray(w_all))
    act = np.nonzero(w_np.max(axis=(0, 1, 2, 4, 5, 6)) > 0)[0]
    cols_m = tuple(int(m) for m in np.nonzero(w_np.max(axis=(0, 1, 3, 4, 5, 6)) > 0)[0])
    rng = np.random.default_rng(0)
    probe_f = jnp.asarray(rng.normal(size=zero_f.shape), dtype)
    resp = np.abs(np.asarray(split(zero, probe_f))).max(axis=(0, 1, 3, 4, 5))
    rows_m = tuple(int(m) for m in np.nonzero(resp > 1e-9 * max(resp.max(), 1e-300))[0])

    by_len: dict[int, list] = {}
    for chain in _chains(cached_jit(lin), shape, np.asarray(modes, dtype=bool), dtype):
        by_len.setdefault(len(chain), []).append(chain)
    idx = [
        (np.array(c)[..., 0], np.array(c)[..., 1]) for _, c in sorted(by_len.items())
    ]
    gdt = ARS_TABLEAUX[scheme][1][1][1] * float(dt)

    spec: tuple[tuple[int, ...], ...] = (tuple(range(ns)),)
    e_mirror, s_only = None, split
    if mirror_rhs is not None:
        mir = cached_jit(mirror_rhs)
        r0, c0 = np.argwhere(modes)[-1]

        # z- and mode-local, the same at every mode: one probe per slot.
        def unit_mirror():
            return jax.lax.map(
                lambda i: mir(
                    jnp.zeros(ns * nl * nm, dtype)
                    .at[i]
                    .set(1)
                    .reshape(ns, nl, nm, 1, 1, 1)
                    * jnp.ones(shape, dtype),
                    zero_f,
                )[..., r0, c0, :],
                jnp.arange(ns * nl * nm),
            )

        ef = cached_jit(unit_mirror)()
        ef = np.asarray(ef).reshape(ns, nl, nm, ns, nl, nm, nz)
        mono = [i for i in range(ns) if np.abs(ef[i, :, :, i]).max() > 0]
        e_lo, e_up = (np.zeros((ns, nm, nl, nl, nz), ef.dtype) for _ in range(2))
        for i in mono:  # e[s, m, l, l'] couples (l', m -+ 1) into (l, m)
            e_lo[i, 1:] = np.diagonal(ef[i, :, :, i], 1, 1, 3).transpose(3, 1, 0, 2)
            e_up[i, :-1] = np.diagonal(ef[i, :, :, i], -1, 1, 3).transpose(3, 1, 0, 2)
        plain = tuple(i for i in range(ns) if i not in mono)
        spec = tuple(g for g in (plain, tuple(mono)) if g)
        e_mirror = (tuple(mono), jnp.asarray(e_lo, dtype), jnp.asarray(e_up, dtype))

        # S probes have F = 0, where the mirror is the probed z-local ef:
        # applying it is cheaper than a second RHS assembly per probe.
        ef_s = jnp.asarray(np.einsum("plmpqnz->pqnlmz", ef), dtype)

        def s_only(v, F):
            return split(v, F) - jnp.einsum("sqnlmz,slmyxz->sqnyxz", ef_s, v)

    # The fields reach moments up to max(rows_m, cols_m): a species keeping
    # fewer stays at the state's counts.
    need = max(rows_m + cols_m, default=0)
    per = [
        c if c is not None and c[1] > need else (nl, nm) for c in counts or [None] * ns
    ]
    spec = tuple(
        tuple(i for i in g if per[i] == d)
        for g in spec
        for d in dict.fromkeys(per[i] for i in g)
    )
    dims = tuple((int(per[g[0]][0]), int(per[g[0]][1])) for g in spec)

    probe_s = cached_jit(jax.vmap(lambda v: s_only(v, zero_f)))
    probe_u = cached_jit(jax.vmap(lambda F: split(zero, F)))
    probed = _probe_stiff_blocks(
        idx, probe_s, probe_u, zero, zero_f, act, rows_m, spec, dims
    )
    dense_parts: list = [None] * len(idx)
    if drift and e_mirror is not None:
        # The fast species (those with the implicit mirror) carry the implicit
        # drifts too: their blocks are probed whole, with no assumed structure.
        probe_full = cached_jit(jax.vmap(lambda v: split(v, zero_f)))
        dense_parts = [{} for _ in idx]
        for gi, (sp, (gl, gm)) in enumerate(zip(spec, dims)):
            if sp[0] in e_mirror[0]:
                for g, blocks in enumerate(
                    _probe_dense_blocks(idx, probe_full, zero, sp, gl, gm)
                ):
                    dense_parts[g][gi] = blocks
    remainders: list = []
    if share:
        # Chains with one operator up to a small z-diagonal share one factor; the
        # difference goes to the explicit side (well below 1 / dt).
        idx, probed, remainders = _share_chain_classes(idx, probed, nz, 0.1 / float(dt))
    built = [
        _factor_chain_group(
            k,
            x,
            s_parts,
            u_cols,
            zero,
            w_all,
            act,
            rows_m,
            cols_m,
            gdt,
            spec,
            dims,
            e_mirror,
            dense_parts[g],
        )
        for g, ((k, x), (s_parts, u_cols)) in enumerate(zip(idx, probed))
    ]
    groups = [g for g, _raw in built]
    mask = np.zeros(shape[3:5], bool)
    for k, x in idx:
        mask[k, x] = True
    on = jnp.asarray(mask, dtype)[None, None, None, :, :, None]
    linear = lin
    if remainders:
        moved = [
            (ky, kx, tuple(jnp.asarray(dl, dtype) for dl in deltas))
            for ky, kx, deltas in remainders
            if any(np.abs(dl).max() > 0 for dl in deltas)
        ]
        ixs = [_ix(sp, gl, gm) for sp, (gl, gm) in zip(spec, dims)]

        def linear(v):  # L minus the z-diagonal parts moved to the explicit side
            out = lin(v)
            for ky, kx, deltas in moved:
                xg = _gather(ky, kx, v)
                corr = jnp.zeros_like(xg)
                for dl, ix in zip(deltas, ixs):
                    corr = corr.at[ix].set(dl * xg[ix])
                corr = jnp.moveaxis(corr.reshape(*corr.shape[:4], ky.shape[1], nz), 0, 3)
                out = out.at[:, :, :, ky, kx, :].add(-corr)
            return out

    op = ChainImplicitLinear(
        tuple(groups), tuple(shape), float(dt), scheme, rows_m, cols_m, linear, spec, dims
    )
    # One solve's residual certifies every structural assumption at once
    # (Hermite tridiagonality, z-local fields, the chain partition).
    r = on * jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype)

    def residual(op):  # only the solved rows: ky < 0 rows are rebuilt
        # Compiled: run eagerly, the factor's layout changes would be real copies.
        y = jax.jit(lambda o, x: o.solve(x))(op, r)
        return float(jnp.linalg.norm(on * (y - gdt * op.linear(y) - r)) / jnp.linalg.norm(r))

    err = residual(op)
    # Refine (one more linear apply and solve per stage) only where needed:
    # 32x32, (4, 8), complex64: 1e-3 at dt 0.05, 3e-2 at 0.2, 0.8 at 0.8.
    if e_mirror is not None and err > 1.0e-2:
        op = dataclasses.replace(op, on=on)
        err = residual(op)
    # I - gamma dt L reaches cond 4e5 on the Cyclone tutorial box (A_par at
    # small k_perp), so a complex64 solve, dense or structured, leaves a
    # ~5e-3 residual; a broken structural assumption leaves O(1).
    if check_tol is None:
        check_tol = 5.0e-2 if jnp.finfo(dtype).bits <= 32 else CHAIN_RESIDUAL_GATE
    if not err < check_tol:
        raise ValueError(
            f"structured implicit factor residual {err:.2e} > {check_tol:.0e}: the "
            'stiff operator is not block-tridiagonal in Hermite with z-local fields; use method = "rk4-pi"'
        )
    if coll is not None:
        loc = _LocalCollisions(coll, fld, shape, dtype, moments)
        op = dataclasses.replace(op, collisions=loc, cfac=loc.factor(float(dt)))
    object.__setattr__(op, "_raw", tuple(raw for _g, raw in built))
    # Kept in the precision of the run: the status gate depends on it.
    single = jnp.finfo(dtype).bits <= 32
    object.__setattr__(op, "_resid", np.float32(err) if single else float(err))
    _FACTORS.update({reuse: op} if reuse else {})
    return op


StatsSolveStepFn = Callable[
    [jnp.ndarray, jnp.ndarray, ImplicitSolveStats],
    tuple[jnp.ndarray, ImplicitSolveStats],
]
DiagnosticStepFn = Callable[
    [tuple[Any, ...], Any],
    tuple[tuple[Any, ...], tuple[Any, Any]],
]


def _advance_imex_nonlinear_state(
    G: jnp.ndarray,
    stats: Any,
    *,
    dt_val: jnp.ndarray,
    method: str,
    nonlinear_term: NonlinearTermFn,
    solve_step: Callable[[jnp.ndarray, jnp.ndarray, Any], tuple[jnp.ndarray, Any]],
    project_state: ProjectFn,
) -> tuple[jnp.ndarray, Any]:
    """One IMEX step, threading whatever solve status ``solve_step`` carries.

    SSPX3 takes three implicit solves per step, so the status is threaded
    through all three rather than summarizing only the last one.
    """

    if method == "sspx3":

        def _euler_step(
            G_state: jnp.ndarray, carried: Any, dt_stage: jnp.ndarray
        ) -> tuple[jnp.ndarray, Any]:
            rhs_stage = G_state + dt_stage * nonlinear_term(G_state)
            return solve_step(G_state, rhs_stage, carried)

        G1, stats = _euler_step(G, stats, _SSPX3_ADT * dt_val)
        G2_euler, stats = _euler_step(G1, stats, _SSPX3_ADT * dt_val)
        G2 = project_state((1.0 - _SSPX3_W1) * G + (_SSPX3_W1 - 1.0) * G1 + G2_euler)
        G3, stats = _euler_step(G2, stats, _SSPX3_ADT * dt_val)
        return (
            (1.0 - _SSPX3_W2 - _SSPX3_W3) * G
            + _SSPX3_W3 * G1
            + (_SSPX3_W2 - 1.0) * G2
            + G3
        ), stats

    rhs = G + dt_val * nonlinear_term(G)
    return solve_step(G, rhs, stats)


def advance_imex_nonlinear_state(
    G: jnp.ndarray,
    *,
    dt_val: jnp.ndarray,
    method: str,
    nonlinear_term: NonlinearTermFn,
    solve_step: SolveStepFn,
    project_state: ProjectFn,
) -> jnp.ndarray:
    """Advance one IMEX nonlinear step with optional SSPX3 stage composition."""

    def _stats_free(
        G_state: jnp.ndarray, rhs: jnp.ndarray, carried: Any
    ) -> tuple[jnp.ndarray, Any]:
        return solve_step(G_state, rhs), carried

    G_new, _ = _advance_imex_nonlinear_state(
        G,
        None,
        dt_val=dt_val,
        method=method,
        nonlinear_term=nonlinear_term,
        solve_step=_stats_free,
        project_state=project_state,
    )
    return G_new


def advance_imex_nonlinear_state_with_stats(
    G: jnp.ndarray,
    stats: ImplicitSolveStats,
    *,
    dt_val: jnp.ndarray,
    method: str,
    nonlinear_term: NonlinearTermFn,
    solve_step: StatsSolveStepFn,
    project_state: ProjectFn,
) -> tuple[jnp.ndarray, ImplicitSolveStats]:
    """Advance one IMEX step and fold every implicit solve into ``stats``."""

    return _advance_imex_nonlinear_state(
        G,
        stats,
        dt_val=dt_val,
        method=method,
        nonlinear_term=nonlinear_term,
        solve_step=solve_step,
        project_state=project_state,
    )


def make_imex_diagnostic_step(
    *,
    method: str,
    nonlinear_term: NonlinearTermFn,
    solve_step: SolveStepFn,
    project_state: ProjectFn,
    state_dtype: jnp.dtype,
    real_dtype: jnp.dtype,
    dt_val: jnp.ndarray,
    compute_fields_fn: FieldSolveFn,
    cache: Any,
    params: Any,
    term_cfg: Any,
    external_phi: jnp.ndarray | float | None,
    compute_diag_from_state: DiagnosticFn,
    diagnostics_stride: int,
    select_diagnostics_fn: Callable[..., Any],
    show_progress: bool,
    steps: int,
    progress_total: jnp.ndarray,
    emit_progress_fn: Callable[..., jnp.ndarray],
    use_collision_split: bool = False,
    damping: Any | None = None,
    collision_scheme: str = "implicit",
    apply_collision_split_fn: CollisionSplitFn | None = None,
    solve_step_with_stats: StatsSolveStepFn | None = None,
) -> DiagnosticStepFn:
    """Build one IMEX diagnostic scan step with injected runtime seams.

    With ``solve_step_with_stats`` the carry grows one
    :class:`~gkx.solvers.linear.implicit.ImplicitSolveStats` leaf and every
    implicit solve folds into it, which is how this route gets a convergence
    channel a traced step cannot raise on. Without it the step
    keeps exactly the five-element carry, and the same solve, it had.
    """

    carries_solve_stats = solve_step_with_stats is not None

    def _advance(G: jnp.ndarray, stats: Any) -> tuple[jnp.ndarray, Any]:
        if solve_step_with_stats is None:
            return (
                advance_imex_nonlinear_state(
                    G,
                    dt_val=dt_val,
                    method=method,
                    nonlinear_term=nonlinear_term,
                    solve_step=solve_step,
                    project_state=project_state,
                ),
                stats,
            )
        return advance_imex_nonlinear_state_with_stats(
            G,
            stats,
            dt_val=dt_val,
            method=method,
            nonlinear_term=nonlinear_term,
            solve_step=solve_step_with_stats,
            project_state=project_state,
        )

    def step(
        carry: tuple[Any, ...],
        idx: Any,
    ) -> tuple[tuple[Any, ...], tuple[Any, Any]]:
        G, G_prev_step, fields_prev_step, diag_prev, t_prev = carry[:5]
        solve_stats = carry[5] if carries_solve_stats else None
        G_new, solve_stats = _advance(G, solve_stats)
        if use_collision_split and damping is not None:
            if apply_collision_split_fn is None:
                raise ValueError(
                    "apply_collision_split_fn is required when collision split is active"
                )
            G_new = apply_collision_split_fn(G_new, damping, dt_val, collision_scheme)
        G_new = project_state(G_new)
        # Keep scan carry dtype stable under mixed-precision scalar constants.
        G_new = jnp.asarray(G_new, dtype=state_dtype)
        t_new = jnp.asarray(t_prev + dt_val, dtype=real_dtype)
        fields_new = compute_fields_fn(
            G_new, cache, params, terms=term_cfg, external_phi=external_phi
        )

        def _compute_diag():
            return compute_diag_from_state(
                G_new, fields_new, G_prev_step, fields_prev_step, dt_val
            )

        diag = select_diagnostics_fn(
            idx,
            diagnostics_stride=diagnostics_stride,
            diag_prev=diag_prev,
            compute_diag_fn=_compute_diag,
            steps=steps,
        )
        G_new = emit_progress_fn(
            G_new,
            show_progress=show_progress,
            diag=diag,
            idx=idx,
            steps=steps,
            t_new=t_new,
            progress_total=progress_total,
        )
        next_carry: tuple[Any, ...] = (G_new, G_new, fields_new, diag, t_new)
        if carries_solve_stats:
            next_carry = (*next_carry, solve_stats)
        return next_carry, (diag, t_new)

    return step


def run_imex_diagnostic_scan(
    step_fn: DiagnosticStepFn,
    initial_carry: tuple[Any, ...],
    *,
    steps: int,
    checkpoint: bool,
    return_solve_stats: bool = False,
) -> DiagnosticScanOutput | tuple[Any, ...]:
    """Run the fixed-step IMEX diagnostic scan.

    ``return_solve_stats=True`` appends the carry's trailing
    :class:`~gkx.solvers.linear.implicit.ImplicitSolveStats`, or ``None`` when
    the step was built without one. A caller that does not ask never reads the
    leaf, so XLA drops the status arithmetic and the compiled scan is the graph
    it was before.
    """

    scan_step = jax.checkpoint(step_fn) if checkpoint else step_fn
    idx = jnp.arange(steps, dtype=jnp.int32)
    final_carry, scan_diag_out = jax.lax.scan(
        scan_step,
        initial_carry,
        idx,
        length=steps,
    )
    G_final = final_carry[0]
    if not return_solve_stats:
        return G_final, scan_diag_out
    solve_stats = final_carry[5] if len(final_carry) > 5 else None
    return G_final, scan_diag_out, solve_stats


__all__ = [
    "ARS_TABLEAUX",
    "ChainImplicitLinear",
    "collisions_bind",
    "IMEX_CHAIN_METHODS",
    "ImexDtControl",
    "StatsSolveStepFn",
    "advance_imex_nonlinear_state",
    "advance_imex_nonlinear_state_with_stats",
    "build_chain_implicit_linear",
    "imex_fixed_point_guess",
    "integrate_cached_imex_scan",
    "make_imex_diagnostic_step",
    "make_imex_nonlinear_term",
    "make_imex_solve_step",
    "make_imex_solve_step_with_stats",
    "refactor_chain_implicit_linear",
    "run_imex_diagnostic_scan",
    "solve_imex_step",
    "solve_imex_step_with_stats",
]
