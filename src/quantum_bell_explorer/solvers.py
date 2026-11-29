"""Unified solver wrapper and comparison utilities for CLARABEL and MOSEK."""

from __future__ import annotations

import importlib.util
import os
import time
from typing import Any

import cvxpy as cp

from quantum_bell_explorer.config import SolverConfig
from quantum_bell_explorer.types import BellInequality, MatrixField, POVMList


class SolverUnavailableError(RuntimeError):
    """Raised when the requested SDP solver or its license is unavailable."""


def _is_clarabel_available() -> bool:
    return importlib.util.find_spec("clarabel") is not None


def _is_mosek_pkg_available() -> bool:
    return importlib.util.find_spec("mosek") is not None


def resolve_solver(solver_cfg: SolverConfig) -> tuple[str, list[str]]:
    """Resolve the solver name and verify availability without silent fallback."""
    warnings: list[str] = []

    if solver_cfg.name == "CLARABEL":
        if not _is_clarabel_available():
            raise SolverUnavailableError("CLARABEL is not installed in CVXPY.")
        return "CLARABEL", warnings

    if solver_cfg.name == "MOSEK":
        lic_path = os.environ.get("MOSEKLM_LICENSE_FILE", "").strip()
        mosek_installed = _is_mosek_pkg_available()
        mosek_ok = mosek_installed and bool(lic_path) and os.path.exists(lic_path)
        if mosek_ok:
            return "MOSEK", warnings
        reason = (
            "MOSEK requested but unavailable "
            f"(installed={mosek_installed}, MOSEKLM_LICENSE_FILE='{lic_path}')."
        )
        if solver_cfg.allow_fallback and _is_clarabel_available():
            warnings.append(f"SOLVER_FALLBACK_TO_CLARABEL: {reason}")
            return "CLARABEL", warnings
        raise SolverUnavailableError(reason)

    raise SolverUnavailableError(f"Unsupported solver: {solver_cfg.name}")


def _build_solver_kwargs(solver_name: str, solver_cfg: SolverConfig) -> dict[str, Any]:
    opts = dict(solver_cfg.options or {})
    if solver_name == "CLARABEL":
        allowed = {
            "tol_gap_abs",
            "tol_gap_rel",
            "tol_feas",
            "max_iter",
            "verbose",
            "equilibrate_enable",
            "static_regularization_enable",
            "static_regularization_constant",
            "dynamic_regularization_enable",
            "dynamic_regularization_delta",
            "dynamic_regularization_eps",
            "iterative_refinement_enable",
            "iterative_refinement_max_iter",
            "iterative_refinement_abstol",
            "iterative_refinement_reltol",
            "presolve_enable",
            "max_threads",
            "reduced_tol_gap_abs",
            "reduced_tol_gap_rel",
            "reduced_tol_feas",
        }
        out = {k: v for k, v in opts.items() if k in allowed}
        if "max_threads" not in out:
            env_threads = os.environ.get("OMP_NUM_THREADS", "1").strip()
            out["max_threads"] = max(1, int(env_threads)) if env_threads.isdigit() else 1
        return out

    if solver_name == "MOSEK":
        mosek_params = dict(opts.get("mosek_params", {}))
        if "tol_gap_abs" in opts:
            mosek_params.setdefault("MSK_DPAR_INTPNT_CO_TOL_DFEAS", float(opts["tol_gap_abs"]))
        if "tol_gap_rel" in opts:
            mosek_params.setdefault("MSK_DPAR_INTPNT_CO_TOL_REL_GAP", float(opts["tol_gap_rel"]))
        if "tol_feas" in opts:
            mosek_params.setdefault("MSK_DPAR_INTPNT_CO_TOL_PFEAS", float(opts["tol_feas"]))
        kwargs: dict[str, Any] = {}
        if mosek_params:
            kwargs["mosek_params"] = mosek_params
        if "verbose" in opts:
            kwargs["verbose"] = bool(opts["verbose"])
        return kwargs

    return {}


def solve_cvxpy_problem(
    prob: cp.Problem,
    solver_cfg: SolverConfig,
) -> tuple[str, str, list[str]]:
    """Solve a CVXPY problem and return (status, used_solver_name, warnings)."""
    used_solver, warnings = resolve_solver(solver_cfg)
    warm_start = bool((solver_cfg.options or {}).get("warm_start", False))
    kwargs = _build_solver_kwargs(used_solver, solver_cfg)
    try:
        prob.solve(solver=used_solver, warm_start=warm_start, **kwargs)
    except Exception as exc:
        raise SolverUnavailableError(f"Solver {used_solver} failed: {exc}") from exc

    status = str(prob.status or "UNKNOWN")
    if status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        warnings.append(f"NON_OPTIMAL_SOLVER_STATUS:{status}")
    return status, used_solver, warnings


def compare_solvers_on_instance(
    ineq: BellInequality,
    A_povms: POVMList,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool,
    matrix_field: MatrixField,
    solver_configs: list[SolverConfig],
) -> list[dict[str, Any]]:
    """Run state SDP and independent validation across multiple solver configs."""
    from quantum_bell_explorer.sdp_core import solve_state_sdp
    from quantum_bell_explorer.validator import validate_solution

    results: list[dict[str, Any]] = []
    for cfg in solver_configs:
        t0 = time.perf_counter()
        try:
            rho, status, used_solver, sol_warnings = solve_state_sdp(
                ineq=ineq,
                A_povms=A_povms,
                B_povms=B_povms,
                dim_a=dim_a,
                dim_b=dim_b,
                ppt_constraint=ppt_constraint,
                matrix_field=matrix_field,
                solver_cfg=cfg,
            )
            report = validate_solution(
                ineq=ineq,
                rho=rho,
                A_povms=A_povms,
                B_povms=B_povms,
                dim_a=dim_a,
                dim_b=dim_b,
                ppt_constraint=ppt_constraint,
            )
            results.append(
                {
                    "requested_solver": cfg.name,
                    "used_solver": used_solver,
                    "status": status,
                    "elapsed_sec": time.perf_counter() - t0,
                    "raw_score": report.raw_score,
                    "raw_violation": report.raw_violation,
                    "repaired_score": report.repaired_score,
                    "repaired_violation": report.repaired_violation,
                    "lambda_min_rho_raw": report.lambda_min_rho_raw,
                    "lambda_min_rho_pt_raw": report.lambda_min_rho_pt_raw,
                    "alpha": report.alpha,
                    "warnings": sol_warnings + report.warnings,
                }
            )
        except SolverUnavailableError as exc:
            results.append(
                {
                    "requested_solver": cfg.name,
                    "used_solver": None,
                    "status": "UNAVAILABLE",
                    "elapsed_sec": time.perf_counter() - t0,
                    "error": str(exc),
                }
            )
    return results
