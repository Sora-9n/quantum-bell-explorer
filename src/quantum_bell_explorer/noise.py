"""White-noise resistance analysis and Dinkelbach visibility optimization."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

from quantum_bell_explorer.config import RunConfig
from quantum_bell_explorer.inequalities import evaluate_bell_score
from quantum_bell_explorer.sdp_core import (
    solve_alice_sdp,
    solve_bob_sdp,
    solve_state_sdp,
)
from quantum_bell_explorer.types import BellInequality, MatrixField, POVMList, ValidationReport
from quantum_bell_explorer.validator import validate_solution


@dataclass
class DinkelbachStepRecord:
    """Record of one outer Dinkelbach iteration."""

    outer_iter: int
    input_v_c: float
    aux_objective_final: float
    candidate_s_repaired: float
    candidate_s_white: float
    candidate_v_c: Optional[float]
    accepted: bool
    accepted_v_c: float
    inner_iters: int
    monotonicity_violations: int


@dataclass
class WhiteNoiseResult:
    """Baseline and optional Dinkelbach-optimized white-noise resistance metrics."""

    run_mode: str
    inequality_name: str
    classical_bound_verified: float
    baseline_s_repaired: float
    baseline_s_white: float
    baseline_repaired_violation: float
    baseline_v_c: Optional[float]
    baseline_p_noise: Optional[float]
    optimized: bool
    final_s_repaired: float
    final_s_white: float
    final_repaired_violation: float
    final_v_c: Optional[float]
    final_p_noise: Optional[float]
    outer_history: list[DinkelbachStepRecord] = field(default_factory=list)
    elapsed_sec: float = 0.0
    warnings: list[str] = field(default_factory=list)
    rho_repaired: Optional[np.ndarray] = field(default=None, repr=False)
    A_repaired: Optional[POVMList] = field(default=None, repr=False)
    B_repaired: Optional[POVMList] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and iteration logs to a JSON-compatible dictionary."""
        return {
            "run_mode": self.run_mode,
            "inequality_name": self.inequality_name,
            "classical_bound_verified": float(self.classical_bound_verified),
            "baseline": {
                "s_repaired": float(self.baseline_s_repaired),
                "s_white": float(self.baseline_s_white),
                "repaired_violation": float(self.baseline_repaired_violation),
                "v_c": None if self.baseline_v_c is None else float(self.baseline_v_c),
                "p_noise": None if self.baseline_p_noise is None else float(self.baseline_p_noise),
            },
            "optimized": bool(self.optimized),
            "final": {
                "s_repaired": float(self.final_s_repaired),
                "s_white": float(self.final_s_white),
                "repaired_violation": float(self.final_repaired_violation),
                "v_c": None if self.final_v_c is None else float(self.final_v_c),
                "p_noise": None if self.final_p_noise is None else float(self.final_p_noise),
            },
            "outer_history": [asdict(r) for r in self.outer_history],
            "elapsed_sec": float(self.elapsed_sec),
            "warnings": list(self.warnings),
        }


def compute_white_noise_metrics(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool = True,
) -> tuple[ValidationReport, float, Optional[float], Optional[float]]:
    """Compute repaired Bell score, white-noise expectation S_white, v_c, and p_noise.

    Returns (validation_report, s_white, None, None) when s_repaired <= L or s_white >= L.
    """
    val = validate_solution(
        ineq=ineq,
        rho=rho,
        A_povms=A_povms,
        B_povms=B_povms,
        dim_a=dim_a,
        dim_b=dim_b,
        ppt_constraint=ppt_constraint,
    )
    assert val.rho_repaired is not None
    assert val.A_repaired is not None
    assert val.B_repaired is not None

    dim_total = dim_a * dim_b
    rho_white = np.eye(dim_total, dtype=val.rho_repaired.dtype) / float(dim_total)
    s_white = evaluate_bell_score(ineq, rho_white, val.A_repaired, val.B_repaired)
    s_rep = val.repaired_score
    L = val.classical_bound_verified

    if s_rep <= L or s_white >= L:
        return val, s_white, None, None

    denom = s_rep - s_white
    if denom <= 0.0:
        return val, s_white, None, None

    v_c = float((L - s_white) / denom)
    p_noise = float(1.0 - v_c)
    return val, s_white, v_c, p_noise


def _make_effective_state(
    rho: np.ndarray,
    rho_white: np.ndarray,
    v_k: float,
    matrix_field: MatrixField,
) -> np.ndarray:
    eff = v_k * rho + (1.0 - v_k) * rho_white
    if matrix_field == "real":
        r_eff = np.real(eff).astype(np.float64)
        return 0.5 * (r_eff + r_eff.T)
    c_eff = eff.astype(np.complex128)
    return 0.5 * (c_eff + c_eff.conj().T)


def evaluate_white_noise_baseline(
    run_cfg: RunConfig,
    rho: np.ndarray,
    A_povms: POVMList,
    B_povms: POVMList,
) -> WhiteNoiseResult:
    """Evaluate baseline white-noise critical visibility without optimization."""
    t0 = time.perf_counter()
    ineq = run_cfg.inequality
    sys_cfg = run_cfg.system
    val, s_white, v_c, p_noise = compute_white_noise_metrics(
        ineq=ineq,
        rho=rho,
        A_povms=A_povms,
        B_povms=B_povms,
        dim_a=sys_cfg.dim_a,
        dim_b=sys_cfg.dim_b,
        ppt_constraint=sys_cfg.ppt_constraint,
    )
    return WhiteNoiseResult(
        run_mode="noise_analysis",
        inequality_name=ineq.name,
        classical_bound_verified=val.classical_bound_verified,
        baseline_s_repaired=val.repaired_score,
        baseline_s_white=s_white,
        baseline_repaired_violation=val.repaired_violation,
        baseline_v_c=v_c,
        baseline_p_noise=p_noise,
        optimized=False,
        final_s_repaired=val.repaired_score,
        final_s_white=s_white,
        final_repaired_violation=val.repaired_violation,
        final_v_c=v_c,
        final_p_noise=p_noise,
        outer_history=[],
        elapsed_sec=time.perf_counter() - t0,
        warnings=list(val.warnings),
        rho_repaired=val.rho_repaired,
        A_repaired=val.A_repaired,
        B_repaired=val.B_repaired,
    )


def optimize_white_noise_dinkelbach(
    run_cfg: RunConfig,
    rho_init: np.ndarray,
    A_init: POVMList,
    B_init: POVMList,
    max_outer_iters: Optional[int] = None,
    inner_max_iters: Optional[int] = None,
) -> WhiteNoiseResult:
    """Minimize critical visibility v_c via modified Dinkelbach seesaw iteration.

    At outer step k with v_k, Alice and Bob POVMs are updated against the effective
    noisy state rho_eff = v_k * rho + (1 - v_k) * I / D, maximizing
    v_k * S(rho, A, B) + (1 - v_k) * S_white(A, B) - L.
    """
    t0 = time.perf_counter()
    ineq = run_cfg.inequality
    sys_cfg = run_cfg.system
    ss_cfg = run_cfg.seesaw
    ns_cfg = run_cfg.noise

    n_outer = int(max_outer_iters if max_outer_iters is not None else ns_cfg.max_outer_iters)
    n_inner = int(inner_max_iters if inner_max_iters is not None else ns_cfg.inner_max_iters)
    patience = int(ns_cfg.inner_patience_iters)

    base_val, base_sw, base_vc, base_pn = compute_white_noise_metrics(
        ineq=ineq,
        rho=rho_init,
        A_povms=A_init,
        B_povms=B_init,
        dim_a=sys_cfg.dim_a,
        dim_b=sys_cfg.dim_b,
        ppt_constraint=sys_cfg.ppt_constraint,
    )
    all_warnings = list(base_val.warnings)

    if base_vc is None or base_pn is None:
        all_warnings.append("NO_POSITIVE_VIOLATION_OR_WHITE_ABOVE_BOUND")
        return WhiteNoiseResult(
            run_mode="noise_analysis",
            inequality_name=ineq.name,
            classical_bound_verified=base_val.classical_bound_verified,
            baseline_s_repaired=base_val.repaired_score,
            baseline_s_white=base_sw,
            baseline_repaired_violation=base_val.repaired_violation,
            baseline_v_c=None,
            baseline_p_noise=None,
            optimized=False,
            final_s_repaired=base_val.repaired_score,
            final_s_white=base_sw,
            final_repaired_violation=base_val.repaired_violation,
            final_v_c=None,
            final_p_noise=None,
            outer_history=[],
            elapsed_sec=time.perf_counter() - t0,
            warnings=list(dict.fromkeys(all_warnings)),
            rho_repaired=base_val.rho_repaired,
            A_repaired=base_val.A_repaired,
            B_repaired=base_val.B_repaired,
        )

    assert base_val.rho_repaired is not None
    assert base_val.A_repaired is not None
    assert base_val.B_repaired is not None

    L = base_val.classical_bound_verified
    dim_total = sys_cfg.dim_a * sys_cfg.dim_b
    dtype = np.complex128 if sys_cfg.matrix_field == "complex" else np.float64
    rho_white = np.eye(dim_total, dtype=dtype) / float(dim_total)

    best_vc = float(base_vc)
    best_pn = float(base_pn)
    best_val = base_val
    best_sw = float(base_sw)
    best_rho = np.array(base_val.rho_repaired, copy=True)
    best_A = [[np.array(e, copy=True) for e in s] for s in base_val.A_repaired]
    best_B = [[np.array(e, copy=True) for e in s] for s in base_val.B_repaired]

    outer_history: list[DinkelbachStepRecord] = []

    for outer_it in range(1, n_outer + 1):
        v_k = best_vc
        rho_cur = np.array(best_rho, copy=True)
        A_cur = [[np.array(e, copy=True) for e in s] for s in best_A]
        B_cur = [[np.array(e, copy=True) for e in s] for s in best_B]

        s_prev = evaluate_bell_score(
            ineq, _make_effective_state(rho_cur, rho_white, v_k, sys_cfg.matrix_field), A_cur, B_cur
        ) - L
        mono_viol = 0
        stale = 0
        iters_done = 0

        for it in range(1, n_inner + 1):
            it_start = s_prev

            rho_eff = _make_effective_state(rho_cur, rho_white, v_k, sys_cfg.matrix_field)
            A_cur, _, _, warn_a = solve_alice_sdp(
                ineq=ineq,
                rho=rho_eff,
                B_povms=B_cur,
                dim_a=sys_cfg.dim_a,
                dim_b=sys_cfg.dim_b,
                matrix_field=sys_cfg.matrix_field,
                solver_cfg=run_cfg.solver,
            )
            all_warnings.extend(warn_a)
            s_a = evaluate_bell_score(ineq, rho_eff, A_cur, B_cur) - L
            if s_a - s_prev < -ss_cfg.monotonicity_tol:
                mono_viol += 1
                all_warnings.append("MONOTONICITY_WARNING")
            s_prev = s_a

            B_cur, _, _, warn_b = solve_bob_sdp(
                ineq=ineq,
                rho=rho_eff,
                A_povms=A_cur,
                dim_a=sys_cfg.dim_a,
                dim_b=sys_cfg.dim_b,
                matrix_field=sys_cfg.matrix_field,
                solver_cfg=run_cfg.solver,
            )
            all_warnings.extend(warn_b)
            s_b = evaluate_bell_score(ineq, rho_eff, A_cur, B_cur) - L
            if s_b - s_prev < -ss_cfg.monotonicity_tol:
                mono_viol += 1
                all_warnings.append("MONOTONICITY_WARNING")
            s_prev = s_b

            rho_cur, _, _, warn_r = solve_state_sdp(
                ineq=ineq,
                A_povms=A_cur,
                B_povms=B_cur,
                dim_a=sys_cfg.dim_a,
                dim_b=sys_cfg.dim_b,
                ppt_constraint=sys_cfg.ppt_constraint,
                matrix_field=sys_cfg.matrix_field,
                solver_cfg=run_cfg.solver,
            )
            all_warnings.extend(warn_r)
            rho_eff_new = _make_effective_state(rho_cur, rho_white, v_k, sys_cfg.matrix_field)
            s_r = evaluate_bell_score(ineq, rho_eff_new, A_cur, B_cur) - L
            if s_r - s_prev < -ss_cfg.monotonicity_tol:
                mono_viol += 1
                all_warnings.append("MONOTONICITY_WARNING")
            s_prev = s_r

            iters_done = it
            if (s_prev - it_start) < ss_cfg.tol_improve:
                stale += 1
            else:
                stale = 0
            if stale >= patience:
                break

        cand_val, cand_sw, cand_vc, cand_pn = compute_white_noise_metrics(
            ineq=ineq,
            rho=rho_cur,
            A_povms=A_cur,
            B_povms=B_cur,
            dim_a=sys_cfg.dim_a,
            dim_b=sys_cfg.dim_b,
            ppt_constraint=sys_cfg.ppt_constraint,
        )
        all_warnings.extend(cand_val.warnings)

        accepted = cand_vc is not None and cand_pn is not None and cand_vc < best_vc - 1e-15
        prev_vc = best_vc
        if accepted:
            assert cand_vc is not None and cand_pn is not None
            assert cand_val.rho_repaired is not None
            assert cand_val.A_repaired is not None
            assert cand_val.B_repaired is not None
            best_vc = float(cand_vc)
            best_pn = float(cand_pn)
            best_val = cand_val
            best_sw = float(cand_sw)
            best_rho = np.array(cand_val.rho_repaired, copy=True)
            best_A = [[np.array(e, copy=True) for e in s] for s in cand_val.A_repaired]
            best_B = [[np.array(e, copy=True) for e in s] for s in cand_val.B_repaired]

        outer_history.append(
            DinkelbachStepRecord(
                outer_iter=outer_it,
                input_v_c=v_k,
                aux_objective_final=s_prev,
                candidate_s_repaired=cand_val.repaired_score,
                candidate_s_white=cand_sw,
                candidate_v_c=cand_vc,
                accepted=accepted,
                accepted_v_c=best_vc,
                inner_iters=iters_done,
                monotonicity_violations=mono_viol,
            )
        )
        if not accepted or (prev_vc - best_vc) < ns_cfg.tol_vc:
            break

    return WhiteNoiseResult(
        run_mode="noise_analysis",
        inequality_name=ineq.name,
        classical_bound_verified=L,
        baseline_s_repaired=base_val.repaired_score,
        baseline_s_white=base_sw,
        baseline_repaired_violation=base_val.repaired_violation,
        baseline_v_c=base_vc,
        baseline_p_noise=base_pn,
        optimized=True,
        final_s_repaired=best_val.repaired_score,
        final_s_white=best_sw,
        final_repaired_violation=best_val.repaired_violation,
        final_v_c=best_vc,
        final_p_noise=best_pn,
        outer_history=outer_history,
        elapsed_sec=time.perf_counter() - t0,
        warnings=list(dict.fromkeys(all_warnings)),
        rho_repaired=best_rho,
        A_repaired=best_A,
        B_repaired=best_B,
    )
