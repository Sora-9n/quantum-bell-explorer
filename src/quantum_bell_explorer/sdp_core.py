"""CVXPY SDP formulations for state optimization and variable-outcome POVM optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cvxpy as cp
import numpy as np

from quantum_bell_explorer.config import SolverConfig
from quantum_bell_explorer.inequalities import build_bell_operator
from quantum_bell_explorer.solvers import solve_cvxpy_problem
from quantum_bell_explorer.types import BellInequality, MatrixField, POVMList


@dataclass
class _StateSdpTemplate:
    m_param: cp.Parameter
    rho_var: cp.Variable
    prob: cp.Problem
    ppt_eps_param: Optional[cp.Parameter] = None


@dataclass
class _PovmSdpTemplate:
    w_params: list[cp.Parameter]
    povm_vars: list[cp.Variable]
    prob: cp.Problem


_STATE_TEMPLATE_CACHE: dict[tuple[int, int, bool, MatrixField, str], _StateSdpTemplate] = {}
_POVM_TEMPLATE_CACHE: dict[tuple[int, int, MatrixField], _PovmSdpTemplate] = {}
_SDP_STATS: dict[str, int] = {
    "state_solves": 0,
    "povm_solves": 0,
    "analytic_2out_solves": 0,
    "refine_triggers": 0,
}


def get_sdp_stats() -> dict[str, int]:
    """Return process-local counters of SDP solves and Clarabel refine triggers."""
    return dict(_SDP_STATS)


def reset_sdp_stats() -> None:
    """Reset process-local SDP call counters."""
    _SDP_STATS["state_solves"] = 0
    _SDP_STATS["povm_solves"] = 0
    _SDP_STATS["analytic_2out_solves"] = 0
    _SDP_STATS["refine_triggers"] = 0


def clear_sdp_template_cache() -> None:
    """Clear cached DPP CVXPY Problem templates."""
    _STATE_TEMPLATE_CACHE.clear()
    _POVM_TEMPLATE_CACHE.clear()


def partial_transpose_np(mat: np.ndarray, dim_a: int, dim_b: int) -> np.ndarray:
    """Compute partial transpose over subsystem B (T_B) via tensor reshape/transpose."""
    expected = dim_a * dim_b
    if mat.shape != (expected, expected):
        raise ValueError(f"Expected shape {(expected, expected)}, got {mat.shape}")
    return (
        mat.reshape(dim_a, dim_b, dim_a, dim_b)
        .transpose(0, 3, 2, 1)
        .reshape(expected, expected)
    )


def partial_transpose_cvxpy(expr: cp.Expression, dim_a: int, dim_b: int) -> cp.Expression:
    """Compute simple partial transpose over B for a CVXPY matrix expression.

    Uses .T (simple transpose), NOT .H (conjugate transpose).
    """
    blocks: list[list[cp.Expression]] = []
    for i in range(dim_a):
        r0, r1 = i * dim_b, (i + 1) * dim_b
        row_blocks: list[cp.Expression] = []
        for j in range(dim_a):
            c0, c1 = j * dim_b, (j + 1) * dim_b
            row_blocks.append(expr[r0:r1, c0:c1].T)
        blocks.append(row_blocks)
    return cp.bmat(blocks)


def _symmetrize(mat: np.ndarray, matrix_field: MatrixField) -> np.ndarray:
    if matrix_field == "real":
        if np.max(np.abs(np.imag(mat))) > 1e-11:
            raise ValueError("Non-zero imaginary part encountered while matrix_field='real'")
        real_mat = np.real(mat).astype(np.float64)
        return 0.5 * (real_mat + real_mat.T)
    c_mat = mat.astype(np.complex128)
    return 0.5 * (c_mat + c_mat.conj().T)


def _check_povms_field(povms: POVMList, matrix_field: MatrixField) -> None:
    if matrix_field == "real":
        for setting in povms:
            for elem in setting:
                if np.max(np.abs(np.imag(elem))) > 1e-11:
                    raise ValueError(
                        "Complex POVM element provided while matrix_field='real' is active"
                    )


def _real_part(expr: cp.Expression) -> cp.Expression:
    return cp.real(expr) if expr.is_complex() else expr


def _get_state_template(
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool,
    matrix_field: MatrixField,
    variant: str,
) -> _StateSdpTemplate:
    key = (dim_a, dim_b, ppt_constraint, matrix_field, variant)
    cached = _STATE_TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached

    dim_total = dim_a * dim_b
    dtype = np.complex128 if matrix_field == "complex" else np.float64
    if matrix_field == "complex":
        m_param = cp.Parameter((dim_total, dim_total), hermitian=True)
        rho_var = cp.Variable((dim_total, dim_total), hermitian=True)
    else:
        m_param = cp.Parameter((dim_total, dim_total), symmetric=True)
        rho_var = cp.Variable((dim_total, dim_total), symmetric=True)

    constraints: list[cp.Constraint] = [rho_var >> 0, _real_part(cp.trace(rho_var)) == 1.0]
    ppt_eps_param: Optional[cp.Parameter] = None
    if ppt_constraint:
        pt_rho = partial_transpose_cvxpy(rho_var, dim_a, dim_b)
        if matrix_field == "complex":
            pt_herm = 0.5 * (pt_rho + pt_rho.H)
        else:
            pt_herm = 0.5 * (pt_rho + pt_rho.T)
        ppt_eps_param = cp.Parameter(nonneg=True)
        eye = np.eye(dim_total, dtype=dtype)
        constraints.append(pt_herm + ppt_eps_param * eye >> 0)

    objective = cp.Maximize(_real_part(cp.trace(m_param @ rho_var)))
    prob = cp.Problem(objective, constraints)
    tpl = _StateSdpTemplate(
        m_param=m_param,
        rho_var=rho_var,
        prob=prob,
        ppt_eps_param=ppt_eps_param,
    )
    _STATE_TEMPLATE_CACHE[key] = tpl
    return tpl


def _get_povm_template(
    dim: int,
    m_out: int,
    matrix_field: MatrixField,
) -> _PovmSdpTemplate:
    key = (dim, m_out, matrix_field)
    cached = _POVM_TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached

    dtype = np.complex128 if matrix_field == "complex" else np.float64
    eye = np.eye(dim, dtype=dtype)
    if matrix_field == "complex":
        w_params = [cp.Parameter((dim, dim), hermitian=True) for _ in range(m_out)]
        povm_vars = [cp.Variable((dim, dim), hermitian=True) for _ in range(m_out)]
    else:
        w_params = [cp.Parameter((dim, dim), symmetric=True) for _ in range(m_out)]
        povm_vars = [cp.Variable((dim, dim), symmetric=True) for _ in range(m_out)]

    constraints: list[cp.Constraint] = [v >> 0 for v in povm_vars]
    constraints.append(cp.sum(povm_vars) == eye)
    obj_expr = cp.sum([_real_part(cp.trace(w @ v)) for w, v in zip(w_params, povm_vars)])
    prob = cp.Problem(cp.Maximize(obj_expr), constraints)
    tpl = _PovmSdpTemplate(w_params=w_params, povm_vars=povm_vars, prob=prob)
    _POVM_TEMPLATE_CACHE[key] = tpl
    return tpl


def solve_state_sdp(
    ineq: BellInequality,
    A_povms: POVMList,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool,
    matrix_field: MatrixField,
    solver_cfg: SolverConfig,
    ppt_eps: float = 0.0,
) -> tuple[np.ndarray, str, str, list[str]]:
    """Maximize Bell score over quantum states rho (optionally PPT with relaxation ppt_eps)."""
    if ppt_eps < 0.0:
        raise ValueError(f"ppt_eps must be >= 0.0, got {ppt_eps}")
    _check_povms_field(A_povms, matrix_field)
    _check_povms_field(B_povms, matrix_field)

    M_hom = build_bell_operator(ineq, A_povms, B_povms, include_offset=False)
    M_hom = _symmetrize(M_hom, matrix_field)

    tpl_main = _get_state_template(dim_a, dim_b, ppt_constraint, matrix_field, "main")
    tpl_main.m_param.value = M_hom
    if tpl_main.ppt_eps_param is not None:
        tpl_main.ppt_eps_param.value = float(ppt_eps)
    _SDP_STATS["state_solves"] += 1
    status, used_solver, warnings = solve_cvxpy_problem(tpl_main.prob, solver_cfg)

    if tpl_main.rho_var.value is None:
        raise RuntimeError(f"State SDP returned no primal value (status={status})")
    rho_val = _symmetrize(np.asarray(tpl_main.rho_var.value), matrix_field)

    def _state_min_eig(mat: np.ndarray) -> float:
        lam = float(np.linalg.eigvalsh(mat).min())
        if ppt_constraint:
            pt_mat = _symmetrize(partial_transpose_np(mat, dim_a, dim_b), matrix_field)
            lam = min(lam, float(np.linalg.eigvalsh(pt_mat).min()) + float(ppt_eps))
        return lam

    if (
        used_solver == "CLARABEL"
        and status == cp.OPTIMAL_INACCURATE
        and solver_cfg.options.get("equilibrate_enable", True) is not False
    ):
        lmin = _state_min_eig(rho_val)
        if lmin < -4e-8:
            _SDP_STATS["refine_triggers"] += 1
            tpl_ref = _get_state_template(dim_a, dim_b, ppt_constraint, matrix_field, "refine")
            tpl_ref.m_param.value = M_hom
            if tpl_ref.ppt_eps_param is not None:
                tpl_ref.ppt_eps_param.value = float(ppt_eps)
            retry_cfg = SolverConfig(
                name=solver_cfg.name,
                allow_fallback=solver_cfg.allow_fallback,
                options={**solver_cfg.options, "equilibrate_enable": False},
            )
            try:
                status_r, _, warn_r = solve_cvxpy_problem(tpl_ref.prob, retry_cfg)
                if tpl_ref.rho_var.value is not None:
                    rho_retry = _symmetrize(np.asarray(tpl_ref.rho_var.value), matrix_field)
                    lmin_retry = _state_min_eig(rho_retry)
                    if lmin_retry > lmin:
                        rho_val = rho_retry
                        status = status_r
                        warnings = list(dict.fromkeys(warnings + warn_r))
            except Exception:
                pass

    return rho_val, status, used_solver, warnings


def compute_alice_effective_operators(
    ineq: BellInequality,
    rho: np.ndarray,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    matrix_field: MatrixField,
) -> list[list[np.ndarray]]:
    """Compute effective operators W_{a|x} = Tr_B[(I_A kron sum_{b,y} c B_{b|y}) rho]."""
    _check_povms_field(B_povms, matrix_field)
    dtype = np.complex128 if matrix_field == "complex" else np.float64
    rho_h = _symmetrize(rho, matrix_field)
    rho_4d = rho_h.reshape(dim_a, dim_b, dim_a, dim_b)

    b_sums: list[list[np.ndarray]] = [
        [np.zeros((dim_b, dim_b), dtype=dtype) for _ in range(m_x)]
        for m_x in ineq.alice_outcomes
    ]
    for term in ineq.terms:
        b_elem = B_povms[term.y][term.b]
        if matrix_field == "real":
            b_elem = np.real(b_elem)
        b_sums[term.x][term.a] = b_sums[term.x][term.a] + term.coeff * b_elem

    effective: list[list[np.ndarray]] = []
    for x, m_x in enumerate(ineq.alice_outcomes):
        row: list[np.ndarray] = []
        for a in range(m_x):
            W = np.einsum("kl,jlik->ji", b_sums[x][a], rho_4d)
            row.append(_symmetrize(W, matrix_field))
        effective.append(row)
    return effective


def compute_bob_effective_operators(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    dim_a: int,
    dim_b: int,
    matrix_field: MatrixField,
) -> list[list[np.ndarray]]:
    """Compute effective operators V_{b|y} = Tr_A[(sum_{a,x} c A_{a|x} kron I_B) rho]."""
    _check_povms_field(A_povms, matrix_field)
    dtype = np.complex128 if matrix_field == "complex" else np.float64
    rho_h = _symmetrize(rho, matrix_field)
    rho_4d = rho_h.reshape(dim_a, dim_b, dim_a, dim_b)

    a_sums: list[list[np.ndarray]] = [
        [np.zeros((dim_a, dim_a), dtype=dtype) for _ in range(n_y)]
        for n_y in ineq.bob_outcomes
    ]
    for term in ineq.terms:
        a_elem = A_povms[term.x][term.a]
        if matrix_field == "real":
            a_elem = np.real(a_elem)
        a_sums[term.y][term.b] = a_sums[term.y][term.b] + term.coeff * a_elem

    effective: list[list[np.ndarray]] = []
    for y, n_y in enumerate(ineq.bob_outcomes):
        row: list[np.ndarray] = []
        for b in range(n_y):
            V = np.einsum("ij,jlik->lk", a_sums[y][b], rho_4d)
            row.append(_symmetrize(V, matrix_field))
        effective.append(row)
    return effective


def solve_two_outcome_povm_analytic(
    w0: np.ndarray,
    w1: np.ndarray,
    matrix_field: MatrixField,
) -> list[np.ndarray]:
    """Solve 2-outcome POVM optimization exactly via eigendecomposition of (W_0 - W_1).

    Maximizes Re Tr(W_0 A_0 + W_1 A_1) = Re Tr((W_0 - W_1) A_0) + Re Tr(W_1)
    subject to 0 <= A_0 <= I, A_1 = I - A_0.
    The optimal A_0 is the projector onto the positive eigenspace of (W_0 - W_1).
    """
    diff = _symmetrize(w0 - w1, matrix_field)
    dim = diff.shape[0]
    dtype = np.complex128 if matrix_field == "complex" else np.float64
    eye = np.eye(dim, dtype=dtype)

    eigvals, eigvecs = np.linalg.eigh(diff)
    pos_mask = eigvals > 0.0
    if np.any(pos_mask):
        v_pos = eigvecs[:, pos_mask]
        a0 = _symmetrize(v_pos @ v_pos.conj().T, matrix_field)
    else:
        a0 = np.zeros((dim, dim), dtype=dtype)
    a1 = _symmetrize(eye - a0, matrix_field)
    return [a0, a1]


def _solve_single_party_povms(
    effective_ops: list[list[np.ndarray]],
    outcomes_per_setting: list[int],
    dim: int,
    matrix_field: MatrixField,
    solver_cfg: SolverConfig,
    use_analytic_2outcome: bool = True,
) -> tuple[POVMList, list[str], str, list[str]]:
    updated: POVMList = []
    statuses: list[str] = []
    all_warnings: list[str] = []
    used_solver_last: str = str(solver_cfg.name)

    for setting_idx, (ops_list, m_out) in enumerate(zip(effective_ops, outcomes_per_setting)):
        if m_out == 2 and use_analytic_2outcome:
            _SDP_STATS["analytic_2out_solves"] += 1
            updated.append(
                solve_two_outcome_povm_analytic(
                    ops_list[0], ops_list[1], matrix_field=matrix_field
                )
            )
            statuses.append("optimal")
            continue

        tpl = _get_povm_template(dim=dim, m_out=m_out, matrix_field=matrix_field)
        for w_param, w_val in zip(tpl.w_params, ops_list):
            w_param.value = w_val

        _SDP_STATS["povm_solves"] += 1
        status, used_solver, warnings = solve_cvxpy_problem(tpl.prob, solver_cfg)
        used_solver_last = used_solver
        statuses.append(status)
        all_warnings.extend(warnings)

        elems: list[np.ndarray] = []
        for v in tpl.povm_vars:
            if v.value is None:
                raise RuntimeError(
                    f"POVM SDP returned no primal value at setting {setting_idx} (status={status})"
                )
            elems.append(_symmetrize(np.asarray(v.value), matrix_field))
        updated.append(elems)

    return updated, statuses, used_solver_last, list(dict.fromkeys(all_warnings))


def solve_alice_sdp(
    ineq: BellInequality,
    rho: np.ndarray,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    matrix_field: MatrixField,
    solver_cfg: SolverConfig,
    use_analytic_2outcome: bool = True,
) -> tuple[POVMList, list[str], str, list[str]]:
    """Optimize Alice's variable-outcome POVMs with rho and Bob's POVMs fixed."""
    effective = compute_alice_effective_operators(
        ineq=ineq,
        rho=rho,
        B_povms=B_povms,
        dim_a=dim_a,
        dim_b=dim_b,
        matrix_field=matrix_field,
    )
    return _solve_single_party_povms(
        effective_ops=effective,
        outcomes_per_setting=ineq.alice_outcomes,
        dim=dim_a,
        matrix_field=matrix_field,
        solver_cfg=solver_cfg,
        use_analytic_2outcome=use_analytic_2outcome,
    )


def solve_bob_sdp(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    dim_a: int,
    dim_b: int,
    matrix_field: MatrixField,
    solver_cfg: SolverConfig,
    use_analytic_2outcome: bool = True,
) -> tuple[POVMList, list[str], str, list[str]]:
    """Optimize Bob's variable-outcome POVMs with rho and Alice's POVMs fixed."""
    effective = compute_bob_effective_operators(
        ineq=ineq,
        rho=rho,
        A_povms=A_povms,
        dim_a=dim_a,
        dim_b=dim_b,
        matrix_field=matrix_field,
    )
    return _solve_single_party_povms(
        effective_ops=effective,
        outcomes_per_setting=ineq.bob_outcomes,
        dim=dim_b,
        matrix_field=matrix_field,
        solver_cfg=solver_cfg,
        use_analytic_2outcome=use_analytic_2outcome,
    )
