"""Independent validator for Bell bounds, partial transpose, and repaired violations.

This module intentionally does NOT depend on sdp_core.py.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from quantum_bell_explorer.inequalities import (
    evaluate_bell_score,
    evaluate_bell_score_complex,
)
from quantum_bell_explorer.types import BellInequality, POVMList, ValidationReport


class ClassicalBoundMismatchError(ValueError):
    """Raised when the configured classical bound disagrees with brute-force calculation."""


def compute_classical_bound(
    ineq: BellInequality,
    max_strategies: int = 10_000_000,
) -> float:
    """Compute the exact local deterministic upper bound by exhaustive enumeration."""
    total_alice = math.prod(ineq.alice_outcomes)
    total_bob = math.prod(ineq.bob_outcomes)
    total_strategies = total_alice * total_bob
    if total_strategies > max_strategies:
        raise ValueError(
            f"Too many deterministic strategies ({total_strategies} > {max_strategies}); "
            "refusing implicit skip."
        )

    alice_strategies = list(itertools.product(*(range(m) for m in ineq.alice_outcomes)))
    bob_strategies = list(itertools.product(*(range(n) for n in ineq.bob_outcomes)))

    best_sum = -math.inf
    for a_strat in alice_strategies:
        for b_strat in bob_strategies:
            val = 0.0
            for term in ineq.terms:
                if a_strat[term.x] == term.a and b_strat[term.y] == term.b:
                    val += term.coeff
            if val > best_sum:
                best_sum = val

    return float(ineq.constant_offset + best_sum)


def verify_classical_bound(ineq: BellInequality, tol: float = 1e-12) -> float:
    """Recompute the classical bound and assert consistency with the configured value."""
    calc = compute_classical_bound(ineq)
    if abs(calc - ineq.classical_bound) > tol:
        raise ClassicalBoundMismatchError(
            f"Classical bound mismatch for '{ineq.name}': "
            f"configured={ineq.classical_bound}, calculated={calc}"
        )
    return calc


def independent_partial_transpose(mat: np.ndarray, dim_a: int, dim_b: int) -> np.ndarray:
    """Compute partial transpose over Bob (T_B) via explicit block transposition.

    Uses simple transpose (.T) on each dim_b x dim_b block, NOT conjugate transpose.
    """
    expected_dim = dim_a * dim_b
    if mat.shape != (expected_dim, expected_dim):
        raise ValueError(f"Expected shape {(expected_dim, expected_dim)}, got {mat.shape}")

    out = np.empty_like(mat)
    for i in range(dim_a):
        r0, r1 = i * dim_b, (i + 1) * dim_b
        for j in range(dim_a):
            c0, c1 = j * dim_b, (j + 1) * dim_b
            out[r0:r1, c0:c1] = mat[r0:r1, c0:c1].T
    return out


def _hermitianize(mat: np.ndarray) -> np.ndarray:
    return 0.5 * (mat + mat.conj().T)


def _min_eig_hermitian(mat: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(_hermitianize(mat)).min())


def repair_state(
    rho: np.ndarray,
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Repair a raw density matrix to satisfy PSD (and PPT if enabled) by mixing I/D."""
    dim_total = dim_a * dim_b
    if rho.shape != (dim_total, dim_total):
        raise ValueError(f"Expected rho shape {(dim_total, dim_total)}, got {rho.shape}")

    herm_err = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    rho_h = _hermitianize(rho)
    raw_trace = float(np.real(np.trace(rho_h)))
    trace_err = abs(raw_trace - 1.0)
    if raw_trace <= 0.0:
        raise ValueError(f"Density matrix trace must be positive, got {raw_trace}")

    rho_norm = rho_h / raw_trace
    lambda_min_raw = _min_eig_hermitian(rho_norm)
    lambda_min_pt_raw: float | None = None
    if ppt_constraint:
        rho_pt_raw = independent_partial_transpose(rho_norm, dim_a, dim_b)
        lambda_min_pt_raw = _min_eig_hermitian(rho_pt_raw)
        lambda_worst = min(lambda_min_raw, lambda_min_pt_raw)
    else:
        lambda_worst = lambda_min_raw

    identity_mix = np.eye(dim_total, dtype=rho_norm.dtype) / float(dim_total)
    alpha = 0.0
    rho_rep = rho_norm

    if lambda_worst < 0.0:
        denom = (1.0 / float(dim_total)) - lambda_worst
        alpha_base = float(min(1.0, max(0.0, (-lambda_worst) / denom)))
        margin = 1e-15
        for _ in range(18):
            alpha_cand = float(min(1.0, alpha_base + margin))
            cand = _hermitianize((1.0 - alpha_cand) * rho_norm + alpha_cand * identity_mix)
            eig_cand = _min_eig_hermitian(cand)
            eig_pt_cand = (
                _min_eig_hermitian(independent_partial_transpose(cand, dim_a, dim_b))
                if ppt_constraint
                else 0.0
            )
            if eig_cand >= 0.0 and (not ppt_constraint or eig_pt_cand >= 0.0):
                alpha = alpha_cand
                rho_rep = cand
                break
            margin *= 10.0
        else:
            alpha = 1.0
            rho_rep = identity_mix

    # Re-normalize trace exactly after mixing
    rho_rep = _hermitianize(rho_rep)
    lambda_min_rep = _min_eig_hermitian(rho_rep)
    lambda_min_pt_rep: float | None = None
    if ppt_constraint:
        lambda_min_pt_rep = _min_eig_hermitian(
            independent_partial_transpose(rho_rep, dim_a, dim_b)
        )

    svd_vals = np.linalg.svd(rho_rep, compute_uv=False)
    rank_rho = int(np.sum(svd_vals > 1e-6))
    rank_rho_pt: int | None = None
    if ppt_constraint:
        pt_rep = independent_partial_transpose(rho_rep, dim_a, dim_b)
        rank_rho_pt = int(np.sum(np.linalg.svd(pt_rep, compute_uv=False) > 1e-6))

    meta: dict[str, Any] = {
        "hermiticity_error_rho": herm_err,
        "trace_error_rho": trace_err,
        "lambda_min_rho_raw": lambda_min_raw,
        "lambda_min_rho_pt_raw": lambda_min_pt_raw,
        "lambda_min_rho_repaired": lambda_min_rep,
        "lambda_min_rho_pt_repaired": lambda_min_pt_rep,
        "rank_rho": rank_rho,
        "rank_rho_pt": rank_rho_pt,
    }
    return rho_rep, alpha, meta


def repair_povms(
    povms: POVMList,
    expected_outcomes: list[int],
    dim: int,
) -> tuple[POVMList, list[float], list[float], list[float], list[float]]:
    """Repair POVMs per setting via completeness absorption and uniform shift normalization."""
    if len(povms) != len(expected_outcomes):
        raise ValueError(
            f"Expected {len(expected_outcomes)} measurement settings, got {len(povms)}"
        )

    repaired: POVMList = []
    comp_errors: list[float] = []
    min_eigs_raw: list[float] = []
    min_eigs_rep: list[float] = []
    deltas: list[float] = []

    for x, (elems, m_x) in enumerate(zip(povms, expected_outcomes)):
        if len(elems) != m_x:
            raise ValueError(f"Setting {x}: expected {m_x} outcomes, got {len(elems)}")
        dtype = elems[0].dtype
        eye = np.eye(dim, dtype=dtype)

        herm_elems = [_hermitianize(e) for e in elems]
        sum_h = sum(herm_elems, np.zeros((dim, dim), dtype=dtype))
        comp_err = float(np.linalg.norm(sum_h - eye, ord="fro"))
        comp_errors.append(comp_err)

        # Distribute completeness residual evenly across outcomes while keeping Hermiticity
        residual = (sum_h - eye) / float(m_x)
        balanced = [_hermitianize(e - residual) for e in herm_elems]

        raw_min = min(_min_eig_hermitian(e) for e in balanced)
        min_eigs_raw.append(raw_min)

        delta = 0.0
        final_elems = balanced
        if raw_min < 0.0:
            base_delta = -raw_min
            margin = 1e-15
            for _ in range(18):
                delta_cand = base_delta + margin
                denom = 1.0 + float(m_x) * delta_cand
                cand_elems = [_hermitianize((e + delta_cand * eye) / denom) for e in balanced]
                if min(_min_eig_hermitian(e) for e in cand_elems) >= 0.0:
                    delta = float(delta_cand)
                    final_elems = cand_elems
                    break
                margin *= 10.0
            else:
                delta = 1.0
                final_elems = [eye / float(m_x) for _ in range(m_x)]

        rep_min = min(_min_eig_hermitian(e) for e in final_elems)
        deltas.append(delta)
        min_eigs_rep.append(rep_min)
        repaired.append(final_elems)

    return repaired, deltas, comp_errors, min_eigs_raw, min_eigs_rep


def validate_solution(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    B_povms: POVMList,
    dim_a: int,
    dim_b: int,
    ppt_constraint: bool,
    large_repair_tol: float = 1e-5,
) -> ValidationReport:
    """Independently verify classical bound, repair state/POVMs, and compute repaired violation."""
    classical_verified = verify_classical_bound(ineq)

    raw_complex = evaluate_bell_score_complex(ineq, rho, A_povms, B_povms)
    imag_mag = float(abs(np.imag(raw_complex)))
    raw_score = float(np.real(raw_complex))
    raw_violation = raw_score - classical_verified

    rho_rep, alpha, state_meta = repair_state(rho, dim_a, dim_b, ppt_constraint)
    A_rep, delta_a, comp_a, min_a_raw, min_a_rep = repair_povms(
        A_povms, ineq.alice_outcomes, dim_a
    )
    B_rep, delta_b, comp_b, min_b_raw, min_b_rep = repair_povms(
        B_povms, ineq.bob_outcomes, dim_b
    )

    repaired_score = evaluate_bell_score(ineq, rho_rep, A_rep, B_rep)
    repaired_violation = repaired_score - classical_verified

    warnings: list[str] = []
    if imag_mag > 1e-9:
        warnings.append("IMAGINARY_SCORE_WARNING")

    max_delta = max([0.0] + delta_a + delta_b)
    max_comp = max([0.0] + comp_a + comp_b)
    if (
        alpha > large_repair_tol
        or max_delta > large_repair_tol
        or max_comp > large_repair_tol
        or state_meta["trace_error_rho"] > large_repair_tol
    ):
        warnings.append("REPAIR_LARGE_WARNING")

    if ppt_constraint and ineq.known_ppt_max_violation is not None:
        limit = ineq.known_ppt_max_violation + ineq.max_violation_tol
        if raw_violation > limit or repaired_violation > limit:
            warnings.append("PPT_MAX_VIOLATION_EXCEEDED")

    return ValidationReport(
        classical_bound_config=ineq.classical_bound,
        classical_bound_verified=classical_verified,
        raw_score=raw_score,
        raw_violation=raw_violation,
        repaired_score=repaired_score,
        repaired_violation=repaired_violation,
        hermiticity_error_rho=float(state_meta["hermiticity_error_rho"]),
        trace_error_rho=float(state_meta["trace_error_rho"]),
        completeness_errors_a=comp_a,
        completeness_errors_b=comp_b,
        imag_score_magnitude=imag_mag,
        lambda_min_rho_raw=float(state_meta["lambda_min_rho_raw"]),
        lambda_min_rho_pt_raw=state_meta["lambda_min_rho_pt_raw"],
        lambda_min_rho_repaired=float(state_meta["lambda_min_rho_repaired"]),
        lambda_min_rho_pt_repaired=state_meta["lambda_min_rho_pt_repaired"],
        min_eig_a_raw=min_a_raw,
        min_eig_b_raw=min_b_raw,
        min_eig_a_repaired=min_a_rep,
        min_eig_b_repaired=min_b_rep,
        alpha=float(alpha),
        delta_a=delta_a,
        delta_b=delta_b,
        rank_rho=int(state_meta["rank_rho"]),
        rank_rho_pt=state_meta["rank_rho_pt"],
        warnings=warnings,
        rho_repaired=rho_rep,
        A_repaired=A_rep,
        B_repaired=B_rep,
    )
