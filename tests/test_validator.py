"""Tests for independent classical bound enumeration, state/POVM repair, and guards."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantum_bell_explorer.config import load_inequality_config
from quantum_bell_explorer.types import BellInequality, BellTerm
from quantum_bell_explorer.validator import (
    ClassicalBoundMismatchError,
    compute_classical_bound,
    independent_partial_transpose,
    validate_solution,
    verify_classical_bound,
)


def test_classical_bound_exhaustive_recalculation() -> None:
    chsh = load_inequality_config("configs/inequalities/chsh_2x2.yaml")
    asym = load_inequality_config("configs/inequalities/asymmetric_smoke.yaml")
    pv3 = load_inequality_config("configs/inequalities/pv_d3_ppt.yaml")

    assert np.isclose(verify_classical_bound(chsh), 2.0, atol=1e-12)
    assert np.isclose(verify_classical_bound(asym), 1.5, atol=1e-12)
    assert np.isclose(verify_classical_bound(pv3), 0.0, atol=1e-12)

    bad = replace(chsh, classical_bound=2.5)
    with pytest.raises(ClassicalBoundMismatchError):
        verify_classical_bound(bad)

    assert np.isclose(compute_classical_bound(bad), 2.0, atol=1e-12)


def test_repair_recovers_psd_ppt_and_completeness() -> None:
    chsh = load_inequality_config("configs/inequalities/chsh_2x2.yaml")
    # Build a slightly non-PSD and non-PPT noisy state
    psi = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho_bell = np.outer(psi, psi.conj())
    # Mix heavily with maximally mixed so it's almost PPT, just slightly negative PT eigenvalue
    rho_bad = 0.35 * rho_bell + 0.65 * np.eye(4, dtype=np.complex128) / 4.0
    # Also perturb hermiticity and trace slightly
    rho_bad[0, 1] += 1e-8j
    rho_bad = rho_bad * 1.00001

    eye2 = np.eye(2, dtype=np.complex128)
    Z0, Z1 = np.array([[1, 0], [0, 0]], dtype=np.complex128), np.array([[0, 0], [0, 1]], dtype=np.complex128)
    # Introduce slight negative eigenvalue and completeness residual in POVMs
    A_bad = [
        [Z0 + 1e-4 * np.array([[-1, 0], [0, 0]], dtype=np.complex128), Z1 + 2e-4 * eye2],
        [Z0, Z1],
    ]
    B_bad = [[Z0, Z1], [Z0, Z1]]

    report = validate_solution(
        ineq=chsh,
        rho=rho_bad,
        A_povms=A_bad,
        B_povms=B_bad,
        dim_a=2,
        dim_b=2,
        ppt_constraint=True,
    )
    assert report.rho_repaired is not None
    assert report.A_repaired is not None
    assert report.B_repaired is not None

    assert report.lambda_min_rho_repaired >= 0.0
    assert report.lambda_min_rho_pt_repaired is not None
    assert report.lambda_min_rho_pt_repaired >= 0.0
    assert np.isclose(np.trace(report.rho_repaired), 1.0, atol=1e-13)
    assert np.linalg.eigvalsh(independent_partial_transpose(report.rho_repaired, 2, 2)).min() >= -1e-15

    for setting in report.A_repaired:
        assert np.allclose(sum(setting), eye2, atol=1e-13)
        for elem in setting:
            assert np.linalg.eigvalsh(elem).min() >= 0.0
    assert "REPAIR_LARGE_WARNING" in report.warnings


def test_known_ppt_max_violation_guard_conditions() -> None:
    # Simple inequality: p(00|00) <= 1.0 (classical bound 1.0), constant_offset=0
    # Under any quantum state p(00|00) <= 1.0 so violation <= 0.0.
    # Let's build an inequality with classical_bound=0.0, constant_offset=-0.25,
    # term +1.0 p(00|00) -> max classical value is 1.0 - 0.25 = 0.75.
    # Instead, test guard directly with a product state achieving violation 0.0 vs small guard.
    ineq_guarded = BellInequality(
        name="guard_test",
        description="test",
        alice_outcomes=[2, 2],
        bob_outcomes=[2, 2],
        classical_bound=0.0,
        constant_offset=-0.5,
        known_ppt_max_violation=0.1,
        max_violation_tol=1e-6,
        terms=[BellTerm(coeff=0.5, a=0, b=0, x=0, y=0)],
    )
    # Wait: max classical sum is 0.5 + (-0.5) = 0.0!
    # Let's use an entangled state + projector that doesn't exceed 0.5, wait:
    # To exceed known_ppt_max_violation=0.1 with a PPT state, set known_ppt_max_violation=-0.1
    # when actual violation is 0.0, OR use CHSH with an entangled state!
    chsh = load_inequality_config("configs/inequalities/chsh_2x2.yaml")
    psi = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    rho_ent = np.outer(psi, psi.conj())
    Z0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    Z1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    X0 = 0.5 * np.array([[1, 1], [1, 1]], dtype=np.complex128)
    X1 = 0.5 * np.array([[1, -1], [-1, 1]], dtype=np.complex128)
    th = np.pi / 8.0
    B0_p = np.array([[np.cos(th), np.sin(th)], [np.sin(th), -np.cos(th)]], dtype=np.complex128)
    B1_p = np.array([[np.cos(th), -np.sin(th)], [-np.sin(th), -np.cos(th)]], dtype=np.complex128)
    A_opt = [[Z0, Z1], [X0, X1]]
    B_opt = [[0.5 * (np.eye(2) + B0_p), 0.5 * (np.eye(2) - B0_p)], [0.5 * (np.eye(2) + B1_p), 0.5 * (np.eye(2) - B1_p)]]

    # Case 1: ppt_constraint=True and guard set -> exceeds 0.0 -> warning fires
    rep1 = validate_solution(chsh, rho_ent, A_opt, B_opt, 2, 2, ppt_constraint=True)
    assert "PPT_MAX_VIOLATION_EXCEEDED" in rep1.warnings

    # Case 2: ppt_constraint=False -> guard must NOT fire even with entangled violation
    rep2 = validate_solution(chsh, rho_ent, A_opt, B_opt, 2, 2, ppt_constraint=False)
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in rep2.warnings

    # Case 3: known_ppt_max_violation is None -> guard must NOT fire
    chsh_no_guard = replace(chsh, known_ppt_max_violation=None)
    rep3 = validate_solution(chsh_no_guard, rho_ent, A_opt, B_opt, 2, 2, ppt_constraint=True)
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in rep3.warnings

    # Case 4: ppt_constraint=True and within known_ppt_max_violation -> must NOT fire
    chsh_high_guard = replace(chsh, known_ppt_max_violation=1.0)
    rep4 = validate_solution(chsh_high_guard, rho_ent, A_opt, B_opt, 2, 2, ppt_constraint=True)
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in rep4.warnings
    assert np.isclose(ineq_guarded.constant_offset, -0.5)
