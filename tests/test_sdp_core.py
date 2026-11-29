"""Tests for complex Hermitian SDP, real symmetric isolation, and variable-outcome POVMs."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_bell_explorer.config import SolverConfig, load_inequality_config
from quantum_bell_explorer.inequalities import evaluate_bell_score
from quantum_bell_explorer.initializers import generate_random_povms
from quantum_bell_explorer.sdp_core import (
    solve_alice_sdp,
    solve_bob_sdp,
    solve_state_sdp,
)
from quantum_bell_explorer.types import BellInequality, BellTerm


def test_complex_hermitian_y_measurement_chsh() -> None:
    """Verify complex Hermitian SDP achieves 2*sqrt(2) when using complex Pauli Y measurements."""
    chsh = load_inequality_config("configs/inequalities/chsh_2x2.yaml")
    solver_cfg = SolverConfig(name="CLARABEL")

    Y0 = 0.5 * np.array([[1.0, -1.0j], [1.0j, 1.0]], dtype=np.complex128)
    Y1 = 0.5 * np.array([[1.0, 1.0j], [-1.0j, 1.0]], dtype=np.complex128)
    X0 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    X1 = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128)
    A_povms = [[X0, X1], [Y0, Y1]]

    # Optimal Bob in XY-plane: (X +/- Y)/sqrt(2)
    s2 = np.sqrt(2.0)
    B0_p = np.array([[0.0, (1.0 - 1.0j) / s2], [(1.0 + 1.0j) / s2, 0.0]], dtype=np.complex128)
    B1_p = np.array([[0.0, (1.0 + 1.0j) / s2], [(1.0 - 1.0j) / s2, 0.0]], dtype=np.complex128)
    eye2 = np.eye(2, dtype=np.complex128)
    B_povms = [
        [0.5 * (eye2 + B0_p), 0.5 * (eye2 - B0_p)],
        [0.5 * (eye2 + B1_p), 0.5 * (eye2 - B1_p)],
    ]

    rho, status, _, _ = solve_state_sdp(
        ineq=chsh,
        A_povms=A_povms,
        B_povms=B_povms,
        dim_a=2,
        dim_b=2,
        ppt_constraint=False,
        matrix_field="complex",
        solver_cfg=solver_cfg,
    )
    assert status in ("optimal", "optimal_inaccurate")
    score = evaluate_bell_score(chsh, rho, A_povms, B_povms)
    assert abs(score - 2.0 * np.sqrt(2.0)) < 1e-6

    # Explicit real mode must reject complex POVM elements
    with pytest.raises(ValueError):
        solve_state_sdp(
            ineq=chsh,
            A_povms=A_povms,
            B_povms=B_povms,
            dim_a=2,
            dim_b=2,
            ppt_constraint=False,
            matrix_field="real",
            solver_cfg=solver_cfg,
        )


def test_real_symmetric_mode_and_variable_outcomes() -> None:
    """Verify real symmetric mode isolation and variable outcome POVM updates."""
    asym = load_inequality_config("configs/inequalities/asymmetric_smoke.yaml")
    solver_cfg = SolverConfig(name="CLARABEL")
    rng = np.random.default_rng(11)

    A_real = generate_random_povms(
        asym.alice_outcomes, dim=3, rng=rng, strategy="random_povm", matrix_field="real"
    )
    B_real = generate_random_povms(
        asym.bob_outcomes, dim=3, rng=rng, strategy="random_povm", matrix_field="real"
    )
    rho, _, _, _ = solve_state_sdp(
        ineq=asym,
        A_povms=A_real,
        B_povms=B_real,
        dim_a=3,
        dim_b=3,
        ppt_constraint=True,
        matrix_field="real",
        solver_cfg=solver_cfg,
    )
    assert rho.dtype == np.float64
    s0 = evaluate_bell_score(asym, rho, A_real, B_real)

    A_new, _, _, _ = solve_alice_sdp(
        ineq=asym,
        rho=rho,
        B_povms=B_real,
        dim_a=3,
        dim_b=3,
        matrix_field="real",
        solver_cfg=solver_cfg,
    )
    assert [len(s) for s in A_new] == [3, 2]
    for setting in A_new:
        assert all(e.dtype == np.float64 for e in setting)
        assert np.allclose(sum(setting), np.eye(3), atol=1e-7)
    s1 = evaluate_bell_score(asym, rho, A_new, B_real)
    assert s1 >= s0 - 1e-7

    B_new, _, _, _ = solve_bob_sdp(
        ineq=asym,
        rho=rho,
        A_povms=A_new,
        dim_a=3,
        dim_b=3,
        matrix_field="real",
        solver_cfg=solver_cfg,
    )
    assert [len(s) for s in B_new] == [2, 3]
    s2 = evaluate_bell_score(asym, rho, A_new, B_new)
    assert s2 >= s1 - 1e-7

    # Also test complex mode on pv_d3_ppt dimensions ([2,2,2] x [3,2])
    pv3 = load_inequality_config("configs/inequalities/pv_d3_ppt.yaml")
    A_c = generate_random_povms(pv3.alice_outcomes, dim=3, rng=rng, strategy="mixed", matrix_field="complex")
    B_c = generate_random_povms(pv3.bob_outcomes, dim=3, rng=rng, strategy="mixed", matrix_field="complex")
    rho_c, _, _, _ = solve_state_sdp(pv3, A_c, B_c, 3, 3, True, "complex", solver_cfg)
    assert rho_c.dtype == np.complex128
    B_c_new, _, _, _ = solve_bob_sdp(pv3, rho_c, A_c, 3, 3, "complex", solver_cfg)
    assert [len(s) for s in B_c_new] == [3, 2]
    assert isinstance(BellInequality("x", "", [2], [2], 0.0, terms=[BellTerm(1.0, 0, 0, 0, 0)]), BellInequality)
