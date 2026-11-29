"""Mandatory independent partial transpose tests (2x3 complex, max-entangled, Tiles UPB)."""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from quantum_bell_explorer.sdp_core import partial_transpose_cvxpy, partial_transpose_np
from quantum_bell_explorer.validator import independent_partial_transpose


def test_2x3_complex_product_and_linear_combination() -> None:
    """Verify (A kron B)^{T_B} = A kron B^T (simple transpose, not conjugate transpose)."""
    rng = np.random.default_rng(12345)
    dim_a, dim_b = 2, 3

    A = rng.normal(size=(dim_a, dim_a)) + 1j * rng.normal(size=(dim_a, dim_a))
    B = rng.normal(size=(dim_b, dim_b)) + 1j * rng.normal(size=(dim_b, dim_b))

    kron_ab = np.kron(A, B)
    pt_ab = independent_partial_transpose(kron_ab, dim_a, dim_b)
    expected_simple = np.kron(A, B.T)
    unexpected_conj = np.kron(A, B.conj().T)

    np.testing.assert_allclose(pt_ab, expected_simple, atol=1e-13, rtol=0.0)
    assert not np.allclose(pt_ab, unexpected_conj, atol=1e-6)

    # Linear combination of 4 random complex 2x2 and 3x3 terms
    coeffs = rng.normal(size=4) + 1j * rng.normal(size=4)
    total = np.zeros((dim_a * dim_b, dim_a * dim_b), dtype=np.complex128)
    expected_lin = np.zeros_like(total)
    for gamma in coeffs:
        Ak = rng.normal(size=(dim_a, dim_a)) + 1j * rng.normal(size=(dim_a, dim_a))
        Bk = rng.normal(size=(dim_b, dim_b)) + 1j * rng.normal(size=(dim_b, dim_b))
        total += gamma * np.kron(Ak, Bk)
        expected_lin += gamma * np.kron(Ak, Bk.T)

    pt_lin = independent_partial_transpose(total, dim_a, dim_b)
    np.testing.assert_allclose(pt_lin, expected_lin, atol=1e-13, rtol=0.0)


def test_maximally_entangled_state_partial_transpose_eigenvalues() -> None:
    """Verify min eigenvalue is -1/d for d=2, 3, 4 maximally entangled states."""
    for d in (2, 3, 4):
        psi = np.zeros(d * d, dtype=np.complex128)
        for i in range(d):
            psi[i * d + i] = 1.0 / np.sqrt(d)
        rho = np.outer(psi, psi.conj())
        rho_pt = independent_partial_transpose(rho, d, d)

        eigs = np.linalg.eigvalsh(0.5 * (rho_pt + rho_pt.conj().T))
        assert np.isclose(eigs.min(), -1.0 / d, atol=1e-13)
        neg_count = int(np.sum(np.isclose(eigs, -1.0 / d, atol=1e-12)))
        pos_count = int(np.sum(np.isclose(eigs, 1.0 / d, atol=1e-12)))
        assert neg_count == d * (d - 1) // 2
        assert pos_count == d * (d + 1) // 2


def test_tiles_upb_auxiliary_ppt() -> None:
    """Auxiliary test: 3x3 Tiles UPB orthogonal complement state is PSD and PPT."""
    e0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    e1 = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    e2 = np.array([0.0, 0.0, 1.0], dtype=np.complex128)

    vecs = [
        np.kron(e0, (e0 - e1) / np.sqrt(2.0)),
        np.kron((e0 - e1) / np.sqrt(2.0), e2),
        np.kron(e2, (e1 - e2) / np.sqrt(2.0)),
        np.kron((e1 - e2) / np.sqrt(2.0), e0),
        np.kron((e0 + e1 + e2) / np.sqrt(3.0), (e0 + e1 + e2) / np.sqrt(3.0)),
    ]
    proj = sum((np.outer(v, v.conj()) for v in vecs), np.zeros((9, 9), dtype=np.complex128))
    rho_tiles = (np.eye(9, dtype=np.complex128) - proj) / 4.0

    assert np.isclose(np.trace(rho_tiles), 1.0, atol=1e-13)
    assert np.linalg.eigvalsh(rho_tiles).min() >= -1e-13
    pt_tiles = independent_partial_transpose(rho_tiles, 3, 3)
    assert np.linalg.eigvalsh(0.5 * (pt_tiles + pt_tiles.conj().T)).min() >= -1e-13


def test_validator_matches_sdp_core_partial_transpose() -> None:
    """Ensure independent_partial_transpose matches both NumPy and CVXPY implementations."""
    rng = np.random.default_rng(77)
    dim_a, dim_b = 2, 3
    n = dim_a * dim_b
    raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    herm = 0.5 * (raw + raw.conj().T)

    pt_val = independent_partial_transpose(herm, dim_a, dim_b)
    pt_np = partial_transpose_np(herm, dim_a, dim_b)
    np.testing.assert_allclose(pt_val, pt_np, atol=1e-13, rtol=0.0)

    expr = partial_transpose_cvxpy(cp.Constant(herm), dim_a, dim_b)
    pt_cvx = np.asarray(expr.value)
    np.testing.assert_allclose(pt_val, pt_cvx, atol=1e-13, rtol=0.0)
