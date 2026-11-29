"""Measurement initializers for random projective, random POVM, and perturbed references."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from quantum_bell_explorer.types import BellInequality, InitStrategy, MatrixField, POVMList


def random_haar_unitary(
    dim: int,
    rng: np.random.Generator,
    matrix_field: MatrixField = "complex",
) -> np.ndarray:
    """Sample a Haar-random unitary (complex) or orthogonal (real) matrix."""
    if matrix_field == "complex":
        z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        q, r = np.linalg.qr(z)
        d = np.diag(r)
        ph = np.where(np.abs(d) > 0, d / np.abs(d), 1.0 + 0.0j)
        return (q * ph[None, :]).astype(np.complex128)
    z_real = rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z_real)
    d = np.diag(r)
    ph = np.where(d >= 0, 1.0, -1.0)
    return (q * ph[None, :]).astype(np.float64)


def random_projective_povm_setting(
    dim: int,
    num_outcomes: int,
    rng: np.random.Generator,
    matrix_field: MatrixField = "complex",
) -> list[np.ndarray]:
    """Generate a projective POVM for a single setting with arbitrary outcome count."""
    u = random_haar_unitary(dim, rng, matrix_field=matrix_field)
    rank1 = [np.outer(u[:, k], u[:, k].conj()) for k in range(dim)]
    dtype = np.complex128 if matrix_field == "complex" else np.float64

    if num_outcomes <= dim:
        elems = [np.zeros((dim, dim), dtype=dtype) for _ in range(num_outcomes)]
        # Assign at least one rank-1 projector to each outcome first, then group extras
        for k in range(dim):
            target = k if k < num_outcomes else int(rng.integers(0, num_outcomes))
            elems[target] = elems[target] + rank1[k]
        return [0.5 * (e + e.conj().T) for e in elems]

    # When num_outcomes > dim, fill first dim with rank-1 projectors and rest with zero matrices
    # or fall back to general POVM if mixed; zero-padded projective preserves rank-1 structure.
    elems = [rank1[k].astype(dtype) for k in range(dim)]
    for _ in range(num_outcomes - dim):
        elems.append(np.zeros((dim, dim), dtype=dtype))
    perm = rng.permutation(num_outcomes)
    return [0.5 * (elems[idx] + elems[idx].conj().T) for idx in perm]


def random_povm_setting(
    dim: int,
    num_outcomes: int,
    rng: np.random.Generator,
    matrix_field: MatrixField = "complex",
) -> list[np.ndarray]:
    """Generate a general full-rank random POVM via regularized Wishart normalization."""
    dtype = np.complex128 if matrix_field == "complex" else np.float64
    reg = 1e-3 * np.eye(dim, dtype=dtype)

    raw_ops: list[np.ndarray] = []
    for _ in range(num_outcomes):
        if matrix_field == "complex":
            g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        else:
            g = rng.normal(size=(dim, dim))
        e = g @ g.conj().T + reg
        raw_ops.append(0.5 * (e + e.conj().T))

    total = sum(raw_ops, np.zeros((dim, dim), dtype=dtype))
    eigvals, eigvecs = np.linalg.eigh(total)
    eigvals = np.maximum(eigvals, 1e-12)
    inv_sqrt = (eigvecs / np.sqrt(eigvals)[None, :]) @ eigvecs.conj().T

    povm = [0.5 * ((inv_sqrt @ e @ inv_sqrt) + (inv_sqrt @ e @ inv_sqrt).conj().T) for e in raw_ops]
    return povm


def generate_random_povms(
    outcomes_per_setting: list[int],
    dim: int,
    rng: np.random.Generator,
    strategy: str,
    projective_ratio: float = 0.7,
    matrix_field: MatrixField = "complex",
) -> POVMList:
    """Generate random POVMs across all measurement settings."""
    povms: POVMList = []
    for m_out in outcomes_per_setting:
        if strategy == "random_projective":
            use_proj = True
        elif strategy == "random_povm":
            use_proj = False
        elif strategy == "mixed":
            use_proj = bool(rng.random() < projective_ratio)
        else:
            raise ValueError(f"Unsupported random POVM strategy: {strategy}")

        if use_proj:
            povms.append(
                random_projective_povm_setting(dim, m_out, rng, matrix_field=matrix_field)
            )
        else:
            povms.append(random_povm_setting(dim, m_out, rng, matrix_field=matrix_field))
    return povms


def _random_unitary_near_identity(
    dim: int,
    strength: float,
    rng: np.random.Generator,
    matrix_field: MatrixField,
) -> np.ndarray:
    if strength <= 0.0:
        dtype = np.complex128 if matrix_field == "complex" else np.float64
        return np.eye(dim, dtype=dtype)
    if matrix_field == "complex":
        g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        h = 0.5 * (g + g.conj().T)
        norm = float(np.linalg.norm(h, ord="fro"))
        if norm > 0:
            h = h / norm
        return np.asarray(expm(1j * strength * h), dtype=np.complex128)
    g_real = rng.normal(size=(dim, dim))
    skew = 0.5 * (g_real - g_real.T)
    norm = float(np.linalg.norm(skew, ord="fro"))
    if norm > 0:
        skew = skew / norm
    return np.asarray(expm(strength * skew), dtype=np.float64)


def _cast_povm_field(povms: POVMList, matrix_field: MatrixField) -> POVMList:
    out: POVMList = []
    for setting in povms:
        row: list[np.ndarray] = []
        for elem in setting:
            if matrix_field == "complex":
                mat = np.asarray(elem, dtype=np.complex128)
                row.append(0.5 * (mat + mat.conj().T))
            else:
                if np.max(np.abs(np.imag(elem))) > 1e-11:
                    raise ValueError("Cannot cast complex reference POVM to real mode")
                mat_r = np.asarray(np.real(elem), dtype=np.float64)
                row.append(0.5 * (mat_r + mat_r.T))
        out.append(row)
    return out


def perturb_measurements(
    A_ref: POVMList,
    B_ref: POVMList,
    unitary_strength: float,
    depolarizing_weight: float,
    rng: np.random.Generator,
    matrix_field: MatrixField = "complex",
) -> tuple[POVMList, POVMList]:
    """Apply small random unitary rotations and depolarizing mixing to reference POVMs."""
    if not (0.0 <= depolarizing_weight <= 1.0):
        raise ValueError(f"depolarizing_weight must be in [0, 1], got {depolarizing_weight}")

    def _perturb_party(povms: POVMList) -> POVMList:
        casted = _cast_povm_field(povms, matrix_field)
        dim = casted[0][0].shape[0]
        dtype = np.complex128 if matrix_field == "complex" else np.float64
        eye = np.eye(dim, dtype=dtype)
        out: POVMList = []
        for setting in casted:
            m_out = len(setting)
            u = _random_unitary_near_identity(dim, unitary_strength, rng, matrix_field)
            new_setting: list[np.ndarray] = []
            for elem in setting:
                rot = u @ elem @ u.conj().T
                mixed = (1.0 - depolarizing_weight) * rot + depolarizing_weight * (eye / float(m_out))
                new_setting.append(0.5 * (mixed + mixed.conj().T))
            out.append(new_setting)
        return out

    return _perturb_party(A_ref), _perturb_party(B_ref)


def build_initial_measurements(
    ineq: BellInequality,
    dim_a: int,
    dim_b: int,
    init_strategy: InitStrategy,
    rng: np.random.Generator,
    matrix_field: MatrixField = "complex",
    projective_ratio: float = 0.7,
    ref_measurements: tuple[POVMList, POVMList] | None = None,
    unitary_strength: float = 0.06,
    depolarizing_weight: float = 0.01,
) -> tuple[POVMList, POVMList]:
    """Create initial Alice and Bob POVMs according to the configured strategy."""
    if init_strategy == "reference_exact":
        if ref_measurements is None:
            raise ValueError("ref_measurements required for init_strategy='reference_exact'")
        return _cast_povm_field(ref_measurements[0], matrix_field), _cast_povm_field(
            ref_measurements[1], matrix_field
        )

    if init_strategy == "reference_perturbed":
        if ref_measurements is None:
            raise ValueError("ref_measurements required for init_strategy='reference_perturbed'")
        return perturb_measurements(
            A_ref=ref_measurements[0],
            B_ref=ref_measurements[1],
            unitary_strength=unitary_strength,
            depolarizing_weight=depolarizing_weight,
            rng=rng,
            matrix_field=matrix_field,
        )

    A_init = generate_random_povms(
        outcomes_per_setting=ineq.alice_outcomes,
        dim=dim_a,
        rng=rng,
        strategy=init_strategy,
        projective_ratio=projective_ratio,
        matrix_field=matrix_field,
    )
    B_init = generate_random_povms(
        outcomes_per_setting=ineq.bob_outcomes,
        dim=dim_b,
        rng=rng,
        strategy=init_strategy,
        projective_ratio=projective_ratio,
        matrix_field=matrix_field,
    )
    return A_init, B_init
