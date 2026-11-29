"""Bell operator construction and score evaluation for variable-outcome POVMs."""

from __future__ import annotations

import numpy as np

from quantum_bell_explorer.types import BellInequality, POVMList


def build_bell_operator(
    ineq: BellInequality,
    A_povms: POVMList,
    B_povms: POVMList,
    include_offset: bool = False,
) -> np.ndarray:
    """Construct the bipartite Bell operator M = sum c_{abxy} A_{a|x} kron B_{b|y}."""
    dim_a = A_povms[0][0].shape[0]
    dim_b = B_povms[0][0].shape[0]
    dim_total = dim_a * dim_b

    is_complex = any(np.iscomplexobj(e) for s in A_povms for e in s) or any(
        np.iscomplexobj(e) for s in B_povms for e in s
    )
    dtype = np.complex128 if is_complex else np.float64
    M = np.zeros((dim_total, dim_total), dtype=dtype)

    for term in ineq.terms:
        M = M + term.coeff * np.kron(A_povms[term.x][term.a], B_povms[term.y][term.b])

    if include_offset and ineq.constant_offset != 0.0:
        M = M + ineq.constant_offset * np.eye(dim_total, dtype=dtype)
    return M


def evaluate_bell_score_complex(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    B_povms: POVMList,
) -> complex:
    """Evaluate complex Bell score directly from rho, A_povms, and B_povms."""
    total = complex(ineq.constant_offset)
    for term in ineq.terms:
        op = np.kron(A_povms[term.x][term.a], B_povms[term.y][term.b])
        total += term.coeff * complex(np.trace(op @ rho))
    return total


def evaluate_bell_score(
    ineq: BellInequality,
    rho: np.ndarray,
    A_povms: POVMList,
    B_povms: POVMList,
) -> float:
    """Evaluate real Bell score directly from rho, A_povms, and B_povms."""
    return float(np.real(evaluate_bell_score_complex(ineq, rho, A_povms, B_povms)))
