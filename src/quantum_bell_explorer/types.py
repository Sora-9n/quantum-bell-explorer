"""Type definitions and structured records for quantum Bell exploration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

import numpy as np

MatrixField = Literal["complex", "real"]
RunMode = Literal["verify_ref", "verify_perturbed", "blind_search", "noise_analysis"]
SolverName = Literal["CLARABEL", "MOSEK"]
InitStrategy = Literal[
    "reference_exact",
    "reference_perturbed",
    "random_projective",
    "random_povm",
    "mixed",
]
POVMList = list[list[np.ndarray]]


@dataclass(frozen=True)
class BellTerm:
    """Single probability term coeff * p(a, b | x, y) in a bipartite Bell functional."""

    coeff: float
    a: int
    b: int
    x: int
    y: int


@dataclass
class BellInequality:
    """Bipartite Bell inequality with variable outcomes per setting."""

    name: str
    description: str
    alice_outcomes: list[int]
    bob_outcomes: list[int]
    classical_bound: float
    constant_offset: float = 0.0
    known_ppt_max_violation: Optional[float] = None
    max_violation_tol: float = 1e-6
    terms: list[BellTerm] = field(default_factory=list)

    @property
    def num_alice_settings(self) -> int:
        return len(self.alice_outcomes)

    @property
    def num_bob_settings(self) -> int:
        return len(self.bob_outcomes)


@dataclass
class ValidationReport:
    """Independent validation and repaired-violation report."""

    classical_bound_config: float
    classical_bound_verified: float
    raw_score: float
    raw_violation: float
    repaired_score: float
    repaired_violation: float
    hermiticity_error_rho: float
    trace_error_rho: float
    completeness_errors_a: list[float]
    completeness_errors_b: list[float]
    imag_score_magnitude: float
    lambda_min_rho_raw: float
    lambda_min_rho_pt_raw: Optional[float]
    lambda_min_rho_repaired: float
    lambda_min_rho_pt_repaired: Optional[float]
    min_eig_a_raw: list[float]
    min_eig_b_raw: list[float]
    min_eig_a_repaired: list[float]
    min_eig_b_repaired: list[float]
    alpha: float
    delta_a: list[float]
    delta_b: list[float]
    rank_rho: int
    rank_rho_pt: Optional[int]
    warnings: list[str] = field(default_factory=list)
    rho_repaired: Optional[np.ndarray] = field(default=None, repr=False)
    A_repaired: Optional[POVMList] = field(default=None, repr=False)
    B_repaired: Optional[POVMList] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Convert scalar metrics and diagnostics to a JSON-serializable dict."""
        return {
            "classical_bound_config": float(self.classical_bound_config),
            "classical_bound_verified": float(self.classical_bound_verified),
            "raw_score": float(self.raw_score),
            "raw_violation": float(self.raw_violation),
            "repaired_score": float(self.repaired_score),
            "repaired_violation": float(self.repaired_violation),
            "hermiticity_error_rho": float(self.hermiticity_error_rho),
            "trace_error_rho": float(self.trace_error_rho),
            "completeness_errors_a": [float(v) for v in self.completeness_errors_a],
            "completeness_errors_b": [float(v) for v in self.completeness_errors_b],
            "imag_score_magnitude": float(self.imag_score_magnitude),
            "lambda_min_rho_raw": float(self.lambda_min_rho_raw),
            "lambda_min_rho_pt_raw": (
                None if self.lambda_min_rho_pt_raw is None else float(self.lambda_min_rho_pt_raw)
            ),
            "lambda_min_rho_repaired": float(self.lambda_min_rho_repaired),
            "lambda_min_rho_pt_repaired": (
                None
                if self.lambda_min_rho_pt_repaired is None
                else float(self.lambda_min_rho_pt_repaired)
            ),
            "min_eig_a_raw": [float(v) for v in self.min_eig_a_raw],
            "min_eig_b_raw": [float(v) for v in self.min_eig_b_raw],
            "min_eig_a_repaired": [float(v) for v in self.min_eig_a_repaired],
            "min_eig_b_repaired": [float(v) for v in self.min_eig_b_repaired],
            "alpha": float(self.alpha),
            "delta_a": [float(v) for v in self.delta_a],
            "delta_b": [float(v) for v in self.delta_b],
            "rank_rho": int(self.rank_rho),
            "rank_rho_pt": None if self.rank_rho_pt is None else int(self.rank_rho_pt),
            "warnings": list(self.warnings),
        }


@dataclass
class SubstepRecord:
    """Record of a single SDP substep inside seesaw optimization."""

    iteration: int
    step_type: str
    score: float
    delta: float
    solver_status: str
    monotonicity_ok: bool


@dataclass
class HomotopyStageRecord:
    """Summary of one completed homotopy relaxation stage."""

    stage_index: int
    eps: float
    iterations_completed: int
    end_raw_score: float
    status: str


@dataclass
class TrialResult:
    """Result of a single seesaw trial or single-SDP verification."""

    run_mode: RunMode
    trial_id: int
    trial_seed: int
    status: str
    solver_name: str
    solver_warnings: list[str]
    iterations_completed: int
    elapsed_sec: float
    initial_raw_score: float
    initial_repaired_violation: float
    validation: ValidationReport
    monotonicity_violations_count: int
    max_score_drop: float
    score_history: list[float]
    substeps: list[SubstepRecord] = field(default_factory=list)
    homotopy_stages: list[HomotopyStageRecord] = field(default_factory=list)
    rho_raw: Optional[np.ndarray] = field(default=None, repr=False)
    A_raw: Optional[POVMList] = field(default=None, repr=False)
    B_raw: Optional[POVMList] = field(default=None, repr=False)
    extra_warnings: list[str] = field(default_factory=list)

    def to_record_dict(self, include_substeps: bool = False) -> dict[str, Any]:
        """Serialize trial metrics into a JSON-compatible dictionary."""
        all_warnings = list(dict.fromkeys(self.solver_warnings + self.extra_warnings + self.validation.warnings))
        data: dict[str, Any] = {
            "run_mode": self.run_mode,
            "trial_id": int(self.trial_id),
            "trial_seed": int(self.trial_seed),
            "status": self.status,
            "solver_name": self.solver_name,
            "iterations_completed": int(self.iterations_completed),
            "elapsed_sec": float(self.elapsed_sec),
            "initial_raw_score": float(self.initial_raw_score),
            "initial_repaired_violation": float(self.initial_repaired_violation),
            "raw_score": float(self.validation.raw_score),
            "raw_violation": float(self.validation.raw_violation),
            "repaired_score": float(self.validation.repaired_score),
            "repaired_violation": float(self.validation.repaired_violation),
            "classical_bound_verified": float(self.validation.classical_bound_verified),
            "eigenvalues": {
                "lambda_min_rho_raw": float(self.validation.lambda_min_rho_raw),
                "lambda_min_rho_pt_raw": (
                    None
                    if self.validation.lambda_min_rho_pt_raw is None
                    else float(self.validation.lambda_min_rho_pt_raw)
                ),
                "lambda_min_rho_repaired": float(self.validation.lambda_min_rho_repaired),
                "lambda_min_rho_pt_repaired": (
                    None
                    if self.validation.lambda_min_rho_pt_repaired is None
                    else float(self.validation.lambda_min_rho_pt_repaired)
                ),
                "min_eig_a_repaired": [float(v) for v in self.validation.min_eig_a_repaired],
                "min_eig_b_repaired": [float(v) for v in self.validation.min_eig_b_repaired],
            },
            "repair_params": {
                "alpha": float(self.validation.alpha),
                "delta_a": [float(v) for v in self.validation.delta_a],
                "delta_b": [float(v) for v in self.validation.delta_b],
                "hermiticity_error_rho": float(self.validation.hermiticity_error_rho),
                "trace_error_rho": float(self.validation.trace_error_rho),
                "completeness_errors_a": [float(v) for v in self.validation.completeness_errors_a],
                "completeness_errors_b": [float(v) for v in self.validation.completeness_errors_b],
            },
            "monotonicity": {
                "monotonicity_violations_count": int(self.monotonicity_violations_count),
                "max_score_drop": float(self.max_score_drop),
                "score_history": [float(s) for s in self.score_history],
            },
            "rank_reference": {
                "rank_rho": int(self.validation.rank_rho),
                "rank_rho_pt": (
                    None if self.validation.rank_rho_pt is None else int(self.validation.rank_rho_pt)
                ),
            },
            "homotopy_stages": [asdict(s) for s in self.homotopy_stages],
            "warnings": all_warnings,
            "validation": self.validation.to_dict(),
        }
        if include_substeps:
            data["substeps"] = [asdict(s) for s in self.substeps]
        return data


@dataclass
class CampaignSummary:
    """Aggregated summary for a search or verification run."""

    run_name: str
    run_mode: RunMode
    inequality_name: str
    solver_name: str
    matrix_field: MatrixField
    ppt_constraint: bool
    dim_a: int
    dim_b: int
    root_seed: int
    total_trials_planned: int
    completed_trials: int
    best_trial_id: Optional[int]
    best_repaired_violation: Optional[float]
    best_raw_violation: Optional[float]
    classical_bound_verified: float
    total_elapsed_sec: float
    stopped_reason: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
