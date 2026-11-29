"""Phase 0 integration tests: 2x2 CHSH (unconstrained & PPT) and asymmetric outcomes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from quantum_bell_explorer.config import load_inequality_config, load_run_config
from quantum_bell_explorer.seesaw import run_campaign


def test_phase0_chsh_unconstrained(tmp_path: Path) -> None:
    """Unconstrained 2x2 CHSH must reach 2*sqrt(2) within 1e-5 with 0 monotonicity warnings."""
    base = load_run_config("configs/runs/phase0_local.yaml")
    cfg = replace(
        base,
        run_name="phase0_chsh_unconstrained",
        system=replace(base.system, ppt_constraint=False),
        seesaw=replace(base.seesaw, init_strategy="random_projective", max_iters=80, patience_iters=15),
        search=replace(base.search, seed=1001, max_trials=5, n_jobs=1),
    )
    out_dir = tmp_path / "chsh_unconstrained"
    summary = run_campaign(cfg, output_dir=out_dir)

    assert summary.best_repaired_violation is not None
    best_repaired_score = summary.best_repaired_violation + summary.classical_bound_verified
    best_raw_score = (summary.best_raw_violation or 0.0) + summary.classical_bound_verified
    target = 2.0 * float(np.sqrt(2.0))
    print(f"\n[Phase0 Unconstrained CHSH] raw={best_raw_score:.8f}, repaired={best_repaired_score:.8f}, target={target:.8f}")

    assert abs(best_raw_score - target) <= 1e-5
    assert abs(best_repaired_score - target) <= 1e-5
    assert "MONOTONICITY_WARNING" not in summary.warnings


def test_phase0_chsh_ppt_constrained(tmp_path: Path) -> None:
    """PPT-constrained 2x2 CHSH must never exceed 2.0 + 1e-6 and stay PSD/PPT."""
    import json

    base = load_run_config("configs/runs/phase0_local.yaml")
    cfg = replace(
        base,
        run_name="phase0_chsh_ppt",
        system=replace(base.system, ppt_constraint=True),
        seesaw=replace(base.seesaw, init_strategy="mixed", max_iters=40, patience_iters=10),
        search=replace(base.search, seed=2002, max_trials=8, n_jobs=1),
    )
    out_dir = tmp_path / "chsh_ppt"
    summary = run_campaign(cfg, output_dir=out_dir)

    lines = (out_dir / "trials.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 8
    max_raw_score = -np.inf
    max_rep_score = -np.inf
    min_eig_rho = np.inf
    min_eig_pt = np.inf

    for line in lines:
        rec = json.loads(line)
        assert rec["raw_score"] <= 2.0 + 1e-6
        assert rec["repaired_score"] <= 2.0 + 1e-6
        assert rec["eigenvalues"]["lambda_min_rho_raw"] >= -1e-7
        assert rec["eigenvalues"]["lambda_min_rho_pt_raw"] >= -1e-7
        assert rec["eigenvalues"]["lambda_min_rho_repaired"] >= 0.0
        assert rec["eigenvalues"]["lambda_min_rho_pt_repaired"] >= 0.0
        max_raw_score = max(max_raw_score, rec["raw_score"])
        max_rep_score = max(max_rep_score, rec["repaired_score"])
        min_eig_rho = min(min_eig_rho, rec["eigenvalues"]["lambda_min_rho_raw"])
        min_eig_pt = min(min_eig_pt, rec["eigenvalues"]["lambda_min_rho_pt_raw"])

    print(
        f"\n[Phase0 PPT CHSH] max_raw={max_raw_score:.8f}, max_repaired={max_rep_score:.8f}, "
        f"min_eig_rho={min_eig_rho:.2e}, min_eig_pt={min_eig_pt:.2e}"
    )
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in summary.warnings


def test_phase0_asymmetric_outcomes_smoke(tmp_path: Path) -> None:
    """Verify mixed 3-outcome and 2-outcome seesaw + validator + checkpoints on d=2 and d=3."""
    base = load_run_config("configs/runs/phase0_local.yaml")
    asym = load_inequality_config("configs/inequalities/asymmetric_smoke.yaml")

    for dim in (2, 3):
        cfg = replace(
            base,
            run_name=f"phase0_asym_d{dim}",
            inequality=asym,
            system=replace(base.system, dim_a=dim, dim_b=dim, ppt_constraint=True, matrix_field="complex"),
            seesaw=replace(base.seesaw, init_strategy="mixed", max_iters=10, patience_iters=5),
            search=replace(base.search, seed=3000 + dim, max_trials=2, n_jobs=1),
        )
        out_dir = tmp_path / f"asym_d{dim}"
        summary = run_campaign(cfg, output_dir=out_dir)
        assert summary.completed_trials == 2
        assert np.isclose(summary.classical_bound_verified, 1.5, atol=1e-12)
        assert "MONOTONICITY_WARNING" not in summary.warnings
        assert (out_dir / "checkpoints" / "best_solution.npz").exists()
