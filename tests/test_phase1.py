"""Phase 1 integration tests for 3x3 Pal-Vertesi PPT Bell violation reproduction."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from quantum_bell_explorer.config import load_run_config
from quantum_bell_explorer.references.phase1_adapter import run_reference_search
from quantum_bell_explorer.seesaw import run_campaign

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def phase1_ref_solution() -> dict[str, Any]:
    """Compute reference solution once per test module."""
    return run_reference_search(seed=0, verbose=False)


def test_phase1_single_sdp_from_reference(
    phase1_ref_solution: dict[str, Any],
    tmp_path: Path,
) -> None:
    """1-1: Single state SDP from reference measurements achieves repaired_violation >= 2.65e-4."""
    base = load_run_config("configs/runs/phase1_verify_local.yaml")
    cfg = replace(
        base,
        run_name="phase1_verify_ref",
        run_mode="verify_ref",
        seesaw=replace(base.seesaw, init_strategy="reference_exact"),
        search=replace(base.search, max_trials=1, n_jobs=1, blas_threads=1),
    )
    out_dir = tmp_path / "verify_ref"
    ref_meas = (phase1_ref_solution["A_povms"], phase1_ref_solution["B_povms"])
    summary = run_campaign(cfg, output_dir=out_dir, ref_measurements=ref_meas)

    best_json = json.loads((out_dir / "checkpoints" / "best_solution.json").read_text(encoding="utf-8"))
    print(
        f"\n[Phase1 verify_ref] repaired_violation={best_json['repaired_violation']:.8e}, "
        f"raw_violation={best_json['raw_violation']:.8e}, "
        f"lam_min_rho={best_json['eigenvalues']['lambda_min_rho_repaired']:.2e}, "
        f"lam_min_pt={best_json['eigenvalues']['lambda_min_rho_pt_repaired']:.2e}, "
        f"elapsed={summary.total_elapsed_sec:.2f}s"
    )
    assert best_json["run_mode"] == "verify_ref"
    assert best_json["repaired_violation"] >= 2.65e-4
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in best_json["warnings"]


def test_phase1_perturbed_seesaw_recovery(
    phase1_ref_solution: dict[str, Any],
    tmp_path: Path,
) -> None:
    """1-2: Perturbed reference drops below 1.5e-4 and seesaw recovers >= 2.65e-4."""
    cfg = load_run_config("configs/runs/phase1_verify_local.yaml")
    out_dir = tmp_path / "verify_perturbed"
    ref_meas = (phase1_ref_solution["A_povms"], phase1_ref_solution["B_povms"])
    summary = run_campaign(cfg, output_dir=out_dir, ref_measurements=ref_meas)

    best_json = json.loads((out_dir / "checkpoints" / "best_solution.json").read_text(encoding="utf-8"))
    print(
        f"\n[Phase1 verify_perturbed] initial_repaired_violation={best_json['initial_repaired_violation']:.8e}, "
        f"recovered_repaired_violation={best_json['repaired_violation']:.8e}, "
        f"iters={best_json['iterations_completed']}, "
        f"mono_warnings={best_json['monotonicity']['monotonicity_violations_count']}, "
        f"lam_min_rho={best_json['eigenvalues']['lambda_min_rho_repaired']:.2e}, "
        f"lam_min_pt={best_json['eigenvalues']['lambda_min_rho_pt_repaired']:.2e}, "
        f"elapsed={summary.total_elapsed_sec:.2f}s"
    )
    assert best_json["run_mode"] == "verify_perturbed"
    assert best_json["initial_repaired_violation"] <= 1.5e-4
    assert best_json["repaired_violation"] >= 2.65e-4
    assert best_json["monotonicity"]["monotonicity_violations_count"] == 0
    assert "PPT_MAX_VIOLATION_EXCEEDED" not in best_json["warnings"]


def test_phase1_blind_search_mode_isolation(tmp_path: Path) -> None:
    """1-3: Blind random-start search runs independently with separated run_mode logs."""
    base = load_run_config("configs/runs/phase1_blind_local.yaml")
    cfg = replace(
        base,
        seesaw=replace(base.seesaw, max_iters=20, patience_iters=8),
        search=replace(base.search, max_trials=2, n_jobs=1, blas_threads=1),
    )
    out_dir = tmp_path / "blind_smoke"
    summary = run_campaign(cfg, output_dir=out_dir)

    assert summary.run_mode == "blind_search"
    assert summary.completed_trials == 2
    best_json = json.loads((out_dir / "checkpoints" / "best_solution.json").read_text(encoding="utf-8"))
    assert best_json["run_mode"] == "blind_search"
    assert "rank_rho" in best_json["rank_reference"]
    assert "rank_rho_pt" in best_json["rank_reference"]
    assert best_json["monotonicity"]["monotonicity_violations_count"] == 0
    print(
        f"\n[Phase1 blind_search smoke] best_repaired_violation={best_json['repaired_violation']:.8e}, "
        f"rank_rho={best_json['rank_reference']['rank_rho']}, "
        f"rank_pt={best_json['rank_reference']['rank_rho_pt']}, "
        f"elapsed={summary.total_elapsed_sec:.2f}s"
    )
