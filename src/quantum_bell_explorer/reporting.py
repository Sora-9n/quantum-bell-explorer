"""Structured summary reporting with strict run_mode and repaired_violation labeling."""

from __future__ import annotations

from pathlib import Path

from quantum_bell_explorer.checkpoint import atomic_write_json
from quantum_bell_explorer.types import CampaignSummary, TrialResult


def write_run_summary(run_dir: Path, summary: CampaignSummary) -> Path:
    """Atomically write run_summary.json in the run directory."""
    target = run_dir / "run_summary.json"
    atomic_write_json(target, summary.to_dict())
    return target


def format_trial_summary(trial: TrialResult) -> str:
    """Format a concise single-line summary for console output."""
    v = trial.validation
    stage_info = f" homotopy_stages={len(trial.homotopy_stages)}" if trial.homotopy_stages else ""
    return (
        f"[mode={trial.run_mode}] trial={trial.trial_id} status={trial.status} "
        f"repaired_violation={v.repaired_violation:.8e} raw_violation={v.raw_violation:.8e} "
        f"alpha={v.alpha:.2e} lam_min_rho={v.lambda_min_rho_repaired:.2e} "
        f"lam_min_pt={v.lambda_min_rho_pt_repaired if v.lambda_min_rho_pt_repaired is not None else 'N/A'} "
        f"mono_warnings={trial.monotonicity_violations_count}{stage_info} elapsed={trial.elapsed_sec:.2f}s"
    )
