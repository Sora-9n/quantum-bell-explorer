"""Atomic checkpoint saving, loading, and resume state management."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from quantum_bell_explorer.config import RunConfig
from quantum_bell_explorer.types import POVMList, TrialResult


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Atomically write raw bytes via temporary file and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(target: Path, payload: Any) -> None:
    """Atomically serialize JSON with UTF-8 encoding."""
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(target, text.encode("utf-8"))


def save_solution_npz(
    target: Path,
    rho_raw: np.ndarray,
    rho_repaired: np.ndarray,
    A_raw: POVMList,
    B_raw: POVMList,
    A_repaired: POVMList,
    B_repaired: POVMList,
    alice_outcomes: list[int],
    bob_outcomes: list[int],
) -> None:
    """Atomically save raw and repaired complex arrays supporting variable outcome counts."""
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "alice_outcomes": np.asarray(alice_outcomes, dtype=np.int64),
        "bob_outcomes": np.asarray(bob_outcomes, dtype=np.int64),
        "rho_raw": np.asarray(rho_raw),
        "rho_repaired": np.asarray(rho_repaired),
    }
    for x, setting in enumerate(A_raw):
        for a, elem in enumerate(setting):
            arrays[f"raw_A_{x}_{a}"] = np.asarray(elem)
    for y, setting in enumerate(B_raw):
        for b, elem in enumerate(setting):
            arrays[f"raw_B_{y}_{b}"] = np.asarray(elem)
    for x, setting in enumerate(A_repaired):
        for a, elem in enumerate(setting):
            arrays[f"rep_A_{x}_{a}"] = np.asarray(elem)
    for y, setting in enumerate(B_repaired):
        for b, elem in enumerate(setting):
            arrays[f"rep_B_{y}_{b}"] = np.asarray(elem)

    tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("wb") as f:
            np.savez(f, **arrays)  # type: ignore[arg-type]
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def load_solution_npz(path: str | Path) -> dict[str, Any]:
    """Load saved state and variable-outcome POVMs from a checkpoint .npz file."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as data:
        alice_outcomes = [int(v) for v in data["alice_outcomes"].tolist()]
        bob_outcomes = [int(v) for v in data["bob_outcomes"].tolist()]

        def _read_povms(prefix: str, outcomes: list[int]) -> POVMList:
            out: POVMList = []
            for s_idx, m_out in enumerate(outcomes):
                out.append([np.array(data[f"{prefix}_{s_idx}_{o}"]) for o in range(m_out)])
            return out

        return {
            "alice_outcomes": alice_outcomes,
            "bob_outcomes": bob_outcomes,
            "rho_raw": np.array(data["rho_raw"]),
            "rho_repaired": np.array(data["rho_repaired"]),
            "A_raw": _read_povms("raw_A", alice_outcomes),
            "B_raw": _read_povms("raw_B", bob_outcomes),
            "A_repaired": _read_povms("rep_A", alice_outcomes),
            "B_repaired": _read_povms("rep_B", bob_outcomes),
        }


class CheckpointManager:
    """Manages run directory artifacts, best checkpoints, and deterministic resume."""

    def __init__(self, run_dir: Path, run_config: RunConfig) -> None:
        self.run_dir = run_dir
        self.run_config = run_config
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.periodic_dir = self.checkpoints_dir / "periodic"
        self.config_snapshot_path = self.run_dir / "config_snapshot.yaml"
        self.trials_log_path = self.run_dir / "trials.jsonl"
        self.state_latest_path = self.checkpoints_dir / "state_latest.json"
        self.best_json_path = self.checkpoints_dir / "best_solution.json"
        self.best_npz_path = self.checkpoints_dir / "best_solution.npz"

    def initialize(self, resume: bool) -> dict[str, Any]:
        """Initialize a fresh run directory or validate and load state for resume."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.periodic_dir.mkdir(parents=True, exist_ok=True)

        current_hash = self.run_config.config_hash()
        if not resume:
            snap_text = yaml.safe_dump(
                self.run_config.to_snapshot_dict(), sort_keys=False, allow_unicode=True
            )
            atomic_write_bytes(self.config_snapshot_path, snap_text.encode("utf-8"))
            if not self.trials_log_path.exists():
                self.trials_log_path.write_text("", encoding="utf-8")
            initial_state: dict[str, Any] = {
                "run_name": self.run_config.run_name,
                "run_mode": self.run_config.run_mode,
                "config_hash": current_hash,
                "root_seed": int(self.run_config.search.seed),
                "completed_trial_ids": [],
                "best_trial_id": None,
                "best_repaired_violation": None,
                "best_raw_violation": None,
                "cumulative_elapsed_sec": 0.0,
                "stopped_reason": "in_progress",
            }
            atomic_write_json(self.state_latest_path, initial_state)
            return initial_state

        if not self.state_latest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume: missing {self.state_latest_path}"
            )
        with self.state_latest_path.open("r", encoding="utf-8") as f:
            state: dict[str, Any] = json.load(f)

        if state.get("config_hash") != current_hash:
            raise ValueError(
                "Configuration mismatch on resume: "
                f"saved hash={state.get('config_hash')}, current hash={current_hash}"
            )
        return state

    def append_trial_log(self, trial: TrialResult) -> None:
        """Append one trial record to trials.jsonl."""
        line = json.dumps(trial.to_record_dict(include_substeps=False), ensure_ascii=False)
        with self.trials_log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def save_best_solution(self, trial: TrialResult) -> None:
        """Persist the current best solution metrics and complex arrays."""
        if (
            trial.rho_raw is None
            or trial.A_raw is None
            or trial.B_raw is None
            or trial.validation.rho_repaired is None
            or trial.validation.A_repaired is None
            or trial.validation.B_repaired is None
        ):
            raise ValueError("Cannot save best checkpoint without raw and repaired arrays")

        save_solution_npz(
            target=self.best_npz_path,
            rho_raw=trial.rho_raw,
            rho_repaired=trial.validation.rho_repaired,
            A_raw=trial.A_raw,
            B_raw=trial.B_raw,
            A_repaired=trial.validation.A_repaired,
            B_repaired=trial.validation.B_repaired,
            alice_outcomes=self.run_config.inequality.alice_outcomes,
            bob_outcomes=self.run_config.inequality.bob_outcomes,
        )
        atomic_write_json(
            self.best_json_path,
            trial.to_record_dict(include_substeps=True),
        )

    def save_state(self, state: dict[str, Any], save_periodic: bool = False) -> None:
        """Atomically save state_latest.json and optionally a rotating periodic snapshot."""
        atomic_write_json(self.state_latest_path, state)
        if save_periodic:
            n_done = len(state.get("completed_trial_ids", []))
            snap_path = self.periodic_dir / f"state_after_{n_done:05d}.json"
            atomic_write_json(snap_path, state)
            keep = max(1, int(self.run_config.checkpoint.keep_periodic_snapshots))
            snapshots = sorted(self.periodic_dir.glob("state_after_*.json"))
            for old in snapshots[:-keep]:
                old.unlink(missing_ok=True)


def load_run_config_from_snapshot(snapshot_path: Path) -> RunConfig:
    """Reconstruct a RunConfig from a saved config_snapshot.yaml for resume."""
    from quantum_bell_explorer.config import (
        CheckpointConfig,
        HomotopyStage,
        NoiseConfig,
        PerturbationConfig,
        RunConfig,
        SearchConfig,
        SeesawConfig,
        SolverConfig,
        SystemConfig,
        validate_homotopy_schedule,
    )
    from quantum_bell_explorer.types import BellInequality, BellTerm

    with snapshot_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    ineq_raw = raw["inequality"]
    terms = [BellTerm(**t) for t in ineq_raw.get("terms", [])]
    ineq = BellInequality(
        name=ineq_raw["name"],
        description=ineq_raw.get("description", ""),
        alice_outcomes=[int(v) for v in ineq_raw["alice_outcomes"]],
        bob_outcomes=[int(v) for v in ineq_raw["bob_outcomes"]],
        classical_bound=float(ineq_raw["classical_bound"]),
        constant_offset=float(ineq_raw.get("constant_offset", 0.0)),
        known_ppt_max_violation=ineq_raw.get("known_ppt_max_violation"),
        max_violation_tol=float(ineq_raw.get("max_violation_tol", 1e-6)),
        terms=terms,
    )
    system = SystemConfig(**raw["system"])
    ss_raw = dict(raw["seesaw"])
    pert_raw = ss_raw.pop("perturbation", {})
    pert = PerturbationConfig(**pert_raw)
    sched_raw = ss_raw.pop("homotopy_schedule", [])
    homotopy_schedule = [HomotopyStage(**st) for st in sched_raw]
    validate_homotopy_schedule(homotopy_schedule, system.ppt_constraint)
    seesaw = SeesawConfig(perturbation=pert, homotopy_schedule=homotopy_schedule, **ss_raw)
    noise_raw = raw.get("noise", {})
    return RunConfig(
        run_name=raw["run_name"],
        run_mode=raw["run_mode"],
        inequality_config=raw["inequality_config"],
        inequality=ineq,
        system=system,
        solver=SolverConfig(**raw["solver"]),
        seesaw=seesaw,
        search=SearchConfig(**raw["search"]),
        checkpoint=CheckpointConfig(**raw["checkpoint"]),
        noise=NoiseConfig(**noise_raw),
    )
