"""Configuration dataclasses, YAML loaders, and thread-limit helpers."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from quantum_bell_explorer.types import (
    BellInequality,
    BellTerm,
    InitStrategy,
    MatrixField,
    RunMode,
    SolverName,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class SystemConfig:
    dim_a: int = 3
    dim_b: int = 3
    ppt_constraint: bool = True
    matrix_field: MatrixField = "complex"


@dataclass
class SolverConfig:
    name: SolverName = "CLARABEL"
    allow_fallback: bool = False
    options: dict[str, Any] = field(
        default_factory=lambda: {
            "tol_gap_abs": 1e-9,
            "tol_gap_rel": 1e-9,
            "tol_feas": 1e-9,
            "max_iter": 500,
        }
    )


@dataclass
class PerturbationConfig:
    unitary_strength: float = 0.06
    depolarizing_weight: float = 0.01
    require_initial_drop_below: Optional[float] = 1.5e-4


@dataclass
class HomotopyStage:
    eps: float
    max_iters: int
    patience_iters: Optional[int] = None


@dataclass
class SeesawConfig:
    init_strategy: InitStrategy = "mixed"
    projective_ratio: float = 0.7
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    max_iters: int = 200
    patience_iters: int = 12
    tol_improve: float = 1e-9
    monotonicity_tol: float = 1e-7
    strict_monotonicity_abort: bool = False
    homotopy_schedule: list[HomotopyStage] = field(default_factory=list)


def validate_homotopy_schedule(
    schedule: list[HomotopyStage],
    ppt_constraint: bool,
) -> None:
    """Validate PPT homotopy relaxation schedule."""
    if not schedule:
        return
    if not ppt_constraint:
        raise ValueError("homotopy_schedule requires system.ppt_constraint=True")

    prev_eps: Optional[float] = None
    for idx, stage in enumerate(schedule):
        if stage.eps < 0.0:
            raise ValueError(f"homotopy_schedule[{idx}].eps must be >= 0.0, got {stage.eps}")
        if stage.max_iters < 1:
            raise ValueError(
                f"homotopy_schedule[{idx}].max_iters must be >= 1, got {stage.max_iters}"
            )
        if stage.patience_iters is not None and stage.patience_iters < 1:
            raise ValueError(
                f"homotopy_schedule[{idx}].patience_iters must be >= 1, got {stage.patience_iters}"
            )
        if prev_eps is not None and stage.eps > prev_eps:
            raise ValueError(
                "homotopy_schedule eps must be monotonically non-increasing: "
                f"stage {idx - 1} eps={prev_eps} < stage {idx} eps={stage.eps}"
            )
        prev_eps = float(stage.eps)

    if schedule[-1].eps != 0.0:
        raise ValueError(
            f"Final homotopy stage must have eps == 0.0, got {schedule[-1].eps}"
        )


@dataclass
class SearchConfig:
    seed: int = 20260101
    max_trials: int = 10
    max_wall_time_sec: Optional[float] = 1800.0
    stop_on_target_violation: Optional[float] = None
    n_jobs: int = 1
    blas_threads: int = 1


@dataclass
class CheckpointConfig:
    output_dir: str = "runs/"
    save_every_trials: int = 5
    save_every_sec: float = 300.0
    keep_periodic_snapshots: int = 5


@dataclass
class NoiseConfig:
    optimize: bool = False
    max_outer_iters: int = 10
    inner_max_iters: int = 100
    inner_patience_iters: int = 12
    tol_vc: float = 1e-6


@dataclass
class RunConfig:
    run_name: str
    run_mode: RunMode
    inequality_config: str
    inequality: BellInequality
    system: SystemConfig = field(default_factory=SystemConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    seesaw: SeesawConfig = field(default_factory=SeesawConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Serialize full run configuration including inequality definition."""
        return {
            "run_name": self.run_name,
            "run_mode": self.run_mode,
            "inequality_config": self.inequality_config,
            "inequality": asdict(self.inequality),
            "system": asdict(self.system),
            "solver": asdict(self.solver),
            "seesaw": asdict(self.seesaw),
            "search": asdict(self.search),
            "checkpoint": asdict(self.checkpoint),
            "noise": asdict(self.noise),
        }

    def config_hash(self) -> str:
        """Compute deterministic hash of core problem and mode specification."""
        core: dict[str, Any] = {
            "run_mode": self.run_mode,
            "inequality": asdict(self.inequality),
            "system": asdict(self.system),
            "matrix_field": self.system.matrix_field,
        }
        if self.seesaw.homotopy_schedule:
            core["homotopy_schedule"] = [asdict(s) for s in self.seesaw.homotopy_schedule]
        payload = json.dumps(core, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def configure_thread_limits(blas_threads: int = 1) -> None:
    """Set BLAS/OpenMP environment thread limits for controlled local execution."""
    if blas_threads < 1:
        raise ValueError(f"blas_threads must be >= 1, got {blas_threads}")
    val = str(int(blas_threads))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = val


def _validate_inequality(ineq: BellInequality) -> BellInequality:
    if not ineq.alice_outcomes or not ineq.bob_outcomes:
        raise ValueError("alice_outcomes and bob_outcomes must be non-empty")
    for x, m_x in enumerate(ineq.alice_outcomes):
        if m_x < 2:
            raise ValueError(f"alice_outcomes[{x}] must be >= 2, got {m_x}")
    for y, n_y in enumerate(ineq.bob_outcomes):
        if n_y < 2:
            raise ValueError(f"bob_outcomes[{y}] must be >= 2, got {n_y}")

    n_x = len(ineq.alice_outcomes)
    n_y = len(ineq.bob_outcomes)
    for idx, term in enumerate(ineq.terms):
        if not (0 <= term.x < n_x):
            raise ValueError(f"term[{idx}].x={term.x} out of bounds [0, {n_x})")
        if not (0 <= term.y < n_y):
            raise ValueError(f"term[{idx}].y={term.y} out of bounds [0, {n_y})")
        m_x = ineq.alice_outcomes[term.x]
        n_y_out = ineq.bob_outcomes[term.y]
        if not (0 <= term.a < m_x):
            raise ValueError(f"term[{idx}].a={term.a} out of bounds [0, {m_x}) for x={term.x}")
        if not (0 <= term.b < n_y_out):
            raise ValueError(f"term[{idx}].b={term.b} out of bounds [0, {n_y_out}) for y={term.y}")
    return ineq


def load_inequality_config(path: str | Path) -> BellInequality:
    """Load and validate a Bell inequality definition from a YAML file."""
    p = Path(path)
    if not p.is_absolute():
        candidate = PROJECT_ROOT / p
        if candidate.exists():
            p = candidate
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid inequality YAML at {p}")

    terms = [
        BellTerm(
            coeff=float(t["coeff"]),
            a=int(t["a"]),
            b=int(t["b"]),
            x=int(t["x"]),
            y=int(t["y"]),
        )
        for t in raw.get("terms", [])
    ]
    known_max = raw.get("known_ppt_max_violation")
    ineq = BellInequality(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        alice_outcomes=[int(v) for v in raw["alice_outcomes"]],
        bob_outcomes=[int(v) for v in raw["bob_outcomes"]],
        classical_bound=float(raw["classical_bound"]),
        constant_offset=float(raw.get("constant_offset", 0.0)),
        known_ppt_max_violation=None if known_max is None else float(known_max),
        max_violation_tol=float(raw.get("max_violation_tol", 1e-6)),
        terms=terms,
    )
    return _validate_inequality(ineq)


def _resolve_inequality_path(ineq_path_str: str, run_yaml_path: Path) -> Path:
    p = Path(ineq_path_str)
    if p.is_absolute():
        return p
    for base in (run_yaml_path.parent, PROJECT_ROOT, Path.cwd()):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return (PROJECT_ROOT / p).resolve()


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a RunConfig YAML file."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        cand = PROJECT_ROOT / p
        if cand.exists():
            p = cand
    p = p.resolve()

    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid run config YAML at {p}")

    run_mode = raw["run_mode"]
    if run_mode not in ("verify_ref", "verify_perturbed", "blind_search", "noise_analysis"):
        raise ValueError(f"Unsupported run_mode: {run_mode}")

    ineq_path_raw = str(raw["inequality_config"])
    ineq = load_inequality_config(_resolve_inequality_path(ineq_path_raw, p))

    sys_raw = raw.get("system", {})
    matrix_field = sys_raw.get("matrix_field", "complex")
    if matrix_field not in ("complex", "real"):
        raise ValueError(f"matrix_field must be 'complex' or 'real', got {matrix_field}")
    system = SystemConfig(
        dim_a=int(sys_raw.get("dim_a", 3)),
        dim_b=int(sys_raw.get("dim_b", 3)),
        ppt_constraint=bool(sys_raw.get("ppt_constraint", True)),
        matrix_field=matrix_field,
    )
    if system.dim_a < 2 or system.dim_b < 2:
        raise ValueError("dim_a and dim_b must be >= 2")

    sol_raw = raw.get("solver", {})
    sol_name = sol_raw.get("name", "CLARABEL")
    if sol_name not in ("CLARABEL", "MOSEK"):
        raise ValueError(f"Unsupported solver: {sol_name}")
    default_opts = SolverConfig().options
    user_opts = dict(sol_raw.get("options", {}))
    merged_opts = {**default_opts, **user_opts}
    solver = SolverConfig(
        name=sol_name,
        allow_fallback=bool(sol_raw.get("allow_fallback", False)),
        options=merged_opts,
    )

    ss_raw = raw.get("seesaw", {})
    init_strategy = ss_raw.get("init_strategy", "mixed")
    if init_strategy not in (
        "reference_exact",
        "reference_perturbed",
        "random_projective",
        "random_povm",
        "mixed",
    ):
        raise ValueError(f"Unsupported init_strategy: {init_strategy}")
    pert_raw = ss_raw.get("perturbation", {})
    pert = PerturbationConfig(
        unitary_strength=float(pert_raw.get("unitary_strength", 0.06)),
        depolarizing_weight=float(pert_raw.get("depolarizing_weight", 0.01)),
        require_initial_drop_below=(
            None
            if pert_raw.get("require_initial_drop_below", 1.5e-4) is None
            else float(pert_raw.get("require_initial_drop_below", 1.5e-4))
        ),
    )
    raw_schedule = ss_raw.get("homotopy_schedule", [])
    if not isinstance(raw_schedule, list):
        raise ValueError("seesaw.homotopy_schedule must be a list")
    homotopy_schedule = [
        HomotopyStage(
            eps=float(item["eps"]),
            max_iters=int(item["max_iters"]),
            patience_iters=(
                None if item.get("patience_iters") is None else int(item["patience_iters"])
            ),
        )
        for item in raw_schedule
    ]
    validate_homotopy_schedule(homotopy_schedule, system.ppt_constraint)

    seesaw = SeesawConfig(
        init_strategy=init_strategy,
        projective_ratio=float(ss_raw.get("projective_ratio", 0.7)),
        perturbation=pert,
        max_iters=int(ss_raw.get("max_iters", 200)),
        patience_iters=int(ss_raw.get("patience_iters", 12)),
        tol_improve=float(ss_raw.get("tol_improve", 1e-9)),
        monotonicity_tol=float(ss_raw.get("monotonicity_tol", 1e-7)),
        strict_monotonicity_abort=bool(ss_raw.get("strict_monotonicity_abort", False)),
        homotopy_schedule=homotopy_schedule,
    )

    sr_raw = raw.get("search", {})
    search = SearchConfig(
        seed=int(sr_raw.get("seed", 20260101)),
        max_trials=int(sr_raw.get("max_trials", 10)),
        max_wall_time_sec=(
            None
            if sr_raw.get("max_wall_time_sec", 1800.0) is None
            else float(sr_raw.get("max_wall_time_sec", 1800.0))
        ),
        stop_on_target_violation=(
            None
            if sr_raw.get("stop_on_target_violation") is None
            else float(sr_raw["stop_on_target_violation"])
        ),
        n_jobs=int(sr_raw.get("n_jobs", 1)),
        blas_threads=int(sr_raw.get("blas_threads", 1)),
    )

    cp_raw = raw.get("checkpoint", {})
    checkpoint = CheckpointConfig(
        output_dir=str(cp_raw.get("output_dir", "runs/")),
        save_every_trials=int(cp_raw.get("save_every_trials", 5)),
        save_every_sec=float(cp_raw.get("save_every_sec", 300.0)),
        keep_periodic_snapshots=int(cp_raw.get("keep_periodic_snapshots", 5)),
    )

    ns_raw = raw.get("noise", {})
    noise = NoiseConfig(
        optimize=bool(ns_raw.get("optimize", False)),
        max_outer_iters=int(ns_raw.get("max_outer_iters", 10)),
        inner_max_iters=int(ns_raw.get("inner_max_iters", 100)),
        inner_patience_iters=int(ns_raw.get("inner_patience_iters", 12)),
        tol_vc=float(ns_raw.get("tol_vc", 1e-6)),
    )

    return RunConfig(
        run_name=str(raw.get("run_name", p.stem)),
        run_mode=run_mode,
        inequality_config=ineq_path_raw,
        inequality=ineq,
        system=system,
        solver=solver,
        seesaw=seesaw,
        search=search,
        checkpoint=checkpoint,
        noise=noise,
    )
