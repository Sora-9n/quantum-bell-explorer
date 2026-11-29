"""Seesaw SDP optimization engine with monotonicity monitoring and checkpointing."""

from __future__ import annotations

import signal
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from quantum_bell_explorer.checkpoint import CheckpointManager
from quantum_bell_explorer.config import (
    RunConfig,
    configure_thread_limits,
    validate_homotopy_schedule,
)
from quantum_bell_explorer.inequalities import evaluate_bell_score
from quantum_bell_explorer.initializers import build_initial_measurements
from quantum_bell_explorer.reporting import write_run_summary
from quantum_bell_explorer.sdp_core import (
    solve_alice_sdp,
    solve_bob_sdp,
    solve_state_sdp,
)
from quantum_bell_explorer.types import (
    CampaignSummary,
    HomotopyStageRecord,
    POVMList,
    SubstepRecord,
    TrialResult,
)
from quantum_bell_explorer.validator import validate_solution, verify_classical_bound

StateSolverFn = Callable[..., tuple[np.ndarray, str, str, list[str]]]
PartySolverFn = Callable[..., tuple[POVMList, list[str], str, list[str]]]


def _copy_povms(povms: POVMList) -> POVMList:
    return [[np.array(e, copy=True) for e in setting] for setting in povms]


def run_single_trial(
    run_cfg: RunConfig,
    trial_id: int,
    trial_seed: int,
    ref_measurements: tuple[POVMList, POVMList] | None = None,
    deadline_monotonic: float | None = None,
    stop_flag: dict[str, bool] | None = None,
    solve_state_fn: StateSolverFn = solve_state_sdp,
    solve_alice_fn: PartySolverFn = solve_alice_sdp,
    solve_bob_fn: PartySolverFn = solve_bob_sdp,
) -> TrialResult:
    """Execute one seesaw trial (or single-SDP verify_ref) with strict monotonicity tracking."""
    t_start = time.perf_counter()
    ineq = run_cfg.inequality
    sys_cfg = run_cfg.system
    ss_cfg = run_cfg.seesaw
    validate_homotopy_schedule(ss_cfg.homotopy_schedule, sys_cfg.ppt_constraint)

    rng = np.random.default_rng(trial_seed)
    extra_warnings: list[str] = []
    solver_warnings: list[str] = []

    def _call_state_solver(
        A_p: POVMList,
        B_p: POVMList,
        ppt_eps: float,
    ) -> tuple[np.ndarray, str, str, list[str]]:
        if ppt_eps > 0.0:
            return solve_state_fn(
                ineq=ineq,
                A_povms=A_p,
                B_povms=B_p,
                dim_a=sys_cfg.dim_a,
                dim_b=sys_cfg.dim_b,
                ppt_constraint=sys_cfg.ppt_constraint,
                matrix_field=sys_cfg.matrix_field,
                solver_cfg=run_cfg.solver,
                ppt_eps=ppt_eps,
            )
        return solve_state_fn(
            ineq=ineq,
            A_povms=A_p,
            B_povms=B_p,
            dim_a=sys_cfg.dim_a,
            dim_b=sys_cfg.dim_b,
            ppt_constraint=sys_cfg.ppt_constraint,
            matrix_field=sys_cfg.matrix_field,
            solver_cfg=run_cfg.solver,
        )

    initial_eps = float(ss_cfg.homotopy_schedule[0].eps) if ss_cfg.homotopy_schedule else 0.0

    def _init_and_state_sdp(local_rng: np.random.Generator) -> tuple[POVMList, POVMList, np.ndarray, str, str, list[str], float, float]:
        A_0, B_0 = build_initial_measurements(
            ineq=ineq,
            dim_a=sys_cfg.dim_a,
            dim_b=sys_cfg.dim_b,
            init_strategy=ss_cfg.init_strategy,
            rng=local_rng,
            matrix_field=sys_cfg.matrix_field,
            projective_ratio=ss_cfg.projective_ratio,
            ref_measurements=ref_measurements,
            unitary_strength=ss_cfg.perturbation.unitary_strength,
            depolarizing_weight=ss_cfg.perturbation.depolarizing_weight,
        )
        rho_0, st_0, used_0, warn_0 = _call_state_solver(A_0, B_0, initial_eps)
        init_score = evaluate_bell_score(ineq, rho_0, A_0, B_0)
        init_val = validate_solution(
            ineq=ineq,
            rho=rho_0,
            A_povms=A_0,
            B_povms=B_0,
            dim_a=sys_cfg.dim_a,
            dim_b=sys_cfg.dim_b,
            ppt_constraint=sys_cfg.ppt_constraint,
        )
        return A_0, B_0, rho_0, st_0, used_0, warn_0, init_score, init_val.repaired_violation

    if run_cfg.run_mode == "verify_perturbed":
        drop_limit = ss_cfg.perturbation.require_initial_drop_below
        chosen = None
        for attempt in range(10):
            cand_rng = np.random.default_rng(trial_seed + attempt * 9973)
            res_tup = _init_and_state_sdp(cand_rng)
            if drop_limit is None or res_tup[7] <= drop_limit:
                chosen = res_tup
                break
        if chosen is None:
            raise RuntimeError(
                f"Perturbed measurements failed to drop initial repaired_violation below {drop_limit}"
            )
        A_povms, B_povms, rho, st0, used_solver, w0, init_raw_score, init_rep_viol = chosen
    else:
        A_povms, B_povms, rho, st0, used_solver, w0, init_raw_score, init_rep_viol = (
            _init_and_state_sdp(rng)
        )

    solver_warnings.extend(w0)
    substeps: list[SubstepRecord] = [
        SubstepRecord(
            iteration=0,
            step_type="init_state",
            score=init_raw_score,
            delta=0.0,
            solver_status=st0,
            monotonicity_ok=True,
        )
    ]
    score_history: list[float] = [init_raw_score]
    s_prev = init_raw_score
    monotonicity_violations_count = 0
    max_score_drop = 0.0
    status = "single_sdp"
    iterations_completed = 0
    homotopy_stages: list[HomotopyStageRecord] = []

    def _run_stage_loop(
        stage_eps: float,
        stage_max_iters: int,
        stage_patience: int,
    ) -> tuple[str, int]:
        nonlocal A_povms, B_povms, rho, used_solver, s_prev
        nonlocal monotonicity_violations_count, max_score_drop, iterations_completed

        stage_status = "max_iters"
        stale_iters = 0
        stage_iters_done = 0

        for _ in range(1, stage_max_iters + 1):
            if stop_flag is not None and stop_flag.get("stopped"):
                stage_status = "interrupted"
                break
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                stage_status = "time_limit"
                break

            global_it = iterations_completed + 1
            iter_start_score = s_prev
            aborted = False

            # Substep 1: Alice POVM update
            A_povms, st_a, used_a, warn_a = solve_alice_fn(
                ineq=ineq,
                rho=rho,
                B_povms=B_povms,
                dim_a=sys_cfg.dim_a,
                dim_b=sys_cfg.dim_b,
                matrix_field=sys_cfg.matrix_field,
                solver_cfg=run_cfg.solver,
            )
            used_solver = used_a
            solver_warnings.extend(warn_a)
            s_a = evaluate_bell_score(ineq, rho, A_povms, B_povms)
            delta_a = s_a - s_prev
            mono_a = delta_a >= -ss_cfg.monotonicity_tol
            if not mono_a:
                monotonicity_violations_count += 1
                max_score_drop = min(max_score_drop, delta_a)
                extra_warnings.append("MONOTONICITY_WARNING")
            substeps.append(
                SubstepRecord(
                    iteration=global_it,
                    step_type="alice",
                    score=s_a,
                    delta=delta_a,
                    solver_status=",".join(st_a),
                    monotonicity_ok=mono_a,
                )
            )
            s_prev = s_a
            if (not mono_a and ss_cfg.strict_monotonicity_abort) or delta_a < -1e-4:
                stage_status = "numerical_error"
                aborted = True

            if not aborted:
                # Substep 2: Bob POVM update
                B_povms, st_b, used_b, warn_b = solve_bob_fn(
                    ineq=ineq,
                    rho=rho,
                    A_povms=A_povms,
                    dim_a=sys_cfg.dim_a,
                    dim_b=sys_cfg.dim_b,
                    matrix_field=sys_cfg.matrix_field,
                    solver_cfg=run_cfg.solver,
                )
                used_solver = used_b
                solver_warnings.extend(warn_b)
                s_b = evaluate_bell_score(ineq, rho, A_povms, B_povms)
                delta_b = s_b - s_prev
                mono_b = delta_b >= -ss_cfg.monotonicity_tol
                if not mono_b:
                    monotonicity_violations_count += 1
                    max_score_drop = min(max_score_drop, delta_b)
                    extra_warnings.append("MONOTONICITY_WARNING")
                substeps.append(
                    SubstepRecord(
                        iteration=global_it,
                        step_type="bob",
                        score=s_b,
                        delta=delta_b,
                        solver_status=",".join(st_b),
                        monotonicity_ok=mono_b,
                    )
                )
                s_prev = s_b
                if (not mono_b and ss_cfg.strict_monotonicity_abort) or delta_b < -1e-4:
                    stage_status = "numerical_error"
                    aborted = True

            if not aborted:
                # Substep 3: State update
                rho, st_r, used_r, warn_r = _call_state_solver(A_povms, B_povms, stage_eps)
                used_solver = used_r
                solver_warnings.extend(warn_r)
                s_r = evaluate_bell_score(ineq, rho, A_povms, B_povms)
                delta_r = s_r - s_prev
                mono_r = delta_r >= -ss_cfg.monotonicity_tol
                if not mono_r:
                    monotonicity_violations_count += 1
                    max_score_drop = min(max_score_drop, delta_r)
                    extra_warnings.append("MONOTONICITY_WARNING")
                substeps.append(
                    SubstepRecord(
                        iteration=global_it,
                        step_type="state",
                        score=s_r,
                        delta=delta_r,
                        solver_status=st_r,
                        monotonicity_ok=mono_r,
                    )
                )
                s_prev = s_r
                if (not mono_r and ss_cfg.strict_monotonicity_abort) or delta_r < -1e-4:
                    stage_status = "numerical_error"
                    aborted = True

            iterations_completed = global_it
            stage_iters_done += 1
            score_history.append(s_prev)

            if aborted:
                break

            iter_improve = s_prev - iter_start_score
            if iter_improve < ss_cfg.tol_improve:
                stale_iters += 1
            else:
                stale_iters = 0

            if stale_iters >= stage_patience:
                stage_status = "converged"
                break

        return stage_status, stage_iters_done

    if run_cfg.run_mode != "verify_ref":
        if not ss_cfg.homotopy_schedule:
            status, _ = _run_stage_loop(
                stage_eps=0.0,
                stage_max_iters=ss_cfg.max_iters,
                stage_patience=ss_cfg.patience_iters,
            )
        else:
            for stage_idx, stage in enumerate(ss_cfg.homotopy_schedule):
                stage_eps = float(stage.eps)
                stage_patience = (
                    int(stage.patience_iters)
                    if stage.patience_iters is not None
                    else ss_cfg.patience_iters
                )
                if stage_idx > 0:
                    if stop_flag is not None and stop_flag.get("stopped"):
                        status = "interrupted"
                        extra_warnings.append("HOMOTOPY_INCOMPLETE_FINAL_STAGE")
                        break
                    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                        status = "time_limit"
                        extra_warnings.append("HOMOTOPY_INCOMPLETE_FINAL_STAGE")
                        break
                    rho, st_tr, used_tr, warn_tr = _call_state_solver(A_povms, B_povms, stage_eps)
                    used_solver = used_tr
                    solver_warnings.extend(warn_tr)
                    s_trans = evaluate_bell_score(ineq, rho, A_povms, B_povms)
                    substeps.append(
                        SubstepRecord(
                            iteration=iterations_completed,
                            step_type=f"stage_transition(eps={stage_eps:g})",
                            score=s_trans,
                            delta=s_trans - s_prev,
                            solver_status=st_tr,
                            monotonicity_ok=True,
                        )
                    )
                    # Reset intra-stage monotonicity baseline after tightening PPT relaxation
                    s_prev = s_trans
                    score_history.append(s_prev)

                stage_status, stage_iters_done = _run_stage_loop(
                    stage_eps=stage_eps,
                    stage_max_iters=stage.max_iters,
                    stage_patience=stage_patience,
                )
                homotopy_stages.append(
                    HomotopyStageRecord(
                        stage_index=stage_idx,
                        eps=stage_eps,
                        iterations_completed=stage_iters_done,
                        end_raw_score=s_prev,
                        status=stage_status,
                    )
                )
                status = stage_status
                if stage_status in ("interrupted", "time_limit", "numerical_error"):
                    if stage_idx < len(ss_cfg.homotopy_schedule) - 1 or stage_eps != 0.0:
                        extra_warnings.append("HOMOTOPY_INCOMPLETE_FINAL_STAGE")
                    break

    validation = validate_solution(
        ineq=ineq,
        rho=rho,
        A_povms=A_povms,
        B_povms=B_povms,
        dim_a=sys_cfg.dim_a,
        dim_b=sys_cfg.dim_b,
        ppt_constraint=sys_cfg.ppt_constraint,
    )

    return TrialResult(
        run_mode=run_cfg.run_mode,
        trial_id=trial_id,
        trial_seed=trial_seed,
        status=status,
        solver_name=used_solver,
        solver_warnings=list(dict.fromkeys(solver_warnings)),
        iterations_completed=iterations_completed,
        elapsed_sec=time.perf_counter() - t_start,
        initial_raw_score=init_raw_score,
        initial_repaired_violation=init_rep_viol,
        validation=validation,
        monotonicity_violations_count=monotonicity_violations_count,
        max_score_drop=max_score_drop,
        score_history=score_history,
        substeps=substeps,
        homotopy_stages=homotopy_stages,
        rho_raw=np.array(rho, copy=True),
        A_raw=_copy_povms(A_povms),
        B_raw=_copy_povms(B_povms),
        extra_warnings=list(dict.fromkeys(extra_warnings)),
    )


def _worker_trial_entry(args: tuple[RunConfig, int, int]) -> TrialResult:
    run_cfg, trial_id, trial_seed = args
    configure_thread_limits(run_cfg.search.blas_threads)
    return run_single_trial(run_cfg=run_cfg, trial_id=trial_id, trial_seed=trial_seed)


def run_campaign(
    run_cfg: RunConfig,
    output_dir: str | Path | None = None,
    resume: bool = False,
    ref_measurements: tuple[POVMList, POVMList] | None = None,
) -> CampaignSummary:
    """Run a multi-start campaign (or verification run) with deterministic seeds and checkpoints."""
    configure_thread_limits(run_cfg.search.blas_threads)
    validate_homotopy_schedule(run_cfg.seesaw.homotopy_schedule, run_cfg.system.ppt_constraint)
    classical_verified = verify_classical_bound(run_cfg.inequality)

    run_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(run_cfg.checkpoint.output_dir) / run_cfg.run_name
    )
    ckpt = CheckpointManager(run_dir=run_dir, run_config=run_cfg)
    state = ckpt.initialize(resume=resume)

    max_trials = int(run_cfg.search.max_trials)
    seed_seq = np.random.SeedSequence(int(run_cfg.search.seed))
    child_seqs = seed_seq.spawn(max_trials)
    trial_seeds = [int(cs.generate_state(1, dtype=np.uint32)[0]) for cs in child_seqs]

    completed_ids = set(int(x) for x in state.get("completed_trial_ids", []))
    pending_ids = [tid for tid in range(max_trials) if tid not in completed_ids]

    best_trial_id: Optional[int] = state.get("best_trial_id")
    best_rep_viol: Optional[float] = state.get("best_repaired_violation")
    best_raw_viol: Optional[float] = state.get("best_raw_violation")
    prev_elapsed = float(state.get("cumulative_elapsed_sec", 0.0))

    session_start = time.monotonic()
    deadline = (
        session_start + float(run_cfg.search.max_wall_time_sec)
        if run_cfg.search.max_wall_time_sec is not None
        else None
    )
    last_ckpt_time = session_start
    stop_flag: dict[str, bool] = {"stopped": False}
    campaign_warnings: list[str] = []
    used_solver_name: str = run_cfg.solver.name
    stopped_reason = "completed_all_trials"

    def _sigint_handler(_signum: int, _frame: Any) -> None:
        stop_flag["stopped"] = True

    old_handler = None
    try:
        old_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _sigint_handler)
    except (ValueError, RuntimeError):
        old_handler = None

    def _process_completed(trial: TrialResult) -> bool:
        nonlocal best_trial_id, best_rep_viol, best_raw_viol, last_ckpt_time, used_solver_name
        used_solver_name = trial.solver_name
        ckpt.append_trial_log(trial)
        completed_ids.add(trial.trial_id)

        rep_viol = trial.validation.repaired_violation
        if best_rep_viol is None or rep_viol > best_rep_viol:
            best_rep_viol = rep_viol
            best_raw_viol = trial.validation.raw_violation
            best_trial_id = trial.trial_id
            ckpt.save_best_solution(trial)

        campaign_warnings.extend(trial.solver_warnings)
        campaign_warnings.extend(trial.extra_warnings)
        campaign_warnings.extend(trial.validation.warnings)

        now = time.monotonic()
        n_done = len(completed_ids)
        periodic_due = (
            n_done % max(1, run_cfg.checkpoint.save_every_trials) == 0
            or (now - last_ckpt_time) >= run_cfg.checkpoint.save_every_sec
        )
        state_payload: dict[str, Any] = {
            "run_name": run_cfg.run_name,
            "run_mode": run_cfg.run_mode,
            "config_hash": run_cfg.config_hash(),
            "root_seed": int(run_cfg.search.seed),
            "completed_trial_ids": sorted(completed_ids),
            "best_trial_id": best_trial_id,
            "best_repaired_violation": best_rep_viol,
            "best_raw_violation": best_raw_viol,
            "cumulative_elapsed_sec": prev_elapsed + (now - session_start),
            "stopped_reason": "in_progress",
        }
        ckpt.save_state(state_payload, save_periodic=periodic_due)
        if periodic_due:
            last_ckpt_time = now

        target = run_cfg.search.stop_on_target_violation
        if target is not None and best_rep_viol is not None and best_rep_viol >= target:
            return True
        return False

    try:
        if run_cfg.search.n_jobs <= 1 or ref_measurements is not None or len(pending_ids) <= 1:
            for tid in pending_ids:
                if stop_flag["stopped"]:
                    stopped_reason = "interrupted_sigint"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    stopped_reason = "max_wall_time_reached"
                    break
                trial = run_single_trial(
                    run_cfg=run_cfg,
                    trial_id=tid,
                    trial_seed=trial_seeds[tid],
                    ref_measurements=ref_measurements,
                    deadline_monotonic=deadline,
                    stop_flag=stop_flag,
                )
                target_hit = _process_completed(trial)
                if target_hit:
                    stopped_reason = "target_violation_reached"
                    break
                if stop_flag["stopped"]:
                    stopped_reason = "interrupted_sigint"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    stopped_reason = "max_wall_time_reached"
                    break
        else:
            n_workers = min(int(run_cfg.search.n_jobs), len(pending_ids))
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                tasks = [(run_cfg, tid, trial_seeds[tid]) for tid in pending_ids]
                for trial in pool.map(_worker_trial_entry, tasks):
                    target_hit = _process_completed(trial)
                    if target_hit:
                        stopped_reason = "target_violation_reached"
                        break
                    if stop_flag["stopped"]:
                        stopped_reason = "interrupted_sigint"
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        stopped_reason = "max_wall_time_reached"
                        break
    finally:
        if old_handler is not None:
            try:
                signal.signal(signal.SIGINT, old_handler)
            except (ValueError, RuntimeError):
                pass

    total_elapsed = prev_elapsed + (time.monotonic() - session_start)
    final_state: dict[str, Any] = {
        "run_name": run_cfg.run_name,
        "run_mode": run_cfg.run_mode,
        "config_hash": run_cfg.config_hash(),
        "root_seed": int(run_cfg.search.seed),
        "completed_trial_ids": sorted(completed_ids),
        "best_trial_id": best_trial_id,
        "best_repaired_violation": best_rep_viol,
        "best_raw_violation": best_raw_viol,
        "cumulative_elapsed_sec": total_elapsed,
        "stopped_reason": stopped_reason,
    }
    ckpt.save_state(final_state, save_periodic=False)

    summary = CampaignSummary(
        run_name=run_cfg.run_name,
        run_mode=run_cfg.run_mode,
        inequality_name=run_cfg.inequality.name,
        solver_name=used_solver_name,
        matrix_field=run_cfg.system.matrix_field,
        ppt_constraint=run_cfg.system.ppt_constraint,
        dim_a=run_cfg.system.dim_a,
        dim_b=run_cfg.system.dim_b,
        root_seed=int(run_cfg.search.seed),
        total_trials_planned=max_trials,
        completed_trials=len(completed_ids),
        best_trial_id=best_trial_id,
        best_repaired_violation=best_rep_viol,
        best_raw_violation=best_raw_viol,
        classical_bound_verified=classical_verified,
        total_elapsed_sec=total_elapsed,
        stopped_reason=stopped_reason,
        warnings=list(dict.fromkeys(campaign_warnings)),
    )
    write_run_summary(run_dir, summary)
    return summary
