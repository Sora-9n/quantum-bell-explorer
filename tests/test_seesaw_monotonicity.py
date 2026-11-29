"""Tests for seesaw monotonicity monitoring (-1e-7 boundary) and deterministic resume."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from quantum_bell_explorer.checkpoint import load_run_config_from_snapshot, load_solution_npz
from quantum_bell_explorer.config import load_run_config
from quantum_bell_explorer.inequalities import evaluate_bell_score
from quantum_bell_explorer.sdp_core import (
    solve_alice_sdp,
    solve_bob_sdp,
    solve_state_sdp,
)
from quantum_bell_explorer.seesaw import run_campaign, run_single_trial


def test_monotonicity_threshold_boundary_with_nonzero_offset() -> None:
    """Verify -1e-7 threshold behavior using controlled solver wrappers and non-zero offset."""
    base_cfg = load_run_config("configs/runs/phase0_local.yaml")
    from quantum_bell_explorer.config import load_inequality_config

    asym = load_inequality_config("configs/inequalities/asymmetric_smoke.yaml")
    cfg = replace(
        base_cfg,
        inequality=asym,
        system=replace(base_cfg.system, dim_a=2, dim_b=2, ppt_constraint=True),
        seesaw=replace(base_cfg.seesaw, max_iters=2, patience_iters=5, monotonicity_tol=1e-7),
    )

    # Normal run with non-zero constant_offset (-0.5)
    normal = run_single_trial(cfg, trial_id=0, trial_seed=101)
    assert normal.monotonicity_violations_count == 0
    assert "MONOTONICITY_WARNING" not in normal.extra_warnings

    # Wrapper that drops score slightly on iteration 1 Alice step by blending toward maximally mixed
    def _make_drop_alice(target_drop: float):
        def _mock_alice(ineq, rho, B_povms, dim_a, dim_b, matrix_field, solver_cfg):
            A_opt, sts, used, warns = solve_alice_sdp(
                ineq, rho, B_povms, dim_a, dim_b, matrix_field, solver_cfg
            )
            return A_opt, sts, used, warns

        def _mock_state_drop_on_second(ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg):
            rho_opt, st, used, warns = solve_state_sdp(
                ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg
            )
            # Only perturb on iter > 0: check via score relative to maximally mixed
            s_opt = evaluate_bell_score(ineq, rho_opt, A_povms, B_povms)
            rho_mix = np.eye(dim_a * dim_b, dtype=rho_opt.dtype) / float(dim_a * dim_b)
            s_mix = evaluate_bell_score(ineq, rho_mix, A_povms, B_povms)
            if s_opt > s_mix + 1e-4:
                # Blend tiny amount so score decreases by exact target_drop relative to optimal
                eps = target_drop / (s_opt - s_mix)
                eps = float(min(0.5, max(0.0, eps)))
                rho_mod = (1.0 - eps) * rho_opt + eps * rho_mix
                return rho_mod, st, used, warns
            return rho_opt, st, used, warns

        return _mock_alice, _mock_state_drop_on_second

    # First test a deterministic drop via bob step where previous score was already high
    # Simpler: use initial fixed state & on iter=1 alice step return uniform POVM slightly worse by exact amount
    call_counter = {"bob": 0}

    def _bob_drop(drop_amount: float):
        call_counter["bob"] = 0

        def _fn(ineq, rho, A_povms, dim_a, dim_b, matrix_field, solver_cfg):
            call_counter["bob"] += 1
            B_opt, sts, used, warns = solve_bob_sdp(
                ineq, rho, A_povms, dim_a, dim_b, matrix_field, solver_cfg
            )
            # Wait: B_opt maximizes score over B. To drop from s_prev by exact drop_amount,
            # solve_alice_fn on iter 1 already raised score to s_a; if s_opt_b == s_a, mixing
            # slightly toward identity drops score relative to s_a.
            # Actually let's guarantee s_prev == s_b_opt by making iter=1 alice a no-op? Better:
            # return previous B_povms? We don't receive B_povms here. Instead, test on state step:
            return B_opt, sts, used, warns

        return _fn

    # Test on state step after iter 1: first run a normal step to get converged (rho, A, B)
    # Then start from (A, B) that are near-optimal so Alice+Bob give ~0 gain and state step drops by exact amount!
    converged_trial = run_single_trial(
        replace(cfg, seesaw=replace(cfg.seesaw, max_iters=15, patience_iters=15)),
        trial_id=0,
        trial_seed=202,
    )
    A_conv = converged_trial.A_raw
    B_conv = converged_trial.B_raw
    assert A_conv is not None and B_conv is not None

    def _run_with_state_drop(drop_amount: float):
        calls = {"state": 0}

        def _state_fn(ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg):
            calls["state"] += 1
            rho_opt, st, used, warns = solve_state_sdp(
                ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg
            )
            if calls["state"] == 2:
                # Force score drop relative to previous substep
                s_opt = evaluate_bell_score(ineq, rho_opt, A_povms, B_povms)
                rho_mix = np.eye(dim_a * dim_b, dtype=rho_opt.dtype) / float(dim_a * dim_b)
                s_mix = evaluate_bell_score(ineq, rho_mix, A_povms, B_povms)
                if s_opt > s_mix + 1e-3:
                    eps = drop_amount / (s_opt - s_mix)
                    rho_opt = (1.0 - eps) * rho_opt + eps * rho_mix
            return rho_opt, st, used, warns

        cfg_one = replace(
            cfg,
            seesaw=replace(
                cfg.seesaw,
                init_strategy="reference_exact",
                max_iters=1,
                monotonicity_tol=1e-7,
            ),
        )
        return run_single_trial(
            cfg_one,
            trial_id=0,
            trial_seed=202,
            ref_measurements=(A_conv, B_conv),
            solve_state_fn=_state_fn,
            solve_alice_fn=solve_alice_sdp,
            solve_bob_fn=solve_bob_sdp,
        )

    # Drop of 5e-8 is within -1e-7 tolerance -> NO warning
    res_ok = _run_with_state_drop(5e-8)
    assert res_ok.monotonicity_violations_count == 0
    assert "MONOTONICITY_WARNING" not in res_ok.extra_warnings

    # Drop of 2e-7 exceeds -1e-7 tolerance -> MONOTONICITY_WARNING fires
    res_warn = _run_with_state_drop(2e-7)
    assert res_warn.monotonicity_violations_count >= 1
    assert res_warn.max_score_drop < -1e-7
    assert "MONOTONICITY_WARNING" in res_warn.extra_warnings


def test_checkpoint_and_deterministic_resume(tmp_path: Path) -> None:
    """Verify full run and interrupted+resumed run produce identical per-trial results."""
    base_cfg = load_run_config("configs/runs/phase0_local.yaml")
    cfg_full = replace(
        base_cfg,
        run_name="resume_test_full",
        seesaw=replace(base_cfg.seesaw, max_iters=15, patience_iters=5),
        search=replace(base_cfg.search, seed=999, max_trials=4, n_jobs=1),
        checkpoint=replace(base_cfg.checkpoint, save_every_trials=2),
    )
    dir_full = tmp_path / "full"
    sum_full = run_campaign(cfg_full, output_dir=dir_full, resume=False)
    assert sum_full.completed_trials == 4

    # Part 1: run first 2 trials
    dir_res = tmp_path / "resumed"
    cfg_part1 = replace(
        cfg_full,
        run_name="resume_test_part",
        search=replace(cfg_full.search, max_trials=2),
    )
    sum_p1 = run_campaign(cfg_part1, output_dir=dir_res, resume=False)
    assert sum_p1.completed_trials == 2

    # Update config_snapshot to simulate a 4-trial run interrupted after 2 trials, or use
    # resume with same config_hash (config_hash excludes max_trials!)
    snap = load_run_config_from_snapshot(dir_res / "config_snapshot.yaml")
    cfg_part2 = replace(snap, search=replace(snap.search, max_trials=4))
    sum_p2 = run_campaign(cfg_part2, output_dir=dir_res, resume=True)
    assert sum_p2.completed_trials == 4
    assert np.isclose(
        sum_p2.best_repaired_violation or 0.0,
        sum_full.best_repaired_violation or 0.0,
        atol=1e-12,
    )

    # Verify trials.jsonl matches trial-by-trial
    full_lines = [
        json.loads(line)
        for line in (dir_full / "trials.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    res_lines = [
        json.loads(line)
        for line in (dir_res / "trials.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(full_lines) == 4
    assert len(res_lines) == 4
    for a, b in zip(full_lines, res_lines):
        assert a["trial_id"] == b["trial_id"]
        assert a["trial_seed"] == b["trial_seed"]
        assert np.isclose(a["repaired_violation"], b["repaired_violation"], atol=1e-12)

    # Verify NPZ arrays load cleanly
    npz_data = load_solution_npz(dir_res / "checkpoints" / "best_solution.npz")
    assert npz_data["rho_repaired"].shape == (4, 4)
    assert [len(s) for s in npz_data["A_repaired"]] == [2, 2]
