"""Tests for PPT homotopy relaxation, 2-outcome analytic POVMs, and schedule validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantum_bell_explorer.checkpoint import load_run_config_from_snapshot
from quantum_bell_explorer.config import (
    HomotopyStage,
    SolverConfig,
    load_inequality_config,
    load_run_config,
    validate_homotopy_schedule,
)
from quantum_bell_explorer.inequalities import evaluate_bell_score
from quantum_bell_explorer.sdp_core import (
    get_sdp_stats,
    partial_transpose_np,
    reset_sdp_stats,
    solve_alice_sdp,
    solve_bob_sdp,
    solve_state_sdp,
)
from quantum_bell_explorer.seesaw import run_campaign, run_single_trial
from quantum_bell_explorer.types import BellInequality, BellTerm, MatrixField


def test_relaxed_ppt_state_sdp_eps_behavior() -> None:
    """Verify ppt_eps relaxes PT constraint continuously and ppt_eps=0.0 matches exact PPT."""
    chsh = load_inequality_config("configs/inequalities/chsh_2x2.yaml")
    solver_cfg = SolverConfig(name="CLARABEL")

    # Optimal real CHSH measurements (Z, X vs (Z+/-X)/sqrt(2), angle pi/4)
    eye2 = np.eye(2, dtype=np.float64)
    Z0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    Z1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    X0 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    X1 = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    th = np.pi / 4.0
    B0_p = np.array([[np.cos(th), np.sin(th)], [np.sin(th), -np.cos(th)]], dtype=np.float64)
    B1_p = np.array([[np.cos(th), -np.sin(th)], [-np.sin(th), -np.cos(th)]], dtype=np.float64)
    A_real = [[Z0, Z1], [X0, X1]]
    B_real = [[0.5 * (eye2 + B0_p), 0.5 * (eye2 - B0_p)], [0.5 * (eye2 + B1_p), 0.5 * (eye2 - B1_p)]]

    # Also construct complex XY-plane optimal CHSH measurements
    Y0 = 0.5 * np.array([[1.0, -1.0j], [1.0j, 1.0]], dtype=np.complex128)
    Y1 = 0.5 * np.array([[1.0, 1.0j], [-1.0j, 1.0]], dtype=np.complex128)
    A_comp = [[X0.astype(np.complex128), X1.astype(np.complex128)], [Y0, Y1]]
    s2 = np.sqrt(2.0)
    Bc0 = np.array([[0.0, (1.0 - 1.0j) / s2], [(1.0 + 1.0j) / s2, 0.0]], dtype=np.complex128)
    Bc1 = np.array([[0.0, (1.0 + 1.0j) / s2], [(1.0 - 1.0j) / s2, 0.0]], dtype=np.complex128)
    eye2c = np.eye(2, dtype=np.complex128)
    B_comp = [[0.5 * (eye2c + Bc0), 0.5 * (eye2c - Bc0)], [0.5 * (eye2c + Bc1), 0.5 * (eye2c - Bc1)]]

    cases: tuple[tuple[MatrixField, list[list[np.ndarray]], list[list[np.ndarray]]], ...] = (
        ("real", A_real, B_real),
        ("complex", A_comp, B_comp),
    )
    for mf, A_m, B_m in cases:
        rho_0, _, _, _ = solve_state_sdp(chsh, A_m, B_m, 2, 2, True, mf, solver_cfg, ppt_eps=0.0)
        s_0 = evaluate_bell_score(chsh, rho_0, A_m, B_m)
        pt_0 = float(np.linalg.eigvalsh(partial_transpose_np(rho_0, 2, 2)).min())
        assert s_0 <= 2.0 + 1e-6
        assert pt_0 >= -1e-7

        rho_01, _, _, _ = solve_state_sdp(chsh, A_m, B_m, 2, 2, True, mf, solver_cfg, ppt_eps=0.1)
        s_01 = evaluate_bell_score(chsh, rho_01, A_m, B_m)
        pt_01 = float(np.linalg.eigvalsh(partial_transpose_np(rho_01, 2, 2)).min())
        assert s_01 > s_0 + 0.2
        assert -0.1 - 1e-7 <= pt_01 <= -0.09

        # Maximally entangled 2x2 state has PT min eigenvalue -0.5, so ppt_eps=0.5 allows 2*sqrt(2)
        rho_05, _, _, _ = solve_state_sdp(chsh, A_m, B_m, 2, 2, True, mf, solver_cfg, ppt_eps=0.5)
        s_05 = evaluate_bell_score(chsh, rho_05, A_m, B_m)
        assert abs(s_05 - 2.0 * np.sqrt(2.0)) < 1e-5


def test_two_outcome_analytic_matches_sdp() -> None:
    """Verify 2-outcome eigendecomposition solution matches POVM SDP within atol=1e-9."""
    rng = np.random.default_rng(4242)
    solver_cfg = SolverConfig(
        name="CLARABEL",
        options={"tol_gap_abs": 1e-11, "tol_gap_rel": 1e-11, "tol_feas": 1e-11, "max_iter": 500},
    )

    fields: tuple[MatrixField, ...] = ("complex", "real")
    for mf in fields:
        for dim in (2, 3, 4):
            ineq = BellInequality(
                name=f"two_out_{mf}_d{dim}",
                description="test",
                alice_outcomes=[2, 2],
                bob_outcomes=[2],
                classical_bound=0.0,
                terms=[
                    BellTerm(1.3, 0, 0, 0, 0),
                    BellTerm(-0.9, 1, 0, 0, 0),
                    BellTerm(0.7, 0, 1, 1, 0),
                    BellTerm(1.1, 1, 1, 1, 0),
                ],
            )
            # Random valid density matrix
            if mf == "complex":
                g = rng.normal(size=(dim * dim, dim * dim)) + 1j * rng.normal(size=(dim * dim, dim * dim))
                eye_d = np.eye(dim, dtype=np.complex128)
            else:
                g = rng.normal(size=(dim * dim, dim * dim))
                eye_d = np.eye(dim, dtype=np.float64)
            rho = g @ g.conj().T
            rho = 0.5 * (rho + rho.conj().T) / float(np.real(np.trace(rho)))

            # Random valid Bob 2-outcome POVM
            u = rng.normal(size=(dim, dim)) + (1j * rng.normal(size=(dim, dim)) if mf == "complex" else 0.0)
            q, _ = np.linalg.qr(u)
            b0 = np.outer(q[:, 0], q[:, 0].conj())
            b0 = 0.5 * (b0 + b0.conj().T)
            b1 = 0.5 * ((eye_d - b0) + (eye_d - b0).conj().T)
            B_povms = [[b0, b1]]

            reset_sdp_stats()
            A_ana, _, _, _ = solve_alice_sdp(
                ineq, rho, B_povms, dim, dim, mf, solver_cfg, use_analytic_2outcome=True
            )
            stats_ana = get_sdp_stats()
            assert stats_ana["analytic_2out_solves"] == 2
            assert stats_ana["povm_solves"] == 0

            reset_sdp_stats()
            A_sdp, _, _, _ = solve_alice_sdp(
                ineq, rho, B_povms, dim, dim, mf, solver_cfg, use_analytic_2outcome=False
            )
            stats_sdp = get_sdp_stats()
            assert stats_sdp["povm_solves"] == 2

            s_ana = evaluate_bell_score(ineq, rho, A_ana, B_povms)
            s_sdp = evaluate_bell_score(ineq, rho, A_sdp, B_povms)
            assert abs(s_ana - s_sdp) <= 1e-9

            for setting in A_ana:
                assert np.allclose(setting[0] + setting[1], eye_d, atol=1e-12)
                for elem in setting:
                    assert float(np.linalg.eigvalsh(elem).min()) >= -1e-12


def test_homotopy_schedule_validation() -> None:
    """Verify homotopy schedule validation and phase2/phase1 config loading."""
    d4_cfg = load_run_config("configs/runs/phase2_d4_colab.yaml")
    assert len(d4_cfg.seesaw.homotopy_schedule) == 9
    assert d4_cfg.seesaw.homotopy_schedule[0].eps == 0.15
    assert d4_cfg.seesaw.homotopy_schedule[-1].eps == 0.0
    assert d4_cfg.seesaw.homotopy_schedule[-1].max_iters == 200

    d3_hom_cfg = load_run_config("configs/runs/phase1_blind_homotopy_colab.yaml")
    assert d3_hom_cfg.inequality.name == "pv_d3_ppt"
    assert d3_hom_cfg.system.matrix_field == "real"
    assert d3_hom_cfg.solver.name == "MOSEK"
    assert d3_hom_cfg.search.max_trials == 50
    assert len(d3_hom_cfg.seesaw.homotopy_schedule) == 9
    assert d3_hom_cfg.seesaw.homotopy_schedule[-1].eps == 0.0

    # Must reject non-zero final eps
    with pytest.raises(ValueError, match="eps == 0.0"):
        validate_homotopy_schedule(
            [HomotopyStage(eps=0.1, max_iters=5), HomotopyStage(eps=0.01, max_iters=5)],
            ppt_constraint=True,
        )

    # Must reject increasing eps
    with pytest.raises(ValueError, match="monotonically non-increasing"):
        validate_homotopy_schedule(
            [
                HomotopyStage(eps=0.01, max_iters=5),
                HomotopyStage(eps=0.02, max_iters=5),
                HomotopyStage(eps=0.0, max_iters=5),
            ],
            ppt_constraint=True,
        )

    # Must reject negative eps
    with pytest.raises(ValueError, match="must be >= 0.0"):
        validate_homotopy_schedule(
            [HomotopyStage(eps=-0.01, max_iters=5), HomotopyStage(eps=0.0, max_iters=5)],
            ppt_constraint=True,
        )

    # Must reject non-empty schedule when ppt_constraint=False
    with pytest.raises(ValueError, match="ppt_constraint=True"):
        validate_homotopy_schedule(
            [HomotopyStage(eps=0.1, max_iters=5), HomotopyStage(eps=0.0, max_iters=5)],
            ppt_constraint=False,
        )


def test_homotopy_monotonicity_stage_reset_vs_intrastage_drop() -> None:
    """Verify stage tightening does not trigger false warning while intra-stage drop does."""
    base = load_run_config("configs/runs/phase0_local.yaml")
    cfg = replace(
        base,
        run_mode="blind_search",
        system=replace(base.system, dim_a=2, dim_b=2, ppt_constraint=True, matrix_field="complex"),
        seesaw=replace(
            base.seesaw,
            init_strategy="random_projective",
            monotonicity_tol=1e-7,
            homotopy_schedule=[
                HomotopyStage(eps=0.3, max_iters=3, patience_iters=3),
                HomotopyStage(eps=0.0, max_iters=3, patience_iters=3),
            ],
        ),
    )

    trial = run_single_trial(cfg, trial_id=0, trial_seed=123)
    assert len(trial.homotopy_stages) == 2
    assert trial.homotopy_stages[0].eps == 0.3
    assert trial.homotopy_stages[1].eps == 0.0
    # Stage 0 (eps=0.3) exceeds 2.0 and tightening to eps=0.0 drops score back <= 2.0
    transitions = [s for s in trial.substeps if s.step_type.startswith("stage_transition")]
    assert len(transitions) == 1
    assert transitions[0].delta < -0.1
    assert transitions[0].monotonicity_ok is True
    assert trial.monotonicity_violations_count == 0
    assert "MONOTONICITY_WARNING" not in trial.extra_warnings

    # Now inject an artificial -2e-7 drop inside stage 1 (same eps=0.0)
    calls = {"state": 0}

    def _drop_in_stage1(ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg, ppt_eps=0.0):
        calls["state"] += 1
        rho_opt, st, used, warns = solve_state_sdp(
            ineq, A_povms, B_povms, dim_a, dim_b, ppt_constraint, matrix_field, solver_cfg, ppt_eps=ppt_eps
        )
        # Drop on a later state step inside stage 1
        if calls["state"] == 6:
            s_opt = evaluate_bell_score(ineq, rho_opt, A_povms, B_povms)
            rho_mix = np.eye(dim_a * dim_b, dtype=rho_opt.dtype) / float(dim_a * dim_b)
            s_mix = evaluate_bell_score(ineq, rho_mix, A_povms, B_povms)
            if s_opt > s_mix + 1e-3:
                eps_blend = 2e-7 / (s_opt - s_mix)
                rho_opt = (1.0 - eps_blend) * rho_opt + eps_blend * rho_mix
        return rho_opt, st, used, warns

    trial_warn = run_single_trial(
        cfg,
        trial_id=0,
        trial_seed=123,
        solve_state_fn=_drop_in_stage1,
        solve_alice_fn=solve_alice_sdp,
        solve_bob_fn=solve_bob_sdp,
    )
    assert trial_warn.monotonicity_violations_count >= 1
    assert trial_warn.max_score_drop < -1e-7
    assert "MONOTONICITY_WARNING" in trial_warn.extra_warnings


def test_homotopy_d3_clarabel_smoke_and_resume(tmp_path: Path) -> None:
    """Smoke test d=3 homotopy search with CLARABEL, PSD/PPT validation, and resume."""
    base = load_run_config("configs/runs/phase1_blind_local.yaml")
    smoke_schedule = [
        HomotopyStage(eps=0.05, max_iters=3, patience_iters=3),
        HomotopyStage(eps=0.01, max_iters=3, patience_iters=3),
        HomotopyStage(eps=0.0, max_iters=5, patience_iters=5),
    ]
    cfg_full = replace(
        base,
        run_name="homotopy_d3_smoke",
        system=replace(base.system, matrix_field="real"),
        seesaw=replace(base.seesaw, homotopy_schedule=smoke_schedule),
        search=replace(base.search, seed=777, max_trials=2, n_jobs=1, blas_threads=1),
        checkpoint=replace(base.checkpoint, save_every_trials=1),
    )

    dir_full = tmp_path / "full"
    sum_full = run_campaign(cfg_full, output_dir=dir_full, resume=False)
    assert sum_full.run_mode == "blind_search"
    assert sum_full.completed_trials == 2

    best_json = json.loads((dir_full / "checkpoints" / "best_solution.json").read_text(encoding="utf-8"))
    assert best_json["run_mode"] == "blind_search"
    assert len(best_json["homotopy_stages"]) == 3
    assert best_json["homotopy_stages"][-1]["eps"] == 0.0
    assert best_json["eigenvalues"]["lambda_min_rho_repaired"] >= 0.0
    assert best_json["eigenvalues"]["lambda_min_rho_pt_repaired"] >= 0.0
    assert best_json["monotonicity"]["monotonicity_violations_count"] == 0

    # Resume test: run trial 0 first, reload snapshot, then resume up to 2 trials
    dir_res = tmp_path / "resumed"
    cfg_p1 = replace(cfg_full, search=replace(cfg_full.search, max_trials=1))
    run_campaign(cfg_p1, output_dir=dir_res, resume=False)
    snap = load_run_config_from_snapshot(dir_res / "config_snapshot.yaml")
    assert len(snap.seesaw.homotopy_schedule) == 3
    assert snap.seesaw.homotopy_schedule[-1].eps == 0.0

    cfg_p2 = replace(snap, search=replace(snap.search, max_trials=2))
    sum_res = run_campaign(cfg_p2, output_dir=dir_res, resume=True)
    assert sum_res.completed_trials == 2
    assert np.isclose(
        sum_res.best_repaired_violation or 0.0,
        sum_full.best_repaired_violation or 0.0,
        atol=1e-12,
    )
