"""Tests for Phase 2 setup: d=4 inequality, white-noise Dinkelbach, and Colab notebook."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from quantum_bell_explorer.checkpoint import save_solution_npz
from quantum_bell_explorer.config import load_inequality_config, load_run_config
from quantum_bell_explorer.noise import (
    compute_white_noise_metrics,
    optimize_white_noise_dinkelbach,
)
from quantum_bell_explorer.references.phase1_adapter import get_reference_measurements
from quantum_bell_explorer.sdp_core import solve_state_sdp
from quantum_bell_explorer.validator import verify_classical_bound


def test_pv_d4_ppt_classical_bound_and_phase2_configs() -> None:
    """Verify pv_d4_ppt.yaml classical bound is 0.0 over all 128 strategies and configs load."""
    ineq = load_inequality_config("configs/inequalities/pv_d4_ppt.yaml")
    assert ineq.alice_outcomes == [2, 2, 2, 2]
    assert ineq.bob_outcomes == [4, 2]
    assert ineq.known_ppt_max_violation is None
    assert len(ineq.terms) == 11
    assert np.isclose(verify_classical_bound(ineq), 0.0, atol=1e-12)

    d4_cfg = load_run_config("configs/runs/phase2_d4_colab.yaml")
    assert d4_cfg.system.dim_a == 4
    assert d4_cfg.system.dim_b == 4
    assert d4_cfg.system.ppt_constraint is True
    assert d4_cfg.system.matrix_field == "real"
    assert d4_cfg.search.n_jobs == 2
    assert d4_cfg.search.max_wall_time_sec == 14400.0

    noise_cfg = load_run_config("configs/runs/phase2_noise_colab.yaml")
    assert noise_cfg.run_mode == "noise_analysis"
    assert noise_cfg.system.matrix_field == "complex"
    assert noise_cfg.noise.optimize is True
    assert noise_cfg.noise.max_outer_iters == 10


def test_white_noise_baseline_phase1_and_none_cases() -> None:
    """Verify Phase 1 S_white == -2/3, baseline v_c, and None return when S_repaired <= L or S_white >= L."""
    cfg = load_run_config("configs/runs/phase1_verify_local.yaml")
    ineq = cfg.inequality
    # Use known reference angle vector directly (avoids Nelder-Mead runtime)
    A_ref, B_ref = get_reference_measurements([2.4173227, 2.57746615, 0.61547993])
    rho_ref, _, _, _ = solve_state_sdp(
        ineq=ineq,
        A_povms=A_ref,
        B_povms=B_ref,
        dim_a=3,
        dim_b=3,
        ppt_constraint=True,
        matrix_field="complex",
        solver_cfg=cfg.solver,
    )

    val, s_white, v_c, p_noise = compute_white_noise_metrics(
        ineq=ineq,
        rho=rho_ref,
        A_povms=A_ref,
        B_povms=B_ref,
        dim_a=3,
        dim_b=3,
        ppt_constraint=True,
    )
    assert np.isclose(s_white, -2.0 / 3.0, atol=1e-12)
    assert val.repaired_violation >= 2.65e-4
    assert v_c is not None and p_noise is not None
    assert 0.999 < v_c < 1.0
    assert p_noise > 3.9e-4
    assert np.isclose(v_c + p_noise, 1.0, atol=1e-15)

    # Case 1: S_repaired <= L (maximally mixed state gives -2/3 <= 0) -> None
    rho_mix = np.eye(9, dtype=np.complex128) / 9.0
    _, _, vc_mix, pn_mix = compute_white_noise_metrics(
        ineq=ineq, rho=rho_mix, A_povms=A_ref, B_povms=B_ref, dim_a=3, dim_b=3, ppt_constraint=True
    )
    assert vc_mix is None and pn_mix is None

    # Case 2: S_white >= L (shift constant_offset so classical_bound=0.0 <= S_white) -> None
    # Construct simple inequality: p(00|00) + offset <= 0.5 where white noise gives 1/4 + offset >= L
    ineq_white_ge = replace(
        ineq,
        classical_bound=0.0,
        constant_offset=0.7,  # wait: verify_classical_bound checks exhaustive bound!
    )
    # Use a valid inequality where white noise hits classical_bound: constant_offset=-1/4? No, if S_white >= L
    # then every white noise mixture achieves >= L, e.g. constant_offset=0, terms=[] -> L=0, S_white=0 >= L
    ineq_zero = replace(ineq, classical_bound=0.0, constant_offset=0.0, terms=[])
    _, sw_zero, vc_zero, pn_zero = compute_white_noise_metrics(
        ineq=ineq_zero, rho=rho_ref, A_povms=A_ref, B_povms=B_ref, dim_a=3, dim_b=3, ppt_constraint=True
    )
    assert np.isclose(sw_zero, 0.0, atol=1e-12)
    assert vc_zero is None and pn_zero is None


def test_dinkelbach_white_noise_optimization_and_cli(tmp_path: Path) -> None:
    """Verify Dinkelbach step improves v_c monotonically on suboptimal CHSH and CLI noise works."""
    base = load_run_config("configs/runs/phase0_local.yaml")
    cfg = replace(
        base,
        run_mode="noise_analysis",
        system=replace(base.system, dim_a=2, dim_b=2, ppt_constraint=False, matrix_field="complex"),
        seesaw=replace(base.seesaw, tol_improve=1e-9, monotonicity_tol=1e-7),
    )

    # Suboptimal CHSH measurements (Alice Z, X; Bob rotated by pi/4 - offset) -> S < 2*sqrt(2), S > 2
    Z0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    Z1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    X0 = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
    X1 = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128)
    A_sub = [[Z0, Z1], [X0, X1]]

    def _proj_z_rot(theta: float) -> list[np.ndarray]:
        op = np.array([[np.cos(theta), np.sin(theta)], [np.sin(theta), -np.cos(theta)]], dtype=np.complex128)
        eye = np.eye(2, dtype=np.complex128)
        return [0.5 * (eye + op), 0.5 * (eye - op)]

    # Optimal Bob angles are pi/8 and -pi/8; shift by +0.35 rad so initial violation is smaller
    B_sub = [_proj_z_rot(np.pi / 8.0 + 0.35), _proj_z_rot(-np.pi / 8.0 + 0.35)]
    rho_sub, _, _, _ = solve_state_sdp(
        ineq=cfg.inequality,
        A_povms=A_sub,
        B_povms=B_sub,
        dim_a=2,
        dim_b=2,
        ppt_constraint=False,
        matrix_field="complex",
        solver_cfg=cfg.solver,
    )

    res = optimize_white_noise_dinkelbach(
        run_cfg=cfg,
        rho_init=rho_sub,
        A_init=A_sub,
        B_init=B_sub,
        max_outer_iters=4,
        inner_max_iters=20,
    )
    assert res.baseline_v_c is not None and res.final_v_c is not None
    assert res.final_v_c < res.baseline_v_c
    assert abs(res.final_v_c - (1.0 / np.sqrt(2.0))) < 1e-4
    assert len(res.outer_history) >= 1
    # Monotonic non-increasing accepted_v_c
    accepted_seq = [res.baseline_v_c] + [step.accepted_v_c for step in res.outer_history]
    for prev_v, next_v in zip(accepted_seq, accepted_seq[1:]):
        assert next_v <= prev_v + 1e-15

    # Test CLI noise command on saved checkpoint
    ckpt_npz = tmp_path / "chsh_sub.npz"
    save_solution_npz(
        target=ckpt_npz,
        rho_raw=rho_sub,
        rho_repaired=rho_sub,
        A_raw=A_sub,
        B_raw=B_sub,
        A_repaired=A_sub,
        B_repaired=B_sub,
        alice_outcomes=[2, 2],
        bob_outcomes=[2, 2],
    )
    out_json = tmp_path / "noise_cli_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "quantum_bell_explorer.cli",
            "noise",
            "--config",
            "configs/runs/phase0_local.yaml",
            "--checkpoint",
            str(ckpt_npz),
            "--output-json",
            str(out_json),
            "--blas-threads",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["run_mode"] == "noise_analysis"
    assert parsed["optimized"] is False
    assert np.isclose(parsed["baseline"]["v_c"], res.baseline_v_c, atol=1e-7)
    assert out_json.exists()


def test_colab_notebook_json_and_ast_syntax() -> None:
    """Validate notebooks/colab_runner.ipynb JSON schema, required commands, and AST syntax."""
    nb_path = Path("notebooks/colab_runner.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 4

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4

    joined_sources: list[str] = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        joined_sources.append(src)
        filtered = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        ast.parse(filtered, filename=f"colab_runner_cell_{idx}.py")

    full_text = "\n".join(joined_sources)
    for required in (
        "MOSEKLM_LICENSE_FILE",
        "git",
        "pytest",
        "compare-solvers",
        "search",
        "resume",
        "noise",
    ):
        assert required in full_text
