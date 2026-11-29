"""Command-line interface for quantum-bell-explorer."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

from quantum_bell_explorer.checkpoint import (
    atomic_write_json,
    load_run_config_from_snapshot,
    load_solution_npz,
    save_solution_npz,
)
from quantum_bell_explorer.config import (
    SolverConfig,
    configure_thread_limits,
    load_run_config,
)
from quantum_bell_explorer.noise import (
    evaluate_white_noise_baseline,
    optimize_white_noise_dinkelbach,
)
from quantum_bell_explorer.references.phase1_adapter import run_reference_search
from quantum_bell_explorer.seesaw import run_campaign
from quantum_bell_explorer.solvers import compare_solvers_on_instance


def _apply_common_overrides(run_cfg, args: argparse.Namespace):
    search = run_cfg.search
    solver = run_cfg.solver
    if getattr(args, "n_jobs", None) is not None:
        search = replace(search, n_jobs=int(args.n_jobs))
    if getattr(args, "blas_threads", None) is not None:
        search = replace(search, blas_threads=int(args.blas_threads))
    if getattr(args, "max_trials", None) is not None:
        search = replace(search, max_trials=int(args.max_trials))
    if getattr(args, "max_wall_time", None) is not None:
        search = replace(search, max_wall_time_sec=float(args.max_wall_time))
    if getattr(args, "seed", None) is not None:
        search = replace(search, seed=int(args.seed))
    if getattr(args, "solver", None) is not None:
        solver = replace(solver, name=args.solver)
    return replace(run_cfg, search=search, solver=solver)


def _cmd_verify(args: argparse.Namespace) -> int:
    run_cfg = load_run_config(args.config)
    run_cfg = _apply_common_overrides(run_cfg, args)

    if args.mode is not None:
        init_strat = "reference_exact" if args.mode == "verify_ref" else "reference_perturbed"
        run_cfg = replace(
            run_cfg,
            run_mode=args.mode,
            seesaw=replace(run_cfg.seesaw, init_strategy=init_strat),
        )

    configure_thread_limits(run_cfg.search.blas_threads)
    ref_sol = run_reference_search(seed=int(args.ref_seed), verbose=False)
    ref_meas = (ref_sol["A_povms"], ref_sol["B_povms"])

    summary = run_campaign(
        run_cfg=run_cfg,
        output_dir=args.output_dir,
        resume=False,
        ref_measurements=ref_meas,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    run_cfg = load_run_config(args.config)
    run_cfg = _apply_common_overrides(run_cfg, args)
    configure_thread_limits(run_cfg.search.blas_threads)
    summary = run_campaign(
        run_cfg=run_cfg,
        output_dir=args.output_dir,
        resume=False,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    snapshot = ckpt_dir / "config_snapshot.yaml"
    if not snapshot.exists():
        raise FileNotFoundError(f"Cannot resume: missing {snapshot}")
    run_cfg = load_run_config_from_snapshot(snapshot)
    run_cfg = _apply_common_overrides(run_cfg, args)
    configure_thread_limits(run_cfg.search.blas_threads)
    summary = run_campaign(
        run_cfg=run_cfg,
        output_dir=ckpt_dir,
        resume=True,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_compare_solvers(args: argparse.Namespace) -> int:
    run_cfg = load_run_config(args.config)
    configure_thread_limits(run_cfg.search.blas_threads)
    data = load_solution_npz(args.checkpoint)
    A_povms = data["A_repaired"]
    B_povms = data["B_repaired"]

    solver_cfgs = [
        SolverConfig(name=s, allow_fallback=False, options=dict(run_cfg.solver.options))
        for s in args.solvers
    ]
    report = compare_solvers_on_instance(
        ineq=run_cfg.inequality,
        A_povms=A_povms,
        B_povms=B_povms,
        dim_a=run_cfg.system.dim_a,
        dim_b=run_cfg.system.dim_b,
        ppt_constraint=run_cfg.system.ppt_constraint,
        matrix_field=run_cfg.system.matrix_field,
        solver_configs=solver_cfgs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_noise(args: argparse.Namespace) -> int:
    run_cfg = load_run_config(args.config)
    run_cfg = _apply_common_overrides(run_cfg, args)
    configure_thread_limits(run_cfg.search.blas_threads)

    data = load_solution_npz(args.checkpoint)
    rho_in = data["rho_repaired"]
    A_in = data["A_repaired"]
    B_in = data["B_repaired"]

    do_opt = bool(args.optimize) or bool(run_cfg.noise.optimize)
    if do_opt:
        result = optimize_white_noise_dinkelbach(
            run_cfg=run_cfg,
            rho_init=rho_in,
            A_init=A_in,
            B_init=B_in,
            max_outer_iters=args.max_outer_iters,
            inner_max_iters=args.inner_max_iters,
        )
    else:
        result = evaluate_white_noise_baseline(
            run_cfg=run_cfg,
            rho=rho_in,
            A_povms=A_in,
            B_povms=B_in,
        )

    payload = result.to_dict()
    if args.output_json is not None:
        atomic_write_json(Path(args.output_json), payload)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / "noise_summary.json", payload)
        if result.rho_repaired is not None and result.A_repaired is not None and result.B_repaired is not None:
            save_solution_npz(
                target=out_dir / "best_noise_solution.npz",
                rho_raw=result.rho_repaired,
                rho_repaired=result.rho_repaired,
                A_raw=result.A_repaired,
                B_raw=result.B_repaired,
                A_repaired=result.A_repaired,
                B_repaired=result.B_repaired,
                alice_outcomes=run_cfg.inequality.alice_outcomes,
                bob_outcomes=run_cfg.inequality.bob_outcomes,
            )

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum-bell-explorer",
        description="Seesaw SDP explorer and validator for PPT Bell nonlocality",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--n-jobs", type=int, default=None)
        p.add_argument("--blas-threads", type=int, default=None)
        p.add_argument("--max-trials", type=int, default=None)
        p.add_argument("--max-wall-time", type=float, default=None)
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--solver", choices=["CLARABEL", "MOSEK"], default=None)

    p_verify = sub.add_parser("verify", help="Run reference verification (verify_ref or verify_perturbed)")
    p_verify.add_argument("--config", required=True)
    p_verify.add_argument("--output-dir", default=None)
    p_verify.add_argument("--mode", choices=["verify_ref", "verify_perturbed"], default=None)
    p_verify.add_argument("--ref-seed", type=int, default=0)
    _add_common_flags(p_verify)
    p_verify.set_defaults(func=_cmd_verify)

    p_search = sub.add_parser("search", help="Run blind multi-start seesaw search")
    p_search.add_argument("--config", required=True)
    p_search.add_argument("--output-dir", default=None)
    _add_common_flags(p_search)
    p_search.set_defaults(func=_cmd_search)

    p_resume = sub.add_parser("resume", help="Resume an interrupted run from checkpoint directory")
    p_resume.add_argument("--checkpoint-dir", required=True)
    _add_common_flags(p_resume)
    p_resume.set_defaults(func=_cmd_resume)

    p_cmp = sub.add_parser("compare-solvers", help="Compare CLARABEL and MOSEK on a saved checkpoint")
    p_cmp.add_argument("--config", required=True)
    p_cmp.add_argument("--checkpoint", required=True)
    p_cmp.add_argument("--solvers", nargs="+", choices=["CLARABEL", "MOSEK"], default=["CLARABEL", "MOSEK"])
    p_cmp.set_defaults(func=_cmd_compare_solvers)

    p_noise = sub.add_parser("noise", help="Evaluate baseline white-noise v_c or run Dinkelbach optimization")
    p_noise.add_argument("--config", required=True)
    p_noise.add_argument("--checkpoint", required=True)
    p_noise.add_argument("--optimize", action="store_true", help="Run modified Dinkelbach v_c minimization")
    p_noise.add_argument("--max-outer-iters", type=int, default=None)
    p_noise.add_argument("--inner-max-iters", type=int, default=None)
    p_noise.add_argument("--output-json", default=None)
    p_noise.add_argument("--output-dir", default=None)
    _add_common_flags(p_noise)
    p_noise.set_defaults(func=_cmd_noise)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
