"""Safe loader adapter for project-root phase1_reference.py."""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from quantum_bell_explorer.types import POVMList

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REFERENCE_PATH = PROJECT_ROOT / "phase1_reference.py"


@lru_cache(maxsize=1)
def load_phase1_reference_module() -> ModuleType:
    """Safely load phase1_reference.py by explicit file path using importlib.util."""
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Expected phase1_reference.py at {REFERENCE_PATH}")
    spec = importlib.util.spec_from_file_location("phase1_reference", str(REFERENCE_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {REFERENCE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["phase1_reference"] = module
    spec.loader.exec_module(module)
    return module


def get_reference_measurements(
    t: Any,
    dtype: Any = np.complex128,
) -> tuple[POVMList, POVMList]:
    """Return (A_povms, B_povms) from phase1_reference.get_measurements(t)."""
    mod = load_phase1_reference_module()
    A_raw, B_raw = mod.get_measurements(t)
    A_povms = [[np.asarray(e, dtype=dtype) for e in setting] for setting in A_raw]
    B_povms = [[np.asarray(e, dtype=dtype) for e in setting] for setting in B_raw]
    return A_povms, B_povms


def run_reference_search(
    seed: int = 0,
    verbose: bool = False,
    dtype: Any = np.complex128,
) -> dict[str, Any]:
    """Execute phase1_reference.find_reference_solution() and return typed arrays."""
    mod = load_phase1_reference_module()
    res = mod.find_reference_solution(seed=seed, verbose=verbose)
    A_povms = [[np.asarray(e, dtype=dtype) for e in setting] for setting in res["A_povms"]]
    B_povms = [[np.asarray(e, dtype=dtype) for e in setting] for setting in res["B_povms"]]
    return {
        "t": np.asarray(res["t"], dtype=np.float64),
        "violation": float(res["violation"]),
        "rho": np.asarray(res["rho"], dtype=dtype),
        "A_povms": A_povms,
        "B_povms": B_povms,
        "elapsed": float(res["elapsed"]),
    }
