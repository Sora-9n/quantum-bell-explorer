"""Core package for bound-entangled (PPT) Bell nonlocality exploration."""

from quantum_bell_explorer.types import (
    BellInequality,
    BellTerm,
    CampaignSummary,
    InitStrategy,
    MatrixField,
    POVMList,
    RunMode,
    SolverName,
    SubstepRecord,
    TrialResult,
    ValidationReport,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BellInequality",
    "BellTerm",
    "CampaignSummary",
    "InitStrategy",
    "MatrixField",
    "POVMList",
    "RunMode",
    "SolverName",
    "SubstepRecord",
    "TrialResult",
    "ValidationReport",
]
