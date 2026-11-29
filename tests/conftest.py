"""Global pytest configuration to keep local BLAS thread usage bounded."""

from quantum_bell_explorer.config import configure_thread_limits

configure_thread_limits(1)
