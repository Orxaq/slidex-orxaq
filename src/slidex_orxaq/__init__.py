"""Slidex-Orxaq — Causal reasoning plugin for slidex dashboards."""

__version__ = "0.1.0"

from slidex_orxaq.config import CausalSpec
from slidex_orxaq.engine import OrxaqEngine

_DEFAULT_SPEC: CausalSpec | None = None


def configure(causal_spec: CausalSpec) -> None:
    """Set the default CausalSpec for the auto-discovered engine."""
    global _DEFAULT_SPEC
    _DEFAULT_SPEC = causal_spec


def create_engine() -> OrxaqEngine:
    """Factory function for slidex entry point discovery."""
    if _DEFAULT_SPEC is not None:
        return OrxaqEngine(causal_spec=_DEFAULT_SPEC)
    return OrxaqEngine(causal_spec=CausalSpec(nodes=["default"], edges=[]))


__all__ = [
    "__version__",
    "CausalSpec",
    "OrxaqEngine",
    "configure",
    "create_engine",
]
