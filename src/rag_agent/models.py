"""The models of the agent: they come from the registry of the layer.

The layer is reached through `compat`, the only module that knows it. This
module is the name the rest of the agent uses, so that a reader of the agent
does not have to know where the layer is.
"""

from __future__ import annotations

from rag_agent.compat import MissingModelError, Model, ModelFailure, Models, ModelSpec, ModelTimeout

__all__ = ["MissingModelError", "Model", "ModelFailure", "ModelSpec", "ModelTimeout", "Models"]
