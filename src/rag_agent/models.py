"""The models of the agent: they come from the registry of the layer.

This module is the only place that knows `model-access`. Everything else in the
agent talks to a model through the three methods that are written here:
`embed()`, `rerank()` and `complete()`. A test may write a fake of its own.
"""

from __future__ import annotations

from typing import Any

from models_access.backends import LiteLLMBackend
from models_access.config import settings as layer_settings
from models_access.env import load_env
from models_access.gateway import ModelGateway
from models_access.settings import effective_for


class MissingModelError(RuntimeError):
    """The role has no model. The registry does not have one of that kind."""


class Models:
    """The three models of the agent, and the backends that call them."""

    def __init__(self, embedding: str = "", rerank: str = "", chat: str = "") -> None:
        load_env()
        """The keys of the layer: the file of its own home, and cc-switch.

        The layer does this too, in its own command. The agent that does not
        would find a model without a key, and would blame the registry.
        """
        self.embedding = embedding
        self.rerank = rerank
        self.chat = chat
        self.saved = layer_settings()
        """The settings of the layer: the registry of the models, and the session."""

    def entry(self, name: str) -> dict[str, Any]:
        """The entry of the registry of a model."""
        return (self.saved.models or {}).get(name) or {}

    def backend(self, name: str) -> LiteLLMBackend:
        """The backend of the model of the registry: the layer resolves it.

        The name of the entry, the address and the key are the business of the
        layer: the agent never sees a key.
        """
        if not name:
            raise MissingModelError("the agent has no model of this role")
        resolved = effective_for(name, self.saved, self.entry(name))
        return LiteLLMBackend(
            resolved["model_name"],
            model_kwargs=resolved["model_kwargs"],
            reasoning_effort=resolved.get("reasoning_effort", ""),
            set_cache_control=resolved.get("set_cache_control", "") or None,
            max_retries=int(resolved.get("max_retries", 3) or 0),
        )

    def embedder(self) -> LiteLLMBackend:
        """The model that turns a text into a vector."""
        return self.backend(self.embedding)

    def reranker(self) -> LiteLLMBackend | None:
        """The model that puts the documents in order, if there is one.

        There may be none: the agent then recalls by the vector alone.
        """
        return self.backend(self.rerank) if self.rerank else None

    def chatter(self) -> ModelGateway:
        """The model that writes the answer."""
        return ModelGateway(self.backend(self.chat))
