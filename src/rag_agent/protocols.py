"""What the agent asks of a model: three calls, and what each of them says it cost.

The agent never names a model and never reads a key. It asks for a model of a
role, and it hears back what the call used and what it cost.

A model that has no price says so with `priced=False` and a cost of `None`:
the money of such a call is unknown, not zero.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Usage:
    """What one call of a model used, and what it cost."""

    cost: float | None = 0.0
    """The money of the call. None when the model has no price: unknown, not zero."""
    tokens: int = 0
    priced: bool = True
    model: str = ""
    ms: float = 0.0
    """How long the call took. The layer does not say, so the agent measures it."""

    def __add__(self, other: Usage) -> Usage:
        """Two calls, added: the money, the tokens and the time of both."""
        priced = self.priced and other.priced
        if not priced:
            cost = None
        else:
            cost = (self.cost or 0.0) + (other.cost or 0.0)
        return Usage(
            cost=cost,
            tokens=self.tokens + other.tokens,
            priced=priced,
            model=self.model or other.model,
            ms=self.ms + other.ms,
        )


@dataclass(frozen=True)
class Ranked:
    """A document of a ranking: where it was, and how much it is worth."""

    index: int
    score: float


class Stream:
    """The answer of a model as it arrives, and what it cost.

    The pieces come one by one, and the reader takes them as they come. The
    cost is known when the last piece has come: before that it is unknown,
    and it is said so.
    """

    def __init__(self, pieces: Iterator[str]) -> None:
        self.pieces = pieces
        """The pieces of the answer, one at a time."""
        self.usage: Usage | None = None
        """What the call cost. None until the last piece has come."""

    def __iter__(self) -> Iterator[str]:
        """The pieces of the answer, one at a time."""
        return iter(self.pieces)


@runtime_checkable
class Embedder(Protocol):
    """The model that turns texts into vectors."""

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        """The vector of every text, in the order of the texts, and what it cost."""


@runtime_checkable
class Reranker(Protocol):
    """The model that puts documents in order."""

    def rerank(self, query: str, documents: list[str]) -> tuple[list[Ranked], Usage]:
        """The documents, the best first, and what the call cost."""


@runtime_checkable
class Chatter(Protocol):
    """The model that writes the answer."""

    def complete(self, messages: list[dict[str, Any]]) -> tuple[str, Usage]:
        """The answer, and what it cost."""
