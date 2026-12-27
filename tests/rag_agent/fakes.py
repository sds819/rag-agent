"""The fakes of the models: they write what a model would write, without a network.

A model of the agent has three methods: `embed()`, `rerank()` and `complete()`.
Each of them answers with what it did and what it cost, so that the money of a
whole answer can be told apart from the money of its stages.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from rag_agent.protocols import Ranked, Usage


def vector_of(text: str) -> list[float]:
    """The vector of a text: it is the same for the same text, and it is short."""
    return [
        float(len(text)),
        float(text.count("a")),
        float(text.count("e")),
        float(sum(ord(char) for char in text) % 17),
    ]


@dataclass
class FakeEmbedder:
    """A model that embeds: every text gets its own vector."""

    table: dict[str, list[float]] = field(default_factory=dict)
    cost: float = 0.0
    priced: bool = True
    calls: list[list[str]] = field(default_factory=list)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        """The vectors of the texts, and what the call cost."""
        self.calls.append(list(texts))
        vectors = [self.table.get(text, vector_of(text)) for text in texts]
        tokens = sum(len(text) for text in texts)
        usage = Usage(cost=self.cost if self.priced else None, tokens=tokens, priced=self.priced, model="fake-embed")
        return vectors, usage


@dataclass
class Together(FakeEmbedder):
    """A model that several threads ask at once: it counts them.

    A call waits a moment, and the calls that are in the air at the same
    time are counted: the model of the agent is asked for a few groups at
    once, and a test can see that it happened.
    """

    wait: float = 0.2
    """How long a call is in the air."""
    most: int = 0
    """How many calls were in the air at the same time."""
    flying: int = 0
    """How many calls are in the air now."""
    lock: Any = field(default_factory=threading.Lock)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        """The vectors of the texts, and what the call cost."""
        with self.lock:
            self.flying += 1
            self.most = max(self.most, self.flying)
        time.sleep(self.wait)
        with self.lock:
            self.flying -= 1
        return super().embed(texts)


@dataclass
class FakeReranker:
    """A model that reranks: the documents that hold a word of the question win."""

    word: str = ""
    reverse: bool = False
    cost: float = 0.0
    priced: bool = True
    calls: list[tuple[str, list[str]]] = field(default_factory=list)

    def rerank(self, query: str, documents: list[str]) -> tuple[list[Ranked], Usage]:
        """The documents, the best first, and what the call cost."""
        self.calls.append((query, list(documents)))
        word = self.word or (query.split()[0] if query.split() else "")
        scored = []
        for index, document in enumerate(documents):
            score = 1.0 if word and word in document else 0.1
            scored.append(Ranked(index=index, score=score))
        if self.reverse:
            scored.reverse()
        scored.sort(key=lambda item: item.score, reverse=True)
        tokens = sum(len(document) for document in documents)
        usage = Usage(cost=self.cost if self.priced else None, tokens=tokens, priced=self.priced, model="fake-rerank")
        return scored, usage


@dataclass
class FakeChatter:
    """A model that talks: it writes what it was told to write."""

    answer: str = "an answer"
    priced: bool = True
    cost: float = 0.5
    messages: list[dict] = field(default_factory=list)
    calls: int = 0
    """How many times the model was asked. The money of a route is counted here."""

    def complete(self, messages: list[dict]) -> tuple[str, Usage]:
        """The answer, and the money it costs."""
        self.messages = list(messages)
        self.calls += 1
        usage = Usage(
            cost=self.cost if self.priced else None,
            tokens=len(str(messages)),
            priced=self.priced,
            model="fake-chat",
        )
        return self.answer, usage


@dataclass
class FakeVision:
    """A model that sees: it writes what it was told to write about a picture."""

    answer: str = "a picture of a chart"
    priced: bool = True
    cost: float = 0.1
    messages: list[dict] = field(default_factory=list)
    calls: int = 0
    """How many pictures the model was asked about."""
    fails: bool = False
    """When the model does not answer, the picture is not read."""

    def complete(self, messages: list[dict]) -> tuple[str, Usage]:
        """The words of the picture, and the money they cost."""
        self.messages = list(messages)
        self.calls += 1
        if self.fails:
            raise RuntimeError("the model did not answer")
        usage = Usage(
            cost=self.cost if self.priced else None,
            tokens=len(str(messages)),
            priced=self.priced,
            model="fake-vision",
        )
        return self.answer, usage


@dataclass
class FakeJudge:
    """A model that judges: it writes the verdicts it was told to write."""

    answer: str = '{"claims": []}'
    priced: bool = True
    cost: float = 0.25
    messages: list[dict] = field(default_factory=list)
    calls: int = 0

    def complete(self, messages: list[dict]) -> tuple[str, Usage]:
        """The verdict, and the money it costs."""
        self.messages = list(messages)
        self.calls += 1
        usage = Usage(
            cost=self.cost if self.priced else None,
            tokens=len(str(messages)),
            priced=self.priced,
            model="fake-judge",
        )
        return self.answer, usage
