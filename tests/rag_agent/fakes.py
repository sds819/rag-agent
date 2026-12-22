"""The fakes of the models: they write what a model would write, without a network.

A model of the agent has three methods: `embed()`, `rerank()` and `complete()`.
A fake of the first two returns the same shape as the layer does.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Embedding:
    """The vectors of the texts: one for every text, in the order of the texts."""

    vectors: list[list[float]]
    cost: float = 0.0
    tokens: int = 0


@dataclass
class Ranked:
    """A document of a ranking: where it was, and how much it is worth."""

    index: int
    score: float
    document: str = ""


@dataclass
class Reranking:
    """The documents, the best first."""

    results: list[Ranked] = field(default_factory=list)
    cost: float = 0.0
    tokens: int = 0


def vector_of(text: str) -> list[float]:
    """The vector of a text: it is the same for the same text, and it is short."""
    return [
        float(len(text)),
        float(text.count("a")),
        float(text.count("e")),
        float(sum(ord(char) for char in text) % 17),
    ]


class FakeEmbedder:
    """A model that embeds: every text gets its own vector."""

    def __init__(self, table: dict[str, list[float]] | None = None) -> None:
        self.table = table or {}
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> Embedding:
        """The vectors of the texts."""
        self.calls.append(list(texts))
        vectors = [self.table.get(text, vector_of(text)) for text in texts]
        return Embedding(vectors=vectors, tokens=sum(len(text) for text in texts))


class FakeReranker:
    """A model that reranks: the documents that hold a word of the question win."""

    def __init__(self, word: str = "", reverse: bool = False) -> None:
        self.word = word
        self.reverse = reverse
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query: str, documents: list[str]) -> Reranking:
        """The documents, the best first."""
        self.calls.append((query, list(documents)))
        word = self.word or query.split()[0] if query.split() else ""
        scored = []
        for index, document in enumerate(documents):
            score = 1.0 if word and word in document else 0.1
            scored.append(Ranked(index=index, score=score, document=document))
        if self.reverse:
            scored.reverse()
        scored.sort(key=lambda item: item.score, reverse=True)
        return Reranking(results=scored, tokens=sum(len(document) for document in documents))


class FakeChatter:
    """A model that talks: it writes what it was told to write."""

    def __init__(self, answer: str = "an answer", priced: bool = True, cost: float = 0.5) -> None:
        self.answer = answer
        self.priced = priced
        self.cost = cost
        self.total_cost = 0.0
        self.total_tokens = 0
        self.messages: list[dict] = []

    def complete(self, messages: list[dict]) -> str:
        """The answer, and the money it costs."""
        self.messages = list(messages)
        self.total_cost += self.cost
        self.total_tokens += len(str(messages))
        return self.answer
