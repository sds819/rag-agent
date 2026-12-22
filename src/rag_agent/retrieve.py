"""The two stages of the search: the vector recalls, the model reranks.

The first stage is cheap and rough: the question becomes a vector, and the
pieces of the index that are the closest to it are taken. The second stage is
dear and sharp: the model reads those pieces and puts them in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag_agent.store import Store

TOP_K = 20
"""How many pieces the vector stage recalls. The reranker reads them all."""

TOP_N = 5
"""How many pieces go into the answer."""


@dataclass
class Passage:
    """A piece of a document that is given to the model that writes the answer."""

    source: str
    ordinal: int
    title: str
    text: str
    score: float
    vector_score: float = 0.0
    """The score of the vector stage. The reranker does not say it."""

    def where(self) -> str:
        """Where the piece came from: the file, and the piece of it."""
        if self.title:
            return f"{self.source} — {self.title} (#{self.ordinal + 1})"
        return f"{self.source} (#{self.ordinal + 1})"


class Retriever:
    """The search: the vector stage, and the rerank stage if there is one."""

    def __init__(
        self,
        store: Store,
        embedder: Any,
        reranker: Any = None,
        top_k: int = TOP_K,
        top_n: int = TOP_N,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.top_k = top_k
        self.top_n = top_n

    def retrieve(self, question: str) -> list[Passage]:
        """The pieces that may answer the question: the best first."""
        if not question.strip():
            return []
        vectors = self.embedder.embed([question]).vectors
        if not vectors:
            return []
        hits = self.store.search(vectors[0], self.top_k)
        passages = [Passage(row.source, row.ordinal, row.title, row.text, score, score) for row, score in hits]
        if self.reranker is not None and passages:
            passages = self._rerank(question, passages)
        return passages[: self.top_n]

    def _rerank(self, question: str, passages: list[Passage]) -> list[Passage]:
        """The model puts the pieces in order. The score of the model is the score."""
        ranking = self.reranker.rerank(question, [passage.text for passage in passages])
        scores = {int(item.index): float(item.score) for item in ranking.results}
        out = [
            Passage(
                passage.source,
                passage.ordinal,
                passage.title,
                passage.text,
                scores.get(number, passage.vector_score),
                passage.vector_score,
            )
            for number, passage in enumerate(passages)
        ]
        out.sort(key=lambda passage: passage.score, reverse=True)
        return out
