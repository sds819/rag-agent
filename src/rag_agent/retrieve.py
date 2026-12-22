"""The two stages of the search: the vector recalls, the model reranks.

The first stage is cheap and rough: the question becomes a vector, and the
pieces of the index that are the closest to it are taken. The second stage is
dear and sharp: the model reads those pieces and puts them in order.

The two stages do not speak the same scale: the cosine of a vector and the
score of a reranker are not two numbers of the same kind. The score of the
reranker is therefore kept apart from the score of the vector, and the pieces
that the reranker did not answer for are put after the ones it did.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from rag_agent.chunk import identifier
from rag_agent.protocols import Usage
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
    rerank_score: float | None = None
    """The score of the reranker. None when the reranker did not answer for it."""
    identifier: str = ""
    """The name of the piece: the same piece has the same name, always."""

    def where(self) -> str:
        """Where the piece came from: the file, and the piece of it."""
        if self.title:
            return f"{self.source} — {self.title} (#{self.ordinal + 1})"
        return f"{self.source} (#{self.ordinal + 1})"


def _order(passages: list[Passage]) -> list[Passage]:
    """The pieces, the best first, without mixing the scales of the stages.

    The pieces the reranker answered for come first, in the order of the
    reranker. The others come after, in the order of the vector.
    """
    return sorted(
        passages,
        key=lambda passage: (
            passage.rerank_score is None,
            -(passage.rerank_score if passage.rerank_score is not None else passage.vector_score),
        ),
    )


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
        self.embed_usage = Usage()
        """What the embedding of the question cost."""
        self.rerank_usage = Usage()
        """What the reranking cost. Nothing when there is no reranker."""

    def retrieve(self, question: str) -> list[Passage]:
        """The pieces that may answer the question: the best first."""
        if not question.strip():
            return []
        vectors, usage = self.embedder.embed([question])
        self.embed_usage = self.embed_usage + usage
        if not vectors:
            return []
        hits = self.store.search(vectors[0], self.top_k)
        passages = [
            Passage(
                source=row.source,
                ordinal=row.ordinal,
                title=row.title,
                text=row.text,
                score=score,
                vector_score=score,
                identifier=identifier(row.source, row.ordinal),
            )
            for row, score in hits
        ]
        if self.reranker is not None and passages:
            passages = self._rerank(question, passages)
        return passages[: self.top_n]

    def _rerank(self, question: str, passages: list[Passage]) -> list[Passage]:
        """The model puts the pieces in order. The score of the model is the score."""
        ranking, usage = self.reranker.rerank(question, [passage.text for passage in passages])
        self.rerank_usage = self.rerank_usage + usage
        scores = {int(item.index): float(item.score) for item in ranking}
        out = []
        for number, passage in enumerate(passages):
            rerank_score = scores.get(number)
            out.append(
                replace(
                    passage,
                    rerank_score=rerank_score,
                    score=rerank_score if rerank_score is not None else passage.vector_score,
                )
            )
        return _order(out)
