"""The search: two roads, one fusion, and the model that reads the best pieces.

The vector road recalls by meaning and the word road recalls by the words
themselves. Neither of them is enough alone: a question about a name that
was never written in Latin is found by the words, and a question about a
thing that is said in other words is found by the vector. So both roads run,
and their results are fused by their ranks.

The fusion is a number of its own: it is not a cosine and not a score of a
full-text index, and it is kept apart from both. The model that reranks reads
the wide set of the fusion and says the order of it; the pieces it did not
answer for come after the ones it did.

The reranker is not always worth its money: when the two roads agree on the
best piece, the answer is written without it, and the agent says that the
ranking is degraded.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rag_agent import fusion
from rag_agent.chunk import identifier
from rag_agent.protocols import Usage
from rag_agent.store import Store

TOP_K = 40
"""How many pieces each road of the search recalls. The reranker reads them all."""

TOP_N = 6
"""How many pieces go into the answer."""

RERANK_TRIGGER = 0.98
"""How sure the two roads must be before the reranker is left out.

The number is the share of the ceiling that the best piece holds: one when
the two roads put the same piece first, a half when only one of them
answered. The reranker is asked when the share is under this number — and
only when the conditional way is turned on.
"""


@dataclass
class Passage:
    """A piece of a document that is given to the model that writes the answer."""

    source: str
    ordinal: int
    title: str
    text: str
    score: float
    """The score that ordered it: the score of the reranker, or the fusion."""
    vector_score: float = 0.0
    """The score of the vector road. The reranker does not say it."""
    word_score: float = 0.0
    """The score of the word road. The reranker does not say it."""
    fused_score: float = 0.0
    """The score of the fusion of the two roads."""
    rerank_score: float | None = None
    """The score of the reranker. None when the reranker did not answer for it."""
    identifier: str = ""
    """The name of the piece: the same piece has the same name, always."""
    chunk_id: int = 0
    """The number of the piece in the index. Zero when it is not in one."""

    def where(self) -> str:
        """Where the piece came from: the file, and the piece of it."""
        if self.title:
            return f"{self.source} — {self.title} (#{self.ordinal + 1})"
        return f"{self.source} (#{self.ordinal + 1})"


def _order(passages: list[Passage]) -> list[Passage]:
    """The pieces, the best first, without mixing the scales of the stages.

    The pieces the reranker answered for come first, in the order of the
    reranker. The others come after, in the order of the fusion.
    """
    return sorted(
        passages,
        key=lambda passage: (
            passage.rerank_score is None,
            -(passage.rerank_score if passage.rerank_score is not None else passage.fused_score),
        ),
    )


class Retriever:
    """The search: the two roads, the fusion, and the rerank stage if there is one."""

    def __init__(
        self,
        store: Store,
        embedder: Any,
        reranker: Any = None,
        top_k: int = TOP_K,
        top_n: int = TOP_N,
        weights: Sequence[float] | None = None,
        lambda_: float = fusion.LAMBDA,
        conditional: bool = False,
        trigger: float = RERANK_TRIGGER,
        sources: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.top_k = top_k
        self.top_n = top_n
        self.weights = list(weights) if weights else None
        """The weight of each road. The same weight for both, unless it is said otherwise."""
        self.lambda_ = lambda_
        """How much the relevance counts against the diversity."""
        self.conditional = conditional
        """True when the reranker is left out when the two roads agree.

        Off by default: the reranker is the sharpest thing the agent has, and
        the money of one call is small next to an answer that is wrong.
        """
        self.trigger = trigger
        """How sure the roads must be before the reranker is left out."""
        self.sources = list(sources) if sources else None
        """The documents that are wanted. The filter goes into the query."""
        self.metadata = dict(metadata) if metadata else None
        """The fields of the documents that are wanted. The filter goes into the query."""
        self.embed_usage = Usage()
        """What the embedding of the question cost."""
        self.rerank_usage = Usage()
        """What the reranking cost. Nothing when there is no reranker."""
        self.degraded: list[str] = []
        """The words of what the search could not do. The answer says them."""

    def retrieve(self, question: str) -> list[Passage]:
        """The pieces that may answer the question: the best first."""
        self.degraded = []
        if not question.strip():
            return []
        vectors, usage = self.embedder.embed([question])
        self.embed_usage = self.embed_usage + usage
        if not vectors:
            return []
        dense = self.store.search(vectors[0], self.top_k, self.sources, self.metadata)
        sparse = self.store.search_bm25(question, self.top_k, self.sources, self.metadata)
        if not dense and not sparse:
            return []
        pieces, dense_keys, sparse_keys = self._pieces(dense, sparse)
        scores = fusion.rrf([dense_keys, sparse_keys], self.weights)
        ceiling = fusion.ceiling(2, self.weights)
        for key, score in scores.items():
            piece = pieces[key]
            pieces[key] = replace(piece, fused_score=score)
        confidence = max(scores.values()) / ceiling if ceiling else 0.0
        wide = _order(sorted(pieces.values(), key=lambda piece: -piece.fused_score))[: self.top_k]
        if self.reranker is not None:
            if not self.conditional or confidence < self.trigger:
                wide = self._rerank(question, wide)
        else:
            self.degraded.append("no_rerank")
        if not sparse:
            self.degraded.append("no_words")
        return self._diverse(wide)

    def _pieces(
        self,
        dense: list[tuple[Any, float]],
        sparse: list[tuple[Any, float]],
    ) -> tuple[dict[str, Passage], list[str], list[str]]:
        """The pieces of the two roads, and the names of them in the order of the roads."""
        pieces: dict[str, Passage] = {}
        dense_keys: list[str] = []
        sparse_keys: list[str] = []
        for row, score in dense:
            key = identifier(row.source, row.ordinal, self.store.collection)
            dense_keys.append(key)
            pieces[key] = Passage(
                source=row.source,
                ordinal=row.ordinal,
                title=row.title,
                text=row.text,
                score=score,
                vector_score=score,
                identifier=key,
                chunk_id=int(row.id),
            )
        for row, score in sparse:
            key = identifier(row.source, row.ordinal, self.store.collection)
            sparse_keys.append(key)
            if key in pieces:
                pieces[key] = replace(pieces[key], word_score=score)
            else:
                pieces[key] = Passage(
                    source=row.source,
                    ordinal=row.ordinal,
                    title=row.title,
                    text=row.text,
                    score=score,
                    word_score=score,
                    identifier=key,
                    chunk_id=int(row.id),
                )
        return pieces, dense_keys, sparse_keys

    def parent_of(self, chunk_id: int) -> str:
        """The text of the piece of context a piece belongs to.

        The parent is the big piece around a small one: it is what goes into
        the answer when the room is there.
        """
        return self.store.parent_text(chunk_id) if chunk_id else ""

    def _diverse(self, passages: list[Passage]) -> list[Passage]:
        """The pieces that go into the answer: the best first, and not the same thing twice."""
        candidates = [
            fusion.Candidate(
                key=passage.identifier,
                score=passage.rerank_score if passage.rerank_score is not None else passage.fused_score,
                text=passage.text,
                source=passage.source,
            )
            for passage in passages
        ]
        names = fusion.mmr(candidates, self.top_n, self.lambda_)
        by_name = {passage.identifier: passage for passage in passages}
        return [by_name[name] for name in names if name in by_name]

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
                    score=rerank_score if rerank_score is not None else passage.fused_score,
                )
            )
        return _order(out)
