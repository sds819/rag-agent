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

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from rag_agent import fusion
from rag_agent.chunk import header_of, identifier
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

PENALTY = 0.5
"""How much lower a piece that tries to speak for itself is put.

The fusion is made of ranks, so a piece is not put lower by a smaller score
but by a worse place in the road it came from.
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
    ingested_at: float = 0.0
    """When the library read the document of the piece."""
    flagged: bool = False
    """True when the text of the piece tried to speak for itself."""

    def where(self) -> str:
        """Where the piece came from: the file, and the piece of it."""
        if self.title:
            return f"{self.source} — {self.title} (#{self.ordinal + 1})"
        return f"{self.source} (#{self.ordinal + 1})"


def _order(passages: list[Passage]) -> list[Passage]:
    """The pieces, the best first, without mixing the scales of the stages.

    The pieces the reranker answered for come first, in the order of the
    reranker. The others come after, in the order of the fusion.

    A piece that tried to speak for itself goes to the end: it is still there
    to be read, but it does not lead the answer.
    """
    return sorted(
        passages,
        key=lambda passage: (
            passage.flagged,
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
        fresh_after: float | None = None,
        penalty: float = PENALTY,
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
        self.fresh_after = fresh_after
        """The documents that are wanted are the ones touched after this moment."""
        self.penalty = penalty
        """How much lower a piece that tries to speak for itself is put."""
        self.embed_usage = Usage()
        """What the embedding of the question cost."""
        self.rerank_usage = Usage()
        """What the reranking cost. Nothing when there is no reranker."""
        self.search_ms = 0.0
        """How long the two roads and the fusion took."""
        self.degraded: list[str] = []
        """The words of what the search could not do. The answer says them."""
        self.flagged: list[str] = []
        """The names of the pieces that tried to speak for themselves."""
        self.candidates: list[Passage] = []
        """The wide list of the last search: every piece the search ranked,
        before the room of the context cut it down.

        The measure of the search is made on this list, and the measure of the
        context is made on the shorter one: two things, two numbers."""
        self._marked: set[int] | None = None
        """The parents that hold a marked piece: they are looked for once."""

    def reset(self) -> None:
        """The counters of the search start from nothing again.

        One question may take the search more than once, so the counters are
        cleared when the question starts and not when a search starts: the
        money of the search belongs to the question.
        """
        self.embed_usage = Usage()
        self.rerank_usage = Usage()
        self.search_ms = 0.0

    def retrieve(self, question: str) -> list[Passage]:
        """The pieces that may answer the question: the best first."""
        self.degraded = []
        self.flagged = []
        self._marked = None
        """The marks of the index are read again: the index may have changed."""
        if not question.strip():
            return []
        vectors, usage = self.embedder.embed([question])
        self.embed_usage = self.embed_usage + usage
        if not vectors:
            return []
        started = time.perf_counter()
        dense = self._penalize(self.store.search(vectors[0], self.top_k, self.sources, self.metadata, self.fresh_after))
        sparse = self._penalize(
            self.store.search_bm25(question, self.top_k, self.sources, self.metadata, self.fresh_after)
        )
        if not dense and not sparse:
            return []
        pieces, dense_keys, sparse_keys = self._pieces(dense, sparse)
        scores = fusion.rrf([dense_keys, sparse_keys], self.weights)
        ceiling = fusion.ceiling(2, self.weights)
        for key, score in scores.items():
            piece = pieces[key]
            if piece.flagged:
                """A piece that tried to speak for itself does not lead the answer."""
                score *= self.penalty
            pieces[key] = replace(piece, fused_score=score)
        confidence = max(scores.values()) / ceiling if ceiling else 0.0
        wide = _order(sorted(pieces.values(), key=lambda piece: -piece.fused_score))[: self.top_k]
        self.search_ms += (time.perf_counter() - started) * 1000.0
        if self.reranker is not None:
            if not self.conditional or confidence < self.trigger:
                wide = self._rerank(question, wide)
        else:
            self.degraded.append("no_rerank")
        if not sparse:
            self.degraded.append("no_words")
        self.candidates = list(wide)
        return self._diverse(wide)

    def _marks(self) -> dict[int, list[str]]:
        """The pieces that are marked in the index, and the rules that marked them."""
        store = getattr(self, "store", None)
        if store is None:
            return {}
        try:
            return dict(store.flags())
        except Exception:  # noqa: BLE001 - a mark that cannot be read is no mark
            return {}

    def _penalize(self, hits: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
        """The pieces that try to speak for themselves are put lower in their road.

        The fusion is made of ranks, so a smaller score is not enough: the
        piece has to be in a worse place in the road it came from.
        """
        if not hits:
            return hits
        marked = self._marks()
        if not marked:
            return hits
        scored = [(row, float(score) * (self.penalty if int(row.id) in marked else 1.0)) for row, score in hits]
        return sorted(scored, key=lambda item: -item[1])

    def _pieces(
        self,
        dense: list[tuple[Any, float]],
        sparse: list[tuple[Any, float]],
    ) -> tuple[dict[str, Passage], list[str], list[str]]:
        """The pieces of the two roads, and the names of them in the order of the roads."""
        pieces: dict[str, Passage] = {}
        dense_keys: list[str] = []
        sparse_keys: list[str] = []
        marked = self._marks()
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
                ingested_at=float(row.ingested_at),
                flagged=int(row.id) in marked,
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
                    ingested_at=float(row.ingested_at),
                    flagged=int(row.id) in marked,
                )
        self.flagged = sorted(key for key, piece in pieces.items() if piece.flagged)
        return pieces, dense_keys, sparse_keys

    def parent_of(self, chunk_id: int) -> str:
        """The text of the piece of context a piece belongs to.

        The parent is the big piece around a small one: it is what goes into
        the answer when the room is there. A parent that holds a piece which
        tried to speak for itself does not come in: the words of that piece
        are the words of an injection, and they are not the context of
        anything. The piece itself is the fallback, and it is marked.
        """
        if not chunk_id:
            return ""
        if self.store.parent_id(chunk_id) in self._marked_parents():
            return ""
        return self.store.parent_text(chunk_id)

    def _marked_parents(self) -> set[int]:
        """The parents that hold a marked piece: their words do not come into an answer."""
        if self._marked is None:
            store = getattr(self, "store", None)
            if store is None:
                self._marked = set()
            else:
                try:
                    self._marked = set(store.marked_parents())
                except Exception:  # noqa: BLE001 - a mark that cannot be read is no mark
                    self._marked = set()
        return self._marked

    def _diverse(self, passages: list[Passage]) -> list[Passage]:
        """The pieces that go into the answer: the best first, and not the same thing twice.

        The pieces that tried to speak for themselves come last, and only when
        there is room left: they are still worth reading, but they do not
        take the place of a piece that behaves.
        """
        clean = [passage for passage in passages if not passage.flagged]
        marked = [passage for passage in passages if passage.flagged]
        names = fusion.mmr(self._candidates(clean), self.top_n, self.lambda_)
        if len(names) < self.top_n and marked:
            names += fusion.mmr(self._candidates(marked), self.top_n - len(names), self.lambda_)
        by_name = {passage.identifier: passage for passage in passages}
        return [by_name[name] for name in names if name in by_name]

    def _candidates(self, passages: list[Passage]) -> list[fusion.Candidate]:
        """The pieces as the chooser of the diverse ones sees them."""
        return [
            fusion.Candidate(
                key=passage.identifier,
                score=passage.rerank_score if passage.rerank_score is not None else passage.fused_score,
                text=passage.text,
                source=passage.source,
            )
            for passage in passages
        ]

    @staticmethod
    def _readable(passage: Passage) -> str:
        """The text a piece is read by: the name of it and its body.

        The name is the line the embedding saw: the document and the section
        the piece lives in. A piece that says "密钥" in the name of its
        section is about keys, and the model that reads only the body does
        not know it.
        """
        return f"{header_of(passage.source, passage.title)}\n{passage.text}"

    def _rerank(self, question: str, passages: list[Passage]) -> list[Passage]:
        """The model puts the pieces in order. The score of the model is the score.

        The model reads the name of a piece as well as its body: the
        embedding has always read both, and a piece that knows the section it
        lives in is found by that section.
        """
        ranking, usage = self.reranker.rerank(question, [self._readable(passage) for passage in passages])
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
