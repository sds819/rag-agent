"""The three tools of the library: search, look, read.

The agent of the library has three ways to reach a document, and they are
three different questions:

- `hybrid_search` asks the whole stack: the two roads, the fusion, the rerank.
  It is the question "what does the library say about this?".
- `exact_lookup` asks for one piece that is already known: the document and
  the number of the piece. It is the question "what does this exact place say?".
- `read_section` asks for a whole section of a document: the path of the
  headings. It is the question "what does this chapter say?".

The three are of different sizes, and the answer of the agent is short: the
tool that answers the question is the one that is asked.

The `Toolbox` holds the three together and holds their permission: the
filters of the search are pushed into the index, and a tool that is asked for
a document that is not wanted says nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag_agent.chunk import identifier
from rag_agent.retrieve import Passage
from rag_agent.store import Row, Store


def _passage(row: Row, collection: str) -> Passage:
    """The row of the index, as the piece the agent knows."""
    return Passage(
        source=row.source,
        ordinal=row.ordinal,
        title=row.title,
        text=row.text,
        score=0.0,
        identifier=identifier(row.source, row.ordinal, collection),
        chunk_id=row.id,
    )


def hybrid_search(retriever: Any, question: str, k: int = 5) -> list[Passage]:
    """The pieces that may answer the question: the best first."""
    retriever.top_n = int(k)
    return list(retriever.retrieve(question))


def exact_lookup(store: Store, source: str, ordinal: int) -> Passage | None:
    """The piece of a document at a number, if it is there."""
    row = store.piece(source, ordinal)
    return _passage(row, store.collection) if row else None


def read_section(store: Store, source: str, path: str) -> list[Passage]:
    """The pieces of a section of a document: the path of the headings."""
    return [_passage(row, store.collection) for row in store.section(source, path)]


class Toolbox:
    """The tools of the library, and the permission they hold.

    The permission is not a line in a prompt: the filters of the search are
    pushed into the query of the index, and a tool that is asked for a
    document that is not wanted says nothing at all. The permission of the
    tools is the permission of the search.
    """

    def __init__(self, retriever: Any, store: Store | None = None, sources: Sequence[str] | None = None) -> None:
        self.retriever = retriever
        self.store = store
        self.sources = list(sources) if sources is not None else getattr(retriever, "sources", None)
        """The documents that are wanted. None means every document."""
        self.top_n = int(getattr(retriever, "top_n", 5) or 5)
        """How many pieces a search gives."""

    def allowed(self, source: str) -> bool:
        """Whether a document may be read."""
        if self.sources is None:
            return True
        return source in self.sources

    def search(self, question: str, k: int = 0) -> list[Passage]:
        """The pieces that may answer the question: the best first."""
        return hybrid_search(self.retriever, question, k or self.top_n)

    def lookup(self, source: str, ordinal: int) -> Passage | None:
        """The piece of a document at a number, if it is there and if it is wanted."""
        if self.store is None or not self.allowed(source):
            return None
        return exact_lookup(self.store, source, ordinal)

    def section(self, source: str, path: str) -> list[Passage]:
        """The pieces of a section of a document, if the document is wanted."""
        if self.store is None or not self.allowed(source):
            return []
        return read_section(self.store, source, path)

    def documents(self) -> list[dict[str, Any]]:
        """The documents of the index, when there is an index."""
        if self.store is None:
            return []
        try:
            return list(self.store.sources())
        except Exception:  # noqa: BLE001 - a list that cannot be read is an empty list
            return []
