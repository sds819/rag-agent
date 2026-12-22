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
"""

from __future__ import annotations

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
