"""An index of the old shape becomes an index of the new one.

The pieces of the old index are kept, and so are their vectors: nothing is
embedded again, and no money is spent. The documents are put back together out
of the pieces, and the words of the pieces are cut the way the new index cuts
them — the Chinese of a piece becomes the pairs of two characters, so that a
question in Chinese finds it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from rag_agent.chunk import CHUNKER, Chunk, digest, header_of
from rag_agent.store import DEFAULT_COLLECTION, Store
from rag_agent.tokenize import estimate, search_text


def _pieces(old_path: Path) -> list[tuple[str, int, str, str, bytes, int]]:
    """The pieces of the old index: where they were, and their vector."""
    conn = sqlite3.connect(f"file:{old_path}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT source, ordinal, title, text, vector, dims FROM chunks ORDER BY source, ordinal"
        ).fetchall()
    except (sqlite3.OperationalError, sqlite3.DatabaseError) as error:
        raise RuntimeError(f"the file '{old_path}' is not an index of the old shape: {error}") from error
    finally:
        conn.close()
    return [(str(row[0]), int(row[1]), str(row[2] or ""), str(row[3]), bytes(row[4]), int(row[5])) for row in rows]


def migrate(
    old_path: str | Path,
    new_path: str | Path,
    collection: str = DEFAULT_COLLECTION,
    embedding_model: str = "",
    chunker: str = CHUNKER,
) -> int:
    """The pieces of the old index go into the new one. The answer is how many.

    The vectors are carried over: the new index holds what the old one held,
    and nothing is embedded again.
    """
    old = Path(old_path)
    new = Path(new_path)
    if old.resolve() == new.resolve():
        raise RuntimeError("the new index is the old one: an index is not migrated into itself")
    pieces = _pieces(old)
    store = Store(new, collection)
    try:
        store.bind(embedding_model, chunker)
        sources = sorted({source for source, *_ in pieces})
        for source in sources:
            mine = [piece for piece in pieces if piece[0] == source]
            text = "\n\n".join(piece[3] for piece in mine)
            document_id = store.put_document(source, digest(text), 0.0, len(text))
            for _, ordinal, title, body, vector, dims in mine:
                chunk = Chunk(
                    source=source,
                    ordinal=ordinal,
                    text=body,
                    title=title,
                    token_count=estimate(body),
                    search_text=search_text(body),
                    header=header_of(source, title),
                )
                chunk.content_hash = digest(chunk.embed_text)
                store.add(document_id, chunk, _vector(vector, dims))
            store.commit()
        if pieces:
            store.set_dims(pieces[0][5])
        return len(pieces)
    finally:
        store.close()


def _vector(blob: bytes, dims: int) -> list[float]:
    """The vector of a piece, as the numbers of it."""
    return [float(number) for number in np.frombuffer(blob, dtype=np.float32)]
