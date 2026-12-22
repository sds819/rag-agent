"""The pieces of the documents and their vectors, in one file of sqlite.

The vector is kept as it is, but normalized: the cosine of two vectors is then
their dot, and the search is a scan of the file.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rag_agent.chunk import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    source  TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    title   TEXT NOT NULL DEFAULT '',
    text    TEXT NOT NULL,
    vector  BLOB NOT NULL,
    dims    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_source ON chunks(source);
"""


@dataclass
class Row:
    """A piece of the index: where it came from, and what it says."""

    id: int
    source: str
    ordinal: int
    title: str
    text: str


def unit(vector: Any) -> np.ndarray:
    """The vector as a unit vector. The cosine is then the dot."""
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


class Store:
    """The index: the pieces of the documents, and the vectors of the pieces."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        """The file is closed. The index is on the disk either way."""
        self.conn.close()

    def add(self, chunk: Chunk, vector: Any) -> int:
        """A piece of a document, and the vector of it."""
        value = unit(vector).astype(np.float32)
        cursor = self.conn.execute(
            "INSERT INTO chunks (source, ordinal, title, text, vector, dims) VALUES (?, ?, ?, ?, ?, ?)",
            (chunk.source, chunk.ordinal, chunk.title, chunk.text, value.tobytes(), int(value.size)),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def delete(self, source: str) -> int:
        """Every piece of a source is taken away. The answer is how many were there."""
        cursor = self.conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
        self.conn.commit()
        return int(cursor.rowcount)

    def count(self) -> int:
        """How many pieces the index holds."""
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def sources(self) -> list[dict[str, Any]]:
        """The documents of the index, with the number of their pieces."""
        rows = self.conn.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source ORDER BY source").fetchall()
        return [{"source": source, "chunks": int(number)} for source, number in rows]

    def dims(self) -> int:
        """The width of the vectors of the index. Zero when the index is empty."""
        row = self.conn.execute("SELECT dims FROM chunks LIMIT 1").fetchone()
        return int(row[0]) if row else 0

    def search(self, vector: Any, k: int) -> list[tuple[Row, float]]:
        """The pieces that are the closest to a vector: the best first.

        The pieces whose vector has another width are left out: they were made
        by another model, and they are not comparable.
        """
        query = unit(vector)
        rows = self.conn.execute("SELECT id, source, ordinal, title, text, vector, dims FROM chunks").fetchall()
        hits: list[tuple[Row, float]] = []
        for row in rows:
            if int(row[6]) != int(query.size):
                continue
            other = np.frombuffer(row[5], dtype=np.float32)
            hits.append((Row(int(row[0]), row[1], int(row[2]), row[3], row[4]), float(np.dot(query, other))))
        hits.sort(key=lambda hit: hit[1], reverse=True)
        return hits[:k]
