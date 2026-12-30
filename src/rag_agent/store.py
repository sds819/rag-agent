"""The index of the agent: the documents, their pieces, and the vectors of the pieces.

One SQLite file holds everything: the pieces, the words of the pieces in a
full-text index beside them, and the vectors in the pieces themselves, as
float32 that is already normalized — the cosine of two vectors is then their
dot, and a search is one matrix multiplied by one vector.

The schema is the third one. A collection says which model of the embedding
made its vectors and which cut of the chunker made its pieces: a collection
made by another model is another collection, because the vectors of the two
are not comparable, and mixing them is worse than having two.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from rag_agent.chunk import Chunk, identifier
from rag_agent.tokenize import search_query

SCHEMA_VERSION = 3
"""The version of the schema of the index."""

DEFAULT_COLLECTION = "default"
"""The collection of the index when the user does not name one."""

SERIES_GAP = 600.0
"""How long two questions of the terminal may be apart and still be one sitting.

A question that was asked at the terminal belongs to a conversation when it
has no name — and the questions of a sitting are the ones that were asked
close to each other. Ten minutes is the gap: long enough to gather a burst of
questions, short enough to tell one sitting from the next.
"""

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS collection (
    name            TEXT PRIMARY KEY,
    embedding_model TEXT NOT NULL,
    dims            INTEGER NOT NULL DEFAULT 0,
    chunker         TEXT NOT NULL DEFAULT '',
    schema_version  INTEGER NOT NULL,
    created_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS document (
    id           INTEGER PRIMARY KEY,
    collection   TEXT NOT NULL REFERENCES collection(name) ON DELETE CASCADE,
    source       TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    mtime        REAL NOT NULL DEFAULT 0,
    size         INTEGER NOT NULL DEFAULT 0,
    metadata     TEXT NOT NULL DEFAULT '{}',
    ingested_at  REAL NOT NULL,
    UNIQUE (collection, source)
);

CREATE TABLE IF NOT EXISTS chunk (
    id           INTEGER PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL,
    parent_id    INTEGER REFERENCES chunk(id),
    title        TEXT NOT NULL DEFAULT '',
    text         TEXT NOT NULL,
    search_text  TEXT NOT NULL DEFAULT '',
    token_count  INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT NOT NULL DEFAULT '',
    vector       BLOB NOT NULL,
    dims         INTEGER NOT NULL,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunk_by_document ON chunk(document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    search_text, title,
    content='chunk', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunk_ai AFTER INSERT ON chunk BEGIN
    INSERT INTO chunk_fts(rowid, search_text, title) VALUES (new.id, new.search_text, new.title);
END;

CREATE TRIGGER IF NOT EXISTS chunk_ad AFTER DELETE ON chunk BEGIN
    INSERT INTO chunk_fts(chunk_fts, rowid, search_text, title)
    VALUES ('delete', old.id, old.search_text, old.title);
END;

CREATE TRIGGER IF NOT EXISTS chunk_au AFTER UPDATE ON chunk BEGIN
    INSERT INTO chunk_fts(chunk_fts, rowid, search_text, title)
    VALUES ('delete', old.id, old.search_text, old.title);
    INSERT INTO chunk_fts(rowid, search_text, title) VALUES (new.id, new.search_text, new.title);
END;

CREATE TABLE IF NOT EXISTS embedding_cache (
    model        TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    vector       BLOB NOT NULL,
    dims         INTEGER NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (model, content_hash)
);

CREATE TABLE IF NOT EXISTS run (
    id         INTEGER PRIMARY KEY,
    trace      TEXT NOT NULL,
    collection TEXT NOT NULL,
    question   TEXT NOT NULL,
    started_at REAL NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    tokens     INTEGER NOT NULL DEFAULT 0,
    cost       REAL,
    priced     INTEGER NOT NULL DEFAULT 1,
    route      TEXT NOT NULL DEFAULT '',
    stages     TEXT NOT NULL DEFAULT '{}',
    manifest   TEXT NOT NULL DEFAULT '{}',
    citations  TEXT NOT NULL DEFAULT '[]',
    answer     TEXT NOT NULL DEFAULT '',
    session    TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunk_flag (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunk(id) ON DELETE CASCADE,
    rule     TEXT NOT NULL,
    at       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS talk (
    collection TEXT NOT NULL,
    session    TEXT NOT NULL,
    body       TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL,
    PRIMARY KEY (collection, session)
);

CREATE TABLE IF NOT EXISTS mirror (
    collection TEXT PRIMARY KEY,
    mirror     TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""
"""The pieces that try to speak for themselves, and the rule that gave them away.

The table is an addition, not a change: an index of the old shape has no flags,
and a piece with no flag is a piece that is taken at its word.

The mirror says which collections are written together: a collection and the
one it mirrors get the same documents, and each of them keeps the model of
its own.

The talk is the conversation of a session: the turns of it and the state they
leave. The run table is the account of the answers; the talk is the memory of
the agent, and a memory that dies with the process is not a memory. The body is
the text of the talk as the module of the talk writes it: the store holds it and
does not know its shape.
"""


class StoreMismatchError(RuntimeError):
    """The collection was made by another model, or by another cut."""


METADATA_KEY = re.compile(r"^[A-Za-z0-9_]+$")
"""The name of a field of the metadata. Only the plain names are asked for."""


def _as_text(value: Any) -> str:
    """The value of a field of the metadata, as the words of it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return str(value)


@dataclass
class Row:
    """A piece of the index: where it came from, and what it says."""

    id: int
    document_id: int
    source: str
    ordinal: int
    title: str
    text: str
    parent_id: int = 0
    """The piece of the context this piece belongs to. Zero when it is one."""
    ingested_at: float = 0.0
    """When the library read the document of the piece."""


@dataclass
class Run:
    """One answer of the agent, as it is written down.

    The money of a run is `None` when a model of it has no price: the money
    is unknown, not zero. The tokens are always there — tokens are
    comparable, money is not.
    """

    trace: str
    """The name of the run: the same name is in the log and in the answer."""
    question: str
    """The question that was asked."""
    started_at: float
    """When the run began."""
    latency_ms: int = 0
    """How long the whole run took."""
    tokens: int = 0
    cost: float | None = None
    priced: bool = True
    route: str = ""
    """The road the question took: single, loop or abstain."""
    stages: dict[str, Any] = field(default_factory=dict)
    """What each stage cost and how long it took."""
    manifest: dict[str, Any] = field(default_factory=dict)
    """What went into the context, and what was left out."""
    citations: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    """The words of the answer.

    They are kept so that the page can read a past turn again: a history of
    questions and bills is a ledger, and a talk needs the words of it.
    """
    """The names the answer gave, and what is behind each of them."""
    session: str = ""
    """The conversation the answer belongs to.

    The page has one talk for its browser, and the command line has one for
    its name. The session says which conversation an answer is a turn of:
    without it, the history is a list of questions and not a list of
    conversations.
    """


@dataclass
class Series:
    """A series of questions that belong together: one row of the history.

    The name of a series is its first question — that is what the reader
    remembers the conversation by — and the traces are the answers it holds.
    The facts of it are the sum of the facts of its answers: the road it
    took, what it cost, and how long it took.
    """

    name: str
    """The first question of the series."""
    count: int = 1
    """How many questions the series holds."""
    started_at: float = 0.0
    """When the series began."""
    updated_at: float = 0.0
    """When the last question of it was asked."""
    session: str = ""
    """The conversation it belongs to: empty when it is a burst of questions."""
    trace: str = ""
    """The name of the first answer of it: the name of the series itself."""
    traces: list[str] = field(default_factory=list)
    """The answers of it, the oldest first."""
    routes: list[str] = field(default_factory=list)
    """The roads its answers took, without a repeat."""
    tokens: int = 0
    """The tokens of all of them together."""
    latency_ms: int = 0
    """How long all of them took together."""
    cost: float | None = None
    """What all of them cost together: None when one of them has no price."""
    priced: bool = True
    """Whether every answer of it has a price."""


def unit(vector: Any) -> np.ndarray:
    """The vector as a unit vector. The cosine is then the dot."""
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


def _row(row: Any) -> Row:
    """A row of the file, as a piece of the index."""
    return Row(
        int(row[0]),
        int(row[1]),
        str(row[2]),
        int(row[3]),
        str(row[4]),
        str(row[5]),
        int(row[6]) if row[6] is not None else 0,
        float(row[7]) if len(row) > 7 and row[7] is not None else 0.0,
    )


def _plain(value: Any, empty: Any) -> Any:
    """A column of JSON, as a plain thing.

    A column that cannot be read is the empty thing and not an error: a run
    that was written badly must not stop the history from being read.
    """
    if isinstance(value, type(empty)):
        return value
    try:
        out = json.loads(str(value or ""))
    except (TypeError, ValueError):
        return empty
    return out if isinstance(out, type(empty)) else empty


def _with_the_facts_of(series: Series, row: Any) -> Series:
    """The facts of one answer are added to the series that holds it.

    The money of a series is the sum of the money of its answers, and it is
    unknown when one of them has no price: a part that is unknown cannot be
    added to a part that is known, and a sum of money that is half unknown
    is unknown.
    """
    route = str(row["route"] or "")
    if route and route not in series.routes:
        series.routes.append(route)
    series.latency_ms += int(row["latency_ms"] or 0)
    series.tokens += int(row["tokens"] or 0)
    if not bool(row["priced"]) or row["cost"] is None:
        series.priced = False
        series.cost = None
        return series
    if series.cost is not None:
        series.cost += float(row["cost"])
    return series


class Store:
    """The index: the documents, their pieces, and the vectors of the pieces."""

    def __init__(self, path: Path | str, collection: str = DEFAULT_COLLECTION) -> None:
        self.path = Path(path)
        self.collection = collection
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._add_columns()
        self.conn.commit()

    def _add_columns(self) -> None:
        """The columns an older index does not have are added to it.

        `CREATE TABLE IF NOT EXISTS` does not give an existing table a new
        column: an index made before the answers were kept would not open with
        the answer in it. The table is looked at once, and the column that is
        missing is added.

        The session of an answer is one of them: an index made before the
        answers knew which conversation they belonged to has an empty
        session, and the answers of one conversation cannot be gathered.
        """
        columns = {str(row["name"]) for row in self.conn.execute("PRAGMA table_info(run)")}
        if "answer" not in columns:
            self.conn.execute("ALTER TABLE run ADD COLUMN answer TEXT NOT NULL DEFAULT ''")
        if "session" not in columns:
            self.conn.execute("ALTER TABLE run ADD COLUMN session TEXT NOT NULL DEFAULT ''")

    def close(self) -> None:
        """The file is closed. The index is on the disk either way."""
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def commit(self) -> None:
        """What was written is on the disk now."""
        self.conn.commit()

    # ---- the collection ----

    def collection_row(self) -> sqlite3.Row | None:
        """The row of the collection of this store, if it is there."""
        row = self.conn.execute("SELECT * FROM collection WHERE name = ?", (self.collection,)).fetchone()
        return cast("sqlite3.Row | None", row)

    def _write_collection(self, embedding_model: str, chunker: str) -> None:
        """The row of the collection is written down."""
        self.conn.execute(
            "INSERT OR IGNORE INTO collection (name, embedding_model, dims, chunker, schema_version, created_at)"
            " VALUES (?, ?, 0, ?, ?, ?)",
            (self.collection, embedding_model, chunker, SCHEMA_VERSION, time.time()),
        )
        self.conn.commit()

    def _ensure_collection(self) -> None:
        """The collection is there before a document is written into it.

        A collection that was only a place carries no model yet: it is bound
        when the model is known, and the pieces before that are the pieces of
        nobody.
        """
        if self.collection_row() is None:
            self._write_collection("", "")

    def bind(self, embedding_model: str, chunker: str) -> None:
        """The collection is bound to a model and to a cut of the chunker.

        A collection that was made by another model is another collection: the
        vectors of the two are not comparable, and a mixed table is worse than
        two tables.
        """
        row = self.collection_row()
        if row is None:
            self._write_collection(embedding_model, chunker)
            return
        if str(row["embedding_model"]) == "" and str(row["chunker"]) == "":
            """The collection was only a place: it is bound now, for the first time."""
            self.conn.execute(
                "UPDATE collection SET embedding_model = ?, chunker = ? WHERE name = ?",
                (embedding_model, chunker, self.collection),
            )
            self.conn.commit()
            return
        if str(row["embedding_model"]) != embedding_model or str(row["chunker"]) != chunker:
            raise StoreMismatchError(
                f"the collection '{self.collection}' was made by the model "
                f"'{row['embedding_model']}' and the cut '{row['chunker']}', "
                f"and not by '{embedding_model}' and '{chunker}'. "
                "The vectors of the two are not comparable: use another collection, "
                "or a new file."
            )

    def replace(self, embedding_model: str, chunker: str) -> None:
        """The collection is cut again: its pieces go, and the binding is new.

        A collection is bound to the cut that made its pieces. When the cut
        changes, the pieces of the old cut are not the pieces of the new one:
        they go, the documents are read again, and the collection is bound
        to the new cut. The history of the collection stays: it is the
        questions that were asked, and they do not change.
        """
        self.conn.execute(
            "DELETE FROM chunk WHERE document_id IN (SELECT id FROM document WHERE collection = ?)",
            (self.collection,),
        )
        self.conn.execute("DELETE FROM document WHERE collection = ?", (self.collection,))
        self.conn.execute("DELETE FROM chunk_flag WHERE chunk_id NOT IN (SELECT id FROM chunk)")
        self.conn.execute(
            "UPDATE collection SET embedding_model = ?, chunker = ? WHERE name = ?",
            (embedding_model, chunker, self.collection),
        )
        self.conn.commit()

    def set_dims(self, dims: int) -> None:
        """The width of the vectors of the collection, once it is known."""
        if dims <= 0:
            return
        row = self.collection_row()
        if row is None:
            return
        if int(row["dims"]) and int(row["dims"]) != int(dims):
            raise StoreMismatchError(
                f"the collection '{self.collection}' holds vectors of {int(row['dims'])} dimensions, "
                f"and the model gives {int(dims)}."
            )
        self.conn.execute("UPDATE collection SET dims = ? WHERE name = ?", (int(dims), self.collection))
        self.conn.commit()

    # ---- the documents ----

    def document(self, source: str) -> sqlite3.Row | None:
        """The document of a source, if it is in the index."""
        row = self.conn.execute(
            "SELECT * FROM document WHERE collection = ? AND source = ?", (self.collection, source)
        ).fetchone()
        return cast("sqlite3.Row | None", row)

    def put_document(
        self,
        source: str,
        content_hash: str,
        mtime: float = 0.0,
        size: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """The document is written down, and its old pieces are taken away.

        The pieces go before the new ones come: a document is written once,
        never twice.
        """
        row = self.document(source)
        stamp = time.time()
        if row is None:
            self._ensure_collection()
            cursor = self.conn.execute(
                "INSERT INTO document (collection, source, content_hash, mtime, size, metadata, ingested_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    self.collection,
                    source,
                    content_hash,
                    float(mtime),
                    int(size),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    stamp,
                ),
            )
            return int(cursor.lastrowid or 0)
        document_id = int(row["id"])
        self.conn.execute("DELETE FROM chunk WHERE document_id = ?", (document_id,))
        self.conn.execute(
            "UPDATE document SET content_hash = ?, mtime = ?, size = ?, metadata = ?, ingested_at = ? WHERE id = ?",
            (
                content_hash,
                float(mtime),
                int(size),
                json.dumps(metadata or {}, ensure_ascii=False),
                stamp,
                document_id,
            ),
        )
        return document_id

    def delete(self, source: str) -> int:
        """Every piece of a source is taken away. The answer is how many were there."""
        row = self.document(source)
        if row is None:
            return 0
        document_id = int(row["id"])
        count = int(self.conn.execute("SELECT COUNT(*) FROM chunk WHERE document_id = ?", (document_id,)).fetchone()[0])
        self.conn.execute("DELETE FROM document WHERE id = ?", (document_id,))
        self.conn.commit()
        return count

    def sources(self) -> list[dict[str, Any]]:
        """The documents of the index, with the number of their pieces."""
        rows = self.conn.execute(
            "SELECT d.source, COUNT(*) FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND c.ordinal >= 0 GROUP BY d.source ORDER BY d.source",
            (self.collection,),
        ).fetchall()
        return [{"source": str(row[0]), "chunks": int(row[1])} for row in rows]

    def recent_documents(self, limit: int = 5) -> list[dict[str, Any]]:
        """The documents that came in last, the newest first.

        The page names a few documents and not all of them: the ones that
        came in last are the ones the user is working on.
        """
        rows = self.conn.execute(
            "SELECT d.source, d.ingested_at, COUNT(c.id) FROM document d"
            " LEFT JOIN chunk c ON c.document_id = d.id AND c.ordinal >= 0"
            " WHERE d.collection = ? GROUP BY d.source, d.ingested_at"
            " ORDER BY d.ingested_at DESC LIMIT ?",
            (self.collection, int(limit)),
        ).fetchall()
        return [{"source": str(row[0]), "chunks": int(row[2]), "ingested_at": float(row[1])} for row in rows]

    def documents(self) -> list[dict[str, Any]]:
        """The documents of the index, with what is known of where they came from.

        The root is the directory that owns the document: a directory that is
        ingested again knows which of its documents are gone. A document
        without a root is a document nobody owns, and it is never taken away.
        """
        rows = self.conn.execute(
            "SELECT source, content_hash, metadata FROM document WHERE collection = ? ORDER BY source",
            (self.collection,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                metadata = json.loads(str(row[2] or "{}")) or {}
            except (TypeError, ValueError):
                metadata = {}
            out.append(
                {
                    "source": str(row[0]),
                    "content_hash": str(row[1] or ""),
                    "root": str(metadata.get("root") or ""),
                    "path": str(metadata.get("path") or ""),
                }
            )
        return out

    def collections(self) -> list[dict[str, Any]]:
        """Every collection of the file, with the model that made its vectors.

        A collection is bound to a model and to a cut of the chunker: the
        vectors of two collections are not comparable, so they never meet.
        The listing says which model made which, because that is the first
        question when two collections give different answers. It says the
        mirror of each one too: the collections that are written together are
        written together forever.
        """
        rows = self.conn.execute(
            "SELECT c.name, c.embedding_model, c.chunker, c.dims, c.schema_version, c.created_at,"
            " (SELECT COUNT(*) FROM document d WHERE d.collection = c.name),"
            " (SELECT COUNT(*) FROM chunk ch JOIN document d ON d.id = ch.document_id"
            "  WHERE d.collection = c.name AND ch.ordinal >= 0),"
            " (SELECT m.mirror FROM mirror m WHERE m.collection = c.name)"
            " FROM collection c ORDER BY c.created_at, c.name"
        ).fetchall()
        return [
            {
                "name": str(row[0]),
                "embedding_model": str(row[1]),
                "chunker": str(row[2]),
                "dims": int(row[3]),
                "schema_version": int(row[4]),
                "created_at": float(row[5]),
                "documents": int(row[6]),
                "chunks": int(row[7]),
                "mirror": str(row[8] or ""),
            }
            for row in rows
        ]

    # ---- the mirror ----

    def mirror_of(self) -> str:
        """The name of the collection that is the mirror of this one.

        A mirror is another collection that gets the same documents: the two
        are written together, each with the model of its own. The mirror of a
        mirror is the one it came from.
        """
        row = self.conn.execute("SELECT mirror FROM mirror WHERE collection = ?", (self.collection,)).fetchone()
        return str(row[0]) if row else ""

    def set_mirror(self, other: str) -> None:
        """This collection and the other one are mirrors of each other.

        The two are written together from now on: the documents that come
        later go into both, and a document that changes goes into both. Each
        of them keeps the model of its own — the vectors of two models are
        not comparable.
        """
        now = time.time()
        self.conn.execute(
            "INSERT OR REPLACE INTO mirror (collection, mirror, created_at) VALUES (?, ?, ?)",
            (self.collection, other, now),
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO mirror (collection, mirror, created_at) VALUES (?, ?, ?)",
            (other, self.collection, now),
        )
        self.conn.commit()

    def clear_mirror(self) -> None:
        """The mirror of this collection is gone: the two are written apart."""
        other = self.mirror_of()
        self.conn.execute("DELETE FROM mirror WHERE collection = ?", (self.collection,))
        if other:
            self.conn.execute("DELETE FROM mirror WHERE collection = ?", (other,))
        self.conn.commit()

    def count(self) -> int:
        """How many pieces the index holds.

        The parents are not counted: a parent is the context of a piece, not a
        piece of its own. The parents are numbered backwards, and a piece that
        is found is numbered from zero.
        """
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM chunk c JOIN document d ON d.id = c.document_id"
                " WHERE d.collection = ? AND c.ordinal >= 0",
                (self.collection,),
            ).fetchone()[0]
        )

    def dims(self) -> int:
        """The width of the vectors of the index. Zero when the index is empty."""
        row = self.conn.execute(
            "SELECT c.dims FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND c.dims > 0 LIMIT 1",
            (self.collection,),
        ).fetchone()
        return int(row[0]) if row else 0

    # ---- the pieces ----

    def add(self, document_id: int, chunk: Chunk, vector: Any, parent_id: int = 0) -> int:
        """A piece of a document, and the vector of it.

        A parent has no vector of its own: it is the context of the pieces that
        find it, and it is found through them.
        """
        value = unit(vector).astype(np.float32)
        cursor = self.conn.execute(
            "INSERT INTO chunk (document_id, ordinal, parent_id, title, text, search_text, token_count, content_hash, vector, dims)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                int(document_id),
                int(chunk.ordinal),
                int(parent_id) or None,
                chunk.title,
                chunk.text,
                chunk.search_text,
                int(chunk.token_count),
                chunk.content_hash,
                value.tobytes(),
                int(value.size),
            ),
        )
        return int(cursor.lastrowid or 0)

    def parent_text(self, chunk_id: int) -> str:
        """The text of the piece of context a piece belongs to."""
        row = self.conn.execute(
            "SELECT p.text FROM chunk c JOIN chunk p ON p.id = c.parent_id WHERE c.id = ?",
            (int(chunk_id),),
        ).fetchone()
        return str(row[0]) if row else ""

    def parent_id(self, chunk_id: int) -> int:
        """The number of the parent of a piece: zero when the piece has none."""
        row = self.conn.execute("SELECT parent_id FROM chunk WHERE id = ?", (int(chunk_id),)).fetchone()
        return int(row[0]) if row and row[0] else 0

    def marked_parents(self) -> set[int]:
        """The parents that hold a piece which tried to speak for itself.

        The words of such a piece are the words of an injection. A parent that
        holds them is not the context of anything: it would bring the
        injection in with the context.
        """
        rows = self.conn.execute(
            "SELECT DISTINCT c.parent_id FROM chunk c JOIN chunk_flag f ON f.chunk_id = c.id"
            " JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND c.parent_id IS NOT NULL",
            (self.collection,),
        ).fetchall()
        return {int(row[0]) for row in rows}

    def piece(self, source: str, ordinal: int) -> Row | None:
        """The piece of a document at a number: the exact lookup.

        The number is the one the piece has in the document, and it does not
        change when the index is built again.
        """
        row = self.conn.execute(
            "SELECT c.id, c.document_id, d.source, c.ordinal, c.title, c.text, c.parent_id, d.ingested_at"
            " FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND d.source = ? AND c.ordinal = ?",
            (self.collection, source, int(ordinal)),
        ).fetchone()
        return _row(row) if row else None

    def section(self, source: str, path: str) -> list[Row]:
        """The pieces of a section of a document: the path of the headings.

        The path is the breadcrumb of the headings: "设计 > 存储". The pieces
        of the section itself and of the sections under it are the pieces of
        the path.
        """
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, d.source, c.ordinal, c.title, c.text, c.parent_id, d.ingested_at"
            " FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND d.source = ? AND c.ordinal >= 0"
            " AND (c.title = ? OR c.title LIKE ?)"
            " ORDER BY c.ordinal",
            (self.collection, source, path, f"{path} > %"),
        ).fetchall()
        return [_row(row) for row in rows]

    def matrix(self, dims: int = 0) -> tuple[np.ndarray, list[Row]]:
        """The vectors of the pieces of the collection, as one matrix, and their rows.

        The search multiplies this matrix by the vector of the question: one
        call of numpy instead of one call per row. The matrix is the promise
        of the plan — the arithmetic of ten thousand pieces is a millisecond,
        not a second — and it is a promise about the arithmetic, not about
        the machine that reads the rows.

        The width of the vectors wanted may be given; without it the width of
        the collection is used, and the pieces without a vector are left out.
        """
        width = int(dims) or self.dims()
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, d.source, c.ordinal, c.title, c.text, c.parent_id, d.ingested_at, c.vector"
            " FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE c.dims = ? AND d.collection = ?",
            (width, self.collection),
        ).fetchall()
        if not rows:
            return np.zeros((0, 0), dtype=np.float32), []
        vectors = np.frombuffer(b"".join(row[8] for row in rows), dtype=np.float32).reshape(len(rows), -1)
        return vectors, [_row(row) for row in rows]

    def search(
        self,
        vector: Any,
        k: int,
        sources: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        fresh_after: float | None = None,
    ) -> list[tuple[Row, float]]:
        """The pieces that are the closest to a vector: the best first.

        The pieces whose vector has another width are left out: they were made
        by another model, and they are not comparable. The comparison is one
        matrix multiplied by one vector: a loop over the rows would be a call
        of numpy per row, and the index of ten thousand pieces would take a
        second instead of a millisecond.

        The filter of the documents is pushed into the query: the pieces that
        are not wanted are not read at all.
        """
        query = unit(vector)
        where, values = self._filter(sources, metadata, fresh_after)
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, d.source, c.ordinal, c.title, c.text, c.parent_id, d.ingested_at, c.vector"
            " FROM chunk c JOIN document d ON d.id = c.document_id"
            f" WHERE c.dims = ? AND d.collection = ?{where}",
            [int(query.size), self.collection, *values],
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(row[8] for row in rows), dtype=np.float32).reshape(len(rows), -1)
        scores = matrix @ query
        order = np.argsort(-scores, kind="stable")[: int(k)]
        return [(_row(rows[int(at)]), float(scores[int(at)])) for at in order]

    def search_bm25(
        self,
        query: str,
        k: int,
        sources: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        fresh_after: float | None = None,
    ) -> list[tuple[Row, float]]:
        """The pieces that hold the words of the question.

        The words of the question are cut the way the words of the documents
        were cut, or a question in Chinese would find nothing. The parents are
        left out: they are the context, not the pieces.
        """
        asked = search_query(query)
        if not asked:
            return []
        where, values = self._filter(sources, metadata, fresh_after)
        rows = self.conn.execute(
            "SELECT c.id, c.document_id, d.source, c.ordinal, c.title, c.text, c.parent_id, d.ingested_at, bm25(chunk_fts)"
            " FROM chunk_fts JOIN chunk c ON c.id = chunk_fts.rowid"
            " JOIN document d ON d.id = c.document_id"
            f" WHERE chunk_fts MATCH ? AND d.collection = ? AND c.ordinal >= 0{where}"
            " ORDER BY bm25(chunk_fts) LIMIT ?",
            [asked, self.collection, *values, int(k)],
        ).fetchall()
        return [(_row(row), -float(row[8])) for row in rows]

    def _filter(
        self,
        sources: Sequence[str] | None,
        metadata: Mapping[str, Any] | None,
        fresh_after: float | None = None,
    ) -> tuple[str, list[Any]]:
        """The words of a filter of the documents, and their values.

        The filter is a part of the query, not a walk over the pieces that
        were found: a library of a million pieces is still read once.

        The freshness of a document is the time of the file itself: a document
        that was not touched since before the line is not read at all.
        """
        clauses: list[str] = []
        values: list[Any] = []
        if sources:
            names = list(sources)
            clauses.append(f"d.source IN ({','.join('?' for _ in names)})")
            values += names
        if metadata:
            for key in sorted(metadata):
                if not METADATA_KEY.match(key):
                    """A name that is not plain is not asked for: the query of it is not written."""
                    continue
                clauses.append(f"CAST(json_extract(d.metadata, '$.{key}') AS TEXT) = ?")
                values.append(_as_text(metadata[key]))
        if fresh_after is not None:
            clauses.append("d.mtime >= ?")
            values.append(float(fresh_after))
        if not clauses:
            return "", values
        return " AND " + " AND ".join(clauses), values

    # ---- the cache of the embeddings ----

    def cached_vector(self, model: str, content_hash: str) -> list[float] | None:
        """The vector of a text, if it was embedded before."""
        row = self.conn.execute(
            "SELECT vector, dims FROM embedding_cache WHERE model = ? AND content_hash = ?",
            (model, content_hash),
        ).fetchone()
        if row is None:
            return None
        value = np.frombuffer(row[0], dtype=np.float32)
        if int(row[1]) != int(value.size):
            return None
        return [float(number) for number in value]

    def put_vector(self, model: str, content_hash: str, vector: Any) -> None:
        """The vector of a text is kept, so that the text is never embedded twice."""
        value = unit(vector).astype(np.float32)
        self.conn.execute(
            "INSERT OR REPLACE INTO embedding_cache (model, content_hash, vector, dims, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (model, content_hash, value.tobytes(), int(value.size), time.time()),
        )

    # ---- the flags ----

    def flag(self, chunk_id: int, rule: str) -> None:
        """A piece is marked: it tried to speak for itself.

        The mark is a rule and a time, and it stays in the index: the audit
        of what was found and what was let through.
        """
        self.conn.execute(
            "INSERT OR REPLACE INTO chunk_flag (chunk_id, rule, at) VALUES (?, ?, ?)",
            (int(chunk_id), str(rule), time.time()),
        )

    def flags(self) -> dict[int, list[str]]:
        """The pieces that are marked, and the rules that marked them."""
        rows = self.conn.execute(
            "SELECT f.chunk_id, f.rule FROM chunk_flag f JOIN chunk c ON c.id = f.chunk_id"
            " JOIN document d ON d.id = c.document_id WHERE d.collection = ?",
            (self.collection,),
        ).fetchall()
        marked: dict[int, list[str]] = {}
        for row in rows:
            marked.setdefault(int(row[0]), []).append(str(row[1]))
        return marked

    def identifiers(self) -> set[str]:
        """The names of every piece of the collection.

        The name of a piece is the same wherever it is asked for: the number
        of the piece in the document and the collection it belongs to. The
        names are what a citation is checked against.

        The names are kept until the index changes: a question is asked more
        often than an index is written.
        """
        return set(self._names())

    def _names(self) -> dict[str, tuple[str, int]]:
        """The name of every piece of the collection, and the row behind it.

        The name of a piece is the digest of the row it stands for, so the
        row behind a name is found by digesting the rows and looking for the
        one that gives the name back. The digests are made once and kept
        until the index changes: a click on a citation is a question of its
        own, and it is asked more often than an index is written.

        The index is watched by two things: how many pieces it holds, and how
        many rows this connection has changed. A document that is written
        again may hold the same number of pieces and stand somewhere else,
        and the names have to follow it.
        """
        stamp = (self.count(), int(self.conn.total_changes))
        cached = getattr(self, "_name_cache", None)
        if cached is not None and cached[0] == stamp:
            return cast("dict[str, tuple[str, int]]", cached[1])
        rows = self.conn.execute(
            "SELECT d.source, c.ordinal FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND c.ordinal >= 0",
            (self.collection,),
        ).fetchall()
        names = {identifier(str(row[0]), int(row[1]), self.collection): (str(row[0]), int(row[1])) for row in rows}
        self._name_cache = (stamp, names)
        return names

    def piece_of_identifier(self, name: str) -> Row | None:
        """The piece a name points at: the piece behind a citation.

        The name of a piece is the digest of its row, so the row is found by
        the names of the collection. A name that names nothing is a name the
        model made up, and there is no piece behind it.
        """
        found = self._names().get(str(name))
        if found is None:
            return None
        return self.piece(found[0], found[1])

    def identifiers_of(self, source: str) -> set[str]:
        """The names of the pieces of one document.

        The annotations of the golden set name documents, not pieces: the
        evaluation has to know which pieces belong to a document before it
        can say whether the right one was recalled.
        """
        rows = self.conn.execute(
            "SELECT c.ordinal FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND d.source = ?",
            (self.collection, source),
        ).fetchall()
        return {identifier(str(source), int(row[0]), self.collection) for row in rows}

    def pieces_of(self, source: str) -> list[dict[str, Any]]:
        """The pieces of one document: their names, their sections and their text.

        The evaluation needs to know which pieces are about the question: the
        annotation names a section, and a section is the path of the headings
        above a piece.
        """
        rows = self.conn.execute(
            "SELECT c.ordinal, c.title, c.text FROM chunk c JOIN document d ON d.id = c.document_id"
            " WHERE d.collection = ? AND d.source = ? AND c.ordinal >= 0"
            " ORDER BY c.ordinal",
            (self.collection, source),
        ).fetchall()
        return [
            {
                "id": identifier(str(source), int(row[0]), self.collection),
                "ordinal": int(row[0]),
                "title": str(row[1]),
                "text": str(row[2]),
            }
            for row in rows
        ]

    def write_run(self, run: Run) -> int:
        """The record of one answer is written down.

        The run table is the history of the agent: which question was asked,
        which road it took, how long it took, what it cost and what it said.
        The money of a run is written as it is: `None` when it is unknown.
        The words of the answer are written too: a history that cannot be read
        back is a ledger, and the page wants a talk.
        """
        cursor = self.conn.execute(
            "INSERT INTO run (trace, collection, question, started_at, latency_ms, tokens,"
            " cost, priced, route, stages, manifest, citations, answer, session)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run.trace,
                self.collection,
                run.question,
                float(run.started_at),
                int(run.latency_ms),
                int(run.tokens),
                None if run.cost is None else float(run.cost),
                1 if run.priced else 0,
                run.route,
                json.dumps(run.stages, ensure_ascii=False),
                json.dumps(run.manifest, ensure_ascii=False),
                json.dumps(run.citations, ensure_ascii=False),
                run.answer,
                run.session,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid or 0)

    def name_the_run(self, trace: str, session: str) -> None:
        """The conversation an answer belongs to is written down.

        The agent writes the answer before it knows which conversation it
        was asked in: the session belongs to the one who asked — the page
        with its cookie, the command line with its name — and it is written
        here, after the fact.
        """
        self.conn.execute(
            "UPDATE run SET session = ? WHERE trace = ? AND collection = ?",
            (
                str(session),
                str(trace),
                self.collection,
            ),
        )
        self.conn.commit()

    def runs(self, limit: int = 20) -> list[Run]:
        """The last answers of the agent, the newest first."""
        rows = self.conn.execute(
            "SELECT trace, question, started_at, latency_ms, tokens, cost, priced, route,"
            " stages, manifest, citations, answer, session FROM run WHERE collection = ?"
            " ORDER BY id DESC LIMIT ?",
            (self.collection, int(limit)),
        ).fetchall()
        return [self._run(row) for row in rows]

    def run_of(self, trace: str) -> Run | None:
        """The run of the history that has this name, or None.

        The name is looked up in this collection only: a trace of another
        collection is not a run of this one.
        """
        row = self.conn.execute(
            "SELECT trace, question, started_at, latency_ms, tokens, cost, priced, route,"
            " stages, manifest, citations, answer, session FROM run WHERE trace = ? AND collection = ?"
            " ORDER BY id DESC LIMIT 1",
            (str(trace), self.collection),
        ).fetchone()
        return self._run(row) if row is not None else None

    def _run(self, row: Any) -> Run:
        """A row of the history, as a run."""
        return Run(
            trace=str(row[0]),
            question=str(row[1]),
            started_at=float(row[2]),
            latency_ms=int(row[3]),
            tokens=int(row[4]),
            cost=None if row[5] is None else float(row[5]),
            priced=bool(row[6]),
            route=str(row[7]),
            stages=_plain(row[8], {}),
            manifest=_plain(row[9], {}),
            citations=_plain(row[10], []),
            answer=str(row[11] or ""),
            session=str(row[12] or "") if len(row) > 12 else "",
        )

    def series(self, limit: int = 20, gap: float = SERIES_GAP) -> list[Series]:
        """The conversations of the collection: one row per series of questions.

        A series is a conversation when the question came with one — the talk
        of the page, the talk of the command line — and a burst of questions
        when it did not: the questions that were asked close to each other at
        the terminal belong to the same sitting.

        The name of a series is its first question: that is what the reader
        remembers a conversation by, and it is what the history shows.
        """
        rows = self.conn.execute(
            "SELECT trace, session, question, started_at, latency_ms, tokens, cost, priced, route"
            " FROM run WHERE collection = ? ORDER BY started_at, id",
            (self.collection,),
        ).fetchall()
        pools: dict[str, list[Any]] = {}
        for row in rows:
            pools.setdefault(str(row["session"] or ""), []).append(row)
        groups: list[Series] = []
        for session, pool in pools.items():
            current: Series | None = None
            for row in pool:
                when = float(row["started_at"])
                trace = str(row["trace"])
                if current is None or (not session and when - current.updated_at > gap):
                    """A new series: the questions of the terminal that were
                    asked far apart from each other are two sittings."""
                    current = Series(
                        name=str(row["question"]),
                        count=1,
                        started_at=when,
                        updated_at=when,
                        session=session,
                        trace=trace,
                        traces=[trace],
                        cost=0.0,
                    )
                    groups.append(current)
                    current = _with_the_facts_of(current, row)
                    continue
                current.traces.append(trace)
                current.count = len(current.traces)
                current.updated_at = when
                _with_the_facts_of(current, row)
        groups.sort(key=lambda one: one.updated_at, reverse=True)
        return groups[: int(limit)]

    # ---- the talk ----

    def talk(self, session: str) -> str:
        """The talk of a session, as it was written down.

        An empty text is a session that has not talked yet: the talk of a
        session is read in this collection only, and a session of another
        collection is not a session of this one.
        """
        row = self.conn.execute(
            "SELECT body FROM talk WHERE collection = ? AND session = ?",
            (self.collection, str(session or "")),
        ).fetchone()
        if row is None:
            return ""
        return str(row["body"] or "")

    def write_talk(self, session: str, body: str) -> None:
        """The talk of a session is written down.

        The body is the text of the talk: the module of the talk writes it and
        the store only holds it. Writing it again writes over it: a session
        has one talk, and the newest of it is the true one.
        """
        self.conn.execute(
            "INSERT INTO talk (collection, session, body, updated_at) VALUES (?, ?, ?, ?)"
            " ON CONFLICT(collection, session) DO UPDATE SET body = excluded.body,"
            " updated_at = excluded.updated_at",
            (self.collection, str(session or ""), str(body or ""), time.time()),
        )
        self.conn.commit()
