"""An index of the old shape becomes an index of the new one."""

import sqlite3

import numpy as np
import pytest

from rag_agent.migrate import migrate
from rag_agent.store import Store

OLD_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    source  TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    title   TEXT NOT NULL DEFAULT '',
    text    TEXT NOT NULL,
    vector  BLOB NOT NULL,
    dims    INTEGER NOT NULL
);
"""


def _old_index(path, rows):
    """An index of the old shape: pieces and their vectors."""
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA)
    for source, ordinal, title, text, vector in rows:
        conn.execute(
            "INSERT INTO chunks (source, ordinal, title, text, vector, dims) VALUES (?, ?, ?, ?, ?, ?)",
            (source, ordinal, title, text, np.asarray(vector, dtype=np.float32).tobytes(), len(vector)),
        )
    conn.commit()
    conn.close()


def test_the_pieces_of_the_old_index_are_brought_over(tmp_path):
    old = tmp_path / "old.db"
    new = tmp_path / "new.db"
    _old_index(old, [("a.md", 0, "A", "the cat sleeps", [1.0, 0.0])])

    count = migrate(old, new, "default", "openai/a-model", "char-800/120")

    assert count == 1
    store = Store(new, "default")
    try:
        assert store.count() == 1
        assert store.sources() == [{"source": "a.md", "chunks": 1}]
    finally:
        store.close()


def test_the_vectors_are_carried_over_and_not_embedded_again(tmp_path):
    """Nothing is paid for a second time: the vectors of the old index are kept."""
    old = tmp_path / "old.db"
    new = tmp_path / "new.db"
    _old_index(old, [("a.md", 0, "A", "the cat sleeps", [1.0, 0.0])])

    migrate(old, new, "default", "openai/a-model", "char-800/120")

    store = Store(new, "default")
    try:
        hits = store.search([1.0, 0.0], 5)
    finally:
        store.close()
    assert hits and hits[0][0].text == "the cat sleeps"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_the_words_of_the_old_pieces_are_cut_again(tmp_path):
    """The Chinese of an old piece becomes pairs of two characters."""
    old = tmp_path / "old.db"
    new = tmp_path / "new.db"
    _old_index(old, [("a.md", 0, "", "重排模型在哪里一层？", [1.0, 0.0])])

    migrate(old, new, "default", "openai/a-model", "char-800/120")

    store = Store(new, "default")
    try:
        hits = store.search_bm25("重排", 5)
    finally:
        store.close()
    assert hits and hits[0][0].text == "重排模型在哪里一层？"


def test_an_index_is_not_migrated_into_itself(tmp_path):
    old = tmp_path / "old.db"
    _old_index(old, [("a.md", 0, "A", "text", [1.0, 0.0])])

    with pytest.raises(RuntimeError):
        migrate(old, old, "default", "openai/a-model", "char-800/120")


def test_a_file_that_is_not_an_index_is_refused(tmp_path):
    other = tmp_path / "not.db"
    other.write_text("hello", encoding="utf-8")

    with pytest.raises(RuntimeError):
        migrate(other, tmp_path / "new.db", "default", "openai/a-model", "char-800/120")
