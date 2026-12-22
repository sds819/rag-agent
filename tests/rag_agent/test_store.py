"""The index: the documents, their pieces, and the search over them."""

import pytest

from rag_agent.chunk import Chunk
from rag_agent.store import Store


@pytest.fixture
def store(tmp_path):
    """An index of its own."""
    return Store(tmp_path / "index.db")


def _piece(store: Store, source: str, ordinal: int, text: str, vector) -> int:
    document_id = store.put_document(source, f"hash-{source}")
    return store.add(document_id, Chunk(source=source, ordinal=ordinal, text=text, title="A title"), vector)


def test_a_piece_is_written_and_read(store):
    _piece(store, "doc.md", 0, "the text", [1.0, 0.0, 0.0, 0.0])

    assert store.count() == 1
    assert store.sources() == [{"source": "doc.md", "chunks": 1}]


def test_the_search_finds_the_closest_piece(store):
    _piece(store, "a.md", 0, "far", [1.0, 0.0, 0.0, 0.0])
    _piece(store, "b.md", 0, "near", [0.0, 1.0, 0.0, 0.0])

    hits = store.search([0.0, 1.0, 0.0, 0.0], 2)

    assert hits[0][0].text == "near"
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)


def test_the_search_gives_the_best_first(store):
    _piece(store, "a.md", 0, "far", [1.0, 0.0])
    _piece(store, "b.md", 0, "near", [0.9, 0.1])

    hits = store.search([1.0, 0.0], 2)

    assert [hit[0].text for hit in hits] == ["far", "near"]


def test_a_vector_of_another_width_is_left_out(store):
    _piece(store, "a.md", 0, "old", [1.0, 0.0])
    _piece(store, "b.md", 0, "new", [1.0, 0.0, 0.0])

    hits = store.search([1.0, 0.0], 5)

    assert [hit[0].text for hit in hits] == ["old"]


def test_the_search_of_an_empty_index_finds_nothing(store):
    assert store.search([1.0, 0.0], 5) == []


def test_a_source_is_taken_away(store):
    _piece(store, "a.md", 0, "one", [1.0, 0.0])
    _piece(store, "b.md", 0, "two", [0.0, 1.0])

    assert store.delete("a.md") == 1
    assert store.count() == 1
    assert store.sources() == [{"source": "b.md", "chunks": 1}]


def test_the_width_of_the_vectors_of_the_index(store):
    assert store.dims() == 0
    _piece(store, "a.md", 0, "one", [1.0, 0.0, 0.0])

    assert store.dims() == 3


def test_the_collections_of_the_file_are_listed_with_their_models(tmp_path):
    """A collection is bound to the model that made its vectors."""
    path = tmp_path / "index.db"
    green = Store(path, "green")
    green.bind("openai/green", "token-160-800-40")
    green.put_document("a.md", "hash")
    green.close()
    blue = Store(path, "blue")
    blue.bind("openai/blue", "token-160-800-40")
    blue.close()

    store = Store(path)
    rows = store.collections()

    assert [row["name"] for row in rows] == ["green", "blue"]
    assert rows[0]["embedding_model"] == "openai/green"
    assert rows[0]["documents"] == 1
    assert rows[1]["documents"] == 0
    store.close()


def test_two_collections_keep_their_vectors_apart(tmp_path):
    """The vectors of two models are not comparable, and they never meet."""
    path = tmp_path / "index.db"
    green = Store(path, "green")
    green.bind("openai/green", "token-160-800-40")
    green.put_document("a.md", "hash")
    green.close()

    blue = Store(path, "blue")
    blue.bind("openai/blue", "token-160-800-40")
    blue.put_document("b.md", "hash")
    blue.close()

    store = Store(path, "green")
    assert store.sources() == []
    store.close()
    other = Store(path, "blue")
    assert other.sources() == []
    other.close()
