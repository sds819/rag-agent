"""The index of the third shape: collections, cascades, the cache, and the words."""

import numpy as np
import pytest

from rag_agent.chunk import Chunk, identifier
from rag_agent.store import SCHEMA_VERSION, Run, Store, StoreMismatchError
from rag_agent.tokenize import search_text, terms


@pytest.fixture
def store(tmp_path):
    """An index of its own."""
    return Store(tmp_path / "index.db")


def _piece(store: Store, source: str, ordinal: int, text: str, vector) -> int:
    document_id = store.put_document(source, f"hash-{source}")
    return store.add(document_id, Chunk(source=source, ordinal=ordinal, text=text, title="A title"), vector)


def test_the_schema_says_which_version_it_is(store):
    row = store.collection_row()
    assert row is None
    store.bind("openai/a-model", "char-800/120")

    row = store.collection_row()
    assert int(row["schema_version"]) == SCHEMA_VERSION
    assert str(row["embedding_model"]) == "openai/a-model"


def test_a_collection_is_bound_to_its_model(store):
    store.bind("openai/a-model", "char-800/120")

    with pytest.raises(StoreMismatchError) as error:
        store.bind("openai/another-model", "char-800/120")

    assert "another-model" in str(error.value)


def test_a_collection_is_bound_to_its_cut(store):
    store.bind("openai/a-model", "char-800/120")

    with pytest.raises(StoreMismatchError):
        store.bind("openai/a-model", "token-160/40")


def test_the_width_of_the_vectors_of_a_collection_is_kept(store):
    store.bind("openai/a-model", "char-800/120")
    store.set_dims(1024)

    assert int(store.collection_row()["dims"]) == 1024


def test_the_pieces_of_a_document_go_with_it(store):
    """The cascade: a document that is taken away takes its pieces with it."""
    _piece(store, "a.md", 0, "one", [1.0, 0.0])
    _piece(store, "a.md", 1, "two", [0.0, 1.0])
    _piece(store, "b.md", 0, "three", [0.5, 0.5])

    store.delete("a.md")

    assert store.count() == 1
    assert store.sources() == [{"source": "b.md", "chunks": 1}]


def test_the_search_of_the_matrix_is_the_search_of_the_rows(store):
    """One matrix multiplied by one vector: the same answer, and fast."""
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(200, 16)).astype(np.float32)
    for at in range(200):
        _piece(store, f"doc-{at}.md", 0, f"piece {at}", vectors[at])

    query = vectors[3] / np.linalg.norm(vectors[3])

    hits = store.search(query, 5)

    assert hits[0][0].text == "piece 3"
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_a_chinese_question_finds_a_chinese_piece(store):
    """The words of a question are cut the way the words of a document are."""
    document_id = store.put_document("doc.md", "hash")
    body = "这一段讲的是重排模型，以及它在哪里一层。"
    store.add(
        document_id,
        Chunk(source="doc.md", ordinal=0, text=body, title="", search_text=search_text(body)),
        [1.0, 0.0],
    )
    store.commit()

    hits = store.search_bm25("重排", 5)

    assert hits and hits[0][0].text == body


def test_the_words_of_a_question_are_the_words_of_the_document(store):
    """One function cuts both: that is the rule, and this is the test of it."""
    body = "重排模型在哪里一层？"
    document_id = store.put_document("doc.md", "hash")
    store.add(
        document_id,
        Chunk(source="doc.md", ordinal=0, text=body, title="", search_text=search_text(body)),
        [1.0, 0.0],
    )
    store.commit()

    asked = terms("重排")
    held = search_text(body).split()

    assert asked and set(asked) <= set(held)


def test_a_vector_is_embedded_only_once(store):
    """The cache: the same text is never paid for twice."""
    store.put_vector("openai/a-model", "hash-1", [1.0, 0.0])

    assert store.cached_vector("openai/a-model", "hash-1") == pytest.approx([1.0, 0.0])
    assert store.cached_vector("openai/a-model", "hash-2") is None
    assert store.cached_vector("openai/another-model", "hash-1") is None


def test_two_collections_live_side_by_side(tmp_path):
    """The vectors of two models are not comparable: they are in two tables."""
    one = Store(tmp_path / "index.db", "one")
    other = Store(tmp_path / "index.db", "other")

    document_id = one.put_document("a.md", "hash")
    one.add(document_id, Chunk(source="a.md", ordinal=0, text="one", title=""), [1.0, 0.0])
    one.commit()
    other.put_document("a.md", "hash")
    other.commit()

    assert one.count() == 1
    assert other.count() == 0


def test_a_parent_is_not_a_piece_of_its_own(store):
    """The parent is the context of the pieces; it is not found by itself."""
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(document_id, Chunk(source="a.md", ordinal=-1, text="the parent", title=""), [])
    store.add(document_id, Chunk(source="a.md", ordinal=0, text="the child", title=""), [1.0, 0.0], parent_id)
    store.commit()

    assert store.count() == 1
    assert store.search([1.0, 0.0], 5)[0][0].text == "the child"


def test_the_text_of_the_parent_is_kept(store):
    """A small piece finds the place; the big piece gives the context."""
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(document_id, Chunk(source="a.md", ordinal=-1, text="the parent", title=""), [])
    child_id = store.add(
        document_id, Chunk(source="a.md", ordinal=0, text="the child", title=""), [1.0, 0.0], parent_id
    )
    store.commit()

    assert store.parent_text(child_id) == "the parent"


def test_the_parents_are_not_found_by_their_words(store):
    """The words of a parent are the words of its children: the children are the ones found."""
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(
        document_id, Chunk(source="a.md", ordinal=-1, text="重排模型", title="", search_text="重排 模型"), []
    )
    store.add(
        document_id,
        Chunk(source="a.md", ordinal=0, text="the child", title="", search_text="重排 模型"),
        [1.0, 0.0],
        parent_id,
    )
    store.commit()

    hits = store.search_bm25("重排", 5)

    assert [hit[0].text for hit in hits] == ["the child"]


def test_the_filter_of_the_documents_is_pushed_into_the_query(store):
    """The pieces of the documents that are not wanted are not read at all."""
    one = store.put_document("a.md", "hash-a", metadata={"kind": "note"})
    store.add(one, Chunk(source="a.md", ordinal=0, text="one", title=""), [1.0, 0.0])
    two = store.put_document("b.md", "hash-b", metadata={"kind": "letter"})
    store.add(two, Chunk(source="b.md", ordinal=0, text="two", title=""), [0.0, 1.0])
    store.commit()

    by_source = store.search([1.0, 0.0], 10, sources=["a.md"])
    by_metadata = store.search([1.0, 0.0], 10, metadata={"kind": "letter"})

    assert [hit[0].source for hit in by_source] == ["a.md"]
    assert [hit[0].source for hit in by_metadata] == ["b.md"]


def test_the_filter_of_the_words_is_pushed_into_the_query(store):
    """The words of the question are asked of the documents that are wanted."""
    document_id = store.put_document("a.md", "hash", metadata={"kind": "note"})
    store.add(
        document_id,
        Chunk(source="a.md", ordinal=0, text="重排模型", title="", search_text=search_text("重排模型")),
        [1.0, 0.0],
    )
    store.commit()

    hits = store.search_bm25("重排", 5, metadata={"kind": "letter"})

    assert hits == []


def test_a_piece_that_tries_to_speak_for_itself_is_marked(store):
    """The mark is written down: it is the audit of what was let through."""
    document_id = store.put_document("a.md", "hash")
    chunk_id = store.add(document_id, Chunk(source="a.md", ordinal=0, text="one", title=""), [1.0, 0.0])

    store.flag(chunk_id, "ignore_previous")

    assert store.flags() == {chunk_id: ["ignore_previous"]}


def test_the_marks_go_with_the_pieces_that_are_taken_away(store):
    """A piece that is taken away takes its mark with it."""
    document_id = store.put_document("a.md", "hash")
    chunk_id = store.add(document_id, Chunk(source="a.md", ordinal=0, text="one", title=""), [1.0, 0.0])
    store.flag(chunk_id, "ignore_previous")
    store.commit()

    store.delete("a.md")

    assert store.flags() == {}


def test_the_names_of_the_pieces_are_the_names_of_the_index(store):
    """The names are what a citation is checked against."""
    document_id = store.put_document("a.md", "hash")
    store.add(document_id, Chunk(source="a.md", ordinal=0, text="one", title=""), [1.0, 0.0])
    store.commit()

    assert store.identifiers() == {identifier("a.md", 0, "default")}


def test_the_old_documents_are_not_read(store):
    """The freshness of a document is the time of the file itself."""
    old = store.put_document("old.md", "hash-old", mtime=100.0)
    store.add(old, Chunk(source="old.md", ordinal=0, text="one", title=""), [1.0, 0.0])
    new = store.put_document("new.md", "hash-new", mtime=1000.0)
    store.add(new, Chunk(source="new.md", ordinal=0, text="two", title=""), [0.0, 1.0])
    store.commit()

    hits = store.search([1.0, 0.0], 10, fresh_after=500.0)

    assert [hit[0].source for hit in hits] == ["new.md"]


def test_the_parent_of_a_marked_piece_is_known(store):
    """A parent that holds a marked piece is a parent that is not to be used."""
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(document_id, Chunk(source="a.md", ordinal=-1, text="the parent", title=""), [])
    child_id = store.add(
        document_id, Chunk(source="a.md", ordinal=0, text="the child", title=""), [1.0, 0.0], parent_id
    )
    other_id = store.add(
        document_id, Chunk(source="a.md", ordinal=1, text="the other", title=""), [0.0, 1.0], parent_id
    )
    store.flag(child_id, "ignore_previous")
    store.commit()

    assert store.marked_parents() == {parent_id}
    assert store.parent_id(child_id) == parent_id
    assert store.parent_id(other_id) == parent_id


def test_a_collection_that_is_cut_again_forgets_its_pieces(store):
    """The pieces of the old cut go, and the binding is new."""
    document_id = store.put_document("a.md", "hash")
    store.add(document_id, Chunk(source="a.md", ordinal=0, text="the piece", title=""), [1.0, 0.0])
    store.commit()

    store.replace("another-model", "token-new-cut")

    assert store.count() == 0
    assert str(store.collection_row()["chunker"]) == "token-new-cut"
    assert str(store.collection_row()["embedding_model"]) == "another-model"


def test_the_history_of_a_collection_that_is_cut_again_stays(store):
    """The questions that were asked do not change: only the pieces do."""
    document_id = store.put_document("a.md", "hash")
    store.add(document_id, Chunk(source="a.md", ordinal=0, text="the piece", title=""), [1.0, 0.0])
    store.write_run(
        Run(
            trace="abc123",
            question="the question",
            started_at=1.0,
            latency_ms=10,
            tokens=100,
            cost=None,
            priced=False,
            route="single",
            stages={},
            manifest={},
            citations=[],
            answer="the answer",
            session="",
        )
    )
    store.commit()

    store.replace("another-model", "token-new-cut")

    assert len(store.runs()) == 1
