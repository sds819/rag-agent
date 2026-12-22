"""The two stages of the search: the vector recalls, the model reranks."""

import pytest

from rag_agent.chunk import Chunk, identifier
from rag_agent.protocols import Usage
from rag_agent.retrieve import Retriever
from rag_agent.store import Store
from tests.rag_agent.fakes import FakeEmbedder, FakeReranker

CAT = [1.0, 0.0, 0.0, 0.0]
DOG = [0.0, 1.0, 0.0, 0.0]


@pytest.fixture
def store(tmp_path):
    """An index with two pieces in it."""
    store = Store(tmp_path / "index.db")
    for source, text, title, vector in (
        ("a.md", "the cat sleeps", "A", CAT),
        ("b.md", "the dog runs", "B", DOG),
    ):
        document_id = store.put_document(source, f"hash-{source}")
        store.add(document_id, Chunk(source=source, ordinal=0, text=text, title=title), vector)
    store.commit()
    return store


@pytest.fixture
def embedder():
    """A model that knows the two texts of the index."""
    return FakeEmbedder({"the cat sleeps": CAT, "the dog runs": DOG})


def test_the_pieces_are_the_ones_that_are_the_closest(store, embedder):
    retriever = Retriever(store, embedder, None)

    passages = retriever.retrieve("the cat sleeps")

    assert passages[0].text == "the cat sleeps"


def test_the_reranker_says_the_order(store, embedder):
    """The vector says one thing, the model says another: the model wins."""
    retriever = Retriever(store, embedder, FakeReranker(word="dog"))

    passages = retriever.retrieve("the cat sleeps")

    assert passages[0].text == "the dog runs"


def test_without_a_reranker_the_vector_says_the_order(store, embedder):
    retriever = Retriever(store, embedder, None)

    passages = retriever.retrieve("the cat sleeps")

    assert passages[0].text == "the cat sleeps"


def test_the_score_of_the_vector_is_kept(store, embedder):
    """The reranker gives its own score; the score of the vector is not lost."""
    retriever = Retriever(store, embedder, FakeReranker(word="dog"))

    passages = retriever.retrieve("the cat sleeps")
    cat = next(passage for passage in passages if passage.text == "the cat sleeps")

    assert cat.vector_score == pytest.approx(1.0, abs=1e-5)
    assert cat.score == pytest.approx(0.1, abs=1e-5)


def test_an_empty_question_finds_nothing(store, embedder):
    retriever = Retriever(store, embedder, None)

    assert retriever.retrieve("   ") == []


def test_only_the_asked_number_of_pieces_is_given(store, embedder):
    retriever = Retriever(store, embedder, None, top_n=1)

    assert len(retriever.retrieve("the cat sleeps")) == 1


def test_a_reranker_that_answers_for_half_does_not_mix_the_scales(store, embedder):
    """The score of the vector and the score of the reranker are not added up."""

    class Half(FakeReranker):
        def rerank(self, query, documents):
            ranked, _ = super().rerank(query, documents)
            return ranked[:1], Usage(cost=0.0)

    retriever = Retriever(store, embedder, Half(word="dog"))

    passages = retriever.retrieve("the cat sleeps")

    answered = [passage for passage in passages if passage.rerank_score is not None]
    silent = [passage for passage in passages if passage.rerank_score is None]
    assert len(answered) == 1 and len(silent) == 1
    """The piece the reranker did not answer for comes after the one it did."""
    assert passages[0].rerank_score is not None


def test_the_pieces_have_a_name_that_does_not_change(store, embedder):
    retriever = Retriever(store, embedder, None)

    passages = retriever.retrieve("the cat sleeps")

    assert passages[0].identifier
    assert passages[0].identifier == identifier("a.md", 0)
