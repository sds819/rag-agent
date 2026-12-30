"""The two stages of the search: the vector recalls, the model reranks."""

import pytest

from rag_agent.chunk import Chunk, identifier
from rag_agent.protocols import Usage
from rag_agent.retrieve import Retriever
from rag_agent.store import Store
from rag_agent.tokenize import search_text
from tests.rag_agent.fakes import FakeEmbedder, FakeReranker

CAT = [1.0, 0.0, 0.0, 0.0]
DOG = [0.0, 1.0, 0.0, 0.0]
ALPHA = [1.0, 0.0, 0.0, 0.0]
BETA = [0.0, 1.0, 0.0, 0.0]
GAMMA = [0.0, 0.0, 1.0, 0.0]
DELTA = [0.0, 0.0, 0.0, 1.0]
EPSILON = [0.0, 0.0, 0.0, -1.0]


@pytest.fixture
def store(tmp_path):
    """An index with two pieces in it."""
    store = Store(tmp_path / "index.db")
    for source, text, title, vector in (
        ("a.md", "the cat sleeps", "A", CAT),
        ("b.md", "the dog runs", "B", DOG),
    ):
        document_id = store.put_document(source, f"hash-{source}")
        store.add(
            document_id,
            Chunk(source=source, ordinal=0, text=text, title=title, search_text=search_text(text)),
            vector,
        )
    store.commit()
    return store


@pytest.fixture
def embedder():
    """A model that knows the two texts of the index."""
    return FakeEmbedder({"the cat sleeps": CAT, "the dog runs": DOG})


@pytest.fixture
def many(tmp_path):
    """An index with five pieces in it, each with a vector of its own."""
    store = Store(tmp_path / "many.db")
    for source, text, vector in (
        ("alpha.md", "alpha", ALPHA),
        ("beta.md", "beta", BETA),
        ("gamma.md", "gamma", GAMMA),
        ("delta.md", "delta", DELTA),
        ("epsilon.md", "epsilon", EPSILON),
    ):
        document_id = store.put_document(source, f"hash-{source}")
        store.add(
            document_id,
            Chunk(source=source, ordinal=0, text=text, title=source, search_text=search_text(text)),
            vector,
        )
    store.commit()
    return store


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


def test_the_reranker_reads_the_name_of_the_piece(store, embedder):
    """The name of a piece is part of it: the model that orders it reads the name."""
    reranker = FakeReranker(word="dog")
    retriever = Retriever(store, embedder, reranker)

    retriever.retrieve("the cat sleeps")

    documents = reranker.calls[0][1]
    assert documents[0].startswith("[《a》 > A]")
    assert documents[0].endswith("the cat sleeps")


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
    assert passages[0].identifier == identifier("a.md", 0, "default")


def test_the_word_road_finds_what_the_vector_road_misses(store):
    """The vector of the question says nothing about the dog: the words do."""
    retriever = Retriever(store, FakeEmbedder({"dog": CAT}))

    passages = retriever.retrieve("dog")

    assert passages[0].text == "the dog runs"


def test_the_vector_road_finds_what_the_word_road_misses(store, embedder):
    """The words of the question are in no piece: the vector speaks alone."""
    retriever = Retriever(store, embedder)

    passages = retriever.retrieve("这只猫")

    assert passages[0].text == "the cat sleeps"
    assert "no_words" in retriever.degraded


def test_the_two_roads_are_fused(store, embedder):
    """The pieces of the two roads are put together, and the best of them wins."""
    retriever = Retriever(store, embedder)

    passages = retriever.retrieve("the cat sleeps")

    cat = next(passage for passage in passages if passage.text == "the cat sleeps")
    assert cat.fused_score > 0.0
    assert cat.vector_score > 0.0


def test_the_reranker_is_asked_when_the_two_roads_do_not_agree(many):
    """The roads disagree, so the model is asked to say the order."""
    reranker = FakeReranker(word="epsilon")
    retriever = Retriever(many, FakeEmbedder({"epsilon": ALPHA}), reranker, conditional=True)

    retriever.retrieve("epsilon")

    assert reranker.calls


def test_the_reranker_is_left_out_when_the_two_roads_agree(many):
    """The roads put the same piece first: the money of the reranker is saved."""
    reranker = FakeReranker(word="alpha")
    retriever = Retriever(many, FakeEmbedder({"alpha": ALPHA}), reranker, conditional=True)

    retriever.retrieve("alpha")

    assert not reranker.calls


def test_the_reranker_is_asked_even_when_the_roads_agree(many):
    """The conditional way is off by default: the sharpest thing the agent has is used."""
    reranker = FakeReranker(word="alpha")
    retriever = Retriever(many, FakeEmbedder({"alpha": ALPHA}), reranker)

    retriever.retrieve("alpha")

    assert reranker.calls


def test_the_search_says_that_it_is_degraded(store, embedder):
    """No rerank model: the answer says that the order is the fusion's."""
    retriever = Retriever(store, embedder, None)

    retriever.retrieve("the cat sleeps")

    assert "no_rerank" in retriever.degraded


def test_the_filter_of_the_documents_is_pushed_into_the_query(store, embedder):
    """The pieces that are not wanted are not read at all."""
    retriever = Retriever(store, embedder, None, sources=["a.md"])

    passages = retriever.retrieve("the cat sleeps")

    assert [passage.source for passage in passages] == ["a.md"]


def test_a_piece_that_tries_to_speak_for_itself_does_not_lead(many):
    """The third wall: the piece is marked, and the search puts it lower."""
    row = many.search([1.0, 0.0, 0.0, 0.0], 1)[0][0]
    many.flag(int(row.id), "ignore_previous")
    many.commit()

    retriever = Retriever(many, FakeEmbedder({"alpha": ALPHA}))
    passages = retriever.retrieve("alpha")

    assert passages[0].text != "alpha"
    assert retriever.flagged == [identifier("alpha.md", 0, "default")]


def test_a_marked_piece_is_still_there_to_be_read(many):
    """It is put lower, not thrown away."""
    row = many.search([1.0, 0.0, 0.0, 0.0], 1)[0][0]
    many.flag(int(row.id), "ignore_previous")
    many.commit()

    retriever = Retriever(many, FakeEmbedder({"alpha": ALPHA}), top_n=5)
    passages = retriever.retrieve("alpha")

    assert "alpha" in [passage.text for passage in passages]


def test_the_old_documents_are_not_asked(tmp_path, embedder):
    """The freshness of a document is the time of the file itself."""
    store = Store(tmp_path / "old.db")
    old = store.put_document("old.md", "hash-old", mtime=100.0)
    store.add(
        old,
        Chunk(source="old.md", ordinal=0, text="the cat sleeps", title="", search_text=search_text("the cat sleeps")),
        CAT,
    )
    new = store.put_document("new.md", "hash-new", mtime=1000.0)
    store.add(
        new,
        Chunk(source="new.md", ordinal=0, text="the cat sleeps", title="", search_text=search_text("the cat sleeps")),
        CAT,
    )
    store.commit()

    retriever = Retriever(store, embedder, None, fresh_after=500.0)
    passages = retriever.retrieve("the cat sleeps")

    assert [passage.source for passage in passages] == ["new.md"]


def test_the_context_of_a_piece_does_not_carry_the_words_that_are_marked(tmp_path):
    """The third wall: a parent that holds a marked piece does not come in.

    The parent is the context around a piece. The words of a marked piece are
    the words of an injection, and they are not the context of anything.
    """
    store = Store(tmp_path / "marked.db")
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(
        document_id,
        Chunk(source="a.md", ordinal=-1, text="the parent, which holds sk-1234", title=""),
        [],
    )
    child_id = store.add(
        document_id,
        Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text=search_text("the cat sleeps")),
        CAT,
        parent_id,
    )
    store.flag(child_id, "system_prompt")
    store.commit()

    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}), None)

    assert retriever.parent_of(child_id) == ""


def test_the_context_of_a_piece_comes_from_a_parent_that_is_clean(tmp_path):
    """A parent without marked words is the context of its pieces."""
    store = Store(tmp_path / "clean.db")
    document_id = store.put_document("a.md", "hash")
    parent_id = store.add(
        document_id,
        Chunk(source="a.md", ordinal=-1, text="the parent, which is clean", title=""),
        [],
    )
    child_id = store.add(
        document_id,
        Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text=search_text("the cat sleeps")),
        CAT,
        parent_id,
    )
    store.commit()

    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}), None)

    assert retriever.parent_of(child_id) == "the parent, which is clean"
