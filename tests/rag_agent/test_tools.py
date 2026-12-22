"""The three tools of the library: search, look, read."""

import pytest

from rag_agent.chunk import Chunk
from rag_agent.retrieve import Retriever
from rag_agent.store import Store
from rag_agent.tokenize import search_text
from rag_agent.tools import Toolbox, exact_lookup, hybrid_search, read_section
from tests.rag_agent.fakes import FakeEmbedder

CAT = [1.0, 0.0, 0.0, 0.0]
DOG = [0.0, 1.0, 0.0, 0.0]


@pytest.fixture
def store(tmp_path):
    """An index of two documents: one of them has a section."""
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
    document_id = store.put_document("c.md", "hash-c.md")
    for ordinal, title in ((0, "设计 > 存储"), (1, "设计 > 存储 > 表")):
        store.add(
            document_id,
            Chunk(source="c.md", ordinal=ordinal, text="the piece of the table", title=title),
            CAT,
        )
    store.commit()
    return store


def test_the_search_tool_asks_the_whole_stack(store):
    """The search tool is the question "what does the library say about this?"."""
    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}))

    passages = hybrid_search(retriever, "the cat sleeps", k=1)

    assert len(passages) == 1
    assert passages[0].text == "the cat sleeps"


def test_the_search_tool_asks_for_as_many_pieces_as_it_is_told(store):
    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}))

    hybrid_search(retriever, "the cat sleeps", k=2)

    assert retriever.top_n == 2


def test_the_exact_tool_finds_the_piece_of_a_number(store):
    """The question "what does this exact place say?" has one answer."""
    piece = exact_lookup(store, "a.md", 0)

    assert piece is not None
    assert piece.text == "the cat sleeps"
    assert piece.source == "a.md"


def test_the_exact_tool_says_nothing_when_the_piece_is_not_there(store):
    assert exact_lookup(store, "a.md", 99) is None


def test_the_read_tool_reads_a_whole_section(store):
    """The question "what does this chapter say?" has a list for an answer."""
    pieces = read_section(store, "c.md", "设计 > 存储")

    assert [piece.text for piece in pieces] == ["the piece of the table", "the piece of the table"]
    assert [piece.title for piece in pieces] == ["设计 > 存储", "设计 > 存储 > 表"]


def test_the_read_tool_reads_nothing_of_another_section(store):
    assert read_section(store, "c.md", "检索") == []


def test_the_tools_speak_the_same_words_as_the_search(store):
    """The piece of the exact tool is the piece of the search: the same name."""
    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}))

    found = hybrid_search(retriever, "the cat sleeps", k=1)[0]
    looked = exact_lookup(store, "a.md", 0)

    assert found.identifier == looked.identifier


def test_a_tool_that_is_asked_for_a_document_that_is_not_wanted_says_nothing(store):
    """The permission of the tools is in the tools: not in a line of the prompt."""
    toolbox = Toolbox(Retriever(store, FakeEmbedder()), store=store, sources=["a.md"])

    assert toolbox.allowed("a.md") is True
    assert toolbox.allowed("b.md") is False
    assert toolbox.lookup("b.md", 0) is None
    assert toolbox.section("b.md", "B") == []


def test_a_tool_that_is_wanted_reads_the_document(store):
    toolbox = Toolbox(Retriever(store, FakeEmbedder()), store=store, sources=["a.md"])

    piece = toolbox.lookup("a.md", 0)

    assert piece is not None
    assert piece.text == "the cat sleeps"
