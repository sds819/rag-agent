"""The writing of the index: a document goes in, its pieces come out."""

import pytest

from rag_agent.index import Indexer, documents
from rag_agent.store import Store
from tests.rag_agent.fakes import FakeEmbedder


def test_the_documents_of_a_directory_are_found(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\ntext", encoding="utf-8")
    (tmp_path / "b.txt").write_text("text", encoding="utf-8")
    (tmp_path / "c.py").write_text("print(1)", encoding="utf-8")

    found = documents([str(tmp_path)])

    assert [path.name for path in found] == ["a.md", "b.txt"]


def test_a_document_goes_into_the_index(tmp_path):
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    count = indexer.add_text("doc.md", "# A title\n\nthe text of the document")

    assert count == 1
    assert store.count() == 1
    assert store.sources() == [{"source": "doc.md", "chunks": 1}]


def test_a_document_of_the_disk_goes_into_the_index(tmp_path):
    store = Store(tmp_path / "index.db")
    path = tmp_path / "doc.md"
    path.write_text("# A title\n\nthe text of the document", encoding="utf-8")

    count = Indexer(store, FakeEmbedder()).add(path)

    assert count == 1


def test_an_empty_document_adds_nothing(tmp_path):
    store = Store(tmp_path / "index.db")

    assert Indexer(store, FakeEmbedder()).add_text("doc.md", "") == 0
    assert store.count() == 0


def test_a_document_that_is_read_twice_is_in_the_index_once(tmp_path):
    """The pieces of a source are taken away before the new ones are put down."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_text("doc.md", "# A title\n\nthe text of the document")
    indexer.add_text("doc.md", "# A title\n\nthe text of the document")

    assert store.count() == 1
    assert store.sources() == [{"source": "doc.md", "chunks": 1}]


def test_the_money_of_the_embedding_is_kept(tmp_path):
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder(cost=0.02))

    indexer.add_text("doc.md", "# A title\n\nthe text of the document")

    assert indexer.usage.cost == pytest.approx(0.02)


def test_the_same_file_given_twice_is_read_once(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\ntext", encoding="utf-8")

    found = documents([str(tmp_path), str(tmp_path / "a.md")])

    assert [path.name for path in found] == ["a.md"]


def test_the_hidden_directories_are_not_read(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "a.md").write_text("# A\n\ntext", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n\ntext", encoding="utf-8")

    found = documents([str(tmp_path)])

    assert [path.name for path in found] == ["b.md"]
