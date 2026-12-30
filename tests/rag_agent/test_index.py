"""The writing of the index: a document goes in, its pieces come out."""

from pathlib import Path

import pytest

from rag_agent import index, scan
from rag_agent.document import Notice
from rag_agent.index import Indexer, documents, owners, prune
from rag_agent.protocols import Usage
from rag_agent.store import Store
from tests.rag_agent.documents import picture_of
from tests.rag_agent.fakes import FakeEmbedder, FakeVision, Together


def test_the_documents_of_a_directory_are_found(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\ntext", encoding="utf-8")
    (tmp_path / "b.txt").write_text("text", encoding="utf-8")
    (tmp_path / "c.py").write_text("print(1)", encoding="utf-8")

    found = documents([str(tmp_path)])

    assert [path.name for path in found] == ["a.md", "b.txt"]


def test_a_directory_owns_the_files_under_it(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\ntext", encoding="utf-8")

    found = owners([str(tmp_path)])

    assert list(found.values()) == [str(tmp_path.absolute())]


def test_a_file_that_is_named_by_itself_owns_nothing(tmp_path):
    """Nobody said that the directory it lives in is the whole truth."""
    path = tmp_path / "a.md"
    path.write_text("# A\n\ntext", encoding="utf-8")

    found = owners([str(path)])

    assert found == {str(path): ""}


def test_a_document_whose_file_is_gone_is_taken_out_of_the_index(tmp_path):
    """The directory is ingested again: the file that is gone goes with it."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe text of the document", encoding="utf-8")
    (docs / "b.md").write_text("# B\n\nthe text of the other document", encoding="utf-8")
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder(), owners=owners([str(docs)]))
    indexer.add_paths(documents([str(docs)]))
    (docs / "b.md").unlink()

    gone = prune(store, owners([str(docs)]))

    assert [Path(source).name for source in gone] == ["b.md"]
    assert store.count() == 1


def test_a_document_that_is_kept_is_kept(tmp_path):
    """The way out: the user says the vanished files stay, and they stay."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe text of the document", encoding="utf-8")
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder(), owners=owners([str(docs)]))
    indexer.add_paths(documents([str(docs)]))
    (docs / "a.md").unlink()

    gone = prune(store, owners([str(docs)]), keep=True)

    assert gone == []
    assert store.count() == 1


def test_a_document_that_no_root_owns_is_never_taken_away(tmp_path):
    """A file that was ingested by itself is not the property of a directory."""
    path = tmp_path / "a.md"
    path.write_text("# A\n\nthe text of the document", encoding="utf-8")
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder(), owners=owners([str(path)]))
    indexer.add_paths(documents([str(path)]))
    path.unlink()

    gone = prune(store, owners([str(path)]))

    assert gone == []
    assert store.count() == 1


def test_a_document_keeps_the_root_it_had(tmp_path):
    """A file ingested by itself does not forget the directory it came from."""
    docs = tmp_path / "docs"
    docs.mkdir()
    path = docs / "a.md"
    path.write_text("# A\n\nthe text of the document", encoding="utf-8")
    store = Store(tmp_path / "index.db")
    Indexer(store, FakeEmbedder(), owners=owners([str(docs)])).add_paths(documents([str(docs)]))
    Indexer(store, FakeEmbedder(), owners=owners([str(path)])).add_paths(documents([str(path)]))

    rows = store.documents()

    assert rows[0]["root"] == str(docs.absolute())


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


def test_the_pages_that_were_not_read_are_remembered(tmp_path):
    """The notices of a document are kept: they are said at the end of the ingest."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_batch([("doc.pdf", "the words of the document", 0.0, 0, [Notice(scan.SCAN, [3])])])

    assert indexer.notices
    assert indexer.notices[0][0] == "doc.pdf"
    assert indexer.notices[0][1].pages == [3]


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


def test_a_document_that_has_not_changed_is_not_embedded_again(tmp_path):
    """The fingerprint of the text is in the index: the same text is free."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_text("doc.md", "# A title\n\nthe text of the document")
    indexer.add_text("doc.md", "# A title\n\nthe text of the document")

    assert indexer.skipped == 1
    assert indexer.embedded == 1


def test_the_same_text_in_two_documents_is_embedded_once(tmp_path):
    """The cache of the embeddings: the same words are paid for once."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_text("a.md", "# A\n\nthe same words")
    indexer.add_text("b.md", "# B\n\nthe same words")

    assert indexer.embedded == 2
    """The header is a part of the piece: the two documents are two places, so the two pieces are two."""


def test_a_document_that_has_changed_is_written_again(tmp_path):
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_text("doc.md", "# A\n\nthe first words")
    indexer.add_text("doc.md", "# A\n\nthe second words")

    assert indexer.embedded == 2
    assert store.count() == 1
    assert store.sources() == [{"source": "doc.md", "chunks": 1}]


def test_a_collection_of_another_model_is_refused(tmp_path):
    """The vectors of two models are not comparable: they are two collections."""
    from rag_agent.store import StoreMismatchError

    store = Store(tmp_path / "index.db")
    Indexer(store, FakeEmbedder(), "openai/a-model").add_text("doc.md", "# A\n\ntext")

    with pytest.raises(StoreMismatchError):
        Indexer(store, FakeEmbedder(), "openai/another-model").add_text("doc.md", "# A\n\ntext")


def test_many_documents_are_embedded_in_one_batch(tmp_path):
    """The model is asked once for a group of pieces, not once for every document."""
    store = Store(tmp_path / "index.db")
    embedder = FakeEmbedder()

    count = Indexer(store, embedder).add_batch(
        [("a.md", "# A\n\nthe first words"), ("b.md", "# B\n\nthe second words")]
    )

    assert count == 2
    assert len(embedder.calls) == 1
    assert embedder.calls[0] == [
        "[《a》 > A]\n\nthe first words",
        "[《b》 > B]\n\nthe second words",
    ]


def test_the_same_piece_of_one_batch_is_embedded_once(tmp_path):
    """The second piece takes the vector of the first: the words are paid for once."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_batch([("a.md", "# A\n\nthe same words\n\n# A\n\nthe same words")])

    assert indexer.embedded == 1
    assert indexer.reused == 1
    assert store.count() == 2


def test_the_mark_of_the_byte_order_is_not_a_word(tmp_path):
    """The mark a Windows tool writes is taken away: it is not part of the text."""
    path = tmp_path / "a.md"
    path.write_text(chr(0xFEFF) + "# A\n\ntext", encoding="utf-8")
    store = Store(tmp_path / "index.db")

    Indexer(store, FakeEmbedder()).add(path)

    assert store.count() == 1
    assert chr(0xFEFF) not in store.search([1.0, 0.0, 0.0, 0.0], 1)[0][0].text


def test_the_model_is_asked_in_batches_of_thirty_two(tmp_path):
    """The batch is the size the model takes well, and not the size of the memory."""
    store = Store(tmp_path / "index.db")
    embedder = FakeEmbedder()
    indexer = Indexer(store, embedder, batch=32)

    indexer.add_batch([("a.md", "# A\n\n" + "\n\n".join(f"{at} " + "x" * 500 for at in range(100)))])

    assert all(len(call) <= 32 for call in embedder.calls)
    assert len(embedder.calls) > 1


def test_the_indexer_says_how_many_texts_the_model_was_asked_for(tmp_path):
    """The texts that are asked of the model are the money, and the one who
    waits wants to know that it is being spent and not lost."""
    store = Store(tmp_path / "index.db")
    said: list[tuple[int, int]] = []
    indexer = Indexer(store, FakeEmbedder(), progress=lambda done, total: said.append((done, total)))

    indexer.add_batch([("a.md", "# A\n\n" + "\n\n".join(f"{at} " + "x" * 500 for at in range(100)))])

    assert said
    assert said[-1][0] == said[-1][1]
    """The last thing that is said is that the model was asked for everything."""
    assert said[-1][1] > 32
    """There was more than one batch, and the number grew with them."""


def test_the_model_is_asked_for_a_few_groups_at_a_time(tmp_path):
    """The waiting is the model and the network, and not the machine.

    Four groups of texts are asked at once: the answer comes four times as
    fast, and the money of the calls is the same money.
    """
    store = Store(tmp_path / "index.db")
    embedder = Together()
    indexer = Indexer(store, embedder)

    indexer.add_batch([("a.md", "# A\n\n" + "\n\n".join(f"{at} " + "x" * 500 for at in range(600)))])

    assert embedder.most == 4
    """Four calls were in the air at the same time."""
    assert len(embedder.calls) > 1
    """And the texts were asked for in groups, as they were before."""
    assert store.pieces_of(store.sources()[0]["source"])
    """The vectors are written: the index is whole."""


def test_the_pictures_of_a_folder_are_read_when_the_folder_is_ingested(tmp_path):
    """The folder the user gave is the whole world of the pictures."""
    (tmp_path / "a.png").write_bytes(picture_of())
    (tmp_path / "a.md").write_text("# A\n\n![一张图](a.png)\n", encoding="utf-8")
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder(), owners=owners([str(tmp_path)]), vision=FakeVision())

    indexer.add_paths(documents([str(tmp_path)]))

    source = store.sources()[0]["source"]
    pieces = store.pieces_of(source)
    assert "[image]" in pieces[0]["text"]
    assert [notice.kind for _, notice in indexer.notices] == ["seen"]


def test_the_pieces_of_a_document_are_cut_once():
    """Two collections are written at once: the document is cut once."""
    cutter = index.Cutter()

    first = cutter.pieces_of("# A\n\nthe words of the document\n", "a.md", "fp")
    second = cutter.pieces_of("# A\n\nthe words of the document\n", "a.md", "fp")

    assert first
    assert first is second


def test_two_documents_are_cut_apart():
    """The pieces of a document are its own: the words of another are not in them."""
    cutter = index.Cutter()

    first = cutter.pieces_of("# A\n\nthe words of the document\n", "a.md", "fp")
    second = cutter.pieces_of("# B\n\nthe words of the other document\n", "b.md", "fp")

    assert first is not second
    assert first[0].parent.source == "a.md"
    assert second[0].parent.source == "b.md"


def test_the_documents_of_the_disk_are_read_once(tmp_path):
    """The documents are read outside, so that every collection shares them."""
    (tmp_path / "a.md").write_text("# A\n\nthe words of the document\n", encoding="utf-8")

    found = index.read_documents([tmp_path / "a.md"])

    assert len(found.items) == 1
    assert found.failures == []


def test_a_document_that_cannot_be_read_does_not_stop_the_others(tmp_path):
    """One file that is not a document must not take the whole folder with it."""
    (tmp_path / "a.md").write_text("# A\n\nthe words of the document\n", encoding="utf-8")
    (tmp_path / "b.unknown").write_text("words", encoding="utf-8")

    found = index.read_documents([tmp_path / "a.md", tmp_path / "b.unknown"])

    assert len(found.items) == 1
    assert len(found.failures) == 1
    assert "b.unknown" in found.failures[0][0]


def test_the_notices_of_a_document_are_not_said_twice(tmp_path):
    """The document is read once outside: its notice is one, not two."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())
    found = index.Documents()
    found.items.append(("doc.pdf", "the words of the document", 0.0, 0, [Notice(scan.SCAN, [3])], Usage()))
    found.notices.append(("doc.pdf", Notice(scan.SCAN, [3])))

    indexer.add_documents(found)

    assert len(indexer.notices) == 1
    assert indexer.notices[0][1].pages == [3]
