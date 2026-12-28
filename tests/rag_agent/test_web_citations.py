"""The citation behind an answer: the name, the piece it names, and the file.

The reader doubts the answer and wants to see where it came from. The page
gives them a way: the name of the piece is a link, the piece shows its own
words, and the file itself may be opened.

Nothing here asks a model: the index has a piece in it, and the piece is
enough.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest

from rag_agent import web
from rag_agent.chunk import Chunk, identifier
from rag_agent.store import Run, Store

SOURCE = "docs/a.md"
"""The document of the index: a path, the way the command line writes it."""


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    server.collection = "default"
    """The collection of the index of the test: the page reads this one, and
    not the one the settings of the machine name."""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def a_piece(served, tmp_path):
    """An index with one piece in it, and the name of that piece."""
    server, _ = served
    store = Store(server.db, "default")
    store.bind("openai/green", "token-160-800-40")
    document = store.put_document(SOURCE, "hash-a")
    store.add(
        document,
        Chunk(source=SOURCE, ordinal=0, text="the cat sleeps", title="Design", search_text="the cat sleeps"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()
    store.close()
    return identifier(SOURCE, 0, "default")


def _get(address: str, path: str) -> str:
    """The page comes up, and the page is read."""
    with urllib.request.urlopen(address + path, timeout=10) as response:
        return response.read().decode("utf-8")


def _run(db: str, name: str, answer: str, valid: bool = True) -> None:
    """A run in the history: an answer, and the name it points at."""
    store = Store(db, "default")
    store.write_run(
        Run(
            trace="t-1",
            question="what does the cat do?",
            started_at=1700000000.0,
            latency_ms=42,
            tokens=7,
            cost=None,
            priced=False,
            route="single",
            stages={},
            manifest={"selected": []},
            citations=[{"id": name, "in_retrieved": True, "valid": valid}],
            answer=answer,
        )
    )
    store.close()


def test_a_citation_of_the_answer_is_a_link(served, a_piece):
    """The name of a piece in the answer is a way to the piece."""
    server, address = served
    _run(server.db, a_piece, f"the cat sleeps [{a_piece}]")

    page = _get(address, "/?run=t-1")

    assert f'<a class="cite" href="/piece/{a_piece}">[{a_piece}]</a>' in page


def test_a_name_that_is_not_a_piece_is_not_a_link(served):
    """A name the model made up points at nothing: it stays the words it was."""
    server, address = served
    _run(server.db, "zzzzzz", "the cat sleeps [zzzzzz]", valid=False)

    page = _get(address, "/?run=t-1")

    assert "/piece/zzzzzz" not in page
    assert "[zzzzzz]" in page


def test_the_piece_shows_its_own_words(served, a_piece):
    """The piece behind a citation is a page: the words of it are on it."""
    _, address = served

    page = _get(address, f"/piece/{a_piece}")

    assert "the cat sleeps" in page
    assert "Design" in page
    assert SOURCE in page


def test_the_piece_shows_the_way_to_the_file(served, a_piece):
    """The reader may go further: the file itself, and the document page."""
    _, address = served

    page = _get(address, f"/piece/{a_piece}")

    assert f"/source?doc={urllib.parse.quote(SOURCE, safe='')}" in page
    assert "/documents?document=docs%2Fa.md" in page


def test_a_name_that_names_nothing_is_not_there(served):
    """A name that names no piece is a name the model made up."""
    _, address = served

    with pytest.raises(urllib.error.HTTPError) as error:
        _get(address, "/piece/zzzzzz")

    assert error.value.code == 404


def test_the_names_follow_the_index_when_it_is_written_again(served):
    """A document that is taken away leaves its name behind in the cache."""
    server, _ = served
    store = Store(server.db, "default")
    store.bind("openai/green", "token-160-800-40")
    one = store.put_document(SOURCE, "hash-a")
    store.add(
        one,
        Chunk(source=SOURCE, ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()
    name = identifier(SOURCE, 0, "default")

    assert store.piece_of_identifier(name) is not None

    store.delete(SOURCE)
    other = store.put_document("docs/b.md", "hash-b")
    store.add(
        other,
        Chunk(source="docs/b.md", ordinal=0, text="the dog runs", title="", search_text="the dog runs"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()

    assert store.piece_of_identifier(name) is None
    assert store.piece_of_identifier(identifier("docs/b.md", 0, "default")) is not None


def test_the_document_page_marks_the_piece_the_reader_came_for(served, tmp_path):
    """The reader comes from a citation: the piece is marked among the pieces."""
    server, address = served
    path = tmp_path / "a.md"
    path.write_text("# Title\n\nthe cat sleeps\n", encoding="utf-8")
    store = Store(server.db, "default")
    store.bind("openai/green", "token-160-800-40")
    store.put_document(str(path), "hash-a")
    store.commit()
    store.close()
    name = identifier(str(path), 0, "default")

    query = urllib.parse.urlencode({"document": str(path), "piece": name})
    page = _get(address, f"/documents?{query}")

    assert 'class="on"' in page
    assert f'id="piece-{name}"' in page


def test_the_file_of_a_document_is_served(served, a_piece, tmp_path):
    """The original file is there for the reader who wants to see it."""
    server, address = served
    path = tmp_path / "a.md"
    path.write_text("the cat sleeps", encoding="utf-8")
    store = Store(server.db, "default")
    store.put_document(str(path), "hash-a")
    store.commit()
    store.close()

    query = urllib.parse.urlencode({"doc": str(path), "token": "the-token"})
    with urllib.request.urlopen(f"{address}/source?{query}", timeout=10) as response:
        body = response.read().decode("utf-8")

    assert body == "the cat sleeps"


def test_the_file_is_not_served_without_the_token_of_the_page(served, tmp_path):
    """The bytes of a file of the user are not for any other page."""
    server, address = served
    path = tmp_path / "a.md"
    path.write_text("the cat sleeps", encoding="utf-8")
    store = Store(server.db, "default")
    store.put_document(str(path), "hash-a")
    store.commit()
    store.close()

    query = urllib.parse.urlencode({"doc": str(path)})
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{address}/source?{query}", timeout=10)

    assert error.value.code == 403


def test_a_file_that_is_not_in_the_index_is_not_served(served, tmp_path):
    """Only the documents of the index are served: the rest are not ours."""
    _, address = served
    path = tmp_path / "secret.md"
    path.write_text("a secret", encoding="utf-8")

    query = urllib.parse.urlencode({"doc": str(path), "token": "the-token"})
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{address}/source?{query}", timeout=10)

    assert error.value.code == 403
