"""The page of the answer, written while the answer is made.

The reader does not wait for the whole of the answer: the page comes in
pieces, the words of the answer come as the model writes them, and the marks
of the turn come last.
"""

from __future__ import annotations

import threading
import urllib.parse
import urllib.request
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from rag_agent import web
from rag_agent.chunk import Chunk, identifier
from rag_agent.protocols import Usage
from rag_agent.store import Store

NAME = identifier("a.md", 0, "default")
"""The name of the piece of the index: the citation of the answer is it."""


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    server.collection = "default"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


class _Answer:
    """An answer of a fake agent: the words of it, and what is behind it."""

    def __init__(self, question: str, text: str) -> None:
        self.question = question
        self.text = text
        self.trace = ""
        self.passages: list = []
        self.citations: list = []
        self.degraded: list = []
        self.abstained = False
        self.route = "single"
        self.priced = False
        self.cost = None
        self.tokens = 12
        self.latency_ms = 5
        self.manifest = SimpleNamespace(selected=[])


class _Telling:
    """An agent that tells the answer in pieces, as a model that streams does."""

    def __init__(self, retriever, chatter, talk=None, compressor=None):
        self.retriever = retriever
        self.memory = talk

    def ask(self, question: str, before: str = "", on_text=None) -> _Answer:
        """The answer, told in pieces, and the answer itself at the end."""
        answer = _Answer(question, f"the piece says so [{NAME}]")
        if on_text is not None:
            on_text("the piece says ")
            on_text(f"so [{NAME}]")
        return answer


@pytest.fixture
def answered(served, monkeypatch):
    """The page, with a fake agent behind it, and an index to answer from."""
    server, address = served
    with closing(Store(server.db, "default")) as store:
        store.bind("openai/green", "token-160-800-40")
        document = store.put_document("a.md", "hash-a")
        store.add(
            document,
            Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
            np.zeros(8, dtype=np.float32),
        )
        store.commit()
    monkeypatch.setattr(web, "embedding_model", lambda db, name: "openai/green")
    monkeypatch.setattr(web, "entry_of_embedding", lambda db, name: "B_EMBED")
    monkeypatch.setattr(
        web,
        "models_of",
        lambda db, name: SimpleNamespace(
            embedder=lambda: SimpleNamespace(embed=lambda texts: (np.ones((len(texts), 8), dtype=np.float32), Usage())),
            reranker=lambda: None,
            chatter=lambda: SimpleNamespace(),
            compressor=lambda: SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(web, "RagAgent", _Telling)
    return server, address


def _ask(address: str, token: str, question: str, cookie: str = "") -> tuple[str, str]:
    """A question is asked of the page, and the page and its cookie are read."""
    body = urllib.parse.urlencode({"token": token, "question": question}).encode("utf-8")
    headers = {"Cookie": cookie} if cookie else {}
    request = urllib.request.Request(address, data=body, method="POST", headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        page = response.read().decode("utf-8")
        given = response.headers.get("Set-Cookie", "")
    return page, given


def test_the_page_comes_in_pieces(answered):
    """The head of the page, the question, the answer, and the marks of it.

    The page is written while the answer is made: the head of it goes out
    first, and the words of the answer come after it. The marks of the turn
    come last, when the answer is whole.
    """
    _, address = answered

    page, _ = _ask(address, "the-token", "a question")

    assert page.index("<!doctype html>") < page.index("a question")
    assert page.index("a question") < page.index("the piece says ")
    assert page.index("the piece says ") < page.index('class="notes"')


def test_the_answer_of_the_page_has_no_length(answered):
    """The length of the page is not known before the answer is whole.

    The page ends when the connection ends: the browser reads it until the
    end, and it paints the words as they come.
    """
    _, address = answered

    body = urllib.parse.urlencode({"token": "the-token", "question": "a question"}).encode("utf-8")
    request = urllib.request.Request(address, data=body, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.headers.get("Content-Length") is None
        assert response.headers.get("Connection") == "close"
        response.read()


def test_the_names_of_the_answer_are_links_while_it_is_written(answered):
    """A name of a piece of the index is a link while the answer is written.

    The reader who doubts the answer follows the name as it is written, and
    sees the words behind the claim.
    """
    _, address = answered

    page, _ = _ask(address, "the-token", "a question")

    assert f'href="/piece/{NAME}"' in page
    assert f"[{NAME}]" in page


def test_the_newest_turn_stands_inside_the_scroll(answered):
    """The newest turn is in the scroll of the talk: there is one scroll.

    The talk is one column that scrolls: the older turns and the turn that
    is being written are in it together. A turn that scrolls away is a
    second panel, and the reader does not want panels — they want the talk.
    """
    _, address = answered

    page, _ = _ask(address, "the-token", "a question")

    scroll = page.index('<div class="scroll">')
    newest = page.index('<div class="newest">')
    answer = page.index("the piece says ")
    ask = page.index('class="glass card ask-card"')
    assert scroll < newest < answer < ask


def test_the_page_ends_even_when_the_answer_fails(answered, monkeypatch):
    """The page has begun, so it has to end.

    A failure that nobody thought of is not a reason to leave the reader
    with half a page: the notice says what happened, and the page is whole.
    """

    class _Failing:
        """An agent that falls over while it answers."""

        def __init__(self, retriever, chatter, talk=None, compressor=None):
            self.retriever = retriever
            self.memory = talk

        def ask(self, question: str, before: str = "", on_text=None) -> _Answer:
            raise RuntimeError("the model fell over")

    monkeypatch.setattr(web, "RagAgent", _Failing)
    _, address = answered

    page, _ = _ask(address, "the-token", "a question")

    assert "the answer failed: the model fell over" in page
    assert page.rstrip().endswith("</html>")
