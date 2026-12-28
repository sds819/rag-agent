"""The page: the form, the answer, and the requests that are refused.

The page is served on the machine of the test, and the questions are not
asked: the index is empty, and the page says so without asking a model.
"""

from __future__ import annotations

import signal
import threading
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from rag_agent import memory, web
from rag_agent.chunk import Chunk
from rag_agent.protocols import Usage
from rag_agent.store import Store


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def taken_port():
    """A port of the machine that is already taken, and stays taken."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    try:
        yield int(server.server_address[1])
    finally:
        server.server_close()


def _post(address: str, token: str, question: str = "", before: str = "") -> str:
    """A question is asked of the page, and the page is read."""
    body = urllib.parse.urlencode({"token": token, "question": question, "before": before}).encode("utf-8")
    request = urllib.request.Request(address, data=body, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


def test_the_page_comes_up_with_a_form(served):
    _, address = served

    with urllib.request.urlopen(address, timeout=10) as response:
        page = response.read().decode("utf-8")

    assert "rag-agent" in page
    assert 'name="token"' in page


def test_a_request_without_the_token_of_the_page_is_refused(served):
    _, address = served

    with pytest.raises(urllib.error.HTTPError) as error:
        _post(address, "not-the-token", "a question")

    assert error.value.code == 403


def test_the_page_says_that_the_index_is_empty(served):
    _, address = served

    page = _post(address, "the-token", "a question")

    assert "index" in page.lower()


def test_the_question_before_is_carried_in_the_form(served):
    """The state of the talk is data: the form holds it."""
    _, address = served

    page = _post(address, "the-token", "and its default?", before="what is the window?")

    assert "what is the window?" in page


def test_a_body_that_is_too_big_is_not_a_question(served):
    _, address = served

    body = urllib.parse.urlencode({"token": "the-token", "question": "x" * (web.MAX_BODY + 10)}).encode("utf-8")
    request = urllib.request.Request(address, data=body, method="POST")

    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=10)

    assert error.value.code == 413


def test_the_words_of_the_user_are_escaped():
    assert web._escape("<script>") == "&lt;script&gt;"


def _index(path: str, model: str) -> None:
    """An index with one piece in it, made by a model."""
    store = Store(path, "default")
    store.bind(model, "token-160-800-40")
    document = store.put_document("a.md", "hash-a")
    store.add(
        document,
        Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()
    store.close()


def _answer(db: str, question: str) -> str:
    """The page answers a question, without a server behind it."""
    server = SimpleNamespace(db=db, language="en", token="the-token", collection="default")
    handler = web.Handler.__new__(web.Handler)
    handler.server = server
    return handler._answer_now(question, "")[0]


def test_the_page_refuses_a_collection_of_a_model_it_does_not_have(served, monkeypatch):
    """The vectors of a model the registry does not have cannot be searched."""
    server, address = served
    _index(server.db, "openai/ghost")
    monkeypatch.setattr(web, "embedding_model", lambda db, name: "openai/ghost")
    monkeypatch.setattr(web, "entry_of_embedding", lambda db, name: "")

    page = _post(address, "the-token", "a question")

    assert "ghost" in page
    assert "registry" in page


def test_the_page_asks_in_the_space_of_its_collection(tmp_path, monkeypatch):
    """The question is embedded by the model that made the vectors."""
    db = str(tmp_path / "index.db")
    _index(db, "openai/green")
    asked: list[list[str]] = []
    wanted: list[str] = []

    class _Fake:
        """A model that only remembers that it was asked."""

        def embed(self, texts):
            asked.append(list(texts))
            return np.ones((len(texts), 8), dtype=np.float32), Usage(cost=None, tokens=1, priced=False)

    class _Models:
        """The models of a collection, of which only the embedder is used here."""

        def embedder(self):
            return _Fake()

        def reranker(self):
            return None

        def chatter(self):
            return _Fake()

        def compressor(self):
            """The model that compresses the talk: the fake has one model."""
            return _Fake()

    class _Agent:
        """An agent that only remembers the embedder it was given."""

        def __init__(self, retriever, chatter, talk=None, compressor=None):
            wanted.append(retriever.embedder)
            self.memory = talk

        def ask(self, question, before="", on_text=None):
            raise RuntimeError("the page stops here: the agent is a fake")

    monkeypatch.setattr(web, "embedding_model", lambda db, name: "openai/green")
    monkeypatch.setattr(web, "entry_of_embedding", lambda db, name: "B_EMBED")
    monkeypatch.setattr(web, "models_of", lambda db, name: _Models())
    monkeypatch.setattr(web, "RagAgent", _Agent)

    with pytest.raises(RuntimeError):
        _answer(db, "a question")

    assert len(wanted) == 1
    assert isinstance(wanted[0], _Fake)


def test_a_port_that_is_taken_is_said_in_a_sentence(taken_port, capsys):
    """A port that is taken is the agent's own words, not a stack of a library."""
    code = web.serve(host="127.0.0.1", port=taken_port, language="en")
    said = capsys.readouterr().out
    assert code == 7
    assert f"the port {taken_port} is taken" in said
    assert "Traceback" not in said


def test_a_port_that_is_taken_is_said_in_chinese(taken_port, capsys):
    """The words of a failure exist in both languages."""
    code = web.serve(host="127.0.0.1", port=taken_port, language="zh")
    said = capsys.readouterr().out
    assert code == 7
    assert f"端口 {taken_port} 已经被占住了" in said


def test_the_page_that_is_already_there_is_not_a_failure(served, capsys):
    """The user asked for the page and the page is up: that is not a failure."""
    server, address = served
    code = web.serve(host="127.0.0.1", port=server.server_address[1], language="en")
    said = capsys.readouterr().out
    assert code == 0
    assert f"the page is already at {address}" in said


def test_the_page_that_is_already_there_is_said_in_chinese(served, capsys):
    """The words of the page exist in both languages."""
    server, address = served
    code = web.serve(host="127.0.0.1", port=server.server_address[1], language="zh")
    said = capsys.readouterr().out
    assert code == 0
    assert f"页面已经在 {address}" in said


def test_the_page_says_it_is_stopped_when_the_keyboard_says_so(monkeypatch, capsys):
    """A Ctrl+C stops the page, and the page says so in words."""

    def _interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(web.Server, "serve_forever", _interrupt)

    code = web.serve(host="127.0.0.1", port=0, language="en")

    assert code == 0
    assert "the page is stopped" in capsys.readouterr().out


def test_the_page_stops_when_the_shell_asks_it_to(monkeypatch, capsys):
    """A `kill` says the same words as a Ctrl+C does."""

    def _interrupt(*_args: object) -> None:
        """The signal is what a `kill` sends, and the handler is what answers it.

        The signal is not sent to the process itself: on some systems that
        would end the test run instead of the page. The handler the page
        installed is called instead, which is what the signal reaches.
        """
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        handler(signal.SIGTERM, None)

    monkeypatch.setattr(web.Server, "serve_forever", _interrupt)

    code = web.serve(host="127.0.0.1", port=0, language="zh")

    assert code == 0
    assert "页面停了" in capsys.readouterr().out


def test_the_page_shows_the_name_of_the_talk(served):
    """The name is there to be taken: the command line goes on with it."""
    _, address = served

    with urllib.request.urlopen(address, timeout=10) as response:
        shown = response.read().decode("utf-8")

    assert "session:" in shown


def test_the_page_takes_the_name_of_the_talk(served):
    """The user may name the talk, and the page keeps that name."""
    _, address = served

    with urllib.request.urlopen(address + "?session=work", timeout=10) as response:
        shown = response.read().decode("utf-8")
        cookie = response.headers.get("Set-Cookie", "")

    assert "session: work" in shown
    assert "rag-agent-session=work" in cookie


def test_a_name_that_is_not_a_name_is_ignored(served):
    """A name with surprises in it is not a name: the browser keeps its talk."""
    _, address = served

    with urllib.request.urlopen(address + "?session=" + urllib.parse.quote("a b;c"), timeout=10) as response:
        shown = response.read().decode("utf-8")

    assert "session: a b;c" not in shown


def test_the_talk_of_the_command_line_is_the_talk_of_the_page(served, tmp_path):
    """The same name and the same table: the page shows what the command wrote."""
    _, address = served
    store = Store(tmp_path / "index.db")
    talk = memory.Memory(
        turns=[
            memory.Turn(
                question="the question of the command line",
                answer="the answer of the command line",
                trace="t",
            )
        ]
    )
    store.write_talk("work", memory.as_json(talk))
    store.close()

    with urllib.request.urlopen(address + "?session=work", timeout=10) as response:
        shown = response.read().decode("utf-8")

    assert "the question of the command line" in shown
    assert "the answer of the command line" in shown
