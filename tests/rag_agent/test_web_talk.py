"""The talk of the page: the browser has one, and it is still there tomorrow.

The page asks a question and answers it. The questions of one browser are a
conversation: the second one knows the first, and the conversation is written
down, so that it outlives the process that had it.
"""

from __future__ import annotations

import threading
import time
import urllib.parse
import urllib.request
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from rag_agent import memory, web
from rag_agent.chunk import Chunk
from rag_agent.protocols import Usage
from rag_agent.store import Run, Store


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    server.collection = "default"
    """The page has a collection of its own: the file of the user is not read."""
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

    def invalid_citations(self) -> list:
        """The names the answer gives that are not there."""
        return []


class _Agent:
    """An agent that answers without a model, and remembers the talk.

    The answer says how many turns came before it: that is how the test sees
    that the second question knows the first.
    """

    def __init__(self, retriever, chatter, talk=None, compressor=None):
        self.retriever = retriever
        self.memory = talk if talk is not None else memory.Memory()

    def ask(self, question: str, before: str = "") -> _Answer:
        """The answer, and the turn of it goes into the memory."""
        answer = _Answer(question, f"the answer of {question} after {len(self.memory.turns)} turns")
        answer.trace = f"the-trace-{len(self.memory.turns) + 1}"
        self.retriever.store.write_run(
            Run(
                trace=answer.trace,
                question=question,
                started_at=time.time(),
                latency_ms=5,
                tokens=12,
                cost=None,
                priced=False,
                route="single",
                answer=answer.text,
            )
        )
        self.memory.add(question, answer.text, answer.trace)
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
    monkeypatch.setattr(web, "RagAgent", _Agent)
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


def _get(address: str, cookie: str = "") -> tuple[str, str]:
    """The page comes up again, and the cookie it gives is read."""
    headers = {"Cookie": cookie} if cookie else {}
    request = urllib.request.Request(address, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        page = response.read().decode("utf-8")
        given = response.headers.get("Set-Cookie", "")
    return page, given


def _session(cookie: str) -> str:
    """The name of the session that the cookie says."""
    return cookie.split("=", 1)[1].split(";", 1)[0]


def test_the_page_gives_the_browser_a_talk_of_its_own(answered):
    _, address = answered

    _, given = _get(address)

    assert "rag-agent-session=" in given


def test_the_talk_of_a_browser_is_written_down(answered):
    server, address = answered

    _, given = _ask(address, "the-token", "a question")

    with closing(Store(server.db, "default")) as store:
        body = store.talk(_session(given))
    assert "a question" in body


def test_the_second_question_knows_the_first(answered):
    _, address = answered

    _, given = _ask(address, "the-token", "the first question")
    page, _ = _ask(address, "the-token", "the second question", given.split(";", 1)[0])

    assert "the answer of the second question after 1 turns" in page


def test_the_talk_is_still_there_when_the_process_is_gone(answered):
    """The talk is written down, so it outlives the page that had it."""
    server, address = answered

    _, given = _ask(address, "the-token", "the first question")

    """A new process opens the same index and finds the talk of the session."""
    with closing(Store(server.db, "default")) as store:
        read = memory.from_json(store.talk(_session(given)))
    assert [turn.question for turn in read.turns] == ["the first question"]


def test_the_page_shows_the_whole_talk_and_not_only_the_last_turn(answered):
    _, address = answered

    _, given = _ask(address, "the-token", "the first question")
    page, _ = _ask(address, "the-token", "the second question", given.split(";", 1)[0])

    assert "the first question" in page
    assert "the second question" in page
    assert page.count('<div class="q">') == 2


def test_the_page_shows_the_talk_again_when_it_comes_back(answered):
    _, address = answered

    _, given = _ask(address, "the-token", "the first question")
    page, _ = _get(address, given.split(";", 1)[0])

    assert "the first question" in page


def test_two_browsers_have_two_talks(answered):
    server, address = answered

    _, first = _ask(address, "the-token", "the question of the first browser")
    _, second = _ask(address, "the-token", "the question of the second browser")

    with closing(Store(server.db, "default")) as store:
        one = memory.from_json(store.talk(_session(first)))
        two = memory.from_json(store.talk(_session(second)))
    assert [turn.question for turn in one.turns] == ["the question of the first browser"]
    assert [turn.question for turn in two.turns] == ["the question of the second browser"]


def test_the_state_of_the_talk_is_shown_above_it(answered, monkeypatch):
    """The state is data: one line per entry, and the kind of it is written out."""
    _, address = answered

    def _with_state(retriever, chatter, talk=None, compressor=None):
        agent = _Agent(retriever, chatter, talk, compressor)
        agent.memory.state = [memory.Entry(memory.GOAL, "know the schema")]
        return agent

    monkeypatch.setattr(web, "RagAgent", _with_state)
    page, _ = _ask(address, "the-token", "a question")

    assert "goal: know the schema" in page
    assert "the state of the talk" in page
