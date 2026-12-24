"""The page in three columns: the history, the talk, and the models.

The page is served on the machine of the test. Nothing here asks a model: the
index has a piece in it, the history has a run in it, and the page says what
it knows.
"""

from __future__ import annotations

import sqlite3
import threading
import urllib.request

import numpy as np
import pytest

from rag_agent import web
from rag_agent.chunk import Chunk
from rag_agent.store import Run, Store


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


def _get(address: str, path: str = "/") -> str:
    """The page comes up, and the page is read."""
    with urllib.request.urlopen(address + path, timeout=10) as response:
        return response.read().decode("utf-8")


def _index(db: str) -> None:
    """An index with one piece in it."""
    store = Store(db, "default")
    store.bind("openai/green", "token-160-800-40")
    document = store.put_document("a.md", "hash-a")
    store.add(
        document,
        Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()
    store.close()


def _run(db: str, trace: str = "t-1", rerank: float | None = None) -> None:
    """A run in the history: a question, an answer, and the piece behind it."""
    store = Store(db, "default")
    store.write_run(
        Run(
            trace=trace,
            question="what is the window?",
            started_at=1700000000.0,
            latency_ms=42,
            tokens=7,
            cost=None,
            priced=False,
            route="single",
            stages={},
            manifest={
                "selected": [
                    {
                        "id": "doc-1",
                        "source": "docs/DESIGN.md",
                        "title": "Design > Storage",
                        "score_fused": 0.0164,
                        "score_rerank": rerank,
                        "tokens": 128,
                        "flagged": False,
                    }
                ]
            },
            citations=[{"id": "doc-1", "valid": True}],
            answer="the room of the context",
        )
    )
    store.close()


def test_the_page_has_three_columns(served):
    """The history on the left, the talk in the middle, the models on the right."""
    _, address = served

    page = _get(address)

    assert 'class="col left"' in page
    assert 'class="col center"' in page
    assert 'class="col right"' in page
    assert page.index("col left") < page.index("col center") < page.index("col right")


def test_the_talk_scrolls_in_its_own_column(served):
    """The talk is in a column that scrolls: the screen itself does not move."""
    _, address = served

    page = _get(address)

    assert 'class="scroll"' in page
    assert ".col.center > .scroll {" in page
    assert "overflow-y: auto;" in page


def test_the_models_are_in_the_right_column(served):
    """The models of the roles are on the right of the page."""
    _, address = served

    page = _get(address)

    right = page.index('class="col right"')
    assert 'name="chat"' in page[right:]
    assert 'name="rerank"' in page[right:]
    assert 'name="embedding"' in page[right:]


def test_the_history_shows_the_answers_that_were_given(served):
    """The left column is the history: the question, the road, and the money."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address)

    assert "what is the window?" in page
    assert "single" in page
    assert "cost unknown" in page


def test_a_turn_of_the_history_is_read_again(served):
    """A turn of the history is shown in the middle of the page."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert "the room of the context" in page
    assert "what is the window?" in page


def test_a_turn_that_is_not_there_is_not_invented(served):
    """A name of a turn that the history does not have shows nothing."""
    server, address = served
    _index(server.db)

    page = _get(address, "/?run=ghost")

    assert "no turn" in page
    assert "the room of the context" not in page


def test_a_piece_shows_where_it_is_and_how_it_scored(served):
    """The address of the piece, and the score that ordered it."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert "docs/DESIGN.md" in page
    assert "Design &gt; Storage" in page
    assert "confidence 0.500" in page


def test_a_score_that_is_not_there_is_not_shown(served):
    """The reranker did not answer: there is no relevance, and no zero either."""
    server, address = served
    _index(server.db)
    _run(server.db, rerank=None)

    page = _get(address, "/?run=t-1")

    assert 'score">relevance' not in page
    assert "confidence 0.500" in page


def test_the_relevance_is_the_score_of_the_reranker(served):
    """The model that reads the piece says how related it is."""
    server, address = served
    _index(server.db)
    _run(server.db, rerank=0.91)

    page = _get(address, "/?run=t-1")

    assert "relevance 0.910" in page


def test_the_scores_say_that_they_are_not_probabilities(served):
    """A score that orders the pieces is not a chance of being right."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert "not probabilities" in page


def test_the_narrow_page_is_one_column(served):
    """On a narrow screen the columns are one after the other: the talk first."""
    _, address = served

    page = _get(address)

    assert "max-width: 68rem" in page
    assert ".col.center { order: 1; }" in page


def test_the_history_keeps_the_words_of_the_answer(tmp_path):
    """A history that cannot be read back is a ledger: the answer is kept."""
    db = str(tmp_path / "index.db")
    store = Store(db, "default")
    store.write_run(Run(trace="t-1", question="q", started_at=1.0, answer="the words of it"))

    run = store.runs()[0]

    assert run.answer == "the words of it"
    assert store.run_of("t-1").answer == "the words of it"


def test_an_index_of_the_old_shape_still_opens(tmp_path):
    """An index made before the answers were kept is opened all the same."""
    db = str(tmp_path / "index.db")
    store = Store(db, "default")
    store.write_run(Run(trace="t-1", question="q", started_at=1.0))
    store.close()
    with sqlite3.connect(db) as connection:
        connection.execute("ALTER TABLE run DROP COLUMN answer")
        connection.commit()

    store = Store(db, "default")
    store.write_run(Run(trace="t-2", question="q2", started_at=2.0, answer="the words"))

    assert store.runs()[0].answer == "the words"
