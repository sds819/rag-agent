"""The page in two columns: the rail of the state, and the talk.

The page is served on the machine of the test. Nothing here asks a model: the
index has a piece in it, the history has a run in it, and the page says what
it knows.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import urllib.request

import numpy as np
import pytest

from rag_agent import memory, web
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
    document = store.put_document("docs/a.md", "hash-a")
    store.add(
        document,
        Chunk(source="docs/a.md", ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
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


def _talk(db: str, session: str = "work") -> None:
    """A talk of two turns: the older one, and the one that came after it."""
    store = Store(db, "default")
    store.write_talk(
        session,
        memory.as_json(
            memory.Memory(
                turns=[
                    memory.Turn(question="the older question", answer="the older answer"),
                    memory.Turn(question="the newer question", answer="the newer answer"),
                ],
                state=[memory.Entry(memory.GOAL, "know the schema")],
            )
        ),
    )
    store.close()


def test_the_page_has_two_columns(served):
    """The rail of the state on the left, the talk on the right."""
    _, address = served

    page = _get(address)

    assert 'class="col left"' in page
    assert 'class="col center"' in page
    assert 'class="col right"' not in page
    assert page.index("col left") < page.index("col center")


def test_the_talk_scrolls_in_its_own_column(served):
    """The talk is in a column that scrolls: the screen itself does not move."""
    _, address = served

    page = _get(address)

    assert 'class="scroll"' in page
    assert ".col.center > .scroll {" in page
    assert "overflow-y: auto;" in page


def test_the_models_are_sent_under_their_names_in_every_language(served):
    """The words of the page are for the reader: the names of the form are not.

    The roles are named the same way in every language, or the page in
    Chinese could not save what it chose.
    """
    server, address = served
    server.language = "zh"

    page = _get(address)

    assert 'name="chat"' in page
    assert 'name="rerank"' in page
    assert 'name="embedding"' in page
    assert 'name="对话"' not in page


def test_the_models_are_in_the_rail(served):
    """The models of the roles are in the rail: they are the state of the agent."""
    _, address = served

    page = _get(address)

    rail = page.index('class="col left"')
    talk = page.index('class="col center"')
    assert 'name="chat"' in page[rail:talk]
    assert 'name="rerank"' in page[rail:talk]
    assert 'name="embedding"' in page[rail:talk]


def test_the_history_is_in_the_rail_and_the_documents_are_not(served):
    """What was asked stands in the rail; the documents do not.

    A document belongs to the answer that needed it, so it stands at the end
    of that turn and not once for the whole page.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    rail = page.index('class="col left"')
    talk = page.index('class="col center"')
    assert "what is the window?" in page[rail:talk]
    assert "DESIGN.md" not in page[rail:talk]
    assert "DESIGN.md" in page[talk:]


def test_the_state_of_the_talk_is_in_the_rail(served):
    """What the agent remembers is a state: it stands in the rail."""
    server, address = served
    _index(server.db)
    _talk(server.db)

    page = _get(address, "/?session=work")

    rail = page.index('class="col left"')
    talk = page.index('class="col center"')
    assert "goal: know the schema" in page[rail:talk]


def test_the_history_shows_the_answers_that_were_given(served):
    """The history is the questions that were asked."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address)

    assert "what is the window?" in page


def _item_of_the_history(page: str) -> tuple[str, str]:
    """One line of the history: the whole of it, and what is seen of it."""
    start = page.index('<li><a href="/?series=')
    end = page.index("</a></li>", start)
    item = page[start:end]
    opened = re.search(r"<a [^>]*>", item)
    assert opened is not None
    return item, item[opened.end() :]


def test_the_line_of_the_history_is_the_question_and_the_time(served):
    """One line per conversation: the question it began with, and the time.

    The facts of the conversation are in the title of the line: a list of
    five facts per answer is a wall the reader has to climb.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address)

    _, seen = _item_of_the_history(page)
    assert '<span class="q">what is the window?</span>' in seen
    assert re.search(r'<span class="when">\d\d:\d\d</span>', seen)
    assert "single" not in seen
    assert "cost unknown" not in seen


def test_the_facts_of_the_answer_are_in_the_title(served):
    """The road it took and what it cost: they are there when the reader asks."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address)

    item, _ = _item_of_the_history(page)
    assert "single" in item
    assert "cost unknown" in item


def test_the_documents_of_a_turn_are_named_and_the_path_is_in_the_title(served):
    """The reader knows the name of the document: the path is for the machine."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert '<a href="/documents?document=docs%2FDESIGN.md" title="docs/DESIGN.md">DESIGN.md</a>' in page


def test_the_newest_answer_is_the_last_of_the_talk(served):
    """The newest answer stands at the end of the talk, next to the question box.

    The page has no JavaScript: it cannot scroll itself down to the answer.
    The words of the talk are written in the order they were spoken, and the
    newest turn is named, so that the page jumps to it.
    """
    server, address = served
    _index(server.db)
    _run(server.db)
    _talk(server.db)

    page = _get(address, "/?session=work")

    scroll = page.index('<div class="scroll">')
    assert page.index("the older answer") > scroll
    assert page.index("the older answer") < page.index("the newer answer")
    assert 'id="latest"' in page


def test_the_cost_is_under_the_answer_it_belongs_to(served):
    """What the answer cost stands under the answer: it is that answer's bill.

    The talk is written in the order it was spoken, so what stands under the
    answer in the page stands after it in the words of the page.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert '<div class="cost">' in page
    assert page.index("the room of the context") < page.index("cost unknown: the model has no price")


def test_a_turn_of_the_history_is_read_again(served):
    """A turn of the history is shown in the talk of the page."""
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


def test_the_piece_is_named_and_the_path_is_in_the_title(served):
    """The reader knows the name of the document: the path is for the machine."""
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert '<span class="addr" title="docs/DESIGN.md">' in page
    assert ">DESIGN.md</a>" in page
    assert "/documents?document=docs%2FDESIGN.md" in page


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
