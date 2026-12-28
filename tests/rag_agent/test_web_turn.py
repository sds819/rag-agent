"""The shape of a turn: the question on the left, the answer on the right.

The talk of the page reads downwards, the newest turn is the one that is
named, and the documents a turn needed stand at the end of it.
"""

from __future__ import annotations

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


def _run(db: str, trace: str = "t-1", question: str = "what is the window?") -> None:
    """A run in the history: a question, an answer, and the pieces behind it.

    Two of the pieces are of the same document, and one is of another: the
    documents of the turn are two, and the first one has two pieces.
    """
    store = Store(db, "default")
    store.write_run(
        Run(
            trace=trace,
            question=question,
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
                        "score_rerank": None,
                        "tokens": 128,
                        "flagged": False,
                    },
                    {
                        "id": "doc-2",
                        "source": "docs/DESIGN.md",
                        "title": "Design > Search",
                        "score_fused": 0.0164,
                        "score_rerank": None,
                        "tokens": 64,
                        "flagged": False,
                    },
                    {
                        "id": "doc-3",
                        "source": "docs/other.md",
                        "title": "Other",
                        "score_fused": 0.0164,
                        "score_rerank": None,
                        "tokens": 32,
                        "flagged": False,
                    },
                ]
            },
            citations=[
                {"id": "docone", "valid": True},
                {"id": "doc-1", "valid": True},
                {"id": "doc-2", "valid": True},
                {"id": "doc-3", "valid": True},
            ],
            answer="the room of the context [docone]",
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
                ]
            )
        ),
    )
    store.close()


def test_the_question_stands_on_the_left_and_the_answer_on_the_right(served):
    """The question is a bubble on the left, the answer is a bubble on the right.

    The talk reads the way a chat reads: the two sides of a turn stand one
    under the other, and every bubble is as wide as its words.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    turn = page[page.index('<div class="turn">') : page.index("</section>", page.index('<div class="turn">'))]
    assert turn.index('class="said"') < turn.index('class="told"')
    assert ".said { align-self: flex-start; max-width: 64%;" in page
    assert ".told {" in page
    assert "align-self: flex-end;" in page
    assert ".turn { display: flex; flex-direction: column;" in page


def test_the_documents_of_a_turn_stand_at_the_end_of_it(served):
    """The documents a turn needed stand at the end of that turn.

    A document belongs to the answer that needed it, and not to the page:
    the page does not list the documents of the index apart.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    said = "<h2>the documents of this turn:</h2>"
    assert said in page
    assert '<a href="/documents?document=docs%2FDESIGN.md" title="docs/DESIGN.md">DESIGN.md</a>' in page
    assert page.index(said) > page.index("the room of the context")


def test_the_documents_are_not_listed_once_for_the_whole_page(served):
    """The page does not carry a list of the documents of the index.

    The list of every document is on its own page; the page of the talk
    names the documents of the turn that needed them.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    rail = page[page.index('class="col left"') : page.index('class="col center"')]
    assert "a.md" not in rail
    assert 'class="sources"' not in page


def test_the_newest_turn_stands_against_the_question_box(served):
    """The newest turn is the one the reader came for, and it stays.

    The talk is one scroll: the older turns and the newest turn are in the
    same column, and the column is reversed, so that the scroll opens on the
    newest turn — the one that is being written — and the words of it are
    seen as they come.
    """
    server, address = served
    _index(server.db)
    _run(server.db)
    _talk(server.db)

    page = _get(address, "/?session=work")

    scroll = page.index('<div class="scroll">')
    newest = page.index('<div class="newest">')
    ask = page.index('class="glass card ask-card"')
    assert scroll < newest < ask
    assert 'id="latest"' in page
    assert 'action="/#latest"' in page
    assert "flex-direction: column-reverse" in page


def test_the_talk_of_the_page_is_written_in_the_order_it_was_spoken(served):
    """The words of the talk are in the order the talk was spoken.

    The oldest turn is at the top and the newest turn is at the bottom,
    against the question box. The column that shows them is reversed, and
    the newest turn stands first in it — but the words of the page are
    written in the order the talk was spoken.
    """
    server, address = served
    _index(server.db)
    _talk(server.db)

    page = _get(address, "/?session=work")

    talk = page[page.index('<div class="scroll">') :]
    assert talk.index("the older question") < talk.index("the newer question")
    assert ".newest {\n  order: -1;" in page


def test_the_words_about_the_names_stand_once_and_the_names_follow(served):
    """The words about the names of a turn stand once.

    A turn names many pieces and says about them the same thing: the words
    stand once, and the names follow them. The row does not take the room of
    the answer.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert page.count("the name points at a piece of the library") == 1
    said = '<span class="chip id">'
    assert said in page
    names = page[page.index(said) : page.index("</span>", page.index(said))]
    assert names.count("<a") == 4
    assert "[doc-1]" in names and "[doc-2]" in names and "[doc-3]" in names


def test_a_document_of_a_turn_is_one_line_with_the_pieces_of_it(served):
    """A document of a turn is one line: its name, and after it its pieces.

    Two pieces of the same document are one line, and two documents are two
    lines: the reader sees which book the answer came from, and which words
    of it, without a list that takes the room of the answer.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    start = page.index('<ul class="documents-list">')
    lines = page[start : page.index("</ul>", start)]
    assert lines.count("<li>") == 2
    assert "DESIGN.md</a></span>: " in lines
    assert "doc-1</a>, <a" in lines
    assert "doc-2</a>" in lines
    assert "other.md</a></span>: " in lines


def test_the_names_of_the_citations_keep_their_brackets(served):
    """The names of the citations are said between brackets.

    The reader sees where one name ends and the next begins, and the names
    that point at nothing are said the same way as the ones that point at
    something.
    """
    server, address = served
    _index(server.db)
    _run(server.db)

    page = _get(address, "/?run=t-1")

    assert '<a class="cite" href="/piece/docone">[docone]</a>' in page
