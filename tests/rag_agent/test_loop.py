"""The loop of the agent: plan, take a tool, judge the evidence, take again, stop."""

from rag_agent import loop
from rag_agent.retrieve import Passage


def _piece(text: str, source: str = "a.md", ordinal: int = 0, name: str = "aaaaaa") -> Passage:
    """A piece of a document, with the name it has in the library."""
    return Passage(source=source, ordinal=ordinal, title="", text=text, score=0.9, identifier=name)


class _Box:
    """The tools of the library, without an index behind them.

    The search is a table: the question that is asked decides what comes
    back. That is what a search does, and it is enough to judge the
    evidence.
    """

    def __init__(self, table: dict[str, list[Passage]] | None = None) -> None:
        self.table = table or {}
        self.asked: list[str] = []
        self.looked: list[tuple[str, int]] = []
        self.read: list[tuple[str, str]] = []

    def search(self, question: str, k: int = 0) -> list[Passage]:
        self.asked.append(question)
        return list(self.table.get(question, []))

    def lookup(self, source: str, ordinal: int) -> Passage | None:
        self.looked.append((source, ordinal))
        return None

    def section(self, source: str, path: str) -> list[Passage]:
        self.read.append((source, path))
        return []

    def documents(self) -> list[dict[str, str]]:
        return [{"source": "a.md"}]


def test_a_question_of_two_things_is_asked_about_each_of_them():
    """A piece of one side does not answer the other: the two are searched apart."""
    assert loop.plan("存储和检索的区别是什么？") == ["存储", "检索"]


def test_a_question_that_asks_two_things_in_turn_is_cut_in_two():
    assert loop.plan("what is the embedding? and what is the rerank?") == [
        "what is the embedding",
        "what is the rerank",
    ]


def test_a_simple_question_is_a_plan_of_one():
    assert loop.plan("what is the storage?") == ["what is the storage?"]


def test_the_question_is_asked_another_way():
    """The words that say nothing about the content are dropped, and the rest is asked."""
    assert loop.rewrite("what is the storage?") == "storage"
    assert "存储" in loop.rewrite("什么是存储？")
    assert loop.rewrite("存储") == "存储"


def test_the_evidence_is_judged_by_the_words():
    """A piece that holds a word of the question may answer it."""
    piece = _piece("the storage of the index")

    assert loop.enough("what is the storage?", [piece]) is True
    assert loop.enough("what is the rerank?", [piece]) is False
    assert loop.enough("what is the storage?", []) is False


def test_the_loop_takes_the_tools_and_gathers_the_pieces():
    """The pieces of both sides of the question end up together."""
    box = _Box(
        {
            "存储": [_piece("存储是一个文件", "a.md", 0, "aaaaaa")],
            "检索": [_piece("检索是一个栈", "b.md", 1, "bbbbbb")],
        }
    )

    found = loop.run(box, "存储和检索的区别是什么？")

    assert len(found.pieces) == 2
    assert found.plan == ["存储", "检索"]
    assert len(found.steps) == 2
    assert found.exhausted is False


def test_the_loop_stops_at_the_third_hop():
    """The budget is a cap and not a wish: the loop never searches for ever."""
    box = _Box()

    found = loop.run(box, "alpha? beta? gamma? delta?", loop.Limits(hops=3))

    assert len(found.steps) == 3
    assert found.exhausted is True


def test_the_loop_stops_when_the_tokens_are_spent():
    box = _Box({"storage": [_piece("the cat sleeps")]})

    found = loop.run(box, "storage", loop.Limits(tokens=1))

    assert found.exhausted is True


def test_the_loop_asks_again_when_the_evidence_is_not_enough():
    """The question is asked another way, and the pieces come then."""
    box = _Box({"storage": [_piece("the storage of the index")]})

    found = loop.run(box, "what is the storage?", loop.Limits(hops=3))

    assert box.asked == ["what is the storage?", "storage"]
    assert len(found.pieces) == 1
    assert len(found.steps) == 2


def test_an_empty_question_goes_nowhere():
    found = loop.run(_Box(), "   ")

    assert found.pieces == []
    assert found.steps == []
