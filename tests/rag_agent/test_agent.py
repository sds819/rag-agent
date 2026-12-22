"""The agent: the prompt, the answer, and what the answer cost."""

import pytest

from rag_agent.agent import Answer, RagAgent, prompt
from rag_agent.retrieve import Passage, Retriever
from tests.rag_agent.fakes import FakeChatter


def _passages() -> list[Passage]:
    return [
        Passage(source="a.md", ordinal=0, title="A title", text="the first piece", score=0.9),
        Passage(source="b.md", ordinal=3, title="", text="the second piece", score=0.5),
    ]


class _Fixed(Retriever):
    """A search that always gives the same pieces."""

    def __init__(self):
        super().__init__(None, None)

    def retrieve(self, question):
        return _passages()


def test_the_prompt_carries_the_numbers_of_the_pieces():
    body = prompt("a question", _passages())

    assert "[1]" in body and "[2]" in body
    assert "the first piece" in body
    assert "a.md — A title (#1)" in body
    assert "b.md (#4)" in body


def test_the_prompt_of_a_question_without_a_piece_says_so():
    body = prompt("a question", [])

    assert "nothing" in body
    assert "[1]" not in body


def test_the_agent_answers_with_the_pieces_it_found():
    chatter = FakeChatter(answer="the answer [1]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert answer.text == "the answer [1]"
    assert len(answer.passages) == 2


def test_the_agent_tells_the_model_to_cite():
    chatter = FakeChatter()

    RagAgent(_Fixed(), chatter).ask("a question")

    system = chatter.messages[0]["content"]
    assert "[" in system and "passages" in system
    assert "[1]" in chatter.messages[1]["content"]


def test_the_cost_of_the_answer_is_kept():
    answer = RagAgent(_Fixed(), FakeChatter(cost=0.25)).ask("a question")

    assert answer.cost == pytest.approx(0.25)
    assert answer.priced is True


def test_a_model_without_a_price_says_the_cost_is_unknown():
    answer = RagAgent(_Fixed(), FakeChatter(priced=False)).ask("a question")

    assert answer.priced is False


def test_the_places_the_answer_came_from_are_named():
    made = Answer(question="q", text="t", passages=_passages())

    assert made.sources() == ["a.md — A title (#1)", "b.md (#4)"]
