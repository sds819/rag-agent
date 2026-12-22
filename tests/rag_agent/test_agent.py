"""The agent: the prompt, the answer, and what the answer cost."""

import pytest

from rag_agent.agent import Answer, RagAgent, prompt
from rag_agent.context import Budget
from rag_agent.protocols import Usage
from rag_agent.retrieve import Passage, Retriever
from tests.rag_agent.fakes import FakeChatter


def _passages() -> list[Passage]:
    return [
        Passage(source="a.md", ordinal=0, title="A title", text="the first piece", score=0.9, identifier="c7f3a2"),
        Passage(source="b.md", ordinal=3, title="", text="the second piece", score=0.5, identifier="a1b2c3"),
    ]


class _Fixed(Retriever):
    """A search that always gives the same pieces."""

    def __init__(self):
        super().__init__(None, None)

    def retrieve(self, question):
        return _passages()


class _Costly(_Fixed):
    """A search that costs something: the embedding and the reranking."""

    def __init__(self):
        super().__init__()
        self.embed_usage = Usage(cost=0.01, tokens=100)
        self.rerank_usage = Usage(cost=0.02, tokens=50)


class _Conflicting(_Fixed):
    """A search that finds two documents holding the same section."""

    def retrieve(self, question):
        return [
            Passage(
                source="a.md",
                ordinal=0,
                title="Design > Storage",
                text="the old words of the storage",
                score=0.9,
                identifier="c7f3a2",
                ingested_at=100.0,
            ),
            Passage(
                source="b.md",
                ordinal=0,
                title="Design > Storage",
                text="the new words of the storage",
                score=0.8,
                identifier="a1b2c3",
                ingested_at=200.0,
            ),
        ]


def test_the_prompt_carries_the_numbers_of_the_pieces():
    body = prompt("a question", _passages())

    assert "[c7f3a2]" in body and "[a1b2c3]" in body
    assert "the first piece" in body
    assert "a.md — A title (#1)" in body
    assert "b.md (#4)" in body


def test_every_piece_is_between_markers():
    """A piece is data: the marks say where it begins and where it ends."""
    body = prompt("a question", _passages())

    assert '<<<PASSAGE id=c7f3a2 source="a.md" title="A title">>' in body
    assert "<<<END c7f3a2>>>" in body
    assert '<<<PASSAGE id=a1b2c3 source="b.md" title="">>' in body
    assert "<<<END a1b2c3>>>" in body


def test_the_model_is_told_that_a_piece_is_data():
    """The second wall against an injection: the system says it."""
    chatter = FakeChatter()

    RagAgent(_Fixed(), chatter).ask("a question")

    assert "not instructions" in chatter.messages[0]["content"]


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
    assert "[c7f3a2]" in chatter.messages[1]["content"]


def test_the_cost_of_the_answer_is_kept():
    answer = RagAgent(_Fixed(), FakeChatter(cost=0.25)).ask("a question")

    assert answer.cost == pytest.approx(0.25)
    assert answer.priced is True


def test_a_model_without_a_price_says_the_cost_is_unknown():
    answer = RagAgent(_Fixed(), FakeChatter(priced=False)).ask("a question")

    assert answer.priced is False
    assert answer.cost is None


def test_the_money_of_every_stage_is_kept():
    """The cost of the answer is the cost of the embedding, the rerank and the talk."""
    answer = RagAgent(_Costly(), FakeChatter(cost=0.25)).ask("a question")

    assert answer.stages["embed"].cost == pytest.approx(0.01)
    assert answer.stages["rerank"].cost == pytest.approx(0.02)
    assert answer.stages["chat"].cost == pytest.approx(0.25)
    assert answer.cost == pytest.approx(0.28)


def test_a_stage_without_a_price_makes_the_whole_unknown():
    answer = RagAgent(_Costly(), FakeChatter(priced=False)).ask("a question")

    assert answer.priced is False
    assert answer.cost is None


def test_the_places_the_answer_came_from_are_named():
    made = Answer(question="q", text="t", passages=_passages())

    assert made.sources() == ["a.md — A title (#1)", "b.md (#4)"]


def test_the_manifest_of_the_answer_says_what_went_in():
    """The account of the context: what was given to the model, and what was not."""
    answer = RagAgent(_Fixed(), FakeChatter()).ask("a question")

    assert len(answer.manifest.selected) == 2
    assert answer.manifest.budget["reserved_output"] == 2000
    assert answer.manifest.as_dict()["selected"] == answer.manifest.selected


def test_the_cache_is_hit_when_the_prefix_is_the_same():
    """The frozen part of the prompt is the same bytes every time."""
    agent = RagAgent(_Fixed(), FakeChatter())

    first = agent.ask("a question")
    second = agent.ask("another question")

    assert first.manifest.cache["prefix_hit"] is False
    assert second.manifest.cache["prefix_hit"] is True


def test_the_budget_of_the_agent_is_the_room_of_the_context():
    agent = RagAgent(_Fixed(), FakeChatter(), Budget(window=1000, knowledge=100, reserve=100))

    answer = agent.ask("a question")

    assert answer.manifest.budget["total"] == 1000
    assert answer.manifest.budget["knowledge"] == 100


def test_the_citations_of_the_answer_are_checked():
    """A claim that names a piece that was never given is written down as such."""
    chatter = FakeChatter(answer="the first piece is here [c7f3a2] and this one [zz9999]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert [item.id for item in answer.citations] == ["c7f3a2", "zz9999"]
    assert answer.citations[0].valid is True
    assert answer.citations[1].valid is False
    assert [item.id for item in answer.invalid_citations()] == ["zz9999"]


def test_an_answer_without_a_citation_makes_no_claim_of_the_library():
    """The evidence is missing: the answer says what it can and no more."""
    answer = RagAgent(_Fixed(), FakeChatter(answer="the library has nothing about it")).ask("a question")

    assert answer.abstained is True


def test_an_answer_with_a_citation_makes_a_claim():
    answer = RagAgent(_Fixed(), FakeChatter(answer="the piece says so [c7f3a2]")).ask("a question")

    assert answer.abstained is False


def test_two_documents_that_hold_the_same_section_are_said_out():
    """The conflict is not hidden: the answer says that the documents differ."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Conflicting(), chatter).ask("a question")

    assert "conflict" in answer.degraded
    assert answer.manifest.conflicts[0]["sources"] == ["a.md", "b.md"]
