"""The answer of the model, as it is written: the reader takes it in pieces.

The page is written while the model writes, so the agent has to tell the
answer as it comes. What is told is what stands behind the library, and the
answer that is written down is the answer that was told.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from rag_agent.agent import RagAgent
from rag_agent.protocols import Stream, Usage
from rag_agent.retrieve import Passage, Retriever
from tests.rag_agent.fakes import FakeChatter


def _passages() -> list[Passage]:
    """The pieces of the library: two documents, one piece each."""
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


class _Comparing(_Fixed):
    """A search that finds the pieces of both sides of a comparison."""

    def retrieve(self, question):
        return [
            Passage(source="a.md", ordinal=0, title="", text="存储是一个文件", score=0.9, identifier="c7f3a2"),
            Passage(source="b.md", ordinal=1, title="", text="检索是一个栈", score=0.8, identifier="a1b2c3"),
        ]


@dataclass
class _Streaming(FakeChatter):
    """A model that writes its answer in pieces, as a model that streams does."""

    pieces: list[str] = field(default_factory=list)

    def stream(self, messages: list[dict]) -> Stream:
        """The answer, one piece at a time, and the money of it."""
        self.messages = list(messages)
        self.calls += 1

        def telling() -> Iterator[str]:
            yield from self.pieces or [self.answer]

        stream = Stream(telling())
        stream.usage = Usage(
            cost=self.cost if self.priced else None,
            tokens=len(str(messages)),
            priced=self.priced,
            model="fake-chat",
        )
        return stream


def test_the_answer_is_told_as_it_is_written():
    """The words come out in pieces, and the reader takes them as they come."""
    chatter = _Streaming(pieces=["the piece says ", "so [c7f3a2]"])
    told: list[str] = []

    RagAgent(_Fixed(), chatter).ask("what is it?", on_text=told.append)

    assert told == ["the piece says ", "so [c7f3a2]"]


def test_the_answer_that_is_told_is_the_answer_that_is_written_down():
    """What the reader saw is what the library keeps."""
    chatter = _Streaming(pieces=["the piece says ", "so [c7f3a2]"])
    told: list[str] = []

    answer = RagAgent(_Fixed(), chatter).ask("what is it?", on_text=told.append)

    assert "".join(told) == answer.text


def test_a_name_that_is_cut_in_two_is_still_a_name():
    """A piece of the model may end in the middle of a name.

    The words are held back until the name is whole: the reader is not shown
    a name that is not there yet.
    """
    chatter = _Streaming(pieces=["the piece says so [c7f", "3a2]"])
    told: list[str] = []

    answer = RagAgent(_Fixed(), chatter).ask("what is it?", on_text=told.append)

    assert "".join(told) == answer.text
    assert "[c7f3a2]" in "".join(told)


def test_a_claim_that_nothing_backs_is_not_told():
    """What is told is what stands behind the library.

    A claim that names a piece the library does not hold stands behind
    nothing, and it is not said: the reader is not shown a claim the agent
    would not stand behind.
    """
    chatter = _Streaming(pieces=["the piece says so [c7f3a2]. ", "the moon is green [zz9999]."])
    told: list[str] = []

    answer = RagAgent(_Comparing(), chatter).ask("存储和检索的区别是什么？", on_text=told.append)

    said = "".join(told)
    assert "moon" not in said
    assert said == answer.text
    assert "self_check" in answer.degraded


def test_a_model_that_cannot_stream_answers_at_once():
    """A model that cannot write in pieces writes it all at once.

    The reader waits for the whole of it, and the answer is the same.
    """
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")
    told: list[str] = []

    answer = RagAgent(_Fixed(), chatter).ask("what is it?", on_text=told.append)

    assert told == ["the piece says so [c7f3a2]"]
    assert answer.text == told[0]


def test_the_money_of_the_stream_is_told():
    """The cost of the call is known when the last piece has come."""
    chatter = _Streaming(pieces=["a piece", "and another"], cost=0.25)

    answer = RagAgent(_Fixed(), chatter).ask("what is it?", on_text=lambda words: None)

    assert answer.cost == 0.25
    assert answer.priced is True


def test_a_model_without_a_price_says_the_cost_is_unknown():
    """A model without a price has an unknown cost, not a cost of zero."""
    chatter = _Streaming(pieces=["a piece"], cost=0.25, priced=False)

    answer = RagAgent(_Fixed(), chatter).ask("what is it?", on_text=lambda words: None)

    assert answer.cost is None
    assert answer.priced is False
