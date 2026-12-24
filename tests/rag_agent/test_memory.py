"""The talk that came before: the turns of it, and the state they leave."""

from __future__ import annotations

from rag_agent import memory
from rag_agent.memory import Memory
from rag_agent.protocols import Usage


class _Writer:
    """A model that writes the state of a talk, without a network."""

    def __init__(self, answer: str = "", fails: bool = False) -> None:
        self.answer = answer
        self.fails = fails
        self.calls = 0
        self.messages: list[dict] = []

    def complete(self, messages: list[dict]) -> tuple[str, Usage]:
        """The state, and the money it costs."""
        self.calls += 1
        self.messages = list(messages)
        if self.fails:
            raise RuntimeError("the model did not answer")
        return self.answer, Usage(cost=0.0, tokens=10, model="fake-chat")


def _talk(count: int = 8) -> Memory:
    """A talk of so many turns."""
    talk = Memory()
    for at in range(count):
        talk.add(f"question {at}", f"answer {at}")
    return talk


def test_a_line_that_starts_with_a_kind_is_an_entry():
    found = memory.parse("goal: know the schema of the storage")

    assert len(found) == 1
    assert found[0].kind == "goal"
    assert found[0].words == "know the schema of the storage"


def test_a_line_of_prose_is_not_an_entry():
    """The state is data: a line that is not an entry is not data."""
    found = memory.parse("the conversation is about the storage of the documents")

    assert found == []


def test_the_kinds_are_known_in_the_two_languages():
    """The model writes in the language of the talk: both are understood."""
    found = memory.parse("目标: 知道 schema\n约束: 用中文回答")

    assert [entry.kind for entry in found] == ["goal", "constraint"]
    assert found[1].words == "用中文回答"


def test_an_entry_without_words_is_not_an_entry():
    assert memory.parse("goal:") == []


def test_the_state_holds_as_few_entries_as_it_may():
    """The state is read by every answer that follows: it is kept short."""
    found = memory.parse("\n".join(f"fact: the number {at}" for at in range(30)))

    assert len(found) == memory.ENTRIES


def test_the_state_is_not_longer_than_its_limit():
    """A state that costs the room of the pieces again and again is not a state."""
    found = memory.parse("\n".join(f"fact: {'words ' * 200}" for at in range(30)))

    assert len(found) < memory.ENTRIES
    assert sum(len(entry.words) for entry in found) <= memory.LIMIT


def test_the_talk_waits_for_enough_turns_to_be_folded():
    """The compression costs a call of the model: it does not happen at every turn."""
    assert _talk(memory.KEEP + 1).due() is False
    assert _talk(memory.KEEP + memory.EVERY).due() is True


def test_the_last_turns_are_kept_as_they_are():
    talk = _talk(8)

    assert [turn.question for turn in talk.kept()] == ["question 4", "question 5", "question 6", "question 7"]
    assert [turn.question for turn in talk.older()] == ["question 0", "question 1", "question 2", "question 3"]


def test_the_compression_writes_the_state_and_folds_the_older_turns_in():
    talk = _talk(8)
    writer = _Writer("goal: know the schema\nconstraint: answer in Chinese")

    assert talk.compress(writer) is True
    assert [entry.kind for entry in talk.state] == ["goal", "constraint"]
    assert len(talk.turns) == memory.KEEP
    assert talk.compressed == memory.EVERY
    assert talk.reason == ""


def test_a_model_that_does_not_answer_keeps_the_turns():
    """Nothing of the talk is lost because a model did not answer."""
    talk = _talk(8)

    assert talk.compress(_Writer(fails=True)) is False
    assert talk.reason == memory.NO_COMPRESSION
    assert len(talk.turns) == 8
    assert talk.state == []


def test_a_model_that_writes_no_state_keeps_the_turns():
    talk = _talk(8)

    assert talk.compress(_Writer("the conversation went on")) is False
    assert talk.reason == memory.NO_STATE
    assert len(talk.turns) == 8


def test_a_talk_that_is_not_due_is_not_compressed():
    talk = _talk(3)
    writer = _Writer("goal: something")

    assert talk.compress(writer) is False
    assert writer.calls == 0


def test_the_state_stands_before_the_turns():
    """The state steers the answer: it stands first."""
    talk = _talk(2)
    talk.state = [memory.Entry("goal", "know the schema")]

    body = talk.talk()

    assert body.index("[the state of the talk]") < body.index("[the turns of the talk]")
    assert "- goal: know the schema" in body


def test_the_talk_takes_the_room_of_the_window():
    talk = _talk(4)
    before = talk.tokens()

    talk.state = [memory.Entry("goal", "know the schema")]

    assert before > 0
    assert talk.tokens() > before
