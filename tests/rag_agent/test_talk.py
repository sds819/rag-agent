"""The talk that is written down: the memory of a session, and where it is kept.

The talk of the agent is a thing of the process: it is in the memory of the
agent while the agent lives. The page needs it to outlive the process, so the
talk is written down in the index, and read back from there.
"""

from __future__ import annotations

from contextlib import closing

from rag_agent import memory
from rag_agent.memory import Memory
from rag_agent.store import Store


def _talk(count: int = 3) -> Memory:
    """A talk of so many turns, with a state of two entries."""
    talk = Memory()
    for at in range(count):
        talk.add(f"question {at}", f"answer {at}")
    talk.state = [memory.Entry(memory.GOAL, "know the schema"), memory.Entry(memory.OPEN, "the price")]
    talk.compressed = 5
    return talk


def test_a_talk_written_down_is_read_back_the_same(tmp_path):
    with closing(Store(tmp_path / "index.db")) as store:
        store.write_talk("the-session", memory.as_json(_talk()))

        read = memory.from_json(store.talk("the-session"))

    assert [turn.question for turn in read.turns] == ["question 0", "question 1", "question 2"]
    assert [turn.answer for turn in read.turns] == ["answer 0", "answer 1", "answer 2"]
    assert [entry.kind for entry in read.state] == [memory.GOAL, memory.OPEN]
    assert read.state[0].words == "know the schema"
    assert read.compressed == 5


def test_the_talk_of_a_session_that_has_not_talked_is_empty(tmp_path):
    with closing(Store(tmp_path / "index.db")) as store:
        assert store.talk("the-session") == ""


def test_a_talk_is_written_over_and_not_appended(tmp_path):
    with closing(Store(tmp_path / "index.db")) as store:
        store.write_talk("the-session", memory.as_json(_talk(3)))
        store.write_talk("the-session", memory.as_json(_talk(1)))

        read = memory.from_json(store.talk("the-session"))

    assert len(read.turns) == 1


def test_the_talk_of_one_session_is_not_the_talk_of_another(tmp_path):
    with closing(Store(tmp_path / "index.db")) as store:
        store.write_talk("the-first", memory.as_json(_talk(2)))

        assert store.talk("the-second") == ""


def test_the_talk_of_one_collection_is_not_the_talk_of_another(tmp_path):
    with closing(Store(tmp_path / "index.db", "one")) as store:
        store.write_talk("the-session", memory.as_json(_talk(2)))

    with closing(Store(tmp_path / "index.db", "two")) as other:
        assert other.talk("the-session") == ""


def test_a_talk_that_cannot_be_read_is_no_talk():
    """A body that is broken does not make the memory broken: it is empty."""
    read = memory.from_json("{not json at all")

    assert read.turns == []
    assert read.state == []


def test_a_talk_of_another_shape_is_read_as_far_as_it_goes():
    read = memory.from_json('{"turns": [{"question": "q", "answer": "a"}], "state": [{"kind": "nonsense"}]}')

    assert len(read.turns) == 1
    assert read.state == []
