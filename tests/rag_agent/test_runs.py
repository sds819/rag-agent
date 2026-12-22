"""The history of the agent: every answer leaves a row behind."""

from rag_agent import cli
from rag_agent.agent import RagAgent
from rag_agent.retrieve import Passage, Retriever
from rag_agent.store import DEFAULT_COLLECTION, Run, Store
from tests.rag_agent.fakes import FakeChatter


def _store(tmp_path) -> Store:
    """An index with nothing in it, but with a table of history."""
    return Store(tmp_path / "index.db", DEFAULT_COLLECTION)


class _Fixed(Retriever):
    """A search that always gives the same piece, and that has an index."""

    def __init__(self, store):
        super().__init__(None, None)
        self.store = store

    def retrieve(self, question):
        return [Passage(source="a.md", ordinal=0, title="A title", text="the piece", score=0.9, identifier="c7f3a2")]


def test_a_run_is_written_and_read_back(tmp_path):
    """What is written down is what is read back: the row does not change."""
    store = _store(tmp_path)

    store.write_run(
        Run(
            trace="abc123",
            question="what is it?",
            started_at=1000.0,
            latency_ms=1234,
            tokens=99,
            cost=0.5,
            priced=True,
            route="single",
            stages={"chat": {"tokens": 99, "cost": 0.5, "ms": 12.0}},
            manifest={"selected": ["c7f3a2"]},
            citations=[{"id": "c7f3a2", "in_retrieved": True, "valid": True}],
        )
    )
    history = store.runs()

    assert len(history) == 1
    run = history[0]
    assert run.trace == "abc123"
    assert run.question == "what is it?"
    assert run.latency_ms == 1234
    assert run.tokens == 99
    assert run.cost == 0.5
    assert run.priced is True
    assert run.route == "single"
    assert run.stages["chat"]["tokens"] == 99
    assert run.manifest["selected"] == ["c7f3a2"]
    assert run.citations[0]["id"] == "c7f3a2"
    assert run.citations[0]["valid"] is True


def test_a_run_without_a_price_keeps_its_money_unknown(tmp_path):
    """A model without a price has an unknown cost, not a cost of zero."""
    store = _store(tmp_path)

    store.write_run(Run(trace="abc123", question="q", started_at=1.0, cost=None, priced=False))
    run = store.runs()[0]

    assert run.cost is None
    assert run.priced is False


def test_the_history_is_of_the_newest_first(tmp_path):
    store = _store(tmp_path)

    store.write_run(Run(trace="first", question="q", started_at=1.0))
    store.write_run(Run(trace="second", question="q", started_at=2.0))

    assert [run.trace for run in store.runs()] == ["second", "first"]


def test_the_history_of_one_collection_is_not_the_history_of_another(tmp_path):
    store = _store(tmp_path)
    store.write_run(Run(trace="mine", question="q", started_at=1.0))

    other = Store(tmp_path / "index.db", "other")
    assert other.runs() == []


def test_the_answer_of_the_agent_leaves_a_row(tmp_path):
    """Every answer is written down: the history is the account of the agent."""
    store = _store(tmp_path)

    answer = RagAgent(_Fixed(store), FakeChatter(answer="the piece says so [c7f3a2]")).ask("what is it?")

    history = store.runs()
    assert len(history) == 1
    run = history[0]
    assert run.trace == answer.trace
    assert run.route == answer.route
    assert run.latency_ms == answer.latency_ms
    assert run.tokens == answer.tokens
    assert run.manifest["selected"] == answer.manifest.as_dict()["selected"]
    assert run.citations[0]["id"] == "c7f3a2"


def test_three_answers_leave_three_rows(tmp_path):
    """The acceptance of the milestone: three questions, three rows."""
    store = _store(tmp_path)
    agent = RagAgent(_Fixed(store), FakeChatter(answer="the piece says so [c7f3a2]"))

    for _ in range(3):
        agent.ask("what is it?")

    history = store.runs()
    assert len(history) == 3
    assert all(run.latency_ms >= 0 for run in history)
    assert all(run.tokens >= 0 for run in history)


def test_the_history_says_when_the_question_was_asked(tmp_path):
    """The time of a run is the time of the wall: 1970 is not a time."""
    store = _store(tmp_path)

    RagAgent(_Fixed(store), FakeChatter(answer="the piece says so [c7f3a2]")).ask("what is it?")

    run = store.runs()[0]
    assert run.started_at > 1_600_000_000


def test_a_run_that_cannot_be_written_is_not_a_failure(tmp_path):
    """The history is a convenience: an answer is not lost because of it."""
    store = _store(tmp_path)
    store.write_run = lambda run: 1 / 0  # type: ignore[method-assign]

    answer = RagAgent(_Fixed(store), FakeChatter(answer="the piece says so [c7f3a2]")).ask("what is it?")

    assert answer.text


def test_the_command_shows_the_history(tmp_path, capsys):
    """The user may ask what happened."""
    store = _store(tmp_path)
    store.write_run(Run(trace="abc123", question="q", started_at=1000.0, latency_ms=42, tokens=7, route="single"))
    store.close()

    assert cli.main(["runs", "--db", str(tmp_path / "index.db"), "--collection", DEFAULT_COLLECTION]) == 0

    out = capsys.readouterr().out
    assert "single" in out
    assert "42" in out
