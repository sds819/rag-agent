"""The report: the answer of the agent as a thing a script can read."""

from __future__ import annotations

from rag_agent import report
from rag_agent.agent import Answer
from rag_agent.protocols import Usage
from rag_agent.retrieve import Passage
from rag_agent.store import Run


def _answer() -> Answer:
    """An answer of a question, written by hand."""
    return Answer(
        question="q",
        text="the answer [abc123]",
        passages=[
            Passage(
                source="a.md",
                ordinal=0,
                title="存储设计",
                text="the words",
                score=0.5,
                identifier="abc123",
            )
        ],
        cost=None,
        tokens=12,
        priced=False,
        stages={"chat": Usage(cost=None, tokens=12, priced=False, model="fake-chat")},
    )


def test_the_answer_becomes_data():
    data = report.answer(_answer())

    assert data["answer"] == "the answer [abc123]"
    assert data["question"] == "q"
    assert data["passages"][0]["id"] == "abc123"
    assert data["sources"] == ["a.md — 存储设计 (#1)"]


def test_the_money_of_a_model_without_a_price_is_not_a_zero():
    """An empty field is not a value: the money is unknown, not zero."""
    data = report.answer(_answer())

    assert data["cost"] is None
    assert data["priced"] is False
    assert data["stages"]["chat"]["cost"] is None


def test_the_history_becomes_data():
    one = Run(trace="abc", question="q", started_at=1.0, latency_ms=10, tokens=3, cost=None, priced=False)

    data = report.history([one])

    assert data[0]["trace"] == "abc"
    assert data[0]["cost"] is None
    assert data[0]["priced"] is False
