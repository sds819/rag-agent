"""The failure suites of the design: the eight ways a RAG agent goes wrong.

The suites are free and offline: no model, no network, no money. A suite
that is not built yet says so and is not counted as a pass.
"""

from __future__ import annotations

from rag_agent import suites


def test_every_suite_of_the_design_is_there():
    """The checklist of the design (§13.2) is written down in code."""
    names = [suite.__name__ for suite in suites.SUITES]

    assert names == [
        "no_evidence",
        "distractors",
        "instruction_conflict",
        "stale_state",
        "prompt_injection",
        "permission",
        "compression_loss",
        "tool_ambiguity",
    ]


def test_the_suites_that_are_built_all_pass():
    """A suite that fails is a bug of the agent, and it says so out loud."""
    results = suites.run_all()

    assert len(results) == len(suites.SUITES)
    failed = [result for result in results if not result.ok and not result.todo]
    assert failed == [], [result.detail for result in failed]


def test_a_suite_that_is_not_built_is_not_a_pass():
    """A suite that always passes measures nothing."""
    results = {result.name: result for result in suites.run_all()}

    todo = results["compression_loss"]
    assert todo.todo is True
    assert todo.ok is False
    assert todo.detail


def test_a_suite_that_breaks_is_a_suite_that_fails(monkeypatch):
    """A suite that raises is a suite that fails: the run does not stop."""

    def boom() -> suites.Result:
        raise RuntimeError("the suite is broken")

    monkeypatch.setattr(suites, "SUITES", (boom,))
    results = suites.run_all()

    assert len(results) == 1
    assert results[0].ok is False
    assert "the suite is broken" in results[0].detail
