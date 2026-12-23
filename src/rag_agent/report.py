"""The report: the answer of the agent as a thing a script can read.

The command prints words for a person; a script wants data. Both are made of
the same answer: this module turns an answer into a plain dictionary, and the
command writes it as json.

Nothing here decides anything: the report says what the answer was made of,
and nothing more. A field that is not known is `null`, never a zero.
"""

from __future__ import annotations

from typing import Any

from rag_agent.agent import Answer
from rag_agent.store import Run


def stages(answer: Answer) -> dict[str, Any]:
    """What each stage of the answer spent.

    The money of a stage that has no price is null: the model has no price,
    and the agent does not add a zero to a number it does not know.
    """
    return {
        name: {
            "tokens": usage.tokens,
            "cost": usage.cost,
            "priced": usage.priced,
            "ms": usage.ms,
            "model": usage.model,
        }
        for name, usage in answer.stages.items()
    }


def answer(given: Answer) -> dict[str, Any]:
    """The answer, as data: the words, the pieces, the money and the marks."""
    return {
        "question": given.question,
        "answer": given.text,
        "route": given.route,
        "route_reason": given.route_reason,
        "abstained": given.abstained,
        "cost": given.cost,
        "priced": given.priced,
        "tokens": given.tokens,
        "latency_ms": given.latency_ms,
        "timings": given.timings,
        "degraded": list(given.degraded),
        "stages": stages(given),
        "manifest": given.manifest.as_dict(),
        "citations": [citation.as_dict() for citation in given.citations],
        "passages": [
            {
                "id": passage.identifier,
                "source": passage.source,
                "title": passage.title,
                "ordinal": passage.ordinal,
                "score": passage.score,
                "flagged": passage.flagged,
            }
            for passage in given.passages
        ],
        "sources": given.sources(),
        "steps": [{"hop": step.hop, "tool": step.tool, "pieces": step.pieces} for step in given.steps],
    }


def run(one: Run) -> dict[str, Any]:
    """One run of the history, as data."""
    return {
        "trace": one.trace,
        "question": one.question,
        "started_at": one.started_at,
        "latency_ms": one.latency_ms,
        "tokens": one.tokens,
        "cost": one.cost,
        "priced": one.priced,
        "route": one.route,
        "stages": one.stages,
        "manifest": one.manifest,
        "citations": one.citations,
        "answer": one.answer,
    }


def history(runs: list[Run]) -> list[dict[str, Any]]:
    """The history of the answers, as data."""
    return [run(one) for one in runs]
