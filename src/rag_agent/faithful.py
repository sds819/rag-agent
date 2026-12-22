"""The judge of the faithfulness: is the answer behind the pieces it was given?

The last metric of the design was a promise: a model that reads an answer and
the pieces it was written from, and says which claims of it stand behind them.
The citation metrics cannot say it — they count the names, not the support —
so this is the measure of a claim that has a name and no ground under it.

The judge is off by default: it costs money, it is biased, and a biased number
that looks exact is worse than no number at all. When it is on, the judge is
never the model that wrote the answer, and the baseline says which model it
was — a number without its judge is a number nobody can argue with.

Its words are read as words: a verdict that cannot be read is unknown, not a
zero.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

SYSTEM = """You judge whether the pieces support the claims of an answer.

You are given the pieces the answer was written from, and the answer itself.
For every claim of the answer, decide whether the pieces support it.

- A claim is supported when the pieces say it, or when they say it in other words.
- A claim is not supported when the pieces do not say it, even when they say something close.
- Judge only what the pieces support. Do not judge whether the answer is useful, complete or polite.
- A refusal makes no claim, so it has nothing to be judged on.
- Copy every claim in the words of the answer, in the language of the answer.
- Answer with JSON and nothing else:
  {"claims": [{"claim": "...", "supported": true, "because": "the words of the piece, or why it does not"}]}"""


@dataclass(frozen=True)
class Verdict:
    """One claim of an answer, and what the judge said of it."""

    claim: str
    """The claim, in the words of the answer."""
    supported: bool
    because: str = ""
    """Why the judge said it: the words of the piece, or the reason it does not."""


@dataclass(frozen=True)
class Result:
    """What the judge said of an answer, and what the judge cost."""

    score: float | None = None
    """The share of the claims the pieces support.

    None when the verdict could not be read, and None when the answer makes no
    claim: both are unknown, and neither is a zero."""
    verdicts: tuple[Verdict, ...] = ()
    unfaithful: tuple[str, ...] = ()
    """The claims the judge did not find behind the pieces: the evidence of
    the number, and what a person has to look at."""
    cost: float | None = None
    """The money of the judge. None when the judge has no price: unknown, not zero."""
    tokens: int = 0
    priced: bool = True
    model: str = ""
    """The model that judged. It goes into the baseline: the number is its number."""
    failed: str = ""
    """Why the judge did not answer. Empty when it answered."""


def prompt(question: str, answer: str, pieces: list[tuple[str, str]]) -> str:
    """What the judge is given: the pieces, the question, and the answer.

    The pieces carry their names, so that the judge can look at the piece a
    claim names and not at another one.
    """
    lines = ["The pieces:"]
    for name, text in pieces:
        lines.append(f"[{name}] {text}")
    lines += ["", f"The question: {question}", "", f"The answer: {answer}"]
    return "\n".join(lines)


def _blocks(text: str) -> list[str]:
    """The parts of the answer of the judge that may hold the verdict."""
    whole = (text or "").strip()
    if whole.startswith("{"):
        return [whole]
    first = whole.find("{")
    last = whole.rfind("}")
    if first < 0 or last <= first:
        return []
    return [whole[first : last + 1]]


def parse(text: str) -> list[Verdict] | None:
    """The verdicts the judge wrote, or nothing when they cannot be read.

    A judge that answers with prose is a judge that has not answered: the
    number is unknown, not zero.
    """
    for block in _blocks(text):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        claims = data.get("claims") if isinstance(data, dict) else None
        if not isinstance(claims, list):
            continue
        out: list[Verdict] = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            said = str(claim.get("claim") or "").strip()
            if not said:
                continue
            out.append(Verdict(said, bool(claim.get("supported")), str(claim.get("because") or "").strip()))
        if out:
            return out
    return None


def score_of(verdicts: list[Verdict]) -> float | None:
    """The share of the claims the pieces support.

    An answer that makes no claim has nothing to be faithful to: the number is
    unknown, not one — a refusal must not look like a perfect answer.
    """
    if not verdicts:
        return None
    supported = sum(1 for verdict in verdicts if verdict.supported)
    return supported / len(verdicts)


def judge(question: str, answer: str, pieces: list[tuple[str, str]], model: Any) -> Result:
    """The answer, judged by the model.

    The judge is asked once for the whole answer: it reads the pieces and the
    answer, and it says which claims stand behind the pieces. What it cost is
    the cost of the judgement, and it is kept apart from the cost of the
    answer: one is the price of the work, the other the price of looking at it.
    """
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt(question, answer, pieces)},
    ]
    text, usage = model.complete(messages)
    verdicts = parse(str(text or ""))
    return Result(
        score=score_of(verdicts or []),
        verdicts=tuple(verdicts or ()),
        unfaithful=tuple(verdict.claim for verdict in verdicts or () if not verdict.supported),
        cost=usage.cost,
        tokens=usage.tokens,
        priced=usage.priced,
        model=usage.model,
    )
