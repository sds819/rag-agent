"""The loop of the agent: plan, take a tool, judge the evidence, take again, write, check.

A question that needs more than one hop is not answered by one search. The
loop asks the question in pieces: it plans the sub-questions, takes a tool for
each of them, and judges whether the pieces that came back answer the
sub-question. When they do not, the question is asked another way — the words
that say nothing about the content are dropped — and the tool is taken again.

The loop stops at three places: the hops are over, the tokens are spent, or
the time is up. At that point it must write or abstain, and it must not
search for ever: a question that hangs is worse than a question that gives up.

The permission of the tools is the permission of the search: the filters of
the search are pushed into the index, and a tool that is asked for a document
that is not wanted says nothing. The permission is not a line in the prompt.

The plan is a cut of the question and not a model call: a plan that costs a
model call doubles the price of the question, and a cut is enough for the
questions that need more than one hop.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import Any

from rag_agent.retrieve import Passage
from rag_agent.tokenize import estimate, search_text

HOPS = 3
"""How many times the loop may take a tool."""

TOKENS = 6000
"""How many tokens the pieces of the loop may take together."""

SECONDS = 30.0
"""How long the loop may run."""

SPLIT = re.compile(r"[?？;；\n]|(?:然后)|(?:接着)|(?:\band then\b)|(?:\bafter that\b)")
"""Where a question falls into more than one question."""

CONJUNCTION = re.compile(r"\s+(?:and|vs\.?|versus)\s+|(?:和|与|跟|及)")
"""Where a question holds two things side by side."""

COMPARISON = re.compile(
    r"(?:两者|分别|区别|差异|比较|对比|\bcompare\b|\bcomparison\b|\bdifferences?\b|\bversus\b)",
    re.IGNORECASE,
)
"""The words that say a question compares two things."""

TAIL = re.compile(
    r"(?:的)?(?:区别|差别|差异|不同)(?:是什么|是啥|在哪里)?[?？]?$|(?:是什么|是啥|有哪些|有什么|在哪)[?？]?$"
)
"""The tail of a question that says nothing about the content."""

ORDINAL = re.compile(r"(?:#|＃|第)\s*(\d+)")
"""The words that name a piece of a document by its number."""

STOP_CJK = ("请问", "为什么", "怎么样", "什么", "怎么", "如何", "哪些", "哪个", "是否", "多少", "能否")
"""The Chinese words that say nothing about the content."""

STOP_LATIN = (
    "what",
    "how",
    "why",
    "which",
    "who",
    "when",
    "where",
    "please",
    "does",
    "do",
    "is",
    "are",
    "the",
    "of",
    "to",
    "in",
    "about",
    "tell",
    "me",
)
"""The Latin words that say nothing about the content."""


@dataclass(frozen=True)
class Limits:
    """The three caps of the loop: the hops, the tokens and the time."""

    hops: int = HOPS
    tokens: int = TOKENS
    seconds: float = SECONDS


@dataclass(frozen=True)
class Step:
    """What one hop of the loop did."""

    hop: int
    """Which hop it was. The loop counts them, the budget stops them."""
    tool: str
    """The tool that was taken."""
    question: str
    """The question that was asked."""
    pieces: int
    """How many pieces it gave."""
    enough: bool
    """Whether the pieces answered the question."""


@dataclass
class Result:
    """What the loop found, and what it did to find it."""

    pieces: list[Passage] = field(default_factory=list)
    """The pieces the loop gathered, the best first."""
    steps: list[Step] = field(default_factory=list)
    """The hops of the loop."""
    plan: list[str] = field(default_factory=list)
    """The sub-questions the loop asked."""
    exhausted: bool = False
    """True when the budget ran out before the evidence was enough."""


def _sides(text: str) -> list[str]:
    """The two things a question compares, when it compares two things."""
    if not COMPARISON.search(text):
        return []
    match = CONJUNCTION.search(text)
    if not match:
        return []
    left = text[: match.start()].strip(" ，,的？?")
    right = text[match.end() :].strip(" ，,的？?")
    out = []
    for side in (left, right):
        side = TAIL.sub("", side).strip(" ，,的？?")
        if side:
            out.append(side)
    return out if len(out) == 2 else []


def _content(text: str) -> set[str]:
    """The words of a text that say something about the content.

    The words that say nothing about the content are dropped: "the" and
    "is" are in every sentence of the world, and a piece that holds "the"
    says nothing about a question that holds "the".
    """
    terms = set(search_text(text).split())
    return {term for term in terms if term not in STOP_CJK and term not in STOP_LATIN}


def _clean(part: str) -> str:
    """A part of a question, without the word that joins it to the one before."""
    text = part.strip(" ，,。？?")
    for word in ("and then ", "and ", "then ", "然后", "接着", "以及"):
        if text.lower().startswith(word):
            text = text[len(word) :].strip(" ，,。？?")
            break
    return text


def plan(question: str) -> list[str]:
    """The sub-questions of the question.

    A question that compares two things is asked about each of them: the
    whole question is still the question that is answered, but the search
    runs on the two sides, because a piece of one side does not answer the
    other.
    """
    text = (question or "").strip()
    if not text:
        return []
    parts = [part for part in (_clean(part) for part in SPLIT.split(text)) if part]
    if len(parts) > 1:
        return parts
    return _sides(text) or [text]


def rewrite(question: str) -> str:
    """The question, asked another way.

    The words that say nothing about the content — the question words, the
    adverbs — are dropped, and what is left is asked again. A question that
    becomes empty keeps its own words: there is nothing left to ask.
    """
    text = question or ""
    for word in STOP_CJK:
        text = text.replace(word, " ")
    for word in STOP_LATIN:
        text = re.sub(rf"\b{word}\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ，,？?")
    return text or question


def enough(question: str, pieces: list[Passage]) -> bool:
    """Whether the pieces answer the question.

    The judgement is about the words: a piece that holds a word of the
    question may answer it. The score of the search alone does not say — a
    fused score says the piece is near the question, not that it answers it.
    """
    if not pieces:
        return False
    terms = _content(question)
    if not terms:
        return False
    return any(terms & _content(piece.text) for piece in pieces if piece.text)


def _paths(question: str) -> list[str]:
    """The heading paths a question may hold, the longest first.

    The path of a heading is a chain: "设计 > 存储". A question that holds a
    chain may hold it with words after it, so the long paths are tried first
    and the short ones after: the one that the index knows is the one that is
    used.
    """
    if ">" not in question:
        return []
    parts = [part.strip() for part in question.split(">")]
    out = []
    for number in range(len(parts), 1, -1):
        out.append(" > ".join(part for part in parts[:number] if part))
    return out


def _named_source(toolbox: Any, question: str) -> str:
    """The document the question names, if it names one."""
    for entry in toolbox.documents():
        name = str(entry.get("source", ""))
        if not name:
            continue
        if name in question:
            return name
        stem = name.rsplit(".", 1)[0]
        if len(stem) >= 3 and stem in question:
            return name
    return ""


def _ordinal(question: str) -> int | None:
    """The number of the piece the question names, if it names one."""
    match = ORDINAL.search(question)
    if not match:
        return None
    return max(0, int(match.group(1)) - 1)


def _take(toolbox: Any, question: str) -> tuple[list[Passage], str]:
    """The tool that answers the question, and what it says.

    The tool is chosen by what the question names: a document and a number
    is a piece, a document and a heading path is a section, and anything else
    is a search.
    """
    source = _named_source(toolbox, question)
    ordinal = _ordinal(question)
    if source and ordinal is not None:
        piece = toolbox.lookup(source, ordinal)
        return ([piece] if piece else []), "exact_lookup"
    if source:
        for path in _paths(question):
            found = toolbox.section(source, path)
            if found:
                return found, "read_section"
    return toolbox.search(question), "hybrid_search"


def _key(piece: Passage) -> str:
    """The name of a piece, or the place of it when it has no name."""
    return piece.identifier or f"{piece.source}:{piece.ordinal}"


def run(toolbox: Any, question: str, limits: Limits | None = None) -> Result:
    """The pieces the loop found, and the steps it took.

    The loop asks the plan, and when the evidence of a sub-question is not
    enough it asks it another way. It stops at the caps: the hops, the
    tokens and the time. At the caps it returns what it has — the caller
    writes the answer or abstains, and never searches for ever.
    """
    limits = limits or Limits()
    questions = plan(question)
    if not questions:
        return Result()
    started = time.monotonic()
    steps: list[Step] = []
    pieces: list[Passage] = []
    seen: set[str] = set()
    spent = 0
    exhausted = False
    for ask in questions:
        query = ask
        while True:
            if len(steps) >= limits.hops:
                exhausted = True
                break
            if time.monotonic() - started > limits.seconds:
                exhausted = True
                break
            found, tool = _take(toolbox, query)
            steps.append(Step(hop=len(steps) + 1, tool=tool, question=query, pieces=len(found), enough=False))
            for piece in found:
                name = _key(piece)
                if name in seen:
                    continue
                seen.add(name)
                pieces.append(piece)
            spent += sum(estimate(piece.text) for piece in found)
            steps[-1] = replace(steps[-1], enough=enough(ask, found))
            if steps[-1].enough:
                break
            if spent >= limits.tokens:
                exhausted = True
                break
            query = rewrite(ask)
            if query == ask:
                """There is nothing left to change: asking again is the same question."""
                break
        if exhausted:
            break
    return Result(pieces=pieces, steps=steps, plan=questions, exhausted=exhausted)
