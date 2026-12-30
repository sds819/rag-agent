"""The context of an answer is a budget, and the pieces that go into it are chosen to fit.

The window of the model is a limit and not a goal. The room for the pieces is
therefore a number that is written down, and the room for the answer is kept
apart from it: an input that fills the window cuts the answer, and that fault
is often taken for "the model is not good enough".

When the budget is not enough, a whole piece is left out — never half a
sentence. Half a sentence is worse than one piece less.

The pieces are also put in an order that fights the lost-in-the-middle of the
long context: the best piece first, right after the system instructions, and
the second best last, where the end of the context is still read closely.

Every answer leaves a manifest behind: what went in, what was left out and
why. That manifest is what tells a change of the model apart from a change
of the search.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_agent import tokenize, words
from rag_agent.retrieve import Passage

DEFAULT_WINDOW = 12000
"""The window of the model, in tokens."""

DEFAULT_BUDGET = 6000
"""The room for the pieces of the context, in tokens."""

DEFAULT_RESERVE = 2000
"""The room for the answer. It is never given to the pieces."""

DEDUPE = 0.9
"""Two pieces that say this much the same are one piece."""

REASONS = ("low_score", "duplicate", "budget", "filtered")
"""The words of the reasons a piece was left out."""


@dataclass(frozen=True)
class Budget:
    """The room there is, and the room that is kept for the answer."""

    window: int = DEFAULT_WINDOW
    """The window of the model."""
    knowledge: int = DEFAULT_BUDGET
    """The room for the pieces."""
    reserve: int = DEFAULT_RESERVE
    """The room for the answer. It is never given to the pieces."""

    @property
    def room(self) -> int:
        """The room the pieces may take: the window less the room of the answer."""
        return max(0, min(self.knowledge, self.window - self.reserve))


@dataclass
class Piece:
    """A piece of a document, as the context holds it."""

    passage: Passage
    """The piece as the search found it."""
    text: str
    """The text that goes into the context: the parent of the piece, if it fits."""
    tokens: int = 0
    """How many tokens the text is worth."""
    score: float = 0.0
    """The score that ordered it."""


@dataclass
class Manifest:
    """What went into the context, and what was left out."""

    selected: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    trimmed: dict[str, int] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    """The places where two documents say something about the same section."""

    history: dict[str, Any] = field(default_factory=dict)
    """The talk that came before: the turns of it, and the state they leave."""

    def as_dict(self) -> dict[str, Any]:
        """The manifest as a plain thing: it goes into the run table as it is."""
        return {
            "selected": self.selected,
            "rejected": self.rejected,
            "trimmed": self.trimmed,
            "budget": self.budget,
            "cache": self.cache,
            "conflicts": self.conflicts,
            "history": self.history,
        }


@dataclass
class Context:
    """The pieces that go into the answer, in the order they go in."""

    pieces: list[Piece] = field(default_factory=list)
    manifest: Manifest = field(default_factory=Manifest)
    """The account of what was done: what went in, and what did not."""


def reason_word(reason: str) -> str:
    """The word of a reason: the manifest speaks the language of the user.

    The reason is written in the manifest as it is ("budget"), and the word
    of it lives in the words of the command.
    """
    key = f"reason_{reason}"
    return key if key in words.WORDS else reason


def _alike(left: set[str], right: set[str]) -> float:
    """How much the two sets of words say the same thing."""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _edges(pieces: list[Piece]) -> list[Piece]:
    """The best piece first, the second best last, the rest in the middle.

    The model reads the beginning and the end of a long context more closely
    than the middle, so the two pieces that matter most go to the two ends.
    """
    if len(pieces) <= 2:
        return list(pieces)
    return [pieces[0], *pieces[2:], pieces[1]]


def _newest_first(pieces: list[Piece]) -> list[Piece]:
    """The pieces that talk about the same section: the newest one comes first.

    Two documents may hold the same section, and they may not say the same
    thing about it. The rule is the plain one: the newer document wins, and
    the older one is still there to be read.
    """
    out = list(pieces)
    for at in range(len(out)):
        for other in range(at + 1, len(out)):
            first, second = out[at], out[other]
            if not first.passage.title or first.passage.title != second.passage.title:
                continue
            if first.passage.source == second.passage.source:
                continue
            if second.passage.ingested_at > first.passage.ingested_at:
                out[at], out[other] = second, first
    return out


def _conflicts(pieces: list[Piece]) -> list[dict[str, Any]]:
    """The sections that two documents both hold: a place where they may disagree."""
    groups: dict[str, list[Piece]] = {}
    for piece in pieces:
        if piece.passage.title:
            groups.setdefault(piece.passage.title, []).append(piece)
    out: list[dict[str, Any]] = []
    for title, group in sorted(groups.items()):
        sources = sorted({piece.passage.source for piece in group})
        if len(sources) > 1:
            out.append(
                {
                    "title": title,
                    "sources": sources,
                    "ids": [piece.passage.identifier for piece in group],
                }
            )
    return out


def build(
    passages: Sequence[Passage],
    budget: Budget | None = None,
    parent_of: Callable[[int], str] | None = None,
    floor: float = 0.0,
    wanted: set[str] | None = None,
    dedupe: float = DEDUPE,
    estimator: Callable[[str], int] | None = None,
) -> Context:
    """The pieces that fit in the budget, and the manifest of the choosing.

    The pieces come in the order of the search: the best first. A piece whose
    words say the same as a piece already taken is left out; so is a piece
    whose score is under the floor, and a piece of a document that is not
    wanted; and a piece that does not fit the room that is left.

    A piece that has a parent may bring it: the parent is the context around
    the piece, and it is worth more than the piece alone. When the parent does
    not fit, the piece itself is the fallback.
    """
    budget = budget or Budget()
    estimator = estimator or tokenize.ESTIMATOR
    room = budget.room
    chosen: list[Piece] = []
    rejected: list[dict[str, Any]] = []
    seen: list[set[str]] = []
    used = 0
    dropped = 0
    saved = 0

    for passage in passages:
        if wanted is not None and passage.source not in wanted:
            rejected.append({"id": passage.identifier, "reason": "filtered"})
            continue
        if passage.score < floor:
            rejected.append({"id": passage.identifier, "reason": "low_score"})
            continue
        words = set(tokenize.search_text(passage.text).split())
        if any(_alike(words, other) > dedupe for other in seen):
            rejected.append({"id": passage.identifier, "reason": "duplicate"})
            continue
        text = passage.text
        parent = parent_of(passage.chunk_id) if parent_of and passage.chunk_id else ""
        if parent and used + estimator(parent) <= room:
            text = parent
        tokens = estimator(text)
        if used + tokens > room:
            """The piece does not fit. A piece is left out whole, never cut in half."""
            rejected.append({"id": passage.identifier, "reason": "budget"})
            dropped += 1
            saved += tokens
            continue
        used += tokens
        seen.append(words)
        chosen.append(Piece(passage=passage, text=text, tokens=tokens, score=passage.score))

    ordered = _edges(_newest_first(chosen))
    manifest = Manifest(
        selected=[
            {
                "id": piece.passage.identifier,
                "source": piece.passage.source,
                "title": piece.passage.title,
                "score_vector": piece.passage.vector_score,
                "score_rerank": piece.passage.rerank_score,
                "score_fused": piece.passage.fused_score,
                "tokens": piece.tokens,
                "flagged": piece.passage.flagged,
            }
            for piece in ordered
        ],
        rejected=rejected,
        trimmed={"dropped": dropped, "tokens_saved": saved},
        budget={
            "total": budget.window,
            "reserved_output": budget.reserve,
            "knowledge": budget.knowledge,
            "used": used,
            "fill_rate": round(used / room, 4) if room else 0.0,
        },
        cache={"prefix_hit": False},
        conflicts=_conflicts(ordered),
    )
    return Context(pieces=ordered, manifest=manifest)
