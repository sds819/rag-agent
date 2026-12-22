"""The two roads of the search are put together, and the best pieces are chosen.

The vector road and the word road do not speak the same scale: the cosine of a
vector and the score of a full-text index are not two numbers of the same
kind, and adding them is a mistake that everybody has made. So they are not
added: they are fused by their **ranks** — the piece that is first in a road
is worth a lot, the piece that is tenth is worth little, and the two roads
are added together in that scale. This is the fusion of reciprocal rank.

Then the pieces that say the same thing twice are put apart. The answer of
the model is short: five pieces that are the same paragraph are worth less
than five pieces that are five different places of the library.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag_agent.tokenize import search_text

RRF_K = 60
"""The constant of the fusion. The bigger it is, the flatter the ranks are."""

LAMBDA = 0.7
"""How much the relevance counts against the diversity. 1.0 is no diversity."""

SOURCE_PENALTY = 0.1
"""How much a piece of a document that is already in the answer is pushed down."""


@dataclass(frozen=True)
class Candidate:
    """A piece that may go into the answer: what it is worth, and what it says."""

    key: str
    """The name of the piece. The same piece has the same name, always."""
    score: float
    """What the fusion says of it."""
    text: str
    """The words of it. Two pieces that say the same thing are alike."""
    source: str = ""
    """The document it came from. Two pieces of one document are alike too."""


def rrf(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> dict[str, float]:
    """The pieces, fused by the ranks they have in each road.

    A piece that is first in one road and nowhere in the other is worth more
    than a piece that is fifth in both: the two roads know different things,
    and a piece both of them like is a piece worth having.
    """
    scores: dict[str, float] = {}
    for road, ranking in enumerate(rankings):
        weight = float(weights[road]) if weights and road < len(weights) else 1.0
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


def ceiling(roads: int, weights: Sequence[float] | None = None, k: int = RRF_K) -> float:
    """The score a piece would get if it were the first of every road.

    It is the scale of the fused score: the share of the ceiling that the
    best piece holds is how sure the fusion is. A road that answered nothing
    counts all the same — the two roads did not agree, and the best piece of
    one road alone is half sure.
    """
    total = 0.0
    for road in range(max(0, int(roads))):
        weight = float(weights[road]) if weights and road < len(weights) else 1.0
        total += weight / (k + 1)
    return total


def overlap(left: str, right: str) -> float:
    """How much the two texts say the same thing.

    The words are the ones of the full-text index, so the Chinese of the two
    is compared by its pairs of two characters.
    """
    first = set(search_text(left).split())
    second = set(search_text(right).split())
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def mmr(candidates: Sequence[Candidate], k: int, lambda_: float = LAMBDA) -> list[str]:
    """The names of the pieces: the best first, and not twice the same thing.

    Every piece is worth what it is worth (the relevance), and it is pushed
    down by how much it repeats the pieces that are already chosen (the
    diversity). The two are weighed against each other by `lambda_`.
    """
    pool = list(candidates)
    if not pool:
        return []
    top = max(candidate.score for candidate in pool)
    scale = top if top else 1.0
    chosen: list[Candidate] = []
    names: list[str] = []
    while pool and len(chosen) < max(0, int(k)):
        best: Candidate | None = None
        best_value: float | None = None
        for candidate in pool:
            alike = max((overlap(candidate.text, other.text) for other in chosen), default=0.0)
            same = any(other.source == candidate.source for other in chosen) if candidate.source else False
            value = lambda_ * (candidate.score / scale) - (1.0 - lambda_) * alike
            if same:
                value -= SOURCE_PENALTY
            if best_value is None or value > best_value:
                best, best_value = candidate, value
        if best is None:
            break
        chosen.append(best)
        names.append(best.key)
        pool = [candidate for candidate in pool if candidate.key != best.key]
    return names
