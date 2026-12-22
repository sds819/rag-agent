"""The citations of an answer: the pieces the claims came from, and whether they are real.

The model is told to write the name of the piece after every claim, like
`[c7f3a2]`. The names are checked: a name that was given to the model is
`in_retrieved`, a name that names a piece of the index is `valid`, and a name
that names nothing at all is a claim with nothing behind it.

An answer is not trusted because it reads well. It is trusted because every
claim of it can be followed to a piece of the library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

CITE = re.compile(r"\[([A-Za-z0-9_]{4,16})\]")
"""The shape of a citation: the name of a piece between square brackets."""

BRACKET = re.compile(r"\[([^\[\]\n]{2,80})\]")
"""A bracket of any words: the model may have written the title of a piece."""

ID = re.compile(r"^[a-f0-9]{6}$")
"""The shape of the name of a piece: six characters of a digest."""


@dataclass(frozen=True)
class Citation:
    """A name the answer gave, and what is behind it."""

    id: str
    """The name of the piece, as the answer wrote it."""
    in_retrieved: bool
    """The piece was given to the model: the answer saw it."""
    valid: bool
    """The piece is a piece of the index: the name is not made up."""

    def as_dict(self) -> dict[str, object]:
        """The citation as a plain thing: it goes into the run table as it is."""
        return {"id": self.id, "in_retrieved": self.in_retrieved, "valid": self.valid}


def parse(text: str) -> list[str]:
    """The names the answer gave, in the order they come, without the repeats."""
    seen: list[str] = []
    for match in CITE.finditer(text or ""):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def normalize(text: str, aliases: Mapping[str, str]) -> str:
    """The answer with the titles the model wrote turned back into names.

    A model that writes the title of a piece instead of its name still points
    at that piece: the title is known, and the name is behind it. The names
    are the ones we gave to the model, so everything that is checked
    afterwards — the claims, the citations — stays the same.

    A bracket that is not a title is left alone: it may be a word of the
    answer and not a reference at all.
    """
    if not aliases:
        return text or ""

    def swap(match: re.Match[str]) -> str:
        piece = aliases.get(match.group(1).strip())
        return f"[{piece}]" if piece else match.group(0)

    return BRACKET.sub(swap, text or "")


def check(text: str, retrieved: set[str], known: set[str] | None = None) -> list[Citation]:
    """The citations of an answer, and what is behind each of them.

    The names that were given to the model are `in_retrieved`. The names that
    are pieces of the index are `valid`. When the index is not at hand, a name
    that was given to the model is taken at its word.
    """
    out: list[Citation] = []
    for name in parse(text):
        in_retrieved = name in retrieved
        valid = in_retrieved if known is None else name in known
        out.append(Citation(id=name, in_retrieved=in_retrieved, valid=valid))
    return out
