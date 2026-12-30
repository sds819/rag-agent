"""How a text is measured, and how the full-text index reads it.

Three words live here and they are the same words in the whole project:
`counted` says how big a text is, `estimate` says how big it looks without
asking anybody, and `terms` says how the index reads it. The document and the
question are cut by the **same** function, or the words of a question would
not be the words of the documents.

The index of SQLite knows how to cut a Latin word, but not a Chinese one:
`unicode61` leaves a Chinese sentence whole, and a question about two
characters finds nothing. Every run of Chinese characters is therefore cut
into its pairs of two characters here.
"""

from __future__ import annotations

import re
from collections.abc import Callable

WORDS = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
"""A word of Latin letters or of digits. A hyphen separates words."""

CJK = re.compile("[㐀-䶿一-鿿豈-﫿぀-ヿ가-힯]+")
"""A run of characters that no Latin word can hold."""


def estimate(text: str) -> int:
    """How many tokens the text is worth, by the guess of the agent.

    A letter of Latin is worth a quarter of a token, and a character of
    Chinese is worth one. The guess is kept for the tests and for the words
    that are counted before the layer is asked; the agent counts with
    `counted`.
    """
    if not text.strip():
        return 0
    latin = sum(len(word) for word in WORDS.findall(text))
    cjk = sum(len(run) for run in CJK.findall(text))
    return max(1, round(latin / 4) + cjk)


def counted(text: str) -> int:
    """How many tokens the text is worth, by the tokenizer of the industry.

    The words of the tokenizer live in the layer, so the count is asked at the
    door. The encoding is a standard and not a model: the same book is counted
    the same way in every room, whatever model reads it.
    """
    from rag_agent.compat import counter  # the door: the layer holds the words

    return counter()(text)


ESTIMATOR: Callable[[str], int] = counted
"""The one who counts the tokens. It may be replaced: a user with another
tokenizer may put it here. The cut of a document changes with it, so the
fingerprint of the cut changes too."""


def terms(text: str) -> list[str]:
    """The words of the text, as the full-text index reads them.

    The Latin words stay as they are, and every run of Chinese characters
    becomes its pairs of two characters. A run of one character stays one
    character: a pair needs two.
    """
    out = [match.group(0).lower() for match in WORDS.finditer(text)]
    for match in CJK.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            out.append(run)
        else:
            out += [run[at : at + 2] for at in range(len(run) - 1)]
    return out


def search_text(text: str) -> str:
    """The text as the full-text index holds it: its words, one after another."""
    return " ".join(terms(text))


def search_query(text: str) -> str:
    """The question as the full-text index is asked it.

    The words are joined by `OR`: a question holds words that the documents do
    not all have, and a search that asks for every one of them finds nothing.
    """
    words = terms(text)
    if not words:
        return ""
    return " OR ".join(f'"{word}"' for word in words)
