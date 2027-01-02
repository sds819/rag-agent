"""A document of the disk: its words, and what the reader could not read of it.

A reader is honest: a page that is a scan has no words to give, and a figure
inside a page of words is not read by a reader of words. The words and the
notices go together, so that nothing is lost on the way — the caller can say
both what the document says and what it does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rag_agent import ocr, reread, scan, words
from rag_agent.protocols import Usage

EMBEDDED = "embedded"
"""The notice of an object the document carries that could not be read.

It is not a page and it is not a picture: it is a file of its own that the
document carries, and nobody could read it.
"""

UNREADABLE = "unreadable"
"""The notice of the words of a document that could not be read.

Some words are codes and not letters: a font that does not say what its
characters are. They are not words of the document, and the document says
that they are missing — wrong words are worse than missing ones.
"""

GUESSED = "guessed"
"""The notice of the words the OCR program was not sure of.

A guess is a word of the document: the reading does not change. But it may
be a word that was never written, and the document says how many of them
there are and where they stand (§7.3).
"""

REREAD = "reread"
"""The notice of the places of the document that were read again by the door.

The reader at the door reads the doubtful places of a page, and what it says
is a guess: it stands beside the words of the document, and the document says
that it is there and how much the reading cost (§7.3).
"""

SENTENCE = "。！？；.!?;…"
"""The marks a sentence may end with.

The reader of a document and the ruler of a reading must agree on them: a
paragraph that ends with one of them is a whole paragraph, and one that ends
with a word was cut in two.
"""


@dataclass
class Notice:
    """Something the reader could not read: what it is, and where it stands."""

    kind: str
    """The road the page should have taken: a scan, or a figure."""

    pages: list[int] = field(default_factory=list)
    """The pages of the document: the reader says where they are."""

    reason: str = ""
    """Why the page was not read, when the reader knows: a code of the house.

    The code has words in both languages, so the user is told the reason in
    his own language; the tools that are missing are named with it.
    """

    count: int = 0
    """How many things the notice is about, when they are not pages.

    The pages of a pdf are named by their number; the pictures of an office
    document are only counted — the office has no pages to name, and the
    picture stands where it stands in the text of the document.
    """


@dataclass
class Document:
    """The words of a file of the disk, and the notices of what was not read."""

    text: str
    """The words of the document."""

    notices: list[Notice] = field(default_factory=list)
    """What could not be read: each notice says what, and where."""

    usage: Usage = field(default_factory=Usage)
    """What the reading of the document cost.

    A reader that asks a model — the one that sees a picture — spends money,
    and the money travels with the document: an empty field is not a value,
    and the cost of a model without a price is unknown, not zero.
    """

    guesses: list[ocr.Guess] = field(default_factory=list)
    """The words the OCR program was not sure of.

    They are words of the document and they stand where they were found: the
    region of a guess may be cut out of the page and read again by somebody
    else (§7.3).
    """

    titles: list[tuple[str, int]] = field(default_factory=list)
    """The titles of the document and the pages they stand on.

    The page of a title is not a word of the document (M116): it travels
    beside it, so that the ruler can say whether the pages are right (§7.3).
    """

    rereadings: list[reread.Reading] = field(default_factory=list)
    """The words the reader at the door said about the doubtful places.

    They are a reading of the pieces, not a reading of the document: the
    words of the document are the words of the fast program, and the words of
    the door stand beside them until the checks say which reading stays
    (§7.3).
    """


def deeper(text: str) -> str:
    """The words of a document that is said inside the words of another one.

    The headings of the inner document are deeper than they were, so that they
    stay under the heading of the object that carries it.
    """
    levels = [len(match.group(1)) for match in re.finditer(r"^(#{1,6}) ", text, re.MULTILINE)]
    if not levels:
        return text
    shift = max(0, 4 - min(levels))

    def push(match: Any) -> str:
        return "#" * min(6, len(match.group(1)) + shift) + " "

    return re.sub(r"^(#{1,6}) ", push, text, flags=re.MULTILINE)


def letters_of(text: str) -> int:
    """How many letters a text has: the spaces do not count.

    The reader and the ruler count the same way: the spaces of a reader are
    not the letters of a document.
    """
    return sum(1 for char in text if not char.isspace())


def notice_words(notice: Notice, language: str = "en") -> str:
    """The words of a notice: what was not read, and what would read it.

    A notice knows the road the page should have taken: the OCR program of a
    scan, or the model that sees a picture. The tools of that road are named
    with it, so the user knows what is missing. A page that the OCR program
    did read is named too — it was read, but the words of it come from a
    picture, and a picture is read by guessing.
    """
    pages = ", ".join(str(page) for page in notice.pages)
    if notice.kind == GUESSED:
        """The words the program was not sure of: how many, and on how many pages.

        The pages themselves are not all said: a book of a hundred pages with
        a guess on every one of them would say a hundred numbers, and the
        number of the pages says it in one.
        """
        text = words.text("guessed_notice", language).format(count=notice.count, pages=len(notice.pages))
    elif notice.kind == REREAD:
        """The places the reader at the door read again: how many of them.

        The words of the door are guesses, and the document says that they
        are there: they stand beside the words of the document, and the
        checks have the last word on which reading stays (§7.3).
        """
        text = words.text("reread_notice", language).format(count=notice.count)
    elif notice.kind == EMBEDDED:
        """The file the document carries could not be read: it is not a page,
        and it is not a picture."""
        text = words.text("embedded_notice", language).format(count=notice.count)
    elif notice.kind == UNREADABLE:
        """The words of the document that a font could not say."""
        text = words.text("unreadable_notice", language).format(count=notice.count)
    else:
        road = scan.road_of(notice.kind)
        if road.kind == scan.SCAN:
            text = words.text("scan_notice", language).format(pages=pages, program=road.program, extra=road.extra)
        elif road.kind == scan.READ:
            text = words.text("ocr_notice", language).format(pages=pages, program=road.program)
        elif road.kind == scan.SEEN:
            if notice.count:
                text = words.text("pictures_seen", language).format(count=notice.count, role=road.role)
            else:
                text = words.text("seen_notice", language).format(pages=pages, role=road.role)
        elif notice.count:
            text = words.text("pictures_not_read", language).format(count=notice.count, role=road.role)
        else:
            text = words.text("picture_notice", language).format(pages=pages, role=road.role)
    if notice.reason:
        """The reason is a code of the house: it has words in both languages."""
        key = f"reason_{notice.reason}"
        if key in words.WORDS:
            reason = words.text(key, language)
            if "{program}" in reason:
                reason = reason.format(program=scan.PROGRAM)
            text = f"{text} {reason}"
    return text
