"""Two readings of the same page, and the places where they do not agree.

Two programs of the machine read the words of a picture: the one of the
core (tesseract) and the one at the door (paddle). Both are free, and both
can be wrong — but they do not go wrong in the same way, so a place where
the two do not say the same thing is a place to look again (§7.3).

This is the cascade of this house: the two free readers quarrel first, and
only what is left of the quarrel is worth the money of a model.

The quarrel is about the letters of a page, not about the punctuation: a
reader that puts a full stop where the other one does not has not misread
a word, and a place where the two differ only in that is not a place to
look again.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rag_agent import ocr

Box = tuple[float, float, float, float]
"""The place of a piece of a page: left, top, width, height, in points."""


@dataclass(frozen=True)
class Disagreement:
    """A place of a page where the two readers do not say the same thing.

    The place is the place of the page of the pdf, in points, and it is
    measured from the top of the page: the region of it may be cut out of
    the page and read again by somebody else (§7.3).
    """

    page: int
    """The page of the document the place stands on."""

    left: float
    """The place from the left of the page, in points."""

    top: float
    """The place from the top of the page, in points."""

    width: float
    """How wide the place is, in points."""

    height: float
    """How tall the place is, in points."""

    one: str
    """The letters the first reader found there."""

    other: str
    """The letters the second reader found there — nothing when it found none."""


@dataclass(frozen=True)
class Comparison:
    """A page read by the programs of the machine, and where they differ."""

    page: int
    """The page of the document."""

    programs: tuple[str, ...]
    """The programs that read it, in the order they were asked."""

    disagreements: tuple[Disagreement, ...]
    """The places where they do not say the same thing."""


def of_lines(one: list[ocr.Line], other: list[ocr.Line], page: int = 1) -> list[Disagreement]:
    """The places where two readings of a page do not say the same thing.

    The two readings are put side by side and their letters are compared one
    after the other: the two programs do not cut a page the same way, and
    the letters are what both of them found.

    The number of the page is not a quarrel: it is not a word of the
    document, and the two readers do not always see it.
    """
    mine = _letters(one)
    theirs = _letters(other)
    matcher = SequenceMatcher(None, _said(mine), _said(theirs))
    found: list[Disagreement] = []
    for tag, first, last, other_first, other_last in matcher.get_opcodes():
        if tag == "equal":
            continue
        place = _place_of(page, mine[first:last], theirs[other_first:other_last])
        if _is_stamp(place, [one, other]):
            continue
        found.append(place)
    return found


def of_page(path: Path | str, number: int, dpi: int | None = None) -> Comparison:
    """A page read by every program of the machine that answers it.

    Nothing is said when there is only one reader: there is nothing to
    quarrel about, and a place where one reader stands alone is not a place
    where two disagree.
    """
    readings = ocr.readings_of(path, number, dpi)
    programs = tuple(found for found, _lines in readings)
    if len(readings) < 2:
        return Comparison(number, programs, ())
    one, other = readings[0][1], readings[1][1]
    if not one or not other:
        """A program that read nothing of the page has nothing to say about
        it: the page it did not read is not a place where two disagree."""
        return Comparison(number, programs, ())
    return Comparison(number, programs, tuple(of_lines(one, other, number)))


def _is_stamp(place: Disagreement, readings: list[list[ocr.Line]]) -> bool:
    """Whether the place is the number of the page.

    The number of the page is not a word of the document: the two readers
    do not always see it, and a number that stands below everything else on
    the page is the number of the page and not a word of the book.
    """
    if not (place.one + place.other).isdigit():
        return False
    for lines in readings:
        for line in lines:
            if line.top > place.top + line.size:
                """Some line stands below the place: this is a word of the
                document and not the number of the page."""
                return False
    return True


def _letters(lines: list[ocr.Line]) -> list[tuple[str, Box]]:
    """The letters of a reading, and the place of every one of them.

    The letters are the words of the document: the spaces and the marks
    between them are not words, and two readers that disagree about a mark
    have not disagreed about a word.
    """
    found: list[tuple[str, Box]] = []
    for line in lines:
        box = (line.x, line.top, line.width, line.size)
        for char in line.text:
            if char.isalnum():
                found.append((char, box))
    return found


def _said(letters: list[tuple[str, Box]]) -> str:
    """The letters of a reading, as one text."""
    return "".join(char for char, _box in letters)


def _place_of(page: int, mine: list[tuple[str, Box]], theirs: list[tuple[str, Box]]) -> Disagreement:
    """The place of a disagreement: the two pieces and what they say.

    The place is the place of both: a disagreement is bigger than the piece
    of one of the readers when the two do not stand at the same place.
    """
    boxes = [box for _char, box in mine] + [box for _char, box in theirs]
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    return Disagreement(
        page,
        left,
        top,
        right - left,
        bottom - top,
        _said(mine),
        _said(theirs),
    )


def names_of(comparison: Comparison) -> tuple[str, str]:
    """The names of the two readers: the first one and the second one.

    The name of a program is the name of the file of it: the whole path of
    it says where it stands on the machine and not who it is.
    """
    if len(comparison.programs) < 2:
        return "", ""
    return Path(comparison.programs[0]).name, Path(comparison.programs[1]).name


def table(comparisons: list[Comparison], language: str = "en") -> str:
    """The places where the two readers do not agree, one line each.

    The letters of both are said: a place where one of them found nothing
    is a place where the other one found words, and that is worth saying
    too.
    """
    lines: list[str] = []
    for comparison in comparisons:
        one, other = names_of(comparison)
        for place in comparison.disagreements:
            lines.append(
                f"  {place.page:<5} {place.left:.1f},{place.top:.1f}  "
                f"{place.width:.1f}x{place.height:.1f}  "
                f"{one}: {place.one}  |  {other}: {place.other}"
            )
    return "\n".join(lines)


def words_of(comparison: Comparison) -> dict[str, Any]:
    """The data of a comparison: the places and what the two said."""
    one, other = names_of(comparison)
    return {
        "page": comparison.page,
        "programs": [one, other],
        "places": [
            {
                "page": place.page,
                "left": place.left,
                "top": place.top,
                "width": place.width,
                "height": place.height,
                "one": place.one,
                "other": place.other,
            }
            for place in comparison.disagreements
        ],
    }


def the_places_of(comparisons: list[Comparison]) -> int:
    """How many places the two readers do not say the same thing."""
    return sum(len(comparison.disagreements) for comparison in comparisons)
