"""The places of a page that are worth reading again, and the pieces they make.

A place is a rectangle of a page: the words a program was not sure of, or
the words two readers do not say the same thing. The places that stand
close together are one piece — the question is asked once, and the words of
the piece are read together.

Every piece carries the words above and below it: a word is read in the
company of the words around it, and three words alone say nothing (§7.3).

The piece is drawn by the rasterizer of the house and by nothing else: the
drawing of a piece is smaller than the drawing of the page, and it is the
picture that a reader at the door is asked about (§7.3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_agent import agree, ocr, scan

NEAR = 1.5
"""How near two places must stand to be one piece.

The distance is measured in the lines of the text: two places that stand
within a line of each other are neighbours, and two places that stand
within a character of each other are one place.
"""

NEIGHBOUR = 1.2
"""How many lines of text a piece carries above and below it.

A word is read in the company of the words around it, so the piece is not
the word alone: it is the word and the line above it and the line below
it.
"""


@dataclass(frozen=True)
class Place:
    """A place of a page: a rectangle of it, and the page it stands on."""

    page: int
    """The page of the document."""

    left: float
    """The place from the left of the page, in points."""

    top: float
    """The place from the top of the page, in points."""

    width: float
    """How wide the place is, in points."""

    height: float
    """How tall the place is, in points."""


@dataclass(frozen=True)
class Region:
    """A piece of a page: where it stands, how big it is, and how big the
    words of it are.

    The size of the words is the height of one line of the page: the piece
    grows by that much above and below, so that it carries its neighbours.
    """

    page: int
    """The page of the document."""

    left: float
    """The place from the left of the page, in points."""

    top: float
    """The place from the top of the page, in points."""

    width: float
    """How wide the piece is, in points."""

    height: float
    """How tall the piece is, in points."""

    size: float
    """The height of one line of the text of the page, in points."""


def place_of(given: Any) -> Place:
    """The place of a guess or of a disagreement.

    Both of them say where they stand: a guess of a word and a place where
    two readers do not agree are the same kind of thing — a rectangle of a
    page that is worth another look.
    """
    return Place(given.page, given.left, given.top, given.width, given.height)


def places_of(guesses: list[ocr.Guess], disagreements: list[agree.Disagreement]) -> list[Place]:
    """The places of a page that are worth reading again.

    The guesses of the program and the places where the two readers do not
    agree are both worth another look: the first one is a word the program
    was not sure of, and the second one is a word the program read and the
    other one did not.
    """
    return [place_of(one) for one in guesses] + [place_of(one) for one in disagreements]


def suspects_of(one: list[ocr.Line], other: list[ocr.Line], page: int, doubts: Sequence[Any] = ()) -> list[Place]:
    """The places of a page that are worth reading again.

    The first reading is the one of the program that read the document, and
    its guesses are the words it was not sure of. The second one is the
    other reader, and the places where the two do not say the same thing
    are worth another look too. The doubts of the code are worth another
    look as well: an equation that does not hold is a line that was read
    wrong (§7.3).
    """
    guesses = [guess for line in one for guess in line.guesses]
    disagreements = agree.of_lines(one, other, page) if other else []
    return places_of(guesses, disagreements) + [place_of(doubt) for doubt in doubts]


def regions_of(places: list[Place]) -> list[Region]:
    """The pieces of the places: the ones that stand close are one piece.

    The places of a page are sorted and swept: a place that stands near the
    piece being made joins it, and a place that stands far from every piece
    begins one of its own.
    """
    found: list[Region] = []
    for place in sorted(places, key=lambda one: (one.page, one.top, one.left)):
        if found and found[-1].page == place.page and _near(found[-1], place):
            found[-1] = _grown(found[-1], place)
            continue
        found.append(Region(place.page, place.left, place.top, place.width, place.height, place.height))
    return found


def _near(region: Region, place: Place) -> bool:
    """Whether a place stands near a piece and belongs to it.

    Two places that stand at the same height are the same line of the page,
    whatever the distance between them: the piece of a line is the piece of
    the line. Two places that stand near each other — a line apart and a
    word apart — are one piece as well.
    """
    middle = region.top + region.height / 2
    here = place.top + place.height / 2
    line = min(region.size, place.height)
    if abs(middle - here) <= line / 2:
        """The two stand at the same height: they are the same line."""
        return True
    room = NEAR * line
    gap_x = max(region.left - (place.left + place.width), place.left - (region.left + region.width))
    return gap_x <= room and abs(middle - here) <= room


def _grown(region: Region, place: Place) -> Region:
    """The piece of two places: the place of both, and the size of the words."""
    left = min(region.left, place.left)
    top = min(region.top, place.top)
    right = max(region.left + region.width, place.left + place.width)
    bottom = max(region.top + region.height, place.top + place.height)
    return Region(region.page, left, top, right - left, bottom - top, max(region.size, place.height))


def with_neighbours(region: Region) -> Region:
    """The piece with the words above and below it.

    The piece grows by the height of a line of the text: a word is read in
    the company of the words around it, and three words alone say nothing.
    """
    room = NEIGHBOUR * region.size
    return Region(
        region.page,
        region.left,
        max(0.0, region.top - room),
        region.width,
        region.height + 2 * room,
        region.size,
    )


def picture_of(path: Path | str, number: int, region: Region, dpi: int = ocr.DPI) -> bytes:
    """The picture of a piece of a page: the page drawn, and only that piece.

    The rasterizer of the house draws it: the piece is a rectangle of the
    page, and the rasterizer knows how to draw a rectangle of a page. The
    picture is in colour, like the picture of the whole page.
    """
    try:
        import pymupdf
    except ImportError as error:
        raise ocr.OcrError(scan.NO_EXTRA, f"a scan needs the extra: {ocr.EXTRA}") from error

    # The rasterizer is not written in the typed way: it is a program of its
    # own, and the agent only asks it for a drawing.
    rasterizer: Any = pymupdf

    try:
        book = rasterizer.open(str(path))
    except Exception as error:
        raise ocr.OcrError(scan.NO_ANSWER, f"the page cannot be drawn: {error}") from error

    try:
        page = book[number - 1]
        clip = rasterizer.Rect(
            region.left,
            region.top,
            region.left + region.width,
            region.top + region.height,
        )
        return bytes(page.get_pixmap(dpi=dpi, clip=clip).tobytes("png"))
    except Exception as error:
        raise ocr.OcrError(scan.NO_ANSWER, f"the piece cannot be drawn: {error}") from error
    finally:
        book.close()
