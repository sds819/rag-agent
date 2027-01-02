"""The reading of the doubtful places again, by the reader at the door.

The cascade of §7.3 has one part that costs money: the pieces that were cut
out of the page are asked about again by a reader that sees. The reader is at
the door — the agent asks the list of the readers which one reads a picture,
and a reader that is not there means that nobody is asked. The door is shut
by default, and the user opens it.

The words of the reader that sees are guesses: it has no number for how sure
it is, and what it says may be wrong in the way a wrong thing is right. So
its words do not replace the words of the document: they stand beside them,
and the checks of §7.3 have the last word on which reading stays.

The money of the asking is the money of the document: a model without a price
says that its money is unknown, and unknown is not zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rag_agent import crop, vision
from rag_agent.protocols import Usage

if TYPE_CHECKING:
    from rag_agent.loader import Reader

NO_READER = "no_reader"
"""There is no reader of the pictures: the door is shut."""

LIMIT = 20
"""How many places of a document the door is asked about.

The door is asked about the places that are worth another look, and a book of
scans may have a thousand of them: the money of a thousand questions is not a
question the user meant to ask. The places that are the worst are the ones
that are asked about first, and the places that are left are said to be left.
"""


@dataclass(frozen=True)
class Reading:
    """What the reader at the door said about a piece of a page.

    The words are the words of the reader that sees: they are a reading of
    the piece, and a reading that has not been checked is a guess.
    """

    page: int
    """The page of the document the piece stands on."""

    left: float
    """The place from the left of the page, in points."""

    top: float
    """The place from the top of the page, in points."""

    width: float
    """How wide the piece is, in points."""

    height: float
    """How tall the piece is, in points."""

    words: str = ""
    """What the reader said, if it said anything."""

    spent: Usage = field(default_factory=Usage)
    """What the asking cost."""

    why: str = ""
    """Why there are no words, when the reader knows: a code of the house."""


def of_picture(model: Any, region: crop.Region, picture: bytes) -> Reading:
    """The model that sees is asked about the picture of a piece.

    The picture is the piece of the page, drawn by the rasterizer of the
    house: the question is what it says, and the answer comes back with the
    money of the asking.
    """
    words, spent, why = vision.of(model, picture, "image/png", vision.READS)
    return Reading(
        region.page,
        region.left,
        region.top,
        region.width,
        region.height,
        words,
        spent,
        why,
    )


def of(
    model: Any,
    pieces: list[tuple[Path, crop.Region]],
    reader: Reader | None = None,
) -> list[Reading]:
    """The reader at the door is asked about the pieces of a page.

    Every piece is one question: the file of the piece goes to the reader of
    the pictures, and what it says comes back with the money of the asking.
    A reader that is not there, a model that is not there and a model that
    refuses are all a piece with no words and a reason.

    The reader of the user comes first: the door is open only when the user
    opened it, and the reader of the house is used by the commands that ask
    for it (§7.3).
    """
    chosen = reader if reader is not None else _reader_of()
    found: list[Reading] = []
    for target, region in pieces:
        found.append(_of_one(chosen, model, target, region))
    return found


def _reader_of() -> Reader | None:
    """The reader of the pictures of the user, if the user opened the door.

    The loader is imported late: the loader knows the readers, and the loader
    knows the documents, and the documents know the readings — so the three
    of them cannot know each other at once.
    """
    from rag_agent import loader

    return loader.reader_of("a.png")


def _of_one(reader: Reader | None, model: Any, target: Path, region: crop.Region) -> Reading:
    """The words of one piece, and the reason when there are none."""
    if reader is None:
        """The door is shut: nobody was asked."""
        return Reading(region.page, region.left, region.top, region.width, region.height, "", Usage(), NO_READER)
    try:
        read = reader.read(target, model)
    except Exception as error:  # noqa: BLE001 - the reader of the door is not the agent
        return Reading(region.page, region.left, region.top, region.width, region.height, "", Usage(), str(error))
    why = ""
    for notice in read.notices:
        if notice.reason:
            why = notice.reason
            break
    return Reading(
        region.page,
        region.left,
        region.top,
        region.width,
        region.height,
        read.text,
        read.usage,
        why,
    )


def spent_of(readings: list[Reading]) -> Usage:
    """The money of the asking: every piece added up.

    A model without a price says that its money is unknown, and the money of
    such asking is unknown: unknown is not zero.
    """
    total = Usage()
    for one in readings:
        total = total + one.spent
    return total


def table(readings: list[Reading], language: str = "en") -> str:
    """The readings of the pieces, one line each: where it stands, what it says."""
    lines: list[str] = []
    for one in readings:
        place = f"{one.page} {one.left:.0f},{one.top:.0f} {one.width:.0f}x{one.height:.0f}"
        said = one.words or (one.why or "")
        lines.append(f"  {place}  {said}")
    return "\n".join(lines)


def words_of(readings: list[Reading]) -> list[dict[str, Any]]:
    """The readings of the pieces, as data: for a script to read."""
    return [
        {
            "page": one.page,
            "left": one.left,
            "top": one.top,
            "width": one.width,
            "height": one.height,
            "words": one.words,
            "why": one.why,
            "cost": one.spent.cost,
        }
        for one in readings
    ]
