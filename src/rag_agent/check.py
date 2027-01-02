"""The checks of a document: the code looks at the words and says what does not add up.

The OCR program of the machine is fast and free, and it reads a page of a
scan the way a reader reads it: it can be wrong. Some of the ways it is
wrong do not need a model to be caught — an equation that does not hold, a
date that cannot be, an hour that cannot be. The code catches them, and what
it catches is a place of the page that is worth another look: the crop cuts
it out and the reader at the door reads it (§7.3).

The checks are free and offline: no model, no network, no money. They are
not the whole of the checking — the words that no rule can catch are the
words of the two readers that do not say the same thing (§7.3), and the
three checks that are not here yet are the ones that need the reference of
the document itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_agent import ocr

ARITHMETIC = "arithmetic"
"""The words of a line say an equation that does not hold."""

SHAPE = "shape"
"""The words of a line say a date or an hour that cannot be."""

NUMBER = "number"
"""The words of a line say a number whose shape is not the shape of a number."""

TOLERANCE = 0.01
"""How far a sum may be from the sum that was said.

A sum of money is written with two decimals, and a third one is a rounding
of it: the words of a page are rounded too, and a difference of a hundredth
is not a mistake.
"""

EQUATION = re.compile(r"(\d+(?:\.\d+)?)\s*([+\-−–*×÷/])\s*(\d+(?:\.\d+)?)\s*[=＝]\s*(-?\d+(?:\.\d+)?)")
"""The words of a line that say an equation: two numbers, a mark, and what it comes to."""

DATE = re.compile(r"(\d{4})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})")
"""The words of a line that say a date: a year, a month and a day."""

HOUR = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
"""The words of a line that say an hour: the hour and the minute."""

DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
"""How many days a month has, from January on: a day is compared with the month it stands in."""

TOKEN = re.compile(r"[0-9A-Za-z][0-9A-Za-z.,%]*")
"""A run of digits and letters: the shape of a number is written in one of these."""

COMMA = re.compile(r",(?=\d)(?!\d{3}(?!\d))")
"""A comma that does not have three digits behind it: a comma in the wrong place.

A comma that has nothing behind it is not a comma of a number: it is the
comma of a list, and it does not say that a digit was read wrong.
"""

CHINESE_UNITS = ("万", "亿", "元", "块", "％", "‰")
"""The units of a number that a Chinese book writes with them."""

UNIT_AFTER = re.compile(r"([A-Za-z]+)[ \t]*([万亿])")
"""A letter that stands where the digits of a number should be.

The unit says that a number is there: the number is written with digits, and
the letter means that a digit was not seen as a digit ("年赚LOO万" is
"年赚100万" that was read wrong).
"""

UNITS = (
    "%",
    "‰",
    "kg",
    "km",
    "cm",
    "mm",
    "mg",
    "ml",
    "g",
    "m",
    "k",
    "b",
    "t",
    "hz",
    "khz",
    "mhz",
    "ghz",
    "v",
    "w",
    "kw",
    "mw",
    "l",
)
"""The units that may stand behind a number: the agent's own table.

A letter that is a unit is not a mistake: a number is written with the unit
that follows it, and the unit is a letter. The letters that are left, after
the unit is taken off, are the digits the OCR program did not see as digits.
"""


@dataclass(frozen=True)
class Doubt:
    """A place of a page that the code does not believe.

    The words are the words that do not add up, and the place is where they
    stand: the crop cuts the place out of the page, and the reader at the
    door is asked about it (§7.3).
    """

    kind: str
    """What the code did not believe: an equation, or a shape."""

    words: str
    """The words that do not add up."""

    page: int
    """The page of the document the words stand on."""

    left: float
    """The place from the left of the page, in points."""

    top: float
    """The place from the top of the page, in points."""

    width: float
    """How wide the line of the words is, in points."""

    height: float
    """How tall the words of the line are, in points."""


def arithmetics_of(lines: list[ocr.Line], page: int = 0) -> list[Doubt]:
    """The lines that say an equation which does not hold.

    A sum that is written down and does not come out is a line that was read
    wrong: one of the numbers of it was not seen as it is. The line is a
    place worth another look, and the code says what it read.
    """
    found: list[Doubt] = []
    for line in lines:
        for said in EQUATION.finditer(line.text):
            one, mark, two, result = said.groups()
            if _holds(float(one), mark, float(two), float(result)):
                continue
            found.append(_doubt(ARITHMETIC, line, said.group(0), page))
    return found


def _holds(one: float, mark: str, two: float, said: float) -> bool:
    """Whether the equation of the words holds."""
    if mark == "+":
        return abs(one + two - said) <= TOLERANCE
    if mark in ("-", "−", "–"):
        return abs(one - two - said) <= TOLERANCE
    if mark in ("*", "×"):
        return abs(one * two - said) <= TOLERANCE
    if two == 0:
        return False
    return abs(one / two - said) <= TOLERANCE


def shapes_of(lines: list[ocr.Line], page: int = 0) -> list[Doubt]:
    """The lines that say a date or an hour that cannot be.

    The thirteenth month and the thirty-second day are not a date: they are
    a line that was read wrong, or a line that means something else. The
    code cannot tell the two apart, and it says so: the line is a place
    worth another look.
    """
    found: list[Doubt] = []
    for line in lines:
        for said in DATE.finditer(line.text):
            year, month, day = (int(one) for one in said.groups())
            if 1 <= month <= 12 and 1 <= day <= DAYS[month - 1]:
                continue
            found.append(_doubt(SHAPE, line, said.group(0), page))
        for said in HOUR.finditer(line.text):
            hour, minute = (int(one) for one in said.groups())
            if hour <= 23 and minute <= 59:
                continue
            found.append(_doubt(SHAPE, line, said.group(0), page))
    return found


def numbers_of(lines: list[ocr.Line], page: int = 0) -> list[Doubt]:
    """The lines that say a number whose shape is not the shape of a number.

    A number is written with digits, with the marks of a number, and with the
    unit that follows it. A letter inside a number is a digit that was not
    seen as a digit — the letter "l" for the digit one, the letter "O" for
    the digit zero — and a comma that does not have three digits behind it is
    a comma in the wrong place.

    The line is a place worth another look: the crop cuts it out, and the
    reader at the door reads it (§7.3).
    """
    found: list[Doubt] = []
    for line in lines:
        for said in TOKEN.finditer(line.text):
            token = said.group(0)
            if not any(mark.isdigit() for mark in token):
                """Not a number at all: the letters are the words of the book."""
                continue
            if COMMA.search(token):
                found.append(_doubt(NUMBER, line, said.group(0), page))
                continue
            if _letters_of(token):
                found.append(_doubt(NUMBER, line, said.group(0), page))
        for said in UNIT_AFTER.finditer(line.text):
            """The unit says that a number is there, and the letter says it was not read."""
            found.append(_doubt(NUMBER, line, said.group(0), page))
    return found


def _letters_of(token: str) -> str:
    """The letters of a number that are not the unit behind it.

    The unit is taken off the end of the number: what is left is the letters
    that have no business being there.
    """
    body = token
    lowered = body.lower()
    for unit in UNITS:
        if lowered.endswith(unit) and len(body) > len(unit):
            body = body[: -len(unit)]
            break
    return "".join(mark for mark in body if mark.isalpha())


def doubts_of(lines: list[ocr.Line], page: int = 0) -> list[Doubt]:
    """The places of a page that the code does not believe.

    Every check is made and every doubt is kept: the code does not choose
    between the ways it can be wrong, and the reader at the door is asked
    about all of them (§7.3).
    """
    return arithmetics_of(lines, page) + shapes_of(lines, page) + numbers_of(lines, page)


def _doubt(kind: str, line: ocr.Line, words: str, page: int) -> Doubt:
    """The doubt of a line: the words that do not add up, and where they stand."""
    return Doubt(
        kind,
        words,
        page,
        line.x,
        line.top,
        line.width,
        line.size,
    )
