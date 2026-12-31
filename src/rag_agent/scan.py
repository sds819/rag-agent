"""The judgment of a page, and the road the page takes.

A page is not always a page of words. A scan is a picture of a page: the
words of the document are inside the picture, and a reader of words finds
nothing there. A picture inside a page of words is another thing: the words
around it are words, and the picture is a mark.

The agent judges the page first — how many words it has, and how much of it
the pictures cover — and routes it after. A page of words goes to the reader
of words, a scan goes to the reader of scans (the OCR program), and a figure
goes to the model that sees.

The roads are named here, and the tools of each road with them: the program
of the machine that reads the words of a picture, the extra that brings the
rasterizer of a page, and the role of the registry of the model that sees. A
road whose tools are not there is said so — a page that was not read is
named, and never dropped without a word.

A scan that the program did read is a page of the document like any other,
and it is named as one that may be wrong: the words of a scan come from a
picture, and a picture is read by guessing. A figure that the model that sees
read is words of the document too, and it is named in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

TEXT = "text"
"""The road of a page of words: the reader of words reads it."""

SCAN = "scan"
"""The road of a scan: the words of the page are inside a picture."""

PICTURE = "picture"
"""The road of a figure: the model that sees reads it."""

READ = "read"
"""The road of a scan that was read: the words came from the OCR program."""

SEEN = "seen"
"""The road of a figure that was read: the words came from the model that sees."""

WORDS = 40
"""How few words a page may have and still be a page of words."""

COVER = 0.6
"""How much of a page a picture must cover to be the picture of the page."""

FIGURE = 0.1
"""How much of a page a picture must cover to be a figure worth seeing."""

PROGRAM = "tesseract"
"""The program of the machine that reads the words of a picture."""

EXTRA = "pip install 'rag-agent-lite[scan]'"
"""The words that say how to get the rasterizer of a page."""

VISION = "vision"
"""The role of the registry of the model that sees a picture."""

NO_PROGRAM = "no_program"
"""The OCR program is not on the machine."""

NO_EXTRA = "no_extra"
"""The rasterizer of a page is not installed."""

NO_ANSWER = "no_answer"
"""The OCR program did not answer."""

NO_WORDS = "no_words"
"""The OCR program found no words in the page."""

NO_FEW = "no_few"
"""The OCR program found too little to be words: the page is a picture."""

NO_MODEL = "no_model"
"""There is no model of the role of the one that sees."""

NO_VISION = "no_vision"
"""The model that sees did not answer."""

NO_PICTURE = "no_picture"
"""The picture could not be taken out of the document."""

NO_TINY = "no_tiny"
"""The picture has too few dots to be read."""

NO_OFFICE = "no_office"
"""The office of the machine is not there: a drawing cannot be drawn."""

NO_OBJECT = "no_object"
"""The object the document carries could not be read."""

NO_FONT = "no_font"
"""A font of the document did not say what its characters are."""


@dataclass(frozen=True)
class Road:
    """The road a page takes: the one who reads it, and the tools of that one."""

    kind: str
    """The kind of the page: text, scan, or picture."""

    reader: str
    """The one who reads the page: the words, the OCR program, or the model that sees."""

    program: str = ""
    """The program of the machine the reader needs."""

    extra: str = ""
    """The extra of the package the reader needs."""

    role: str = ""
    """The role of the registry the reader needs."""


ROADS: dict[str, Road] = {
    TEXT: Road(TEXT, "words"),
    SCAN: Road(SCAN, "ocr", program=PROGRAM, extra=EXTRA),
    READ: Road(READ, "ocr", program=PROGRAM, extra=EXTRA),
    PICTURE: Road(PICTURE, "vision", role=VISION),
    SEEN: Road(SEEN, "vision", role=VISION),
}
"""The road of every kind of page."""


def judge(words: int, covered: float) -> str:
    """The road of a page: how many words it has, and how much the pictures cover.

    A page with almost no words, and a picture that covers most of it, is a
    scan: the words of the page are inside the picture, and no reader of
    words will find them. A page with words and a picture that is big enough
    to be a figure goes to the model that sees. The rest are words.
    """
    if covered >= COVER and words < WORDS:
        return SCAN
    if covered >= FIGURE:
        return PICTURE
    return TEXT


def road_of(kind: str) -> Road:
    """The road of a kind of page."""
    return ROADS.get(kind, ROADS[TEXT])
