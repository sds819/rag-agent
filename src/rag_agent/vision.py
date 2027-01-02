"""The reading of a picture: the model that sees is asked what is in it.

A figure inside a page of words has no words of its own: a reader of words
finds nothing there, and the text around it looks as if the figure had never
been there. The model that sees is asked instead, and what it says about the
picture becomes words of the document — words of a picture, and a picture is
read by guessing, so the page that was read this way is named.

The model is asked through the door of the layer, the same way the model that
writes the answer is asked: a message with a picture in it. The agent never
names a model and never opens a key — it asks for a model of the role of the
one that sees, and the layer answers.
"""

from __future__ import annotations

import base64
import re
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from rag_agent import convert, scan
from rag_agent.protocols import Usage

ROLE = scan.VISION
"""The role of the registry of the model that sees."""

MARK = "[image]"
"""The mark of a picture in the words of a document.

The picture has no words of its own until the model that sees says what is
in it: until then, the mark stands where the picture stands.
"""

KINDS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".emf": "image/emf",
    ".wmf": "image/wmf",
}
"""The kind of every picture a file of the disk may be: the name says which."""

DRAWN = 3000
"""How many dots a side of the page the office draws on may have."""

BIG = 'png:impress_png_Export:{"PixelWidth":{"type":"long","value":%d},"PixelHeight":{"type":"long","value":%d}}'
"""The filter of the office that draws a picture on a page of a given size."""

VECTORS = {"image/emf", "image/x-emf", "image/wmf", "image/x-wmf"}
"""The kinds of picture that are drawings and not dots.

A vector picture is a list of lines and curves: a model cannot look at it.
The office of the machine draws it, and what the office draws is a picture a
model can look at.
"""

SUFFIXES = {
    "image/emf": ".emf",
    "image/x-emf": ".emf",
    "image/wmf": ".wmf",
    "image/x-wmf": ".wmf",
}
"""The name the drawing of the disk is given: the office reads the name."""

PROMPT = "Describe this picture: what it shows, and the words that are written in it."
"""The words the model is asked.

The question is in English, and the answer is in English too — but the words
that are written in the picture are quoted as they are, so the title of a
Chinese chart comes back as the title of a Chinese chart, and the search knows
it.
"""

READS = (
    "Read the words that are written in this picture. Write the words as they are written, "
    "and nothing else: no description of the picture, no explanation of the words."
)
"""The words the model is asked when the picture is a piece of a page.

The piece of a page is not described: it is read. A description of a line of
words is not the words of it, and the words of the document are what the
agent is after (§7.3).
"""

LIMIT = 600
"""How many characters of the answer are kept: a description is not a chapter."""

SIZE = 1024
"""How many dots the long side of a picture may have when it is sent.

A model does not need a picture of a page at a thousand dots an inch: the
words of the picture are the same, and the request is much lighter.
"""

TINY = 16
"""How many dots a picture must have on a side to be worth a call.

A picture of one dot is a picture of nothing: the model that is asked about
it says no, and the call was money for nothing.
"""

READABLE = {
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/bmp",
}
"""The kinds of picture a model can look at.

The office documents keep pictures of kinds that no model looks at — a drawing
of the old office, a vector of a chart. Such a picture is not asked about:
the answer would be a refusal, and the refusal costs money.
"""

SPACE = re.compile(r"\s+")
"""The spaces of the answer: a description comes in lines, and the lines are
one line in the text of the document."""


class VisionError(RuntimeError):
    """The picture could not be read.

    The reason is a code of the house, so the user can be told the reason in
    his own language; the message of the exception is the detail, for the
    ones who read the logs.
    """

    reason: str

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason


def drawn(picture: bytes, kind: str = "image/emf") -> tuple[bytes, str]:
    """The drawing of a vector picture, drawn as dots.

    A vector picture is a list of lines and curves, and a model looks at
    dots: so the office of the machine draws it, the same office that opens
    the old formats of the documents. What the office draws is a page with
    the drawing on it, and the white around the drawing is cut away — a
    model that is asked about a mostly white page sees nothing.

    The office is a program of the machine, not a package of the agent: when
    it is not there, the picture is not read, and the reason is said. An
    office that is there but cannot draw this picture is another reason:
    the picture could not be taken out of the document.
    """
    try:
        convert.binary()
    except convert.ConversionError:
        """There is no office on this machine: a drawing cannot be drawn."""
        return b"", scan.NO_OFFICE
    with tempfile.TemporaryDirectory() as work:
        room = Path(work)
        source = room / f"picture{SUFFIXES.get(str(kind).lower(), '.emf')}"
        source.write_bytes(picture)
        drawn_file = _drawn_by(source, room)
        if drawn_file is None:
            """The office is there, and it did not draw this picture."""
            return b"", scan.NO_PICTURE
        try:
            drawn_picture = drawn_file.read_bytes()
        except OSError:
            return b"", scan.NO_PICTURE
    return _cropped(drawn_picture), ""


def _drawn_by(source: Path, room: Path) -> Path | None:
    """The picture of the office, drawn on a page as big as it can.

    The office draws the picture on a page, and the drawing is a part of the
    page: the bigger the page, the bigger the drawing, and a drawing that is
    small on the page is a drawing no model can read. An office that is too
    old for the big page draws a small one, and a small one is better than
    none.
    """
    try:
        return convert.run(source, BIG % (DRAWN, DRAWN), room, "picture.png")
    except convert.ConversionError:
        """The office of this machine does not know the big page."""
    try:
        return convert.run(source, "png", room, "picture.png")
    except convert.ConversionError:
        """The office did not draw the picture."""
        return None


def _cropped(picture: bytes) -> bytes:
    """The picture without the white around it: the drawing is what matters.

    A picture that cannot be opened is left as it is: the reader of the
    pictures is not always there, and a picture is a picture.
    """
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return picture
    try:
        with Image.open(BytesIO(picture)) as image:
            dots = image.convert("RGB")
            white = Image.new("RGB", dots.size, (255, 255, 255))
            box = ImageChops.difference(dots, white).getbbox()
            if box:
                dots = dots.crop(box)
            room = BytesIO()
            dots.save(room, format="PNG")
            return room.getvalue()
    except Exception:  # noqa: BLE001 - a picture that cannot be opened is left as it is
        return picture


def prepare(picture: bytes, mime: str = "image/png") -> tuple[bytes, str, str]:
    """The picture as it goes to the model: smaller, and of a kind it can see.

    The picture of a document is not always a picture a model can look at: the
    office documents keep drawings and vectors of the old office, and a model
    that is asked about one says no. A vector is drawn first — by the office
    of the machine — and what it draws is a picture a model can look at.

    A picture with too few dots is not sent either: it has nothing to say, and
    the call would be money for nothing. The picture that is sent is made
    smaller first — a model does not need a picture at a thousand dots an inch.
    Both of these need the reader of the pictures (Pillow), which comes with
    the extras that can read pictures at all; without it the picture is sent
    as it is.
    """
    if not picture:
        return b"", "", scan.NO_PICTURE
    kind = (mime or "").lower()
    if kind in VECTORS:
        """A drawing is drawn first: a model cannot look at a list of curves."""
        picture, why = drawn(picture, kind)
        if not picture:
            return b"", "", why
        kind = "image/png"
    if kind and kind not in READABLE:
        return b"", "", scan.NO_PICTURE
    try:
        from PIL import Image
    except ImportError:
        return picture, kind or "image/png", ""
    try:
        with Image.open(BytesIO(picture)) as image:
            if min(int(image.width), int(image.height)) < TINY:
                return b"", "", scan.NO_TINY
            image.thumbnail((SIZE, SIZE))
            room = BytesIO()
            image.convert("RGB").save(room, format="PNG")
            return room.getvalue(), "image/png", ""
    except Exception:  # noqa: BLE001 - a picture that cannot be opened is no picture
        return b"", "", scan.NO_PICTURE


def ask(model: Any, picture: bytes, mime: str = "image/png", prompt: str = PROMPT) -> tuple[str, Usage]:
    """The model that sees is asked what is in the picture.

    The picture goes into the message as the picture it is: the bytes of it,
    written the way a face of the OpenAI protocol wants them. The answer is
    the words of the picture, and what the call cost.

    The question is the one of the house, unless another one is given: a
    piece of a page is not described, it is read (§7.3).
    """
    url = f"data:{mime};base64," + base64.b64encode(picture).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]
    try:
        text, usage = model.complete(messages)
    except Exception as error:  # noqa: BLE001 - the failure of the model is the failure of the agent
        raise VisionError(scan.NO_VISION, str(error)) from error
    return clean(text), usage


def of(model: Any, picture: bytes, mime: str = "", prompt: str = PROMPT) -> tuple[str, Usage, str]:
    """The words of a picture, and the reason when there are none.

    The model that sees is asked about the picture, and what it says are the
    words of it. Every way of not answering has a reason of the house: no
    model that sees, a picture that cannot be opened, a picture with too few
    dots, a model that refused. The reason is said, so that the reader of the
    document knows what was not read and why.
    """
    if model is None:
        """Nobody was asked: the document says who would read it."""
        return "", Usage(), scan.NO_MODEL
    ready, kind, why = prepare(picture, mime)
    if not ready:
        return "", Usage(), why
    try:
        words, spent = ask(model, ready, kind, prompt)
    except VisionError as error:
        return "", Usage(), error.reason
    if not words:
        return "", Usage(), scan.NO_VISION
    return words, spent, ""


def clean(text: str) -> str:
    """The words of the answer: one line, and not too many of them.

    The model answers in lines, and the lines of a paragraph are one line in
    the text of the document. A long description is cut at a word: the words
    that are cut away are the words of a picture, and a picture is a picture.
    """
    one = SPACE.sub(" ", str(text or "")).strip()
    if len(one) <= LIMIT:
        return one
    cut = one[:LIMIT]
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else cut).rstrip()
