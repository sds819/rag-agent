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
from io import BytesIO
from typing import Any

from rag_agent import scan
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
}
"""The kind of every picture a file of the disk may be: the name says which."""

PROMPT = "Describe this picture: what it shows, and the words that are written in it."
"""The words the model is asked.

The question is in English, and the answer is in English too — but the words
that are written in the picture are quoted as they are, so the title of a
Chinese chart comes back as the title of a Chinese chart, and the search knows
it.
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


def prepare(picture: bytes, mime: str = "image/png") -> tuple[bytes, str, str]:
    """The picture as it goes to the model: smaller, and of a kind it can see.

    The picture of a document is not always a picture a model can look at: the
    office documents keep drawings and vectors of the old office, and a model
    that is asked about one says no. Such a picture is not sent, and the
    reason comes back with it.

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


def ask(model: Any, picture: bytes, mime: str = "image/png") -> tuple[str, Usage]:
    """The model that sees is asked what is in the picture.

    The picture goes into the message as the picture it is: the bytes of it,
    written the way a face of the OpenAI protocol wants them. The answer is
    the words of the picture, and what the call cost.
    """
    url = f"data:{mime};base64," + base64.b64encode(picture).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]
    try:
        text, usage = model.complete(messages)
    except Exception as error:  # noqa: BLE001 - the failure of the model is the failure of the agent
        raise VisionError(scan.NO_VISION, str(error)) from error
    return clean(text), usage


def of(model: Any, picture: bytes, mime: str = "") -> tuple[str, Usage, str]:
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
        words, spent = ask(model, ready, kind)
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
