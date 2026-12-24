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
from typing import Any

from rag_agent import scan
from rag_agent.protocols import Usage

ROLE = scan.VISION
"""The role of the registry of the model that sees."""

PROMPT = "Describe this picture: what it shows, and the words that are written in it."
"""The words the model is asked.

The question is in English, and the answer is in English too — but the words
that are written in the picture are quoted as they are, so the title of a
Chinese chart comes back as the title of a Chinese chart, and the search knows
it.
"""

LIMIT = 600
"""How many characters of the answer are kept: a description is not a chapter."""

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
