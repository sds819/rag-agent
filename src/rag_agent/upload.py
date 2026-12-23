"""The uploads: the documents the user brings, and how they are read.

The user may bring a document three ways: a file they choose, a text they
paste, or the path of a file on this machine. All three end up the same way:
the words of the document are on the disk, under the home of the agent, so
that the original can be shown again and the index can read it later.

The multipart body of a browser is read with the standard library: the
agent carries no web framework and no third-party parser.
"""

from __future__ import annotations

import email
import email.parser
import email.policy
import re
from email.message import Message
from pathlib import Path
from urllib.parse import parse_qs

from rag_agent import config

MAX_UPLOAD = 16 << 20
"""How many bytes an upload may bring. A document is not a question."""

DEFAULT_NAME = "document.txt"
"""The name of a document the user did not name."""

UNSAFE = re.compile(r"[^A-Za-z0-9._\-一-鿿]+")
"""The marks a name may keep. Everything else becomes a dash."""


def clean_name(name: str) -> str:
    """The name of a document, made safe to be a name of a file.

    A name that came from a browser may hold a path of the other machine.
    Only the name of the file is kept, and the marks that a file may not
    have are taken away.
    """
    leaf = Path(str(name or "").replace("\\", "/")).name
    leaf = leaf.strip().strip(".")
    safe = UNSAFE.sub("-", leaf).strip("-")
    return safe or DEFAULT_NAME


def uploads_dir() -> Path:
    """Where the documents the user brought are kept: the home of the agent.

    The home is the agent's own: the documents it was given live beside its
    settings and its index, and not in the home of the layer.
    """
    return config.home() / "uploads"


def save(name: str, data: bytes) -> Path:
    """The document is written into the home of the agent, under a clean name.

    The name that was given is kept as far as it can be: the same document
    brought twice is written once, and the second time replaces the first.
    """
    path = uploads_dir() / clean_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def parts(body: bytes, content_type: str) -> dict[str, tuple[str, bytes]]:
    """The parts of a request: the name of the field, the file name, the bytes.

    A body that is not a multipart is read as a form of names and words.
    A part that is a file carries the name of the file; a part that is only
    words carries an empty name.
    """
    if "multipart/form-data" not in str(content_type or "").lower():
        return _urlencoded(body)
    message = _multipart(body, str(content_type or ""))
    out: dict[str, tuple[str, bytes]] = {}
    for part in message.walk():
        if part.get_content_maintype() == "multipart":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename() or ""
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            payload = b""
        out[str(name)] = (str(filename), payload)
    return out


def _multipart(body: bytes, content_type: str) -> Message:
    """The body of a browser, read as the message it is.

    The browser sends the kind of the body in a header; the header is put
    back in front of the body, and the standard library reads it as a
    multipart message.
    """
    head = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    parser = email.parser.BytesParser(policy=email.policy.compat32)
    return parser.parsebytes(head + body)


def _urlencoded(body: bytes) -> dict[str, tuple[str, bytes]]:
    """A body of names and words, read as a form."""
    form = parse_qs(body.decode("utf-8", errors="replace"))
    return {str(name): ("", str(value[0]).encode("utf-8")) for name, value in form.items()}


def text_of(part: tuple[str, bytes] | None) -> str:
    """The words of a part: the bytes, read as text."""
    if part is None:
        return ""
    return part[1].decode("utf-8", errors="replace")
