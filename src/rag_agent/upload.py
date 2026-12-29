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

    The kind of the name is kept: a name that begins with a dot is a name
    with a kind (`.pdf` is a pdf), and the dot that says the kind is not
    taken away.
    """
    leaf = Path(str(name or "").replace("\\", "/")).name
    leaf = leaf.strip()
    safe = UNSAFE.sub("-", leaf).strip("-")
    """The name is safe now: the marks that a file may not have are dashes."""
    safe = safe.rstrip(".")
    """A name does not end with a dot: the dot of the end is not a kind."""
    if not safe.strip("."):
        """A name of nothing but dots says nothing: it is not a name."""
        return DEFAULT_NAME
    return safe


def uploads_dir() -> Path:
    """Where the documents the user brought are kept: the home of the agent.

    The home is the agent's own: the documents it was given live beside its
    settings and its index, and not in the home of the layer.
    """
    return config.home() / "uploads"


def is_link(path: Path) -> bool:
    """Whether the name is a link: a name that points at another file.

    The link is not followed: the question is about the name itself, and a
    link that points at nothing is a name all the same.
    """
    try:
        return path.is_symlink()
    except OSError:
        return False


def save(name: str, data: bytes) -> Path:
    """The document is written into the home of the agent, under a clean name.

    The name that was given is kept as far as it can be: the same document
    brought twice is written once, and the second time replaces the first.

    A name that is already a link is taken away before the words are
    written: the home keeps names, and writing through a link would put
    the words of the reader into a file that is not theirs to write.
    """
    path = uploads_dir() / clean_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_link(path):
        """The name is a link: the link goes, and the file it pointed at stays."""
        path.unlink()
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
        filename = _name_of(part)
        payload = part.get_payload(decode=True)
        if not isinstance(payload, bytes):
            payload = b""
        out[str(name)] = (filename, payload)
    return out


def _name_of(part: Message) -> str:
    """The name of a file, in the language the browser sent it.

    A browser sends the name of a file in UTF-8. A name that comes back with
    escapes in it is a name whose letters were not read: they are turned
    back into the letters they were. A name that keeps no letters is a
    document that cannot be found.
    """
    filename = part.get_filename() or ""
    try:
        return filename.encode("ascii", "surrogateescape").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        """The name is not UTF-8: it is kept as it was read."""
        return filename


def _multipart(body: bytes, content_type: str) -> Message:
    """The body of a browser, read as the message it is.

    The browser sends the kind of the body in a header; the header is put
    back in front of the body, and the standard library reads it as a
    multipart message.

    The policy is the one that reads a header as it was written: a browser
    sends the name of a file in UTF-8, and the name comes back in the
    language it was sent in.
    """
    head = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    try:
        return email.parser.BytesParser(policy=email.policy.default).parsebytes(head + body)
    except Exception:  # noqa: BLE001 - a body the policy cannot read is read by the older one
        """A body that the policy cannot read is read by the older policy."""
        return email.parser.BytesParser(policy=email.policy.compat32).parsebytes(head + body)


def _urlencoded(body: bytes) -> dict[str, tuple[str, bytes]]:
    """A body of names and words, read as a form."""
    form = parse_qs(body.decode("utf-8", errors="replace"))
    return {str(name): ("", str(value[0]).encode("utf-8")) for name, value in form.items()}


def text_of(part: tuple[str, bytes] | None) -> str:
    """The words of a part: the bytes, read as text."""
    if part is None:
        return ""
    return part[1].decode("utf-8", errors="replace")
