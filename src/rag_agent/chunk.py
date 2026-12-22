"""The text of a document is cut into the pieces that are read one by one.

The cut follows the shape of the document: a heading opens a section, a
paragraph is the smallest piece, and a piece that is too long is cut again with
an overlap, so that a sentence that falls on the border is in two pieces.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rag_agent.tokenize import estimate, search_text

SIZE = 800
"""How many characters a piece has, at most."""

OVERLAP = 120
"""How many characters two pieces that follow each other have in common."""

CHUNKER = f"char-{SIZE}-{OVERLAP}"
"""The fingerprint of the cut. A collection is bound to it: it changes when the cut does."""


@dataclass
class Chunk:
    """A piece of a document: where it came from, and what it says."""

    source: str
    ordinal: int
    text: str
    title: str = ""
    token_count: int = 0
    """How many tokens the piece is worth, as far as the agent can tell."""
    search_text: str = ""
    """The words of the piece, as the full-text index reads them."""
    content_hash: str = ""
    """The fingerprint of the text of the piece."""


def digest(text: str) -> str:
    """The fingerprint of a text: the same text has the same fingerprint."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identifier(source: str, ordinal: int) -> str:
    """The name of a piece: the same piece has the same name, always.

    The name is short, and it does not change when the index is built again:
    a citation that points at a piece keeps pointing at it.
    """
    return hashlib.sha1(f"{source}\0{ordinal}".encode()).hexdigest()[:6]


def sections(text: str) -> list[tuple[str, str]]:
    """The text as a list of (title, body): a heading opens a section.

    A document without a heading is one section without a title.
    """
    out: list[tuple[str, list[str]]] = []
    title = ""
    body: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("#"):
            if body:
                out.append((title, body))
            title = line.lstrip("#").strip()
            body = []
        else:
            body.append(line)
    if body:
        out.append((title, body))
    return [(title, "\n".join(body).strip()) for title, body in out if "\n".join(body).strip()]


def pieces(body: str, size: int = SIZE, overlap: int = OVERLAP) -> list[str]:
    """The paragraphs of a body, gathered into pieces of `size` characters."""
    step = min(overlap, size // 2)
    out: list[str] = []
    current = ""
    for paragraph in (part.strip() for part in body.split("\n\n")):
        if not paragraph:
            continue
        while len(paragraph) > size:
            if current:
                out.append(current)
                current = ""
            out.append(paragraph[:size])
            paragraph = paragraph[size - step :] if step else paragraph[size:]
        if not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= size:
            current = current + "\n\n" + paragraph
        else:
            out.append(current)
            current = paragraph
    if current:
        out.append(current)
    return out


def chunk_text(text: str, source: str, size: int = SIZE, overlap: int = OVERLAP) -> list[Chunk]:
    """The pieces of a document, in the order they are read."""
    chunks: list[Chunk] = []
    for title, body in sections(text):
        for piece in pieces(body, size, overlap):
            chunks.append(
                Chunk(
                    source=source,
                    ordinal=len(chunks),
                    text=piece,
                    title=title,
                    token_count=estimate(piece),
                    search_text=search_text(piece),
                    content_hash=digest(piece),
                )
            )
    return chunks
