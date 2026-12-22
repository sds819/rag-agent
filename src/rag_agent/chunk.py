"""The text of a document is cut into the pieces that are read one by one.

The cut follows the shape of the document: a heading opens a section, a
paragraph is the smallest block, and a code block or a table is never cut.

The pieces come in two sizes, and the sizes have different jobs. The child is
small — a hundred and sixty tokens — and it is the child that is embedded and
found. The parent is big — eight hundred tokens — and it is the parent that
goes into the answer: a small piece finds the right place, a big piece gives
the context around it.

Every piece carries the path of the headings above it, and a header that says
where the piece came from. The header is embedded with the piece, so that the
vector of a piece knows the section it belongs to and not only its words.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag_agent import tokenize

CHILD = 160
"""How many tokens a child is worth. The child is what the search finds."""

PARENT = 800
"""How many tokens a parent is worth. The parent is what the answer reads."""

OVERLAP = 40
"""How many tokens two children that follow each other have in common."""

CHUNKER = f"token-{CHILD}-{PARENT}-{OVERLAP}"
"""The fingerprint of the cut. A collection is bound to it: it changes when the cut does."""

ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
"""A heading of Markdown: the hashes say how deep it is."""

SETEXT = re.compile(r"^(=+|-{2,})\s*$")
"""A heading of the old style: the line under the title says how deep it is."""

HTML = re.compile(r"^<h([1-6])>(.*?)</h\1>\s*$", re.IGNORECASE)
"""A heading of HTML."""

FENCE = re.compile(r"^\s*(```|~~~)")
"""The fence of a code block."""

BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
"""A line of a list."""

TABLE = re.compile(r"^\s*\|")
"""A line of a table."""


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
    header: str = ""
    """The line that says where the piece came from. It is embedded with the piece."""

    @property
    def embed_text(self) -> str:
        """The text that goes to the model: the header and the body."""
        return f"{self.header}\n\n{self.text}" if self.header else self.text


@dataclass
class Block:
    """A block of a section: a paragraph, a list, a code block or a table."""

    kind: str
    text: str


@dataclass
class Section:
    """A part of a document under a heading: its path and its blocks."""

    level: int
    title: str
    path: str
    """The titles of the headings above it, joined: "Design > Storage > Vectors"."""
    blocks: list[Block]


@dataclass
class Piece:
    """A parent and the children that find it."""

    parent: Chunk
    children: list[Chunk]


def digest(text: str) -> str:
    """The fingerprint of a text: the same text has the same fingerprint."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identifier(source: str, ordinal: int, collection: str = "") -> str:
    """The name of a piece: the same piece has the same name, always.

    The name is short, and it does not change when the index is built again:
    a citation that points at a piece keeps pointing at it. The collection is
    part of it, because the same document in two collections is two pieces.
    """
    return hashlib.sha1(f"{collection}\0{source}\0{ordinal}".encode()).hexdigest()[:6]


def header_of(source: str, path: str) -> str:
    """The line that says where a piece came from: the document and its path."""
    name = Path(source).stem or Path(source).name
    return f"[《{name}》 > {path}]" if path else f"[《{name}》]"


def _marks(lines: list[str]) -> list[tuple[int, int, int, str]]:
    """Where the headings are: the line they start at, the line they end at, how deep, their title."""
    marks: list[tuple[int, int, int, str]] = []
    at = 0
    while at < len(lines):
        line = lines[at]
        found = ATX.match(line)
        if found:
            marks.append((at, at, len(found.group(1)), found.group(2).strip()))
            at += 1
            continue
        found = HTML.match(line.strip())
        if found:
            marks.append((at, at, int(found.group(1)), found.group(2).strip()))
            at += 1
            continue
        found = SETEXT.match(line)
        if found and at > 0 and lines[at - 1].strip() and not ATX.match(lines[at - 1]):
            """The old style: the title is the line above the line of equals."""
            level = 1 if found.group(1).startswith("=") else 2
            marks.append((at - 1, at, level, lines[at - 1].strip()))
            at += 1
            continue
        at += 1
    return marks


def blocks_of(body: str) -> list[Block]:
    """The body of a section as the blocks it is made of.

    A code block and a table are blocks of their own: they are never cut, and
    a line of a list never becomes a paragraph.
    """
    blocks: list[Block] = []
    buffer: list[str] = []
    kind = "para"

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        if text:
            blocks.append(Block(kind, text))
        buffer = []

    fenced = False
    for line in body.split("\n"):
        if FENCE.match(line):
            if fenced:
                flush()
                fenced = False
                kind = "para"
            else:
                flush()
                fenced = True
                kind = "code"
            continue
        if fenced:
            buffer.append(line)
            continue
        if not line.strip():
            flush()
            kind = "para"
            continue
        if TABLE.match(line):
            if kind != "table":
                flush()
                kind = "table"
            buffer.append(line)
            continue
        if BULLET.match(line):
            if kind != "list":
                flush()
                kind = "list"
            buffer.append(line)
            continue
        if kind != "para":
            flush()
            kind = "para"
        buffer.append(line)
    flush()
    return blocks


def outline(text: str) -> list[Section]:
    """The document as the sections under its headings.

    Every section knows its path: the titles of the headings above it, joined.
    A document without a heading is one section without a path.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    marks = _marks(lines)
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    for index, (_start, end, level, title) in enumerate(marks):
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(lines)
        body = "\n".join(lines[end + 1 : stop])
        while stack and stack[-1][0] >= level:
            stack.pop()
        path = " > ".join([name for _, name in stack] + [title])
        stack.append((level, title))
        if body.strip():
            sections.append(Section(level=level, title=title, path=path, blocks=blocks_of(body)))
    if not sections:
        body = "\n".join(lines)
        if body.strip():
            sections.append(Section(level=0, title="", path="", blocks=blocks_of(body)))
    return sections


def _weight(counter: Callable[[str], int], text: str) -> int:
    """How many tokens the text is worth."""
    return int(counter(text))


def _chars_for(counter: Callable[[str], int], text: str, tokens: int) -> int:
    """How many characters of this text are worth so many tokens."""
    weight = _weight(counter, text)
    if not weight or not text:
        return 0
    return max(1, int(len(text) * tokens / weight))


def _tail(counter: Callable[[str], int], text: str, tokens: int) -> str:
    """The end of a text, about so many tokens worth of it.

    It is the overlap: the child that follows begins with the words the child
    before it ended with, so that a sentence on the border is in two children.
    """
    size = _chars_for(counter, text, tokens)
    if size <= 0 or not text:
        return ""
    return text[-size:].strip()


def groups_of(blocks: list[Block], counter: Callable[[str], int]) -> list[list[Block]]:
    """The blocks gathered into the parents: pieces of at most PARENT tokens."""
    groups: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        weight = _weight(counter, block.text)
        if current and size + weight > PARENT:
            groups.append(current)
            current = []
            size = 0
        current.append(block)
        size += weight
    if current:
        groups.append(current)
    return groups


def _split_block(block: Block, counter: Callable[[str], int]) -> list[str]:
    """A block that is longer than a child is cut into pieces with an overlap.

    A paragraph may be long; a code block and a table are never cut, because
    half a table is not a table.
    """
    budget = _chars_for(counter, block.text, CHILD)
    step = max(1, _chars_for(counter, block.text, CHILD - OVERLAP))
    out: list[str] = []
    at = 0
    while at < len(block.text):
        out.append(block.text[at : at + budget])
        if at + budget >= len(block.text):
            break
        at += step
    return out


def children_of(group: list[Block], counter: Callable[[str], int]) -> list[str]:
    """The text of a parent cut into the children that are found."""
    children: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            children.append("\n\n".join(current).strip())
        current = []
        size = 0

    for block in group:
        weight = _weight(counter, block.text)
        if weight > CHILD and block.kind in ("para", "list"):
            """A long paragraph is cut; a long code block is not."""
            flush()
            children += _split_block(block, counter)
            continue
        if size and size + weight > CHILD:
            flush()
            tail = _tail(counter, children[-1] if children else "", OVERLAP)
            if tail:
                current = [tail]
                size = _weight(counter, tail)
        current.append(block.text)
        size += weight
    flush()
    return [child for child in children if child]


def chunk_document(text: str, source: str, counter: Callable[[str], int] | None = None) -> list[Piece]:
    """The document cut into the pieces that are read one by one.

    Every piece is a parent and its children. The children are numbered from
    zero, and the parents are numbered backwards: a parent is not a piece of
    its own, it is the context of the pieces that find it.
    """
    counter = counter or tokenize.ESTIMATOR
    pieces: list[Piece] = []
    ordinal = 0
    parents = 0
    for section in outline(text):
        header = header_of(source, section.path)
        for group in groups_of(section.blocks, counter):
            body = "\n\n".join(block.text for block in group)
            parent = Chunk(
                source=source,
                ordinal=-(parents + 1),
                text=body,
                title=section.path,
                token_count=_weight(counter, body),
                search_text=tokenize.search_text(body),
                content_hash=digest(body),
                header=header,
            )
            children = []
            for piece in children_of(group, counter):
                child = Chunk(
                    source=source,
                    ordinal=ordinal,
                    text=piece,
                    title=section.path,
                    token_count=_weight(counter, piece),
                    search_text=tokenize.search_text(piece),
                    header=header,
                )
                child.content_hash = digest(child.embed_text)
                children.append(child)
                ordinal += 1
            parents += 1
            pieces.append(Piece(parent=parent, children=children))
    return pieces
