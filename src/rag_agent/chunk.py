"""The text of a document is cut into the pieces that are read one by one.

The cut follows the shape of the document, and it falls back one level at a
time: a heading opens a section, a paragraph is a block, a sentence is a
place a boundary may fall, and a word is the last place. A code block and a
table are never cut: half a table is not a table.

The pieces come in two sizes, and the sizes have different jobs. The child is
small — a hundred and sixty tokens — and it is the child that is embedded and
found. The parent is big — eight hundred tokens — and it is the parent that
goes into the answer: a small piece finds the right place, a big piece gives
the context around it.

The pieces of a section are as even as the section allows: their number is
the size of the section divided by the size of a piece, so that no piece is
a scrap of a few words at the end of a section. Two pieces that follow each
other have the words of the sentence on the border in common, so that a
question about it finds the piece on either side of the border.

The size of the pieces follows the size of the text: a text that fits in a
piece is one piece and is not cut in two, and a text that is longer is cut
into as many pieces as it takes to cover it — each of them as full as the
budget allows, and none of them a scrap.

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
from rag_agent.compat import ENCODING

CHILD = 160
"""How many tokens a child is worth. The child is what the search finds."""

PARENT = 800
"""How many tokens a parent is worth. The parent is what the answer reads."""

OVERLAP = 40
"""How many tokens two children that follow each other have in common."""

CHUNKER = f"token-{CHILD}-{PARENT}-{OVERLAP}-sentence-fit-{ENCODING}"
"""The fingerprint of the cut. A collection is bound to it: it changes when the cut does.

The name of the encoding is in it, because the tokens of the cut are the
tokens of the tokenizer of the industry: a cut that counts with another
tokenizer cuts the same words differently. The word "fit" says that the
pieces are as full as the budget allows: the size of a piece follows the
size of the text, and a text that fits in a piece is not cut."""

SENTENCE = "。！？…!?"
"""The end of a sentence, in the Chinese and in the Latin."""

CLOSER = "」』】》\"'）)]"
"""The marks that close a sentence and go with it: the quote of a sentence is
not the head of the next one."""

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


def sentences(text: str) -> list[str]:
    """The sentences of a text, each with the white space that follows it.

    The white space goes with the sentence before it, so that the pieces cut
    from a text can be put back together and a piece is a piece of the text
    and not a copy of it.

    A Latin full stop needs a space after it, so that a number or a short
    name is not the end of a sentence.
    """
    out: list[str] = []
    start = 0
    at = 0
    while at < len(text):
        char = text[at]
        if char in SENTENCE or (char == "." and (at + 1 == len(text) or text[at + 1].isspace())):
            at += 1
            while at < len(text) and text[at] in CLOSER:
                at += 1
            while at < len(text) and text[at].isspace():
                at += 1
            out.append(text[start:at])
            start = at
            continue
        at += 1
    if start < len(text):
        out.append(text[start:])
    return [piece for piece in out if piece.strip()]


def _parts_of(block: Block, counter: Callable[[str], int]) -> list[str]:
    """The units of a block: the sentences of a paragraph, the items of a list.

    A code block and a table have one unit each: they are never cut.
    """
    if block.kind == "code" or block.kind == "table":
        return [block.text]
    if block.kind == "list":
        out: list[str] = []
        lines = block.text.split("\n")
        for at, line in enumerate(lines):
            tail = "\n" if at + 1 < len(lines) else ""
            if _weight(counter, line) > CHILD:
                parts = sentences(line)
                if parts and tail:
                    parts[-1] += tail
                out += parts
                continue
            out.append(line + tail)
        return out
    return sentences(block.text)


def _units_of(group: list[Block], counter: Callable[[str], int]) -> list[str]:
    """The text of a parent, cut into the places a boundary may fall.

    The white space between two blocks goes with the unit before it, so that
    the text of a child is a piece of the text of its parent.
    """
    units: list[str] = []
    for at, block in enumerate(group):
        if units and at:
            units[-1] += "\n\n"
        units += _parts_of(block, counter)
    return units


def _tail_units(units: list[str], counter: Callable[[str], int], tokens: int) -> list[str]:
    """The units at the end of a piece, about so many tokens worth of them.

    The whole units go: the overlap is made of whole sentences, so that the
    sentence on the border is in two pieces and both of them are whole.
    """
    out: list[str] = []
    size = 0
    for unit in reversed(units):
        weight = _weight(counter, unit)
        if size + weight > tokens and out:
            break
        out.insert(0, unit)
        size += weight
        if size >= tokens:
            break
    return out


def _broken(text: str, counter: Callable[[str], int], budget: int) -> list[str]:
    """A sentence that is longer than a piece, broken at its words.

    The Chinese has no spaces, so its words are its characters. The pieces
    follow each other without a gap: the words on the border are in the piece
    before and in the piece after, and no word is lost.
    """
    size = _chars_for(counter, text, budget)
    if size <= 0 or not text:
        return [text]
    out: list[str] = []
    at = 0
    while at < len(text):
        piece = text[at : at + size]
        cut = piece.rfind(" ")
        if cut > size // 2:
            piece = piece[: cut + 1]
        out.append(piece)
        if at + len(piece) >= len(text):
            break
        at += len(piece)
    return out


def groups_of(blocks: list[Block], counter: Callable[[str], int]) -> list[list[Block]]:
    """The blocks gathered into the parents: pieces of at most PARENT tokens.

    The parents are as even as the section allows: their number is the size
    of the section divided by the size of a parent, so that the last parent
    is not a scrap of a few words. A block that does not fit ends a parent
    early, and the last parent is then merged into the one before it when
    there is room: the end of a section is not a few words.
    """
    total = sum(_weight(counter, block.text) for block in blocks)
    if not total:
        return []
    count = max(1, -(-total // PARENT))
    share = total / count
    groups: list[list[Block]] = []
    current: list[Block] = []
    size = 0
    for block in blocks:
        weight = _weight(counter, block.text)
        if current and size + weight > share:
            groups.append(current)
            current = []
            size = 0
        current.append(block)
        size += weight
    if current:
        groups.append(current)
    if len(groups) > 1:
        """The last parent is a scrap: it goes into the one before it."""
        last = groups[-1]
        tail = sum(_weight(counter, block.text) for block in last)
        before = sum(_weight(counter, block.text) for block in groups[-2])
        if tail < share / 2 and before + tail <= PARENT:
            groups[-2] = groups[-2] + last
            groups.pop()
    return groups


def children_of(group: list[Block], counter: Callable[[str], int]) -> list[str]:
    """The text of a parent cut into the children that are found.

    The children are as even as the parent allows: their number is the size
    of the parent divided by the size of a child, and the boundaries fall
    where the sentences end. Two children that follow each other have the
    words of the sentence on the border in common, so that a question about
    it finds the child on either side of the border.
    """
    units = _units_of(group, counter)
    total = sum(_weight(counter, unit) for unit in units)
    if not total:
        return []
    count = max(1, -(-(total - OVERLAP) // (CHILD - OVERLAP)))
    """How many pieces the text takes: as many as are needed to cover it, and
    no more. A text that fits in a piece is one piece and is not cut, and a
    text that is twice as long is not cut into four pieces of half the size:
    the pieces are as full as the budget allows."""
    share = total / count + OVERLAP
    children: list[str] = []
    current: list[str] = []
    size = 0
    limit = min(CHILD, share)
    while units:
        unit = units.pop(0)
        weight = _weight(counter, unit)
        if weight > CHILD:
            """A sentence that is longer than a child is broken at its words."""
            for part in reversed(_broken(unit, counter, CHILD)):
                units.insert(0, part)
            continue
        if current and size + weight > limit:
            """The child is full: it is closed and the next one begins with its tail."""
            children.append("".join(current).strip())
            tail = _tail_units(current, counter, OVERLAP)
            room = min(CHILD, share) - sum(_weight(counter, one) for one in tail)
            if room >= weight:
                """The tail fits beside the unit: the border is in two children."""
                current = list(tail)
                size = 0
                limit = room
            else:
                """The tail is too big: the child begins with the unit alone."""
                current = []
                size = 0
                limit = min(CHILD, share)
        current.append(unit)
        size += weight
    if current:
        children.append("".join(current).strip())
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
