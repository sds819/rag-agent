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

The size follows the level of the heading: the deeper the heading, the
smaller the pieces. A chapter is read in bigger pieces than a paragraph
inside it, and a paragraph inside that is smaller again.

The headings of a document are a tree, and the cut walks the tree. A section
under a heading is cut as a section: it is not mixed with the words of the
section above it, nor with the words of the sections under it, and a piece
never crosses a heading. A section that fits in a piece is one piece and is
not cut in two, and the words around it are the context of the piece: the
parent of a piece is the section the piece is in.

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
from dataclasses import dataclass, field
from pathlib import Path

from rag_agent import tokenize
from rag_agent.compat import ENCODING

CHILD = 160
"""How many tokens a child is worth. The child is what the search finds.

The child of the second level. The level of a heading says how deep it is,
and the deeper a heading is, the smaller its pieces are."""

PARENT = 800
"""How many tokens a parent is worth. The parent is what the answer reads.

The parent of the second level."""

OVERLAP = 40
"""How many tokens two children that follow each other have in common.

The most a child may share with its neighbour. A smaller child shares less:
the overlap is a quarter of the child, and never more than this."""

LEVELS: dict[int, tuple[int, int]] = {
    1: (1600, 320),
    2: (PARENT, CHILD),
    3: (400, 100),
    4: (200, 80),
    5: (100, 60),
}
"""The sizes of the pieces of a section: the parent and the child, by the level.

The deeper the heading, the smaller the pieces: a chapter is read in bigger
pieces than a paragraph inside it. The last level is the size of every level
below it, so a heading of the fifth level is as small as one of the sixth.
"""

CHUNKER = f"token-level-{'-'.join(f'{parent}/{child}' for parent, child in LEVELS.values())}"
CHUNKER += f"-quarter-sentence-fit-tree-cohesion-joined-{ENCODING}"
"""The fingerprint of the cut. A collection is bound to it: it changes when the cut does.

The name of the encoding is in it, because the tokens of the cut are the
tokens of the tokenizer of the industry: a cut that counts with another
tokenizer cuts the same words differently. The sizes of every level are in
it, because the level of a heading says how big its pieces are. The word
"quarter" says that the overlap is a quarter of the child, the word "fit"
says that the pieces are as full as the budget allows, the word "tree" says
that the cut walks the tree of the headings, the word "cohesion" says that
the boundary of a piece falls where the words of the two sides share the
least, and the word "joined" says that the paragraphs which continue each
other are one paragraph."""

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

TITLE = re.compile(r"^[《【]\s*(.+?)\s*[》】]$")
"""A title of a plain text: the Chinese book marks around the name."""

RULE = re.compile(r"^[-*_]{3,}\s*$")
"""A line of dashes: the end of a part of the document."""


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
class Node:
    """A section of the document and the sections under it."""

    section: Section
    children: list[Node] = field(default_factory=list)


@dataclass
class Unit:
    """A place where a boundary may fall: a sentence."""

    text: str
    path: str
    """The path of the section the unit belongs to."""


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


def _fenced(lines: list[str]) -> set[int]:
    """The lines that are inside a code block.

    A heading in a code block is a comment and a line of dashes in a code
    block is a string: neither of them is the shape of the document.
    """
    inside: set[int] = set()
    fenced = False
    for at, line in enumerate(lines):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            inside.add(at)
    return inside


def _setext_at(lines: list[str], at: int) -> bool:
    """Whether the line under the line at is the underline of a title."""
    return bool(at > 0 and lines[at - 1].strip() and not ATX.match(lines[at - 1]))


def _marks(lines: list[str]) -> list[tuple[int, int, int, str]]:
    """Where the headings are: the line they start at, the line they end at, how deep, their title."""
    marks: list[tuple[int, int, int, str]] = []
    inside = _fenced(lines)
    at = 0
    while at < len(lines):
        if at in inside:
            at += 1
            continue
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
        if found and _setext_at(lines, at):
            """The old style: the title is the line above the line of equals."""
            level = 1 if found.group(1).startswith("=") else 2
            marks.append((at - 1, at, level, lines[at - 1].strip()))
            at += 1
            continue
        at += 1
    return marks


def _titles(lines: list[str]) -> list[tuple[int, int, int, str]]:
    """The titles of a plain text: the book marks of the Chinese around the name.

    A file of plain text has no hashes in front of its titles, so the titles
    are looked for in the marks of the Chinese book. A file that has titles
    of Markdown keeps them and is not read twice. The titles of a plain text
    are the second level: a plain text has no depth, and its sections are the
    size that is used most.
    """
    marks: list[tuple[int, int, int, str]] = []
    inside = _fenced(lines)
    for at, line in enumerate(lines):
        if at in inside:
            continue
        found = TITLE.match(line.strip())
        if found:
            marks.append((at, at, 2, found.group(1).strip()))
    return marks


def _rules(lines: list[str]) -> list[int]:
    """The lines that end a part of the document: a line of dashes.

    The line of dashes under a title is the underline of the title and not
    the end of a part.
    """
    out: list[int] = []
    inside = _fenced(lines)
    for at, line in enumerate(lines):
        if at in inside:
            continue
        if RULE.match(line.strip()) and not _setext_at(lines, at):
            out.append(at)
    return out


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


def _joined(blocks: list[Block], counter: Callable[[str], int], limit: int) -> list[Block]:
    """The blocks of a section, with the ones that continue each other joined.

    The reader of a document says where a paragraph ends, and it is a guess:
    a page turns in the middle of a sentence, a column ends, a stamp stands in
    the margin of the page. Two blocks of prose of which the first does not end
    a sentence and the second begins with the words that continue it are one
    paragraph, and the cut treats them as one: a guess of the reader does not
    cut a sentence in two.

    Only prose is joined: a list, a table and a code block are a kind of their
    own, and the words of them are not the words of a paragraph. The join is
    bound too: the words of a joined block must still fit in a parent, for a
    block that is bigger than a parent is a parent of its own and cannot be
    cut.
    """
    out: list[Block] = []
    for block in blocks:
        if out and _continues(out[-1], block):
            joined = f"{out[-1].text}\n\n{block.text}"
            if _weight(counter, joined) <= limit:
                out[-1] = Block(out[-1].kind, joined)
                continue
        out.append(block)
    return out


def _continues(one: Block, two: Block) -> bool:
    """Whether the words of the second block continue the words of the first.

    The words of the first block must not end a sentence, and the words of the
    second block must begin like the middle of a sentence: a small letter in
    the Latin, and any letter of the Chinese. A number may stand at the head
    of the second block: it is the mark of a note of the page, and the words
    go on after it.

    The first block must hold a sentence that is finished: a text that says
    no sentence at all says nothing about where a sentence ends, and the words
    of it run on because the author wrote them so.
    """
    if one.kind != "para" or two.kind != "para":
        return False
    if not any(char in SENTENCE or char == "." for char in one.text):
        return False
    last = one.text.rstrip()[-1:]
    if not last or not last.isalnum():
        """The words end with a mark: the sentence is over, or it goes on into
        a list of its own."""
        return False
    first = two.text.lstrip()[:1]
    if not first:
        return False
    return first.islower() or first.isdigit() or bool(tokenize.CJK.match(first))


def tree(text: str) -> list[Node]:
    """The document as a tree of sections: the headings and the sections under them.

    Every section knows its path: the titles of the headings above it, joined.
    A document without a heading is one section without a path.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    marks = _marks(lines)
    plain = not marks
    if plain:
        """A file of plain text: its titles are the ones of the Chinese book."""
        marks = _titles(lines)
    rules = _rules(lines)
    roots: list[Node] = []
    stack: list[Node] = []
    if plain and marks:
        """The words before the first title of a plain text: they are a section of their own."""
        head = _without_rules(lines, rules, marks[0][0])
        if head.strip():
            roots.append(Node(section=Section(level=0, title="", path="", blocks=blocks_of(head))))
    for index, (_start, end, level, title) in enumerate(marks):
        stop = _stop_of(marks, rules, index, end, len(lines))
        body = "\n".join(lines[end + 1 : stop])
        while stack and stack[-1].section.level >= level:
            stack.pop()
        path = " > ".join([node.section.title for node in stack] + [title])
        node = Node(section=Section(level=level, title=title, path=path, blocks=blocks_of(body)))
        if stack:
            stack[-1].children.append(node)
        else:
            roots.append(node)
        stack.append(node)
    if not marks:
        body = _without_rules(lines, rules)
        if body.strip():
            roots.append(Node(section=Section(level=0, title="", path="", blocks=blocks_of(body))))
    return roots


def _without_rules(lines: list[str], rules: list[int], limit: int | None = None) -> str:
    """The lines of a text without the ones that end a part of it.

    The limit says how many of the lines are read: the words before the
    first title of a plain text are a section of their own.
    """
    gone = set(rules)
    end = len(lines) if limit is None else limit
    return "\n".join([line for at, line in enumerate(lines[:end]) if at not in gone])


def _stop_of(marks: list[tuple[int, int, int, str]], rules: list[int], index: int, end: int, total: int) -> int:
    """Where the body of a section ends: at the next heading or at the next rule."""
    stop = marks[index + 1][0] if index + 1 < len(marks) else total
    for rule in rules:
        if end < rule < stop:
            stop = rule
            break
    return stop


def _walk(nodes: list[Node]) -> list[Node]:
    """Every section of the document and the sections under it, in the order of the document."""
    out: list[Node] = []
    for node in nodes:
        out.append(node)
        out += _walk(node.children)
    return out


def outline(text: str) -> list[Section]:
    """The document as the sections under its headings.

    The sections are in the order of the document, and a section without
    words is left out: a heading with nothing under it is not a section of
    text, but it is still a step of the path of the sections under it.
    """
    out: list[Section] = []

    def walk(node: Node) -> None:
        if node.section.blocks:
            out.append(node.section)
        for child in node.children:
            walk(child)

    for root in tree(text):
        walk(root)
    return out


def sizes_of(level: int) -> tuple[int, int, int]:
    """The sizes of the pieces of a section: the parent, the child, the overlap.

    The level of the heading says how deep the section is, and the deeper it
    is, the smaller its pieces are. A section without a heading is the second
    level: a document without a shape is read in the size that is used most.
    """
    if level <= 0:
        level = 2
    parent, child = LEVELS[min(level, max(LEVELS))]
    return parent, child, min(OVERLAP, child // 4)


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


def _units_of_block(block: Block, counter: Callable[[str], int], child: int) -> list[str]:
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
            if _weight(counter, line) > child:
                parts = sentences(line)
                if parts and tail:
                    parts[-1] += tail
                out += parts
                continue
            out.append(line + tail)
        return out
    return sentences(block.text)


def _units_of(blocks: list[Block], path: str, counter: Callable[[str], int], child: int) -> list[Unit]:
    """The places where a boundary may fall: the sentences of the blocks.

    The white space between two blocks goes with the unit before it, so that
    the text of a child is a piece of the text of its parent.
    """
    units: list[Unit] = []
    for at, block in enumerate(blocks):
        if units and at:
            units[-1].text += "\n\n"
        units += [Unit(one, path) for one in _units_of_block(block, counter, child)]
    return units


def _tail_units(units: list[Unit], counter: Callable[[str], int], tokens: int) -> list[Unit]:
    """The units at the end of a piece, about so many tokens worth of them.

    The whole units go: the overlap is made of whole sentences, so that the
    sentence on the border is in two pieces and both of them are whole.
    """
    out: list[Unit] = []
    size = 0
    for unit in reversed(units):
        weight = _weight(counter, unit.text)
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


def _cohesion(left: str, right: str) -> float:
    """How much the words of two neighbours say the same thing.

    The words are the words of the index: the pairs of two characters of the
    Chinese and the words of the Latin. Two sentences that talk about the
    same thing have many words in common, and a sentence that starts
    another thing has few.
    """
    one = set(tokenize.terms(left))
    two = set(tokenize.terms(right))
    if not one or not two:
        return 0.0
    return len(one & two) / len(one | two)


def _weakest_joint(units: list[Unit], counter: Callable[[str], int], following: Unit, child: int) -> int:
    """The place inside a piece where the words share the least.

    It is the place where the subject changes: the boundary of a piece falls
    there, so that a piece holds one thing and not two. The piece stays
    worth more than half of the budget, or the boundary does not move.
    """
    if not units:
        return -1
    score = _cohesion(units[-1].text, following.text)
    best = -1
    size = 0
    for at, unit in enumerate(units[:-1]):
        size += _weight(counter, unit.text)
        if size <= child // 2:
            continue
        here = _cohesion(unit.text, units[at + 1].text)
        if here < score:
            score = here
            best = at
    return best


def _child_of(units: list[Unit]) -> Unit:
    """The piece made of the units: their words, and the section they are in."""
    return Unit(text="".join(unit.text for unit in units).strip(), path=units[0].path)


def children_of(
    units: list[Unit], counter: Callable[[str], int], child: int = CHILD, overlap: int = OVERLAP
) -> list[Unit]:
    """The text of a parent cut into the children that are found.

    The children are as even as the parent allows: their number is the size
    of the parent divided by the size of a child, and the boundaries fall
    where the sentences end. Two children that follow each other have the
    words of the sentence on the border in common, so that a question about
    it finds the child on either side of the border. A child never crosses a
    heading: the words of a section stay in the section they are in, and the
    units of a parent are the units of one section.
    """
    total = sum(_weight(counter, unit.text) for unit in units)
    if not total:
        return []
    count = max(1, -(-(total - overlap) // (child - overlap)))
    """How many pieces the text takes: as many as are needed to cover it, and
    no more. A text that fits in a piece is one piece and is not cut, and a
    text that is twice as long is not cut into four pieces of half the size:
    the pieces are as full as the budget allows."""
    share = total / count + overlap
    limit = min(child, share)
    children: list[Unit] = []
    current: list[Unit] = []
    size = 0
    at = 0
    while at < len(units):
        unit = units[at]
        weight = _weight(counter, unit.text)
        if weight > child:
            """A sentence that is longer than a child is broken at its words."""
            broken = [Unit(part, unit.path) for part in _broken(unit.text, counter, child)]
            units[at : at + 1] = broken
            continue
        if current and size + weight > limit:
            """The child is full: it is closed."""
            joint = _weakest_joint(current, counter, unit, child)
            if joint >= 0:
                """The boundary may fall where the words share the least."""
                moved = current[joint + 1 :]
                current = current[: joint + 1]
                units[at:at] = moved
                children.append(_child_of(current))
                current = []
                size = 0
                continue
            children.append(_child_of(current))
            tail = _tail_units(current, counter, overlap)
            room = limit - sum(_weight(counter, one.text) for one in tail)
            if tail and room >= weight:
                """The tail fits beside the unit: the border is in two children."""
                current = list(tail)
                size = sum(_weight(counter, one.text) for one in current)
            else:
                """The tail is too big: the child begins with the unit alone."""
                current = []
                size = 0
        current.append(unit)
        size += weight
        at += 1
    if current:
        children.append(_child_of(current))
    return [child for child in children if child.text.strip()]


def _groups_of(node: Node, counter: Callable[[str], int], parent: int = PARENT) -> list[list[Block]]:
    """The blocks of a section gathered into the parents: at most PARENT tokens each.

    A section is gathered on its own: the words of the section above it do not
    stand in for it, and the sections under it are gathered by themselves. The
    parents are as even as the section allows: their number is the size of the
    section divided by the size of a parent, so that the last parent is not a
    scrap of a few words. A block that does not fit ends a parent early, and
    the last parent is then merged into the one before it when there is room:
    the end of a section is not a few words.
    """
    blocks = _joined(node.section.blocks, counter, parent)
    total = sum(_weight(counter, block.text) for block in blocks)
    if not total:
        return []
    count = max(1, -(-total // parent))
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
        if tail < share / 2 and before + tail <= parent:
            groups[-2] = groups[-2] + last
            groups.pop()
    return groups


def chunk_document(text: str, source: str, counter: Callable[[str], int] | None = None) -> list[Piece]:
    """The document cut into the pieces that are read one by one.

    Every piece is a parent and its children. The children are numbered from
    zero, and the parents are numbered backwards: a parent is not a piece of
    its own, it is the context of the pieces that find it. The parent of a
    piece is the section the piece is in: the words of the section around it.
    """
    counter = counter or tokenize.ESTIMATOR
    pieces: list[Piece] = []
    ordinal = 0
    parents = 0
    for node in _walk(tree(text)):
        path = node.section.path
        parent_limit, child_limit, overlap = sizes_of(node.section.level)
        for group in _groups_of(node, counter, parent_limit):
            body = "\n\n".join(block.text for block in group)
            parent = Chunk(
                source=source,
                ordinal=-(parents + 1),
                text=body,
                title=path,
                token_count=_weight(counter, body),
                search_text=tokenize.search_text(body),
                content_hash=digest(body),
                header=header_of(source, path),
            )
            children = []
            for child in children_of(_units_of(group, path, counter, child_limit), counter, child_limit, overlap):
                piece = Chunk(
                    source=source,
                    ordinal=ordinal,
                    text=child.text,
                    title=child.path,
                    token_count=_weight(counter, child.text),
                    search_text=tokenize.search_text(child.text),
                    header=header_of(source, child.path),
                )
                piece.content_hash = digest(piece.embed_text)
                children.append(piece)
                ordinal += 1
            parents += 1
            pieces.append(Piece(parent=parent, children=children))
    return pieces
