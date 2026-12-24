"""The reader of the pdf: the words of a page, put back into paragraphs.

A pdf is a picture of a page: the words sit where the page says they sit.
What a reader wants is the paragraphs — a paragraph starts where the page
indents it, and ends where the line ends short. The coordinates that pypdf
gives say exactly that, and the size of the letters says what is a title.

The shape that comes out is markdown, like the shape of the office
documents: a title is `#`, a paragraph is a paragraph. The chunker then cuts
where a person would cut, and the vector of a piece knows the title of the
chapter it came from.

The words themselves are pypdf's own: it knows the width of every letter,
so it knows where a space belongs. The coordinates only say where the words
stand: which line they make, whether the line is a title, and whether the
page starts a new paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TITLE = 1.15
"""How much bigger the letters of a title must be to be a title."""

GAP = 1.4
"""How much bigger the space above a line must be to end a paragraph."""

INDENT = 0.5
"""How much of a letter's size an indent must be to be an indent."""

CJK = (
    (0x3000, 0x303F),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),
)
"""The blocks of the CJK: the letters that are as wide as they are tall."""


EXTRA = "pip install 'rag-agent-lite[pdf]'"
"""The words that say how to get the reader of a pdf."""


class PdfError(RuntimeError):
    """The pdf cannot be read."""


@dataclass
class _Fragment:
    """A piece of text where the page puts it."""

    x: float
    y: float
    size: float
    text: str


@dataclass
class _Line:
    """A line of the page: the words that stand on one height."""

    x: float
    y: float
    size: float
    text: str
    joined: str = ""
    """The same words without the spaces: to know whether two lines are one."""


@dataclass
class _Page:
    """A page of the document: its lines, in the order they are read."""

    lines: list[_Line] = field(default_factory=list)


def _is_cjk(character: str) -> bool:
    """Whether the character is one of the CJK blocks."""
    code = ord(character)
    return any(low <= code <= high for low, high in CJK)


def _join(one: str, two: str) -> str:
    """Two texts as one line: no space between CJK, a space between words."""
    if not one:
        return two
    if not two:
        return one
    if _is_cjk(one[-1]) or _is_cjk(two[0]):
        return one + two
    return one + " " + two


def _multiply(one: list[float], other: list[float]) -> list[float]:
    """The matrix of one times the matrix of other.

    The same product pypdf itself uses to know where a word stands: the text
    matrix of the words times the matrix of the page.
    """
    return [
        one[0] * other[0] + one[1] * other[2],
        one[0] * other[1] + one[1] * other[3],
        one[2] * other[0] + one[3] * other[2],
        one[2] * other[1] + one[3] * other[3],
        one[4] * other[0] + one[5] * other[2] + other[4],
        one[4] * other[1] + one[5] * other[3] + other[5],
    ]


def _fragments(page: Any) -> list[_Fragment]:
    """The pieces of text of a page, with the place each one stands in.

    The place is the text matrix times the matrix of the page: the text
    matrix alone is not the page.
    """
    found: list[_Fragment] = []

    def visitor(text: str, cm: Any, tm: Any, font: Any, size: Any) -> None:
        """The place of every piece of text of the page."""
        if not text.strip():
            return
        place = _multiply([float(value) for value in tm], [float(value) for value in cm])
        found.append(_Fragment(place[4], place[5], float(size), text))

    page.extract_text(visitor_text=visitor)
    return found


def _lines_of(page: Any) -> _Page:
    """The lines of a page: the words that stand on one height.

    The words are pypdf's own when its lines and ours are the same lines:
    it knows the width of every letter, so it knows where a space belongs.
    When the two do not agree, ours are used — the words are the same words,
    only the spaces are ours.
    """
    found = _fragments(page)
    heights: dict[float, list[_Fragment]] = {}
    for fragment in found:
        heights.setdefault(round(fragment.y, 1), []).append(fragment)

    lines: list[_Line] = []
    for height in sorted(heights, reverse=True):
        pieces = sorted(heights[height], key=lambda fragment: fragment.x)
        text = ""
        for piece in pieces:
            text = _join(text, piece.text.strip())
        lines.append(
            _Line(
                x=pieces[0].x,
                y=height,
                size=max(piece.size for piece in pieces),
                text=text,
                joined=text.replace(" ", ""),
            )
        )

    theirs = [line for line in (page.extract_text() or "").split("\n") if line.strip()]
    if len(theirs) == len(lines):
        for line, words in zip(lines, theirs, strict=False):
            if line.joined == words.replace(" ", ""):
                line.text = words.strip()
    return _Page(lines)


def _body_size(pages: list[_Page]) -> float:
    """The size of the body of the document: the size most of the lines are.

    The lines of the body are the lines there are most of; a title is the
    exception, and an exception does not decide what the body is. The lines
    are counted, not the words: a title is often longer than the line of the
    body under it, and it is still a title.
    """
    counted: dict[float, int] = {}
    for page in pages:
        for line in page.lines:
            counted[round(line.size, 1)] = counted.get(round(line.size, 1), 0) + 1
    if not counted:
        return 0.0
    most = max(counted.values())
    return min(size for size, lines in counted.items() if lines == most)


def _left_of(lines: list[_Line], body: float) -> float:
    """Where the body of the page begins: the place most of its lines begin."""
    places: dict[float, int] = {}
    for line in lines:
        if line.size <= body * TITLE:
            places[round(line.x, 1)] = places.get(round(line.x, 1), 0) + 1
    if not places:
        return 0.0
    return max(places, key=lambda place: places[place])


def _gap_of(pages: list[_Page], body: float) -> float:
    """The distance between two lines of the body: the one that happens most."""
    gaps: list[float] = []
    for page in pages:
        heights = [line.y for line in page.lines if line.size <= body * TITLE]
        for before, after in zip(heights, heights[1:], strict=False):
            gap = before - after
            if 0 < gap < 200:
                gaps.append(round(gap, 1))
    if not gaps:
        return 0.0
    gaps.sort()
    return gaps[len(gaps) // 2]


def _levels(pages: list[_Page], body: float) -> dict[float, int]:
    """The level of every size of title: the biggest title is the first."""
    sizes = sorted(
        {round(line.size, 1) for page in pages for line in page.lines if line.size > body * TITLE},
        reverse=True,
    )
    return {size: min(level + 1, 6) for level, size in enumerate(sizes)}


def _markdown(pages: list[_Page], body: float, gap: float, levels: dict[float, int]) -> str:
    """The markdown of the document: its titles and its paragraphs."""
    blocks: list[str] = []
    paragraph = ""
    previous: _Line | None = None
    title_size = 0.0
    after_title = False

    def close() -> None:
        nonlocal paragraph
        if paragraph:
            blocks.append(paragraph)
            paragraph = ""

    for page in pages:
        if not page.lines:
            continue
        left = _left_of(page.lines, body)
        first = True
        for line in page.lines:
            if line.size > body * TITLE:
                close()
                size = round(line.size, 1)
                if after_title and size == title_size and blocks:
                    # The title of a page is often too long and stands on two
                    # lines: it is one title.
                    blocks[-1] = _join(blocks[-1], line.text)
                else:
                    level = levels.get(size, 6)
                    blocks.append("#" * level + " " + line.text)
                title_size = size
                after_title = True
                previous = None
                first = False
                continue

            after_title = False
            if first:
                # The first line of a page: the page before it may have cut
                # the paragraph in half, and the page starts a new one only
                # when it indents it.
                if line.x > left + INDENT * line.size:
                    close()
            elif previous is not None:
                distance = previous.y - line.y
                indented = line.x > left + INDENT * line.size
                if indented or (gap and distance > GAP * gap):
                    close()
            paragraph = _join(paragraph, line.text)
            previous = line
            first = False

    close()
    return "\n\n".join(blocks)


def read(path: Path | str) -> str:
    """The words of a pdf, as markdown: its titles and its paragraphs.

    The reader of a pdf is not always installed: the extra
    `rag-agent-lite[pdf]` brings it, and the error says so.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise PdfError(f"a pdf needs the extra: {EXTRA}") from error

    path = Path(path)
    try:
        reader = PdfReader(str(path))
        pages = [_lines_of(page) for page in reader.pages]
    except Exception as error:
        raise PdfError(f"'{path.name}' is not a readable pdf: {error}") from error

    body = _body_size(pages)
    return _markdown(pages, body, _gap_of(pages, body), _levels(pages, body))
