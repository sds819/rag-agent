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

The pictures of the page are said too: a picture has no words, so the reader
leaves a mark where it stands — otherwise the text that the picture belongs to
is silently joined to the text that follows it. The letters of a chart are
letters like any other: they are small and they stand alone, so they are
read as what they are — the labels of the chart — and they do not become
paragraphs of their own.

Every page is judged before it is read: a page with almost no words and a
picture that covers it is a scan, and a scan goes to the reader of scans
(`scan.py` says which road a page takes). The words of a scan are inside the
picture, so the OCR program is asked for them: the page is drawn, the
program reads the drawing, and the words go through the reader of this file
like the words of any other page. A scan that the program cannot read keeps
its mark, and the page is named in the notices of the document instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from rag_agent import document, ocr, scan, vision
from rag_agent.protocols import Usage

TITLE = 1.15
"""How much bigger the letters of a title must be to be a title."""

GAP = 1.4
"""How much bigger the space above a line must be to end a paragraph."""

INDENT = 0.5
"""How much of a letter's size an indent must be to be an indent."""

SMALL = 0.9
"""How much smaller than the body the letters of a label must be to be a label."""

SHORT = 0.3
"""How much of the column a line must fall short of to be a label."""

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

SIZE = 1024
"""How many dots the long side of a picture may have when it is sent.

A model does not need a picture of a page at a thousand dots an inch: the
words of the picture are the same, and the request is much lighter.
"""

TINY = 16
"""How many dots a picture must have on a side to be worth a call.

A picture of one dot, drawn over a quarter of a page, is a picture of nothing:
the model that is asked about it says no, and the call was money for nothing.
"""

MIME = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "jpx": "image/jp2",
    "jp2": "image/jp2",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "bmp": "image/bmp",
    "gif": "image/gif",
}
"""The kind of every picture the reader may find: the name says which."""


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
class _Figure:
    """A picture of a page: where it stands, and the object of it."""

    x0: float
    y0: float
    x1: float
    y1: float
    reference: Any = None
    """The object of the picture in the file: the way to its bytes."""

    def area(self) -> float:
        """How much of the page the picture covers."""
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


@dataclass
class _Line:
    """A line of the page: the words that stand on one height."""

    x: float
    y: float
    size: float
    text: str
    joined: str = ""
    """The same words without the spaces: to know whether two lines are one."""
    mark: bool = False
    """Whether the line is the mark of a picture, and not words."""
    figure: _Figure | None = None
    """The picture the mark stands for, when there is one."""
    words: str = ""
    """The words the model that sees gave of the picture."""


@dataclass
class _Page:
    """A page of the document: its lines, in the order they are read."""

    lines: list[_Line] = field(default_factory=list)
    number: int = 0
    """The number of the page: a mark of a picture says where the picture is."""
    kind: str = scan.TEXT
    """The road the page takes: the words, the OCR program, or the model that sees."""
    reason: str = ""
    """Why the page was not read, when the reader knows."""
    source: Any = None
    """The page itself: the pictures of it are taken out of it."""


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


def _resources_of(page: Any) -> Any:
    """The resources of a page: a page may inherit them from its parent."""
    resources = page.get("/Resources")
    parent = getattr(page, "parent", None)
    while resources is None and parent is not None:
        resources = parent.get("/Resources")
        parent = getattr(parent, "parent", None)
    return resources


def _pictures(page: Any, reader: Any) -> list[_Figure]:
    """The pictures of a page: where each one stands on the page.

    A picture is a thing of the page, and a reader that says nothing about it
    makes the text around it look as if the picture had never been there. The
    place of a picture is in the content stream: the matrix that stands where
    the picture is put, times the unit square of the picture.

    Only the pictures that are pictures (an image of the resources) are found.
    The lines and the curves of a drawing are not: a page of a book is full
    of them — the letters themselves are often drawn as curves — so a drawing
    is not a picture, and a chart drawn as curves cannot be told apart from
    the page around it.

    The object of the picture goes with it: the bytes of the picture are in
    it, and the model that sees wants the picture and not the place of it.
    """
    resources = _resources_of(page)
    xobjects = resources.get("/XObject", {}) if resources else {}
    names = {name for name, reference in (xobjects or {}).items() if reference.get_object().get("/Subtype") == "/Image"}
    if not names:
        return []

    from pypdf.generic import ContentStream

    try:
        stream = ContentStream(page.get_contents(), reader)
    except Exception:
        return []

    found: list[_Figure] = []
    matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    stack: list[list[float]] = []
    for operands, operator in stream.operations:
        if operator == b"q":
            stack.append(list(matrix))
        elif operator == b"Q":
            if stack:
                matrix = stack.pop()
        elif operator == b"cm":
            matrix = _multiply([float(value) for value in operands], matrix)
        elif operator == b"Do" and operands and operands[0] in names:
            x, y = matrix[4], matrix[5]
            width, height = abs(matrix[0]), abs(matrix[3])
            reference = (xobjects or {}).get(operands[0])
            found.append(_Figure(x, y, x + width, y + height, reference))
    return found


def _area_of(page: Any) -> float:
    """How big the page is: the area the pictures of it are measured against."""
    try:
        box = page.mediabox
        return max(0.0, float(box.width)) * max(0.0, float(box.height))
    except Exception:
        return 0.0


def _covered_of(pictures: list[_Figure], area: float) -> float:
    """How much of the page the pictures cover: a part of the page, from 0 to 1."""
    if not area:
        return 0.0
    covered = 0.0
    for figure in pictures:
        covered += figure.area()
    return min(1.0, covered / area)


def _lines_of(page: Any, number: int, reader: Any) -> _Page:
    """The lines of a page: the words that stand on one height.

    The words are pypdf's own when its lines and ours are the same lines:
    it knows the width of every letter, so it knows where a space belongs.
    When the two do not agree, ours are used — the words are the same words,
    only the spaces are ours.

    The page is judged too: a page with almost no words and a picture that
    covers it is a scan, and it is marked as one — the words of a scan are
    inside the picture, and no reader of words will find them there.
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

    pictures = _pictures(page, reader)
    kind = scan.judge(
        sum(len(line.text) for line in lines),
        _covered_of(pictures, _area_of(page)),
    )
    if kind == scan.SCAN:
        # The page is a picture of a page: the words of it are in the picture,
        # and the reader says that the page is a scan and not words.
        top = max((figure.y1 for figure in pictures), default=0.0)
        lines.append(_Line(x=0.0, y=top, size=0.0, text=f"[scan (page {number})]", mark=True))
    else:
        for figure in pictures:
            lines.append(
                _Line(
                    x=0.0,
                    y=figure.y1,
                    size=0.0,
                    text=f"[image (page {number})]",
                    mark=True,
                    figure=figure,
                )
            )
    lines.sort(key=lambda line: line.y, reverse=True)
    return _Page(lines, number, kind, source=page)


def _line_of(line: ocr.Line) -> _Line:
    """A line of the OCR program, as a line of the page.

    The words are joined the way the words of a page are joined: no space
    between the letters of the CJK, a space between the words.
    """
    text = ""
    for word in line.text.split(" "):
        text = _join(text, word)
    return _Line(
        x=line.x,
        y=line.y,
        size=line.size,
        text=text,
        joined=text.replace(" ", ""),
    )


def _scans_of(pages: list[_Page], path: Path) -> None:
    """The scans are read by the OCR program, when it is there.

    A scan that the program reads is a page of the document like any other:
    its words go through the same reader, so the titles and the paragraphs
    come out as they do in a page of words. A scan that the program cannot
    read keeps its mark, and the reason is said — the tools that are missing,
    or what the program said.
    """
    for page in pages:
        if page.kind != scan.SCAN:
            continue
        try:
            found = ocr.read(path, page.number)
        except ocr.OcrError as error:
            page.reason = error.reason
            continue
        if not found:
            page.reason = scan.NO_WORDS
            continue
        page.lines = [_line_of(line) for line in found]
        page.kind = scan.READ


def _picture_of(page: Any, figure: _Figure) -> tuple[bytes, str, str]:
    """The bytes of a picture of the page, and the kind of picture they are.

    The picture is taken out of the page by the reader of the pdf: pypdf
    knows the pictures of a page and how to write them down again. The picture
    that goes to the model is made smaller first — a model does not need a
    picture of a page at a thousand dots an inch.

    A picture with too few dots is not given to the model: it has nothing to
    say, and a model that is asked about it says no. The reason comes back
    with the picture.
    """
    if page is None:
        return b"", "", scan.NO_PICTURE
    try:
        images = list(page.images)
    except Exception:  # noqa: BLE001 - a page whose pictures cannot be read has no pictures
        return b"", "", scan.NO_PICTURE
    for image in images:
        if image.indirect_reference != figure.reference:
            continue
        picture = image.image
        if picture is not None:
            try:
                if min(int(picture.width), int(picture.height)) < TINY:
                    return b"", "", scan.NO_TINY
                picture.thumbnail((SIZE, SIZE))
                room = BytesIO()
                picture.save(room, format="PNG")
                return room.getvalue(), "image/png", ""
            except Exception:  # noqa: BLE001 - the picture is sent as it is
                pass
        data = image.data or b""
        name = str(image.name or "").rsplit(".", 1)[-1].lower()
        return data, MIME.get(name, "image/png"), ""
    return b"", "", scan.NO_PICTURE


def _figures_of(pages: list[_Page], model: Any) -> Usage:
    """The figures are read by the model that sees, when there is one.

    A figure has no words: the model that sees is asked what is in it, and
    what it says becomes words of the document. A figure too small to be a
    figure is a mark and not a question — a letter of the address of the
    publisher is not worth the money of a call.

    A figure that the model could not read keeps its mark, and the reason is
    said: the tools that are missing, or what the model said.
    """
    usage = Usage()
    for page in pages:
        if page.kind != scan.PICTURE:
            continue
        area = _area_of(page.source)
        reason = ""
        seen = False
        for line in page.lines:
            figure = line.figure
            if figure is None:
                continue
            if area and figure.area() < area * scan.FIGURE:
                """A picture too small to be a figure is a mark, not a question."""
                continue
            picture, mime, why = _picture_of(page.source, figure)
            if not picture:
                reason = reason or why
                continue
            try:
                words, spent = vision.ask(model, picture, mime)
            except vision.VisionError as error:
                reason = reason or error.reason
                continue
            if not words:
                reason = reason or scan.NO_VISION
                continue
            line.words = words
            seen = True
            usage = usage + spent
        if seen:
            page.kind = scan.SEEN
        elif reason:
            page.reason = reason
    return usage


def _normalize(pages: list[_Page], body: float) -> None:
    """The pages of the OCR program are put in the units of the document.

    The program measures the letters by their ink, and the ink is a guess.
    The body of the document says how big the letters are there, and every
    page the program read is scaled by the difference: the reader tells a
    title from a line of the body by their size, and the sizes of the two
    have to mean the same thing.
    """
    for page in pages:
        if page.kind != scan.READ:
            continue
        own = _body_size([page])
        if not own or not body:
            continue
        factor = body / own
        bottom = min(line.y for line in page.lines)
        left = min(line.x for line in page.lines)
        for line in page.lines:
            line.size *= factor
            line.y = bottom + (line.y - bottom) * factor
            line.x = left + (line.x - left) * factor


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
            if line.mark:
                continue
            counted[round(line.size, 1)] = counted.get(round(line.size, 1), 0) + 1
    if not counted:
        return 0.0
    most = max(counted.values())
    return min(size for size, lines in counted.items() if lines == most)


def _left_of(lines: list[_Line], body: float) -> float:
    """Where the body of the page begins: the place most of its lines begin."""
    places: dict[float, int] = {}
    for line in lines:
        if not line.mark and line.size <= body * TITLE:
            places[round(line.x, 1)] = places.get(round(line.x, 1), 0) + 1
    if not places:
        return 0.0
    return max(places, key=lambda place: places[place])


def _gap_of(pages: list[_Page], body: float) -> float:
    """The distance between two lines of the body: the one that happens most."""
    gaps: list[float] = []
    for page in pages:
        heights = [line.y for line in page.lines if not line.mark and line.size <= body * TITLE]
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
        {round(line.size, 1) for page in pages for line in page.lines if not line.mark and line.size > body * TITLE},
        reverse=True,
    )
    return {size: min(level + 1, 6) for level, size in enumerate(sizes)}


def _width_of(line: _Line) -> float:
    """How wide the words of a line stand: the letters of the CJK are wide.

    The reader does not know the width of a font, but it knows that a letter
    of the CJK is as wide as it is tall, and that a letter of the alphabet is
    about half as wide. That is enough to tell a line of the body from a
    label standing alone.
    """
    ems = sum(1.0 if _is_cjk(character) else 0.5 for character in line.text)
    return ems * line.size


def _column_of(lines: list[_Line], body: float) -> float:
    """How wide the column of the body is: the widest line of the body."""
    widths = [_width_of(line) for line in lines if not line.mark and abs(line.size - body) < 0.05]
    return max(widths) if widths else 0.0


def _is_label(line: _Line, body: float, column: float) -> bool:
    """Whether the line is a label: the letters of a chart, a caption.

    A label has smaller letters than the body and stands alone: it is not a
    paragraph of the text. It is read as what it is, and it does not become a
    paragraph of its own — a paragraph of "120" is a piece that says nothing
    and can still be found by a search.
    """
    if not body or not column:
        return False
    if line.size >= body * SMALL:
        return False
    return _width_of(line) < column * SHORT


def _markdown(pages: list[_Page], body: float, gap: float, levels: dict[float, int]) -> str:
    """The markdown of the document: its titles and its paragraphs."""
    blocks: list[str] = []
    paragraph = ""
    previous: _Line | None = None
    title_size = 0.0
    after_title = False
    waiting: list[str] = []
    """The marks of the pictures that have no paragraph to ride with yet."""

    def close() -> None:
        nonlocal paragraph
        if paragraph:
            blocks.append(paragraph)
            paragraph = ""

    for page in pages:
        if not page.lines:
            continue
        left = _left_of(page.lines, body)
        column = _column_of(page.lines, body)
        first = True
        for line in page.lines:
            if line.mark:
                # A picture has no words: the reader says where it is, and the
                # mark rides with the words the picture belongs to.
                if line.words:
                    # The model that sees read the picture: what it said is a
                    # block of its own, and the words of it are found.
                    close()
                    blocks.append(f"{line.text}: {line.words}")
                    previous = None
                    continue
                if paragraph:
                    paragraph = _join(paragraph, line.text)
                else:
                    waiting.append(line.text)
                continue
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
            if not paragraph and waiting:
                paragraph = _join("", " ".join(waiting))
                waiting.clear()
            if _is_label(line, body, column):
                # The label of a chart, a caption, a footnote: it belongs to
                # the words around it.
                paragraph = _join(paragraph, line.text)
                previous = line
                first = False
                continue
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

    if waiting:
        if paragraph:
            paragraph = _join(paragraph, " ".join(waiting))
        elif blocks:
            blocks[-1] = _join(blocks[-1], " ".join(waiting))
        else:
            blocks.append(" ".join(waiting))
    close()
    return "\n\n".join(blocks)


def _notices_of(pages: list[_Page]) -> list[document.Notice]:
    """What was not read, and what was read by guessing.

    A scan page that the OCR program could not read has no words to give —
    the words are inside the picture — and a figure is not read by a reader
    of words. A scan that the program did read is named too: it was read,
    but the words of it come from a picture.

    Every one of them is named: the pages they stand on, the road they
    should have taken, and the reason when there is one.
    """
    found: dict[str, list[int]] = {}
    reasons: dict[str, str] = {}
    for page in pages:
        if page.kind == scan.TEXT:
            continue
        found.setdefault(page.kind, []).append(page.number)
        if page.reason and page.kind not in reasons:
            reasons[page.kind] = page.reason
    return [document.Notice(kind, pages, reasons.get(kind, "")) for kind, pages in found.items()]


def read(path: Path | str, model: Any = None) -> document.Document:
    """The words of a pdf, as markdown: its titles and its paragraphs.

    The reader of a pdf is not always installed: the extra
    `rag-agent-lite[pdf]` brings it, and the error says so. The scans of the
    document are read by the OCR program when it is there, and the figures of
    it are read by the model that sees when there is one; the notices of the
    document say what could not be read of it.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise PdfError(f"a pdf needs the extra: {EXTRA}") from error

    path = Path(path)
    try:
        reader = PdfReader(str(path))
        pages = [_lines_of(page, number, reader) for number, page in enumerate(reader.pages, start=1)]
    except Exception as error:
        raise PdfError(f"'{path.name}' is not a readable pdf: {error}") from error

    _scans_of(pages, path)
    usage = Usage()
    if model is not None:
        usage = _figures_of(pages, model)
    else:
        for page in pages:
            if page.kind == scan.PICTURE:
                """Nobody was asked: the page says who would read it."""
                page.reason = scan.NO_MODEL
    body = _body_size([page for page in pages if page.kind == scan.TEXT]) or _body_size(pages)
    _normalize(pages, body)
    text = _markdown(pages, body, _gap_of(pages, body), _levels(pages, body))
    return document.Document(text, _notices_of(pages), usage)
