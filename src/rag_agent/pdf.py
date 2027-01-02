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

A page may also be drawn and not typed: the bars of a chart and the letters
of a book are curves. A curve has no bytes of its own, so it cannot be
taken out of the page like a picture — but the page is drawn, and the model
that sees is asked what is in it. The drawing of a page is found in the
stream of the page: the points of the curves and the matrix they are drawn
under say where the drawing stands.

The tables of a page are tables too: the cells of a row stand apart, and
the cells of the next row stand in the same places. The reader says the
rows of a table as a grid of markdown, and the chunker keeps a table whole
— a table cut in half is a table that says nothing.

A pdf may carry files of its own: the attachments of the pdf are files in the
file of the pdf. A file that is a pdf is read by this reader, and its words
are the words of the document that carries it. A file that is not one is said
in the notices of the document: its words are out of reach, and the user has
to know that they are there.

A pdf carries words of its own that are not on its pages: the notes that
people write on a page, and the values that stand in the fields of a form.
They are read too, and they are said apart from the words of the pages.

Not every word of a page is a word. A font of characters (a Type0 font) says
which of its characters is drawn, and nothing more: when it does not say what
those characters are, the codes are not letters, and the reader leaves them
out and says that they are missing. Wrong words are worse than missing ones.
"""

from __future__ import annotations

import math
import re
import tempfile
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, cast

from rag_agent import check, config, crop, document, ocr, reread, scan, stream, table, vision
from rag_agent.protocols import Usage

DEPTH = 1
"""How deep the files of a pdf are read: a file that carries a file that
carries a file is too much for one reader."""

SCANS = 4
"""How many pages are read by the OCR program at the same time.

The program of the machine is the wall: a page of a book of pictures takes
a second and a half to be recognized, and the pages of a book do not wait
for each other. Four at a time is what the machine of the user can hold:
the program is a program of its own, and it is told one page at a time.
"""

_CURVES = frozenset({b"m", b"l", b"c", b"v", b"y", b"re"})
"""The operators that draw a curve: the move, the line, the curve and the
rectangle. The letters of a book that is drawn and not typed are made of
them."""

_WORDS = frozenset(
    {
        b"BT",
        b"ET",
        b"q",
        b"Q",
        b"cm",
        b"Tz",
        b"Tc",
        b"Tw",
        b"TL",
        b"Tf",
        b"Td",
        b"TD",
        b"Tm",
        b"T*",
        b"Tj",
        b"TJ",
        b"'",
        b'"',
        b"Do",
    }
)
"""The operators that make the words of a page: the text of pypdf, and the
things that are drawn.

They are the operators the reader of the words knows, and the ones that
place the things that are drawn. The rest of a stream is the numbers of the
lines that draw the letters of a book, and nobody reads those numbers.
"""

TITLE = 1.15
"""How much bigger the letters of a title must be to be a title."""
GAP = 1.4
"""How much bigger the space above a line must be to end a paragraph."""

INDENT = 0.5
"""How much of a letter's size an indent must be to be an indent."""

SMALL = 0.9
"""How much smaller than the body the letters of a label must be to be a label."""

WHOLE = 0.95
"""How much of a page a drawing must cover to be the page itself.

The background of a page and the clip of a picture are drawn over the whole
page: they are not drawings, and a page of them is a page of words.
"""

COLUMN = 0.06
"""How wide the river between two columns must be, as a part of the page."""

CLOSE = 12.0
"""How near two places of words must be to be one place."""

GUTTER = 2.0
"""How wide the space between two cells of a table must be, as a part of the
em of the page: the space between two words of a page is narrower than that.

The house measured it: in the books of Chinese prose the widest space
between two words is under three ems, and the space between two cells of a
table is many ems wide. The reader asks for a wide space, and the words
that stand in the same places in the next line are the cells of a table.
"""

CELLS = 2
"""How many cells a row of a table must have to be a row of a table."""

SEAM = 1.5
"""How near a seam of a table stands to the space of a row, as a part of the
em of the page.

A seam is where the cells of two columns stand apart. The seam of a table is
found where the space is the same again and again: the columns of a table
stand in the same places in every row, and the space between them is the
same space.
"""

LETTER = 1.0
"""How wide the space of a seam must be, as a part of the em of the page.

The space between two words is narrower than a letter: the words of a label
are drawn one by one, and the white between them is a small white. The space
between two cells of a table is a letter wide or more.
"""

ROUNDS = 3
"""How many times the reader reads the rows of a table to know its columns.

A column of numbers is wider in one row than in the next one: the reader
reads the table again, and the column grows to the width it needs.
"""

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

SIZE = vision.SIZE
"""How many dots the long side of a picture may have when it is sent.

The rule is the rule of the model that sees, and it lives with the model.
"""

TINY = vision.TINY
"""How many dots a picture must have on a side to be worth a call."""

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
    """The size of the letters as they stand on the page: a form that is
    shrunk shrinks its letters too, and what the reader compares is what
    stands on the page, not what the font of the form says."""
    text: str
    width: float = 0.0
    """How wide the words stand: the font of the page says how wide a letter
    is, and the reader asks the font."""
    sideways: bool = False
    """Whether the words stand sideways: a stamp of the margin of the page
    stands sideways, and the words of a page do not."""


@dataclass
class _Words:
    """The words of a page: the pieces of them, and the words of the forms.

    A form is a page of its own inside the page, and the reader has to know
    how many words stand inside it: the curves of a form are the drawing of
    the page, unless the words of the page stand inside that form — the
    letters of a book that is drawn and not typed are curves too.
    """

    found: list[_Fragment] = field(default_factory=list)
    """The pieces of text of the page, with the place each one stands in."""

    forms: dict[int, int] = field(default_factory=dict)
    """The characters of the words that stand inside a form, by the name of the
    form. A number that names an object is only good while the object lives."""

    total: int = 0
    """The characters of the words of the page."""


@dataclass
class _Cell:
    """A cell of a row of a table: where it stands, and what it says."""

    x0: float
    x1: float
    text: str


@dataclass
class _Table:
    """A table of a page: its rows, and the words of every cell."""

    y: float
    x: float
    size: float
    rows: list[list[str]]


@dataclass
class _Figure:
    """A picture of a page: where it stands, and the object of it."""

    x0: float
    y0: float
    x1: float
    y1: float
    reference: Any = None
    """The object of the picture in the file: the way to its bytes."""
    drawing: bool = False
    """Whether the thing is a drawing and not a picture: it has no bytes of
    its own, and the page is drawn to show it."""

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
    column: int = 0
    """The column of the page the line stands in: a page of two columns has
    two rivers of words, and they are read one after the other."""
    rows: list[list[str]] = field(default_factory=list)
    """The words of a table of the page: a line that is a table says the rows
    of it, and the reader puts them in a grid."""
    inside: bool = False
    """Whether the words of the line stand inside a drawing: they are the
    words of the drawing, and they do not say how big the body of the page
    is."""
    sideways: bool = False
    """Whether the words of the line stand sideways: a stamp of the margin of
    a page stands sideways, and it is not a word of the page."""
    block: int = 0
    """The block of the layout the line stands in: the OCR program says where
    one block ends and the next begins, and a block is a paragraph of a
    scan. It is zero when nobody said."""
    guesses: list[ocr.Guess] = field(default_factory=list)
    """The words of the line the OCR program was not sure of.

    They are words of the document, and they say that they are guesses
    (§7.3): the region of them may be cut out of the page and read again."""

    width: float = 0.0
    """How wide the words of the line are, in points."""

    top: float = 0.0
    """The place of the line from the top of the page, in points."""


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
    drawing: _Figure | None = None
    """The drawing of the page, when it has one: the curves of it, and the
    place they stand in."""


def _is_cjk(character: str) -> bool:
    """Whether the character is one of the CJK blocks."""
    code = ord(character)
    return any(low <= code <= high for low, high in CJK)


def _says(text: str) -> bool:
    """Whether a piece of text says something.

    A cell of a table has words in it. A piece that says nothing is the
    white between two words, and the white is not a cell.
    """
    return any(character.isalnum() for character in text)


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


@dataclass
class _Font:
    """A font of the document: how wide its letters are, and what it can say."""

    resource: Any
    """The font itself: pypdf reads the book of its letters."""

    widths: dict[str, float] = field(default_factory=dict)
    """How wide every letter of the font is, in thousandths of its size.

    The book is empty when the font cannot be read: an empty field is not a
    value, and the reader then falls back on the guess of the em.
    """

    known: set[str] | None = None
    """The letters the font can say, when it does not say them all.

    A simple font says every letter of its encoding. A font of characters
    (a Type0 font) says only the letters its map knows: the codes the map
    does not know are not letters, and the words that stand on them are not
    words of the document.
    """


@dataclass
class _Lent:
    """A font of the document, lent to pypdf: the font, and the face of it."""

    resource: Any
    """The font itself: it is kept so that its name stays good while it lives."""

    face: Any
    """The face pypdf made of the font: how wide its letters are, and what
    its codes say."""


@dataclass
class _Fonts:
    """The fonts of a document: how wide their letters are, and what they can say."""

    faces: dict[int, _Font] = field(default_factory=dict)
    """The fonts that have been met, by their name while the object lives.

    A number that names an object is only good while the object lives.
    """

    lent: dict[int, _Lent] = field(default_factory=dict)
    """The faces of the fonts lent to pypdf, by the name of the font while
    the object lives.

    The font itself is kept in the lent one, so that the number stays good
    while the object lives.
    """

    unreadable: int = 0
    """The pieces of text whose font did not say what its codes mean."""


@contextmanager
def _lent_to_pypdf(fonts: _Fonts) -> Iterator[None]:
    """The fonts of the document, lent to pypdf while it reads the pages.

    pypdf reads the fonts of a page again for every page: a book of four
    fonts has its four fonts read four hundred times, and that is a third
    of the reading of the book. The reader keeps the face of a font and
    lends it to pypdf, so that the fonts of a document are read once.

    The face of a font is a book of its letters: how wide each letter is,
    and what its codes say. The same book for the same font — the pages of a
    document do not change the letters of a font.

    The patch is put back where it was: the reader is a library, and a
    library does not leave a mark on the house of another.
    """
    try:
        from pypdf.generic._font import Font
    except ImportError:
        yield
        return
    original = Font.__dict__["from_font_resource"]

    def cached(cls: Any, font_resource: Any) -> Any:
        key = id(font_resource)
        lent = fonts.lent.get(key)
        if lent is not None:
            return lent.face
        face = original.__func__(cls, font_resource)
        fonts.lent[key] = _Lent(font_resource, face)
        return face

    house: Any = Font
    """The class of the fonts, held as any: the reader patches it and puts it
    back, and the type of the house is not the reader's business."""

    house.from_font_resource = classmethod(cached)
    try:
        yield
    finally:
        house.from_font_resource = original


def _font_of(font: Any) -> _Font:
    """The font of the document: how wide its letters are, and what it can say.

    The widths of a font are pypdf's book of it: it knows how wide each of
    its letters is, and the reader asks it once and keeps the answer.
    """
    try:
        from pypdf.generic._font import Font
    except ImportError:
        return _Font(font)
    try:
        face = Font.from_font_resource(font)
    except Exception:
        return _Font(font)
    widths: dict[str, float] = {}
    for code, width in face.character_widths.items():
        character = face.character_map.get(code)
        if isinstance(character, str) and len(character) == 1:
            widths[character] = float(width)
    known: set[str] | None = None
    if not isinstance(face.encoding, dict):
        """A font of characters: only its map says what its codes mean."""
        known = set()
        for character in face.character_map.values():
            if isinstance(character, str):
                known.update(character)
    return _Font(font, widths, known)


def _advance_of(text: str, widths: dict[str, float], size: float, scale: float) -> float:
    """How wide a piece of text stands on the page.

    The font says how wide a letter is, and the matrix of the page says how
    much the letters are stretched. A font that says nothing leaves the
    reader with the guess it has always used: a letter of the CJK is as wide
    as it is tall, and a letter of the alphabet is about half as wide.
    """
    if widths:
        total = sum(widths.get(character, 500.0) for character in text)
    else:
        total = sum(1000.0 if _is_cjk(character) else 500.0 for character in text)
    return total / 1000.0 * size * scale


def _fragments(page: Any, fonts: _Fonts, stream: _Stream | None) -> tuple[_Words, str]:
    """The pieces of text of a page, with the place each one stands in.

    The text of pypdf comes with them: pypdf has read the page already, and
    the text it assembled is the text of the page — the page is not read a
    second time to get it.

    The stream is the one the reader of the drawings parsed: the page reads
    it, and the stream of a page is big — a hundred and twenty-eight
    megabytes for a hundred and ninety-four pages — and reading it twice is
    reading the book twice.

    The place is the text matrix times the matrix of the page: the text
    matrix alone is not the page. And a form has a matrix of its own: the
    words of a form stand where the form puts them, and not where the words
    of the form's own space stand. The matrix of the page at the place the
    form is drawn, and the matrix of the form, are the two that are missing.

    Every piece is also measured: the reader has to know where a piece ends
    to know where the next one begins — that is how a cell of a table is
    told from a word of a line. The measures of a font are kept by the
    reader: a document has few fonts, and the reader does not read them
    twice.

    The size of a piece is the size its letters stand at on the page: the
    font of a form may be a big one, and the form may be shrunk into its
    place, and what the reader compares — a title against the body, a label
    against the body — is what stands on the page.

    A piece whose font does not say what its codes mean is not a piece of
    words: it is left out, and the reader counts it, so that the document
    can say that those words are missing.

    The reader also counts the words that stand inside a form: a form that
    holds the words of the page is not a drawing, and the reader has to know
    it.
    """
    words = _Words()
    stack: list[tuple[Any, list[float], Any]] = []
    """The forms the page is inside: the form itself, the matrix its words are
    placed by, and the resources it draws with."""

    def before(operator: Any, operands: Any, cm: Any, tm: Any) -> None:
        """The place of a form: the matrix of the page where it is drawn."""
        if not _is_do(operator):
            return
        resources = stack[-1][2] if stack else _resources_of(page)
        xobjects = resources.get("/XObject", {}) if resources else {}
        reference = (xobjects or {}).get(operands[0]) if operands else None
        form = None
        if reference is not None:
            thing = reference.get_object()
            if thing.get("/Subtype") == "/Form":
                form = thing
        if form is None:
            """A picture is drawn and not written in: there are no words in it."""
            stack.append((None, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], resources))
            return
        """The words of the form stand where the form puts them: the matrix of
        the form, and then the matrix of the page at the place it is drawn."""
        matrix = _multiply(_matrix_of(form), [float(value) for value in cm])
        stack.append((form, matrix, form.get("/Resources") or {}))

    def after(operator: Any, operands: Any, cm: Any, tm: Any) -> None:
        """The form is drawn: the page is out of it."""
        if _is_do(operator) and stack:
            stack.pop()

    def visitor(text: str, cm: Any, tm: Any, font: Any, size: Any) -> None:
        """The place of every piece of text of the page."""
        if not text.strip():
            return
        key = id(font)
        if key not in fonts.faces:
            # The font is kept with its measures: a number that names an
            # object is only good while the object lives.
            fonts.faces[key] = _font_of(font)
        face = fonts.faces[key]
        if face.known is not None and not set(text) - set(" \n\t\r") <= face.known:
            """The font does not say what these codes mean: they are not words."""
            fonts.unreadable += 1
            return
        place = _multiply([float(value) for value in tm], [float(value) for value in cm])
        for _form, matrix, _resources in reversed(stack):
            """The words of a form stand in the page the form is drawn in."""
            place = _multiply(place, matrix)
        wide = math.hypot(place[0], place[1])
        tall = math.hypot(place[2], place[3])
        """How wide and how tall the letters stand: a line that is justified
        is stretched sideways, and the stretch is the width of the letters;
        the height of the letters is their size."""
        sideways = wide > 0 and abs(place[1]) > 0.2 * wide
        """The words stand sideways: the page turns them, and a stamp of the
        margin of a page is turned."""
        words.total += len(text)
        for form, _matrix, _resources in stack:
            if form is not None:
                words.forms[id(form)] = words.forms.get(id(form), 0) + len(text)
        words.found.append(
            _Fragment(
                place[4],
                place[5],
                float(size) * tall,
                text,
                _advance_of(text, face.widths, float(size), wide),
                sideways,
            )
        )

    theirs = ""
    given = page.get("/Contents")
    key = _contents_key()
    if stream is not None:
        """The page reads the stream that was parsed: one parse for the words
        and the drawings. The page is given back what it had afterwards."""
        page[key] = stream.stream
    try:
        theirs = page.extract_text(
            visitor_text=visitor,
            visitor_operand_before=before,
            visitor_operand_after=after,
        )
    finally:
        if stream is not None:
            page[key] = given
    return words, theirs or ""


def _contents_key() -> Any:
    """The key of the stream of a page: the page is given the stream that was
    parsed, so that the reader of the words and the reader of the drawings
    share one parse."""
    from pypdf.generic import NameObject

    return NameObject("/Contents")


def _is_do(operator: Any) -> bool:
    """Whether an operator draws something: the `Do` of the reader of pypdf.

    The operator comes as bytes, and the hook of pypdf is called for every
    operation of a page — four million times for a book of curves — so the
    name is not decoded to be looked at.
    """
    if type(operator) is bytes:
        return operator == b"Do"
    return str(operator) == "Do"


def _resources_of(page: Any) -> Any:
    """The resources of a page: a page may inherit them from its parent."""
    resources = page.get("/Resources")
    parent = getattr(page, "parent", None)
    while resources is None and parent is not None:
        resources = parent.get("/Resources")
        parent = getattr(parent, "parent", None)
    return resources


_Operations = Sequence[tuple[list[Any], Any]]
"""The operations of a stream: the operands of one, and its operator."""


@dataclass
class _Stream:
    """The stream of a page: the bytes of it, and the operations of it.

    The tokenizer of the agent reads the stream when it knows it, and the
    reader of pypdf reads it when the tokenizer does not: the words of the
    page are the same either way.

    The operations that are kept are the ones the words need. The curves are
    wanted only when the page is not a page of words, so they are read when
    they are asked for — and they are most of the stream.
    """

    stream: Any
    """The stream of pypdf: the page is lent this one, and pypdf reads it."""

    data: bytes | None = None
    """The bytes of the stream, when our tokenizer read it."""

    words: list[tuple[list[Any], bytes]] | None = None
    """The operations that make the words of the page, when our tokenizer read them."""

    def operations(self) -> _Operations:
        """The operations of the stream: ours, or the ones of pypdf."""
        if self.words is not None:
            return self.words
        return cast(_Operations, self.stream.operations)

    def curves(self) -> _Operations:
        """The operations of the stream with the curves in them.

        The curves are read again for the page that is not a page of words:
        they are most of the stream, and the money of a call is not spent on
        the curves of a page of words.
        """
        if self.words is None or self.data is None:
            return cast(_Operations, self.stream.operations)
        found = stream.operations_of(self.data, _WORDS | _CURVES)
        return self.words if found is None else found


def _stream_of(page: Any, reader: Any) -> _Stream | None:
    """The stream of a page, parsed once.

    The stream of a page is big: the letters of a book that is drawn and not
    typed are curves, and a hundred and twenty-eight megabytes of it for a
    hundred and ninety-four pages. The reader of the words parses it and the
    reader of the drawings parses it again — parsing it twice is reading the
    book twice.

    The tokenizer of the agent reads the stream when it knows it: the
    operations are ours, and the page is lent them, so that the reader of the
    words and the reader of the drawings share one parse. A stream that the
    tokenizer does not know is read by pypdf, as it was read before.
    """
    try:
        from pypdf.generic import ContentStream
    except ImportError:
        return None
    try:
        contents = page["/Contents"].get_object() if "/Contents" in page else None
        if contents is None:
            return None
        parsed = ContentStream(contents, reader, "bytes")
    except Exception:  # noqa: BLE001 - a page without a stream has no drawings
        return None
    data = parsed.get_data()
    found = stream.operations_of(data, _WORDS)
    if found is None:
        """The tokenizer does not know this stream: pypdf reads it."""
        return _Stream(parsed)
    parsed.operations = found
    return _Stream(parsed, data, found)


def _walk_of(
    operations: _Operations, matrix: list[float], curves: bool
) -> tuple[list[tuple[Any, list[float]]], list[tuple[float, float]]]:
    """One walk over a stream: the things that are drawn in it.

    The `Do` operations are the pictures and the forms of a page: there are
    few of them, and every page has them.

    The curves are the lines and the curves that are drawn: a page of words
    has a great many of them — the letters of a book that is drawn and not
    typed are curves — and they are wanted only when the page is not a page
    of words. The money of a call is not spent on the curves of a page of
    words.

    The matrix is the matrix of the page at that moment: a thing may be drawn
    under a matrix of its own, and the place of it on the page is what the
    matrix says. `q` saves the matrix and `Q` brings it back.

    The walk does not keep every operation: a book of curves has four
    million of them, and a list of four million triples is a list of four
    million objects that the machine has to carry and to look after.
    """
    current = list(matrix)
    stack: list[list[float]] = []
    dos: list[tuple[Any, list[float]]] = []
    points: list[tuple[float, float]] = []
    for operands, operator in operations:
        if type(operator) is not bytes:
            operator = operator.encode("latin-1") if isinstance(operator, str) else b""
        if operator == b"Do":
            dos.append((operands, current))
        elif operator == b"q":
            stack.append(current)
        elif operator == b"Q":
            if stack:
                current = stack.pop()
        elif operator == b"cm" and len(operands) == 6:
            current = _multiply([float(value) for value in operands], current)
        elif curves and operator in _CURVES:
            points.extend(_points_of_one(operands, operator, current))
    return dos, points


def _pictures(page: Any, dos: list[tuple[Any, list[float]]], reader: Any) -> list[_Figure]:
    """The pictures of a page: where each one stands on the page.

    A picture is a thing of the page, and a reader that says nothing about it
    makes the text around it look as if the picture had never been there. The
    place of a picture is in the content stream: the matrix that stands where
    the picture is put, times the unit square of the picture.

    Only the pictures that are pictures (an image of the resources) are found.
    The lines and the curves of a drawing are not: they are the drawing of
    the page, and they are found on their own.

    The object of the picture goes with it: the bytes of the picture are in
    it, and the model that sees wants the picture and not the place of it.

    A form is a page of its own inside the page: the picture of a form is a
    picture of the page, and the place of it is the place of the form times
    the matrix of the form.
    """
    resources = _resources_of(page)
    xobjects = resources.get("/XObject", {}) if resources else {}
    found: list[_Figure] = []
    for operands, matrix in dos:
        if not operands:
            continue
        reference = (xobjects or {}).get(operands[0])
        if reference is None:
            continue
        thing = reference.get_object()
        subtype = thing.get("/Subtype")
        if subtype == "/Image":
            x, y = matrix[4], matrix[5]
            width, height = abs(matrix[0]), abs(matrix[3])
            found.append(_Figure(x, y, x + width, y + height, reference))
        elif subtype == "/Form":
            """A form is a page of its own: what is drawn in it is on the page."""
            found.extend(_pictures_of_form(thing, matrix, reader))
    return found


def _matrix_of(form: Any) -> list[float]:
    """The matrix of a form: the place of the form in the page that draws it.

    A form without a matrix of its own stands where it is drawn.
    """
    try:
        own = [float(value) for value in form.get("/Matrix", [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])]
    except Exception:  # noqa: BLE001 - a form without a matrix stands where it is
        own = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    if len(own) != 6:
        own = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    return own


def _pictures_of_form(form: Any, matrix: list[float], reader: Any) -> list[_Figure]:
    """The pictures of a form: the page that is drawn inside the page.

    The form has a matrix of its own (the place of the form on the page) and
    resources of its own (the picture it draws), so the walk goes on inside
    it with the matrix of the form.
    """
    inside = _multiply(_matrix_of(form), matrix)
    stream = _stream_of_form(form, reader)
    if stream is None:
        return []
    dos, _points = _walk_of(stream.operations, inside, False)
    resources = form.get("/Resources") or {}
    xobjects = resources.get("/XObject", {}) if resources else {}
    found: list[_Figure] = []
    for operands, place in dos:
        if not operands:
            continue
        reference = (xobjects or {}).get(operands[0])
        if reference is None:
            continue
        thing = reference.get_object()
        if thing.get("/Subtype") == "/Image":
            x, y = place[4], place[5]
            width, height = abs(place[0]), abs(place[3])
            found.append(_Figure(x, y, x + width, y + height, reference))
        elif thing.get("/Subtype") == "/Form":
            """A form inside a form: the walk goes on."""
            found.extend(_pictures_of_form(thing, place, reader))
    return found


def _stream_of_form(form: Any, reader: Any) -> Any:
    """The stream of a form, parsed once."""
    try:
        from pypdf.generic import ContentStream
    except ImportError:
        return None
    try:
        return ContentStream(form.get_object(), reader, "bytes")
    except Exception:  # noqa: BLE001 - a form without a stream draws nothing
        return None


def _place(pair: Any, matrix: list[float]) -> tuple[float, float]:
    """Where a point of a curve stands on the page: the point times the matrix.

    The matrix is the one of the page: a curve may be drawn under a matrix
    of its own, and the place of it on the page is what the matrix says.
    """
    x, y = float(pair[0]), float(pair[1])
    return (matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5])


def _drawings_of(page: Any, points: list[tuple[float, float]]) -> list[_Figure]:
    """The drawing of a page: the curves that are drawn on it, and where.

    A page of a pdf may be drawn and not typed: the bars of a chart and the
    letters of a book are curves. A reader of words finds nothing there, and
    a reader of pictures finds nothing either — a curve is not a picture, it
    has no bytes of its own.

    The stream of the page says where every curve stands: the points of it,
    and the matrix they are drawn under. The drawing of the page is one box:
    the bars of a chart are many boxes, and the chart is one thing.

    A box that covers the whole page is a background or a clip, and not a
    drawing: the page behind the words is not a picture of them.
    """
    if not points:
        return []
    figure = _drawing_of(points, page)
    return [figure] if figure is not None else []


def _drawings_of_forms(page: Any, dos: list[tuple[Any, list[float]]], reader: Any) -> list[tuple[_Figure, int]]:
    """The drawings of the forms of a page: a form is a page of its own.

    The curves that are drawn in a form are drawn on the page: the bars of a
    chart that a program put into a form are the bars of the chart of the
    page, and the reader has to say that they are there.

    The name of the form goes with the drawing: the reader has to know how
    many words stand inside the form, to know whether the curves are the
    words of the page or the drawing of it.
    """
    resources = _resources_of(page)
    xobjects = resources.get("/XObject", {}) if resources else {}
    found: list[tuple[_Figure, int]] = []
    for operands, matrix in dos:
        if not operands:
            continue
        reference = (xobjects or {}).get(operands[0])
        if reference is None:
            continue
        thing = reference.get_object()
        if thing.get("/Subtype") != "/Form":
            continue
        points = _points_of_form(thing, matrix, reader)
        if not points:
            continue
        figure = _drawing_of(points, page)
        if figure is not None:
            found.append((figure, id(thing)))
    return found


def _points_of_form(form: Any, matrix: list[float], reader: Any) -> list[tuple[float, float]]:
    """The points of the curves of a form: its own curves, and the curves of
    the forms that are drawn inside it."""
    inside = _multiply(_matrix_of(form), matrix)
    stream = _stream_of_form(form, reader)
    if stream is None:
        return []
    _dos, points = _walk_of(stream.operations, inside, True)
    resources = form.get("/Resources") or {}
    xobjects = resources.get("/XObject", {}) if resources else {}
    for operands, place in _dos:
        if not operands:
            continue
        reference = (xobjects or {}).get(operands[0])
        if reference is None:
            continue
        thing = reference.get_object()
        if thing.get("/Subtype") != "/Form":
            continue
        """A form inside a form: the walk goes on."""
        points.extend(_points_of_form(thing, place, reader))
    return points


def _points_of_page(stream: _Stream | None) -> list[tuple[float, float]]:
    """The points of the curves of a page: where they stand on the page.

    The stream is walked a second time for this: the curves of a page are
    wanted only when the page is not a page of words, and the walk that found
    the pictures did not look for them.
    """
    if stream is None:
        return []
    _dos, points = _walk_of(stream.curves(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], True)
    return points


def _points_of_one(operands: Any, operator: bytes, matrix: list[float]) -> list[tuple[float, float]]:
    """The points of one curve of a stream: where they stand on the page."""
    if operator == b"m" or operator == b"l":
        if len(operands) >= 2:
            return [_place(operands[:2], matrix)]
    elif operator == b"c":
        if len(operands) >= 6:
            return [
                _place(operands[0:2], matrix),
                _place(operands[2:4], matrix),
                _place(operands[4:6], matrix),
            ]
    elif operator == b"v" or operator == b"y":
        if len(operands) >= 4:
            return [_place(operands[0:2], matrix), _place(operands[2:4], matrix)]
    elif operator == b"re" and len(operands) == 4:
        x, y, width, height = (float(one) for one in operands)
        return [_place(corner, matrix) for corner in ((x, y), (x + width, y), (x, y + height), (x + width, y + height))]
    return []


def _drawing_of(points: list[tuple[float, float]], page: Any) -> _Figure | None:
    """The drawing of a set of curves: the box they stand in.

    The part of the box that is off the page is not on the page: a chart that
    the edge of the page cuts off is as big as the page says it is.

    A box that covers the whole page is a background or a clip, and not a
    drawing: the page behind the words is not a picture of them.
    """
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    figure = _clipped(_Figure(min(xs), min(ys), max(xs), max(ys), drawing=True), page)
    area = _area_of(page)
    if area and figure.area() >= area * WHOLE:
        """The box of the whole page is the page behind the words, and not a drawing."""
        return None
    return figure


def _clipped(figure: _Figure, page: Any) -> _Figure:
    """The figure as it stands on the page: what is off the page is not on it."""
    try:
        box = page.mediabox
        left, bottom = float(box.left), float(box.bottom)
        right, top = float(box.right), float(box.top)
    except Exception:  # noqa: BLE001 - a page without a box holds everything
        return figure
    return _Figure(
        max(figure.x0, left),
        max(figure.y0, bottom),
        min(figure.x1, right),
        min(figure.y1, top),
        reference=figure.reference,
        drawing=figure.drawing,
    )


def _area_of(page: Any) -> float:
    """How big the page is: the area the pictures of it are measured against."""
    try:
        box = page.mediabox
        return max(0.0, float(box.width)) * max(0.0, float(box.height))
    except Exception:
        return 0.0


def _covered_of(figures: list[_Figure], area: float) -> float:
    """How much of the page the figures cover: a part of the page, from 0 to 1."""
    if not area:
        return 0.0
    covered = 0.0
    for figure in figures:
        covered += figure.area()
    return min(1.0, covered / area)


def _page_width_of(page: Any) -> float:
    """How wide the page is: the words of it are measured against it."""
    try:
        return max(0.0, float(page.mediabox.width))
    except Exception:
        return 0.0


def _clusters_of(edges: list[float]) -> list[list[float]]:
    """The places where the words of a page stand, in the groups they form.

    The words of a column stand at one margin, and the words of a table
    stand at the margins of its cells: the places where the words stand tell
    the column from the table.
    """
    clusters: list[list[float]] = [[edges[0]]]
    for edge in edges[1:]:
        if edge - clusters[-1][-1] <= CLOSE:
            clusters[-1].append(edge)
        else:
            clusters.append([edge])
    return clusters


def _columns_of(found: list[_Fragment], width: float) -> list[list[_Fragment]]:
    """The fragments of a page, in the columns they stand in.

    A page of two columns is two rivers of words: the words of the left
    column and the words of the right one. Read as one line, the two of them
    are one long line of words that nobody reads that way.

    The river is found by the places where the words stand: two places, far
    enough from each other, and the words of both of them standing on the
    same lines. A table has words in more places than two, and the words of
    a table are read row by row.
    """
    if len(found) < 4 or not width:
        """Too few words to be two columns."""
        return [found]
    edges = sorted({round(fragment.x, 1) for fragment in found})
    if len(edges) < 2:
        return [found]
    clusters = _clusters_of(edges)
    if len(clusters) != 2:
        """The words stand in more than two places: it is a table, or a page
        with something in the middle of it."""
        return [found]
    if clusters[1][0] - clusters[0][-1] < COLUMN * width:
        """The space is not wide enough to be a river."""
        return [found]
    edge = clusters[1][0]
    left = [fragment for fragment in found if fragment.x < edge]
    right = [fragment for fragment in found if fragment.x >= edge]
    if len(left) < 2 or len(right) < 2:
        """One side has almost no words: that is not a column."""
        return [found]
    of_left = {round(fragment.y) for fragment in left}
    of_right = {round(fragment.y) for fragment in right}
    if len(of_left) < 2 or len(of_right) < 2:
        """One side stands on one line: that is an indented block."""
        return [found]
    together = sum(1 for fragment in left if any(abs(fragment.y - other.y) <= 2 for other in right))
    if together < len(of_left) * 0.5:
        """The two sides do not stand on the same lines: they are not two columns."""
        return [found]
    return [left, right]


def _rows_of(found: list[_Fragment]) -> list[list[_Fragment]]:
    """The fragments of a group, in the rows they stand in: the top row first."""
    heights: dict[float, list[_Fragment]] = {}
    for fragment in found:
        heights.setdefault(round(fragment.y, 1), []).append(fragment)
    return [sorted(heights[height], key=lambda fragment: fragment.x) for height in sorted(heights, reverse=True)]


def _seams_of(rows: list[list[_Fragment]]) -> list[tuple[float, float]]:
    """The places where the cells of a table stand apart, row after row.

    The space between two cells of a table may be small: a table of numbers
    has narrow columns, and the space between the number of one column and
    the number of the next is narrower than two ems. One small space is
    not a column — but the same small space comes again in the next row, and
    a space that comes again and again is a column of the table.

    Only the small spaces are seams: the wide ones are already known to be
    spaces between two cells. A seam is between two cells, and a cell has
    words in it: the small space of the words of a label is not a seam. A
    seam is given as the ground it stands on: the middle of the spaces that
    came together, from the first to the last.
    """
    middles: list[float] = []
    for row in rows:
        end: float | None = None
        before = ""
        for piece in row:
            if (
                end is not None
                and piece.x > end
                and LETTER * piece.size <= piece.x - end < GUTTER * piece.size
                and _says(before)
                and _says(piece.text)
            ):
                middles.append((end + piece.x) / 2)
            end = max(end or piece.x, piece.x + piece.width)
            before = piece.text
    if len(middles) < 2:
        return []
    em = max(piece.size for row in rows for piece in row)
    """The em of the table: the height of the letters of it. The space
    between two cells is measured in the letters of the table, and not in
    the letters of the page: a table of small letters has small cells."""
    seams: list[list[float]] = []
    for middle in sorted(middles):
        if seams and middle - seams[-1][0] <= SEAM * em:
            seams[-1][1] = middle
            seams[-1][2] += 1
        else:
            seams.append([middle, middle, 1])
    """A seam stands in more than half of the rows of the table: a space that
    comes again in one row out of two is the indent of a caption, not the
    column of a table."""
    enough = len(rows) // 2 + 1
    return [(seam[0], seam[1]) for seam in seams if seam[2] >= enough]


def _cells_of(row: list[_Fragment], seams: list[tuple[float, float]] | None = None) -> list[_Cell]:
    """The cells of a row: the words of a cell stand together.

    A cell of a table and the cell next to it are apart by a space wider
    than the space between two words. The reader knows where a piece of text
    ends because the font says how wide a letter is, and a piece that ends
    and a piece that begins with a wide space between them are two cells.

    A space that is not wide is a space between two words — unless the table
    says otherwise: a seam of the table is a space between two cells, and
    the reader takes it for one.
    """
    cells: list[_Cell] = []
    if not row:
        """A row of nothing is a row of nothing: it has no cell."""
        return cells
    start = row[0]
    end = start.x + start.width
    text = start.text.strip()
    for piece in row[1:]:
        if _apart_of(end, piece, seams):
            cells.append(_Cell(start.x, end, text))
            start = piece
            text = piece.text.strip()
        else:
            text = _join(text, piece.text.strip())
        end = max(end, piece.x + piece.width)
    cells.append(_Cell(start.x, end, text))
    return cells


def _apart_of(end: float, piece: _Fragment, seams: list[tuple[float, float]] | None) -> bool:
    """Whether two pieces of a row stand apart: they are two cells.

    A wide space is a space between two cells. A narrow space is a space
    between two words, unless the table has a seam there: the cells of two
    columns stand apart at the same place in every row, and a space that
    stands at a seam of the table is a space between two cells.
    """
    if piece.x - end >= GUTTER * piece.size:
        return True
    if not seams:
        return False
    middle = (end + piece.x) / 2
    return any(low - SEAM * piece.size <= middle <= high + SEAM * piece.size for low, high in seams)


def _fits(cell: _Cell, columns: list[_Cell], index: int) -> bool:
    """Whether a cell stands in the column of a table.

    A cell stands on its column: the head of a column may stand in the
    middle of it, and the numbers of a column may stand against its right
    end. What does not belong is a piece of a line of words — it is wider
    than the column, and it is not a cell at all.

    The place of a cell is the white ground between the columns around it.
    A cell that fills that ground is not a cell: it is a box of a drawing,
    and the words in it are the words of a picture.
    """
    band = columns[index]
    if band.x0 - CLOSE <= cell.x0 <= band.x1 + CLOSE:
        return True
    if cell.x1 - cell.x0 > 2 * (band.x1 - band.x0) + CLOSE:
        return False
    before = columns[index - 1].x1 if index else band.x0
    after = columns[index + 1].x0 if index + 1 < len(columns) else band.x1
    middle = (cell.x0 + cell.x1) / 2
    if not before - CLOSE <= middle <= after + CLOSE:
        return False
    return cell.x1 - cell.x0 <= after - before


def _place_of(cells: list[_Cell], columns: list[_Cell]) -> list[int] | None:
    """The column of every cell of a row.

    Nothing when the row does not stand in the columns: such a row is not a
    row of that table, and the table does not take it.
    """
    places: list[int] = []
    index = 0
    for cell in cells:
        while index < len(columns) and not _fits(cell, columns, index):
            index += 1
        if index >= len(columns):
            return None
        places.append(index)
        index += 1
    return places


def _cells_by_bands(row: list[_Fragment], bands: list[_Cell]) -> list[_Cell]:
    """The cells of a row that the spaces alone did not split.

    A row whose cells do not fit the shape of the table is a row whose cells
    ran into each other: a citation in a cell is wider than the cell, and
    the space that is left between the citation and the number next to it is
    too small to be a space. The columns of the table are known from the
    rows around it, and they say where the cells are.
    """
    cells: list[_Cell] = []
    for piece in row:
        middle = piece.x + piece.width / 2
        place: int | None = None
        for number, band in enumerate(bands):
            if band.x0 - CLOSE <= middle <= band.x1 + CLOSE:
                place = number
                break
        if place is None:
            """A piece that no column holds belongs to the column it began
            in: a citation that runs into the next column is still in the
            column it began in."""
            place = 0
            for number, band in enumerate(bands):
                if band.x0 <= piece.x:
                    place = number
        while len(cells) <= place:
            cells.append(_Cell(piece.x, piece.x, ""))
        cell = cells[place]
        cells[place] = _Cell(
            min(cell.x0, piece.x),
            max(cell.x1, piece.x + piece.width),
            _join(cell.text, piece.text.strip()),
        )
    return cells


def _bands_of(run: list[int], cells: list[list[_Cell]], shape: int) -> list[_Cell]:
    """The columns of a table: where the cells of a column stand.

    The column is as wide as the widest of its cells: a column of numbers
    holds a long number in one row and a short one in the next, and the
    column is the ground that holds both.
    """
    columns: list[_Cell] = []
    for place in range(shape):
        pieces = [cells[number][place] for number in run if len(cells[number]) == shape]
        if not pieces:
            break
        columns.append(_Cell(min(piece.x0 for piece in pieces), max(piece.x1 for piece in pieces), ""))
    return columns


def _grid_of(
    run: list[int],
    rows: list[list[_Fragment]],
    cells: list[list[_Cell]],
    columns: list[_Cell],
    shape: int,
) -> tuple[list[list[str]], set[int]]:
    """The rows of a table, and the words of every cell.

    The columns of the table are read once and then made wider: a column of
    numbers is wider in one row than in the next one, and the reader learns
    the width of a column from the rows it has read.
    """
    bands = list(columns)
    grid: list[list[str]] = []
    used: set[int] = set()
    for _ in range(ROUNDS):
        grid = []
        used = set()
        stands: dict[int, list[int]] = {}
        for number in run:
            if len(cells[number]) != shape:
                split = _cells_by_bands(rows[number], bands)
                if len(split) != shape:
                    continue
                cells[number] = split
            stand = _place_of(cells[number], bands)
            if stand is None:
                continue
            words = [""] * len(bands)
            for place, cell in zip(stand, cells[number], strict=True):
                words[place] = cell.text
            grid.append(words)
            used.add(number)
            stands[number] = stand
        if not used:
            break
        for number in used:
            for place, cell in zip(stands[number], cells[number], strict=True):
                band = bands[place]
                bands[place] = _Cell(min(band.x0, cell.x0), max(band.x1, cell.x1), band.text)
    return grid, used


def _bare_of(row: list[_Fragment], boxes: list[tuple[float, float, float, float]]) -> list[_Fragment]:
    """The words of a row that are not the words of a drawing.

    The labels of a chart are the words of the chart: they stand inside the
    box of the drawing, and a table that stands beside the chart is not
    broken by them.
    """
    if not boxes:
        return row
    return [
        fragment
        for fragment in row
        if not any(x0 <= fragment.x <= x1 and y0 <= fragment.y <= y1 for x0, y0, x1, y1 in boxes)
    ]


def _tables_of(
    rows: list[list[_Fragment]], boxes: list[tuple[float, float, float, float]]
) -> tuple[list[_Table], set[int]]:
    """The tables of a group of fragments, and the rows that belong to them.

    A table is a run of rows that stand in the same columns: the cells of
    one row and the cells of the next stand in the same places, and they are
    as many as each other. Words of a line do not do that — a line of a
    book begins and ends where it begins and ends, and the line below it is
    a new line, not a new row.

    The shape of a table is the shape that most of its rows have: that is
    how the columns of the table are found.

    The rows of a table are not lines of the page: they are taken out of the
    flow of the words, and the reader says them as a table.
    """
    bare = [_bare_of(row, boxes) for row in rows]
    cells = [_cells_of(row) for row in bare]
    tables: list[_Table] = []
    taken: set[int] = set()
    index = 0
    while index < len(rows):
        if len(cells[index]) < CELLS:
            index += 1
            continue
        run = [index]
        probe = index + 1
        while probe < len(rows):
            if len(cells[probe]) >= CELLS:
                run.append(probe)
                probe += 1
                continue
            if not cells[probe]:
                """A row of nothing is the words of a drawing: the labels of a
                chart that stands beside the table do not break the table."""
                probe += 1
                continue
            break
        seams = _seams_of([bare[number] for number in run])
        if seams:
            """The columns of the table are known now: the rows are read again,
            and the small spaces that stand at a seam are spaces between two
            cells."""
            for number in run:
                cells[number] = _cells_of(bare[number], seams)
        shapes: dict[int, int] = {}
        for number in run:
            shapes[len(cells[number])] = shapes.get(len(cells[number]), 0) + 1
        shape = max(shapes, key=lambda count: (shapes[count], count))
        seed = next(number for number in run if len(cells[number]) == shape)
        grid, used = _grid_of(run, bare, cells, _bands_of(run, cells, shape), shape)
        if len(grid) >= 2:
            head = run[0] - 1
            if head >= 0 and not grid[0][0] and len(cells[head]) == 1:
                """The head of a table is sometimes written in two lines: the
                name of the first column stands above the rest of the head."""
                grid[0][0] = cells[head][0].text
                used.add(head)
            tables.append(
                _Table(
                    rows[seed][0].y,
                    min(cell.x0 for cell in cells[seed]),
                    max(piece.size for piece in rows[seed]),
                    grid,
                )
            )
            taken |= used
        index = probe
    return tables, taken


def _words_of(found: list[_Fragment], boxes: list[tuple[float, float, float, float]]) -> list[_Line]:
    """The lines of a group of fragments: the words that stand on one height.

    The rows of a table are not lines: they are taken out of the flow of the
    words and said as a table, one line standing for the whole of it.
    """
    rows = _rows_of(found)
    tables, taken = _tables_of(rows, boxes)
    lines: list[_Line] = []
    for number, row in enumerate(rows):
        if number in taken:
            continue
        text = ""
        for piece in row:
            text = _join(text, piece.text.strip())
        lines.append(
            _Line(
                x=row[0].x,
                y=round(row[0].y, 1),
                size=max(piece.size for piece in row),
                text=text,
                joined=text.replace(" ", ""),
                sideways=any(piece.sideways for piece in row),
            )
        )
    for found_table in tables:
        words = " ".join(" ".join(row) for row in found_table.rows)
        lines.append(
            _Line(
                x=found_table.x,
                y=found_table.y,
                size=found_table.size,
                text=words,
                joined=words.replace(" ", ""),
                rows=found_table.rows,
            )
        )
    return lines


def _pages_of(
    reader: Any,
    fonts: _Fonts,
    path: Path,
    progress: Callable[[int, int], None] | None = None,
    dots: int = ocr.DPI,
) -> list[_Page]:
    """The pages of a pdf, one after the other, and where the reader is.

    The scan of a page is read with the page: the words of a scan are the
    words of that page, and a page is read when both are done. So the
    progress counts the pages that are really read, and not the pages whose
    words were taken out of them.

    The progress is said after every page: a page of a big document takes a
    moment, and the one who waits wants to know that the reader is alive.

    The scans of the pages are read at the same time: the program of the
    machine is the wall, and the pages of a book do not wait for each other.
    The words of a page are read in order, one page after the other — only
    the program is asked of several pages at once.

    The dots of the drawings are the user's: they are asked for once, for the
    whole book, and every page is drawn the same way.
    """
    pages = []
    total = len(reader.pages)
    with _lent_to_pypdf(fonts):
        """The fonts of the document are read once, and lent to pypdf."""
        with ThreadPoolExecutor(max_workers=SCANS) as pool:
            reading: list[Any] = []
            for number, page in enumerate(reader.pages, start=1):
                found = _lines_of(page, number, reader, fonts)
                pages.append(found)
                reading.append(pool.submit(_scan_of, found, path, dots))
            for found, waiting in zip(pages, reading, strict=True):
                waiting.result()
                """The page is read: its words are there, and the program that
                read them is done."""
                if progress is not None:
                    progress(found.number, total)
    return pages


def _lines_of(page: Any, number: int, reader: Any, fonts: _Fonts) -> _Page:
    """The lines of a page: the words that stand on one height.

    The words are pypdf's own when its lines and ours are the same lines:
    it knows the width of every letter, so it knows where a space belongs.
    When the two do not agree, ours are used — the words are the same words,
    only the spaces are ours.

    A page of two columns has two rivers of words, and they are read as two:
    the words of the left column come first, and then the words of the
    right one.

    The page is judged too: a page with almost no words and a picture that
    covers it is a scan, and it is marked as one — the words of a scan are
    inside the picture, and no reader of words will find them there.

    The drawing of the page is judged with it, but only when the page is not
    a page of words: the curves of a table and the letters of a book are
    curves too, and the money of a call is not spent on every page that has
    a line in it.

    The curves of a form are the curves of the page: a chart that a program
    put into a form is a chart of the page. They are judged the same way,
    and the words that stand inside the form are counted: a form that holds
    the words of the page is the text of the page, and not a drawing.
    """
    stream = _stream_of(page, reader)
    words, theirs = _fragments(page, fonts, stream)
    found = words.found
    dos, points = (
        _walk_of(stream.operations(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], False) if stream is not None else ([], [])
    )
    pictures = _pictures(page, dos, reader)
    forms = _drawings_of_forms(page, dos, reader)
    """The drawings of the forms are known before the lines: the labels of a
    chart are the words of the chart, and they are not the rows of a table
    that stands beside it."""
    boxes = [(figure.x0, figure.y0, figure.x1, figure.y1) for figure, _ in forms]
    groups = _columns_of(found, _page_width_of(page))

    lines: list[_Line] = []
    for number_of_column, group in enumerate(groups):
        for line in _words_of(group, boxes):
            line.column = number_of_column
            lines.append(line)

    of_pypdf = [line for line in theirs.split("\n") if line.strip()]
    if len(groups) == 1 and len(of_pypdf) == len(lines):
        for line, words_of_pypdf in zip(lines, of_pypdf, strict=False):
            if line.joined == words_of_pypdf.replace(" ", ""):
                line.text = words_of_pypdf.strip()

    letters = sum(len(line.text) for line in lines)
    drawings: list[_Figure] = []
    if letters < scan.WORDS:
        """A page of words is judged by its pictures alone.

        The curves of a table and the letters of a book are curves too, and
        a page of words is not a drawing: the drawing of it is left alone,
        and the money of a call is not spent on it.
        """
        drawings = _drawings_of(page, _points_of_page(stream))
    figures = pictures + drawings
    drawing = drawings[0] if drawings else None
    drawn: list[tuple[float, float, float, float]] = []
    for figure, form in forms:
        """The drawing of a form is a drawing of the page.

        The curves of a form are the curves of the page, unless the words of
        the page stand inside that form: the letters of a book that is drawn
        and not typed are curves too, and the money of a call is not spent on
        every page that has a line in it.
        """
        inside = words.forms.get(form, 0)
        if letters < scan.WORDS or words.total - inside > inside:
            figures.append(figure)
            drawing = drawing or figure
            drawn.append((figure.x0, figure.y0, figure.x1, figure.y1))
    for line in lines:
        """The words that stand inside a drawing are the words of the drawing:
        the labels of a chart are small, and a page of small labels is not a
        page of small words."""
        line.inside = any(x0 <= line.x <= x1 and y0 <= line.y <= y1 for x0, y0, x1, y1 in drawn)
    kind = scan.judge(letters, _covered_of(figures, _area_of(page)))
    marks: list[_Line] = []
    if kind == scan.SCAN:
        # The page is a picture of a page: the words of it are in the picture,
        # and the reader says that the page is a scan and not words.
        top = max((figure.y1 for figure in figures), default=0.0)
        marks.append(_Line(x=0.0, y=top, size=0.0, text=f"[scan (page {number})]", mark=True))
    else:
        for figure in figures:
            marks.append(
                _Line(
                    x=0.0,
                    y=figure.y1,
                    size=0.0,
                    text=f"[image (page {number})]",
                    mark=True,
                    figure=figure,
                )
            )
    for mark in marks:
        """The mark of a picture stands in the column the picture stands in."""
        mark.column = _column_at(mark.figure.x0 if mark.figure else 0.0, groups)
    by_column: list[list[_Line]] = [[] for _ in groups]
    for line in lines:
        by_column[line.column].append(line)
    for mark in marks:
        by_column[mark.column].append(mark)
    ordered: list[_Line] = []
    for number_of_column, column in enumerate(by_column):
        column.sort(key=lambda line: line.y, reverse=True)
        for line in column:
            line.column = number_of_column
        ordered.extend(column)
    return _Page(ordered, number, kind, source=page, drawing=drawing)


def _column_at(x: float, groups: list[list[_Fragment]]) -> int:
    """The column a thing stands in: the one whose words are around it."""
    for number, group in enumerate(groups):
        if not group:
            continue
        if min(fragment.x for fragment in group) <= x <= max(fragment.x for fragment in group):
            return number
    return 0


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
        block=line.block,
        guesses=list(line.guesses),
        width=line.width,
        top=line.top,
    )


def _in_a_column(lines: list[_Line]) -> bool:
    """Whether the words of a page stand in a column.

    The words of a page stand in a column: they begin at the same place, one
    after the other. The words of a picture do not — the cover of a book has
    its name in the middle of it and its price at the bottom, and a reader of
    words finds nothing there but a mark here and there. Half of the lines
    of the page have to stand at the same place for the page to be a page of
    words.
    """
    if not lines:
        return False
    best = 0
    for one in lines:
        near = sum(1 for other in lines if abs(one.x - other.x) <= 0.25 * one.size)
        best = max(best, near)
    return best * 2 >= len(lines)


def _scan_of(page: _Page, path: Path, dots: int = ocr.DPI) -> None:
    """The scan of a page is read by the OCR program, when it is there.

    A scan that the program reads is a page of the document like any other:
    its words go through the same reader, so the titles and the paragraphs
    come out as they do in a page of words. A scan that the program cannot
    read keeps its mark, and the reason is said — the tools that are missing,
    or what the program said.

    The dots of the drawing are the ones the user asked for: the program
    reads the dots, and the dots are the money.
    """
    if page.kind != scan.SCAN:
        return
    try:
        found = ocr.read(path, page.number, dots)
    except ocr.OcrError as error:
        page.reason = error.reason
        return
    if not found:
        page.reason = scan.NO_WORDS
        return
    lines = [_line_of(line) for line in found]
    if not _in_a_column(lines):
        """The program read no words of a page: the marks of a picture are
        scattered, and a page of scattered words is a picture. The model that
        sees reads it, and the marks of it do not go into the document."""
        page.reason = scan.NO_FEW
        return
    page.lines = lines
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


def _drawn_of(page: _Page, path: Path, model: Any) -> tuple[str, str, Usage]:
    """The words of the model that sees of a page that is a drawing.

    The page is drawn by the rasterizer of the machine, and the model that
    sees is asked what is in it. The reason comes back with the words: the
    rasterizer may not be there, and the model may not answer.
    """
    try:
        picture = ocr.drawn(path, page.number)
    except ocr.OcrError as error:
        return "", error.reason, Usage()
    ready, kind, why = vision.prepare(picture, "image/png")
    if not ready:
        return "", why, Usage()
    try:
        words, spent = vision.ask(model, ready, kind)
    except vision.VisionError as error:
        return "", error.reason, Usage()
    if not words:
        return "", scan.NO_VISION, Usage()
    return words, "", spent


def _seen_of(page: _Page, path: Path, model: Any) -> Usage:
    """A page of curves that the OCR program could not read.

    The program reads letters, and a page of curves has none: the page is
    drawn, and the model that sees is asked what is in it. What it says
    becomes the words of the page, and the page is a page that was seen.
    """
    if page.drawing is None:
        """The page is a picture and not a drawing: the model looks at the
        picture, and the page says that there is no model."""
        return Usage()
    words, reason, spent = _drawn_of(page, path, model)
    if not words:
        page.reason = page.reason or reason
        return Usage()
    for line in page.lines:
        if line.mark:
            line.text = f"[image (page {page.number})]"
            line.words = words
            break
    page.kind = scan.SEEN
    page.reason = ""
    return spent


def _figures_of(pages: list[_Page], path: Path, model: Any) -> Usage:
    """The figures are read by the model that sees, when there is one.

    A figure has no words: the model that sees is asked what is in it, and
    what it says becomes words of the document. A figure too small to be a
    figure is a mark and not a question — a letter of the address of the
    publisher is not worth the money of a call.

    A drawing has no bytes of its own: the page is drawn, and the model
    that sees is asked about the page — the drawing is a part of the page,
    and the page is what the model can see.

    A figure that the model could not read keeps its mark, and the reason is
    said: the tools that are missing, or what the model said.
    """
    usage = Usage()
    for page in pages:
        if page.kind == scan.SCAN:
            """A page of curves: the program of the machine did not read it,
            and the model that sees is asked."""
            usage = usage + _seen_of(page, path, model)
            continue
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
            if figure.drawing:
                """A drawing is not a picture that can be taken out: the page
                is drawn, and the model is asked about the page."""
                words, why, spent = _drawn_of(page, path, model)
                if not words:
                    reason = reason or why
                    continue
                line.words = words
                seen = True
                usage = usage + spent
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
        own = _most_lines([page])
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
    """The size of the body of the document: the text that takes the most room.

    The room of a line is the area of its letters: the size of the line
    squared, times the length of the line. An appendix written in a small
    font has more lines than the text of the document, and more words, but it
    takes less room on the page, and it is not the body.

    The text of a page is the size most of the lines of the page are: the
    title of a page is bigger, and a title takes no room. So the room of a
    size is counted only on the pages where that size is the text of the page.

    The words that stand inside a drawing are not counted: they are the
    words of the drawing, and the labels of a chart are small. A page of
    labels is not a page of small words.
    """
    roomed: dict[float, float] = {}
    for page in pages:
        lines = [line for line in page.lines if not line.mark and not line.inside]
        if not lines:
            continue
        size = _text_of(lines)
        for line in lines:
            if round(line.size, 1) != size:
                continue
            roomed[size] = roomed.get(size, 0.0) + size * size * len(line.text)
    if not roomed:
        """No page has a text: the size most of the lines are."""
        return _most_lines(pages)
    return max(roomed, key=lambda size: (roomed[size], -size))


def _text_of(lines: list[_Line]) -> float:
    """The size of the text of a page: the size most of the lines are.

    The lines are counted, not the words: a title is often longer than the
    line of the body under it, and it is still a title. When two sizes have
    the same number of lines, the smaller one is the text: the title of a page
    stands on as many lines as the text under it, and it is not the text.
    """
    counted: dict[float, int] = {}
    for line in lines:
        size = round(line.size, 1)
        counted[size] = counted.get(size, 0) + 1
    most = max(counted.values())
    return min(size for size, lines in counted.items() if lines == most)


def _most_lines(pages: list[_Page]) -> float:
    """The size most of the lines of the document are.

    This is the rule for the pages the OCR program read: the sizes of a scan
    are a guess, and a guess is counted by its lines.
    """
    counted: dict[float, int] = {}
    for page in pages:
        for line in page.lines:
            if line.mark or line.inside:
                continue
            size = round(line.size, 1)
            counted[size] = counted.get(size, 0) + 1
    if not counted:
        return 0.0
    most = max(counted.values())
    return min(size for size, lines in counted.items() if lines == most)


def _left_of(lines: list[_Line], body: float) -> float:
    """Where the body of the page begins: the place most of its lines begin."""
    places: dict[float, int] = {}
    for line in lines:
        if not line.mark and not line.rows and line.size <= body * TITLE:
            places[round(line.x, 1)] = places.get(round(line.x, 1), 0) + 1
    if not places:
        return 0.0
    return max(places, key=lambda place: places[place])


def _places_of(lines: list[_Line], body: float) -> dict[int, dict[float, int]]:
    """Where the lines of every column begin: how many of them begin at each place.

    A column is read against its own margin. The margin is the place most of
    the lines of the column begin at: a stamp in the margin of the page
    stands further to the left, and it is not the margin of the words.
    """
    places: dict[int, dict[float, int]] = {}
    for line in lines:
        if line.mark or line.rows or line.size > body * TITLE:
            continue
        column = places.setdefault(line.column, {})
        at = round(line.x, 1)
        column[at] = column.get(at, 0) + 1
    return places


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
    """The level of every size of title: the biggest title is the first.

    A size that the document uses again and again is a level of its
    structure: a chapter, a section. A size that appears once is the title
    of a part — the name on a cover, a stamp in the margin — and it does not
    make a level of its own: a cover that says its name in five sizes does
    not push the chapters of the book five levels down. Such a title takes
    the level of the title it stands for (the one just below it), and the
    first level when it is bigger than all of them.

    A stamp of the margin of a page is not a title at all: it stands
    sideways, and the reader does not read it.
    """
    counts: dict[float, int] = {}
    for page in pages:
        for line in page.lines:
            if line.mark or line.sideways or line.size <= body * TITLE:
                continue
            size = round(line.size, 1)
            counts[size] = counts.get(size, 0) + 1
    used = [size for size in sorted(counts, reverse=True) if counts[size] > 1]
    if not used:
        """No size is used twice: every title is a level of its own."""
        return {size: min(level + 1, 6) for level, size in enumerate(sorted(counts, reverse=True))}
    shift = 1 if any(size > used[0] for size in counts) else 0
    """A title bigger than all the others is the title of the document: the
    levels of the rest are under it."""
    levels: dict[float, int] = {}
    biggest = max(counts)
    for size, times in counts.items():
        if times > 1:
            levels[size] = min(used.index(size) + 1 + shift, 6)
        elif size == biggest:
            """The biggest title of the document: it is the first level."""
            levels[size] = 1
        else:
            below = [one for one in used if one < size]
            if below:
                levels[size] = min(used.index(below[0]) + 1 + shift, 6)
            else:
                """Smaller than every title of the structure: it is deeper."""
                levels[size] = min(len(used) + shift, 6)
    return levels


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
    widths = [_width_of(line) for line in lines if not line.mark and not line.rows and abs(line.size - body) < 0.05]
    return max(widths) if widths else 0.0


def _indented(
    line: _Line,
    following: _Line | None,
    edge: float,
    body: float,
    column: float,
) -> bool:
    """Whether the line begins a paragraph: it stands further right than the words around it.

    A page says that a paragraph begins by indenting its first line against
    the line that follows it: the line below stands at the margin of the
    block. The margin of the column is the last way to tell, and it is used
    only when the page says nothing else: a block that stands further right
    than the page is a block of its own, and the words of it are one
    paragraph.
    """
    if (
        following is not None
        and following.column == line.column
        and not following.rows
        and following.size <= body * TITLE
        and not _is_label(following, body, column)
    ):
        return line.x > following.x + INDENT * line.size
    return line.x > edge + INDENT * line.size


def _same_place(one: _Line, other: _Line) -> bool:
    """Whether two lines stand at the same place: they are one run of words.

    The letters of a line are not all of the same width, and the page is
    drawn by hand as often as not, so the place of a line is a place within
    a quarter of a letter — not the same place exactly.
    """
    return abs(one.x - other.x) <= 0.25 * one.size


def _hanging(line: _Line, following: _Line | None, above: _Line | None, edge: float) -> bool:
    """Whether the line hangs below a block: it is the rest of it.

    A list whose first line stands left of the rest is a hanging block: the
    lines below it are the same item of the list, and not paragraphs of
    their own. The words that stand at the same place as the line, below a
    block that stands deeper than the margin of the column, are that.
    """
    if following is None or above is None:
        return False
    if not _same_place(line, following):
        return False
    return above.x > edge + INDENT * above.size


def _ends_sentence(text: str) -> bool:
    """Whether the words of a line end with a sentence.

    A line that ends with a mark of a sentence has said what it had to say,
    and the block below it may begin a new one. A line that ends with a word
    has not: it is the middle of a sentence, and the block below it goes on
    with it.
    """
    words = text.rstrip()
    if not words:
        return False
    return words[-1] in document.SENTENCE


def _is_stamp(line: _Line, previous: _Line | None, gap: float) -> bool:
    """Whether the line is the number of the page.

    A page number stands alone at the bottom of the page, and it is a number.
    It is not a word of the document: the reader does not put it into a
    paragraph, because a paragraph that ends with the number of the page is
    a paragraph that was cut in two — the number stands between the words of
    it and the words that go on with them on the next page.
    """
    if previous is None or not gap:
        return False
    if not line.text.strip().isdigit():
        return False
    return previous.y - line.y > GAP * gap


def _begins(
    line: _Line,
    following: _Line | None,
    above: _Line | None,
    edge: float,
    body: float,
    column: float,
) -> bool:
    """Whether a paragraph begins at this line: the layout says it and the words say it.

    A first line that stands further right and a hanging line that stands
    further left look the same from where the reader stands: both are a word
    deeper or shallower than the line around it. Only the words tell them
    apart — a line that ends with a word has not finished its sentence, and
    the block below it goes on with it. So the layout says where the blocks
    change, and the words say whether the sentence ended there.
    """
    if above is None:
        """The first line of a page: the page before it may have cut the
        paragraph in half, and the words of it cannot say so."""
        return _indented(line, following, edge, body, column)
    if line.block and above.block and line.block != above.block:
        """The OCR program says that the block of the layout changed."""
        changed = True
    elif line.x < above.x - INDENT * line.size:
        """The line stands further left than the line above: the block above
        it ended, and this one begins at the margin."""
        changed = True
    elif line.x > above.x + INDENT * line.size and not _hanging(line, following, above, edge):
        """The line stands further right than the line above: it begins a
        block — unless it hangs below another one."""
        changed = True
    else:
        changed = False
    if not changed:
        return False
    return _ends_sentence(above.text)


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


def _markdown(
    pages: list[_Page], body: float, gap: float, levels: dict[float, int]
) -> tuple[str, list[tuple[str, int]]]:
    """The markdown of the document: its titles and its paragraphs.

    The titles come back with the pages they stand on: the page of a title is
    not a word of the document (M116), and the ruler asks whether the pages
    are right (§7.3).
    """
    blocks: list[str] = []
    titles: list[tuple[str, int]] = []
    """The titles of the document and the pages they stand on."""
    paragraph = ""
    previous: _Line | None = None
    above: _Line | None = None
    """The line above the one being read, when it is a line of the run of the
    words: a label is not a part of the run, and the line below a label is
    read against the words before it."""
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
        edges: dict[int, float] = {}
        for place, times in _places_of(page.lines, body).items():
            """The margin of every column of the page: the words of a column
            are indented against the margin of their own column. The margin is
            where most of the lines begin: a stamp in the margin of the page
            is not the margin of the words."""
            edges[place] = max(times, key=lambda at: times[at])
        first = True
        last_column = 0
        above = None
        for at, line in enumerate(page.lines):
            if line.column != last_column:
                """A new column is a new river of words: the paragraph ends."""
                close()
                first = True
                last_column = line.column
            following = page.lines[at + 1] if at + 1 < len(page.lines) else None
            edge = edges.get(line.column, left)
            if line.rows:
                # A table is a table: the reader says the rows of it as a
                # grid, and the words around it are paragraphs of their own.
                close()
                blocks.append(table.grid(line.rows))
                previous = None
                above = None
                first = False
                continue
            if line.mark:
                # A picture has no words: the reader says where it is, and the
                # mark rides with the words the picture belongs to.
                if line.words:
                    # The model that sees read the picture: what it said is a
                    # block of its own, and the words of it are found.
                    close()
                    blocks.append(f"{line.text}: {line.words}")
                    previous = None
                    above = None
                    continue
                if paragraph:
                    paragraph = _join(paragraph, line.text)
                else:
                    waiting.append(line.text)
                continue
            if line.sideways and line.size > body * TITLE:
                """A stamp of the margin of the page: it stands sideways, and
                it is bigger than the words of the page, and it is not a word
                of the page. The reader does not read it, and the paragraph it
                stands in the middle of is not cut by it."""
                previous = None
                continue
            if line.size > body * TITLE:
                close()
                size = round(line.size, 1)
                if after_title and size == title_size and blocks:
                    # The title of a page is often too long and stands on two
                    # lines: it is one title.
                    blocks[-1] = _join(blocks[-1], line.text)
                    if titles:
                        titles[-1] = (_join(titles[-1][0], line.text), titles[-1][1])
                else:
                    level = levels.get(size, 6)
                    blocks.append("#" * level + " " + line.text)
                    titles.append((line.text.strip(), page.number))
                title_size = size
                after_title = True
                previous = None
                above = None
                first = False
                continue

            after_title = False
            if not paragraph and waiting:
                paragraph = _join("", " ".join(waiting))
                waiting.clear()
            if at == len(page.lines) - 1 and _is_stamp(line, previous, gap):
                # The number of the page is not a word of the document.
                continue
            if _is_label(line, body, column):
                # The label of a chart, a caption, a footnote: it belongs to
                # the words around it. It is not part of the run of the words,
                # so the line below it is read against the line above that.
                paragraph = _join(paragraph, line.text)
                previous = line
                first = False
                continue
            if first:
                # The first line of a page: the page before it may have cut
                # the paragraph in half, and the page starts a new one only
                # when it indents it.
                if _begins(line, following, None, edge, body, column):
                    close()
            elif previous is not None:
                distance = previous.y - line.y
                if gap and distance > GAP * gap:
                    # The words stand apart: the page says the block changed,
                    # and it says it as loud as it can.
                    close()
                elif _begins(line, following, above, edge, body, column):
                    close()
            paragraph = _join(paragraph, line.text)
            previous = line
            above = line
            first = False

    if waiting:
        if paragraph:
            paragraph = _join(paragraph, " ".join(waiting))
        elif blocks:
            blocks[-1] = _join(blocks[-1], " ".join(waiting))
        else:
            blocks.append(" ".join(waiting))
    close()
    return "\n\n".join(blocks), titles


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


def _notes_of(reader: Any) -> list[str]:
    """The notes of the pages: the words a person wrote on them.

    A note stands beside the page, not on it: it says what the reader of the
    page cannot see. The words of a note are words of the document all the
    same, and the page they stand on is named with them.
    """
    found: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        for annot in page.get("/Annots") or []:
            note = annot.get_object()
            contents = note.get("/Contents")
            if not contents:
                continue
            text = str(contents).strip()
            if text:
                found.append(f"- (page {number}) {text}")
    return found


def _fields_of(reader: Any, text: str) -> list[str]:
    """The words of the forms: what was written in the fields of the document.

    The value of a field stands in the file of the form, not in the words of
    the page: the page shows the picture of the field, and that picture is
    drawn by the program that opens the pdf. A form that was not flattened
    keeps its words there, and nobody else reads them.

    A value the page already says is not said again: the picture of the
    field is the value itself, and the document says it once.
    """
    root = reader.trailer.get("/Root")
    if root is None:
        return []
    form = root.get_object().get("/AcroForm")
    if form is None:
        return []
    found: list[str] = []
    for entry in form.get_object().get("/Fields") or []:
        found.extend(_words_of_field(entry.get_object(), text))
    return found


def _words_of_field(field: Any, text: str) -> list[str]:
    """The words of one field: its name, and what was written in it.

    A button is not a word: its value is the state of the box, and the state
    of a box that nobody ticked is a word of nobody. A choice is a word: the
    person chose one of the names of it.
    """
    found: list[str] = []
    kids = field.get("/Kids")
    if kids:
        for kid in kids:
            found.extend(_words_of_field(kid.get_object(), text))
    if str(field.get("/FT", "")) == "/Btn":
        return found
    value = field.get("/V")
    if value is None:
        return found
    words = _value_of(value)
    if not words or _said_already(words, text):
        return found
    name = field.get("/T")
    label = str(name).strip() if name else ""
    found.append(f"- {label}: {words}" if label else f"- {words}")
    return found


def _value_of(value: Any) -> str:
    """The words of a value of a field: the lines of it, one after the other."""
    if isinstance(value, list):
        return " ".join(str(part).strip() for part in value if str(part).strip())
    text = str(value).strip()
    if text.startswith("/"):
        """A name of the file is a word without its slash."""
        return text[1:]
    return text


def _said_already(words: str, text: str) -> bool:
    """Whether the page already says what the field says.

    A value of three letters or more that the page says as a word is not said
    again. A shorter value is a mark and not a word, and a mark is always
    said: it may be the only place where the value is written down.
    """
    if len(words) < 3:
        return False
    return bool(re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text))


def _carried_of(reader: Any, model: Any, depth: int) -> tuple[str, int, Usage]:
    """The words of the files a pdf carries, how many were not read, and the cost.

    A pdf may carry files of its own: the attachments of the pdf are files in
    the file of the pdf. A file that is a pdf is read by the reader of pdfs —
    the words of it are the words of the document that carries it. A file that
    is not one is not read, and it is said, so that its words are not lost in
    silence.
    """
    if depth >= DEPTH:
        return "", 0, Usage()
    words = ""
    unreadable = 0
    usage = Usage()
    for _, blob in _attachments_of(reader):
        if not blob.startswith(b"%PDF"):
            """A file that is not a pdf is a file the agent cannot read."""
            unreadable += 1
            continue
        with tempfile.TemporaryDirectory() as room:
            path = Path(room) / "attached.pdf"
            path.write_bytes(blob)
            try:
                carried = read(path, model, depth + 1)
            except Exception:  # noqa: BLE001 - a file that cannot be read has no words
                unreadable += 1
                continue
            usage = usage + carried.usage
            if carried.text:
                words = f"{words}\n\n{carried.text}" if words else carried.text
            else:
                unreadable += 1
    return words, unreadable, usage


def _attachments_of(reader: Any) -> list[tuple[str, bytes]]:
    """The files a pdf carries: the attachments of the pdf.

    The name of the file is said with it: the user sees which file of the
    document was not read.
    """
    try:
        attachments = reader.attachments
    except Exception:
        return []
    found: list[tuple[str, bytes]] = []
    for name, parts in attachments.items():
        for part in parts:
            found.append((str(name), bytes(part)))
    return found


def scans_of(path: Path | str) -> list[int]:
    """The pages of the document that are scans.

    The words of a scan are inside a picture of it, and only a program of
    the machine can read them: the places where two readers quarrel are
    places of a scan, and a page of words has nothing to quarrel about
    (§7.3).

    The pages are judged and not read: the programs of the machine are not
    asked here, and the money of the reading is not spent twice.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise PdfError(f"a pdf needs the extra: {EXTRA}") from error

    path = Path(path)
    try:
        reader = PdfReader(str(path))
        fonts = _Fonts()
        with _lent_to_pypdf(fonts):
            pages = [_lines_of(page, number, reader, fonts) for number, page in enumerate(reader.pages, start=1)]
    except Exception as error:
        raise PdfError(f"'{path.name}' is not a readable pdf: {error}") from error
    return [page.number for page in pages if page.kind == scan.SCAN]


def _ocr_lines(page: _Page) -> list[ocr.Line]:
    """The lines of a page, as the OCR program gave them.

    The checks of the code want the lines of the program: the words of the
    page are joined the way the page joins them, and the checks look at the
    words as they were written.
    """
    return [
        ocr.Line(
            x=line.x,
            y=line.y,
            size=line.size,
            text=line.text,
            width=line.width,
            top=line.top,
        )
        for line in page.lines
    ]


def _reread_of(pages: list[_Page], path: Path, model: Any) -> tuple[list[reread.Reading], Usage]:
    """The doubtful places of the pages, read again by the reader at the door.

    The places are the words the OCR program was not sure of: they are the
    words of the page that are worth another look. The pieces are cut out of
    the page — with the words above and below them — and the model that sees
    is asked about each of them.

    The door asks about so many places and no more: the money of a thousand
    questions is not a question the user meant to ask (§7.3).
    """
    said = [doubt for page in pages for doubt in check.doubts_of(_ocr_lines(page), page.number)]
    doubts = [guess for page in pages for line in page.lines for guess in line.guesses]
    doubts.sort(key=lambda guess: guess.confidence)
    places = [crop.place_of(doubt) for doubt in said]
    places += [crop.place_of(guess) for guess in doubts]
    places = places[: reread.LIMIT]
    regions = [crop.with_neighbours(region) for region in crop.regions_of(places)]
    readings: list[reread.Reading] = []
    spent = Usage()
    for region in regions:
        if model is None:
            """Nobody was asked: the place is said, and who would read it is said too."""
            readings.append(
                reread.Reading(
                    region.page, region.left, region.top, region.width, region.height, "", Usage(), scan.NO_MODEL
                )
            )
            continue
        try:
            picture = crop.picture_of(path, region.page, region)
        except ocr.OcrError as error:
            """The piece could not be drawn: the place is said, and nobody was asked."""
            readings.append(
                reread.Reading(
                    region.page, region.left, region.top, region.width, region.height, "", Usage(), error.reason
                )
            )
            continue
        asked = reread.of_picture(model, region, picture)
        readings.append(asked)
        spent = spent + asked.spent
    return readings, spent


def read(
    path: Path | str,
    model: Any = None,
    depth: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> document.Document:
    """The words of a pdf, as markdown: its titles and its paragraphs.

    The reader of a pdf is not always installed: the extra
    `rag-agent-lite[pdf]` brings it, and the error says so. The scans of the
    document are read by the OCR program when it is there, and the figures of
    it are read by the model that sees when there is one; the notices of the
    document say what could not be read of it.

    The files the pdf carries are read too: they are documents of their own,
    and the depth says how deep that goes.

    The progress is where the reader is: a page of a big document takes a
    moment, and the one who waits wants to know that the reader is alive.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise PdfError(f"a pdf needs the extra: {EXTRA}") from error

    path = Path(path)
    try:
        reader = PdfReader(str(path))
        fonts = _Fonts()
        pages = _pages_of(reader, fonts, path, progress, ocr.dpi())
    except Exception as error:
        raise PdfError(f"'{path.name}' is not a readable pdf: {error}") from error

    usage = Usage()
    if model is not None:
        usage = _figures_of(pages, path, model)
    else:
        for page in pages:
            if page.kind == scan.PICTURE:
                """Nobody was asked: the page says who would read it."""
                page.reason = scan.NO_MODEL
    rereadings: list[reread.Reading] = []
    if model is not None and config.reread():
        """The door is open: the doubtful places are read again (§7.3)."""
        rereadings, spent = _reread_of(pages, path, model)
        usage = usage + spent
    body = _body_size([page for page in pages if page.kind == scan.TEXT]) or _most_lines(pages)
    _normalize(pages, body)
    text, titles = _markdown(pages, body, _gap_of(pages, body), _levels(pages, body))
    notices = _notices_of(pages)
    guesses = [guess for page in pages for line in page.lines for guess in line.guesses]
    if guesses:
        """The words the program was not sure of: they are said, and where they
        stand is kept, so that the region of them may be read again (§7.3)."""
        where = sorted({guess.page for guess in guesses})
        letters = sum(document.letters_of(guess.text) for guess in guesses)
        notices.append(document.Notice(document.GUESSED, where, "", letters))
    if rereadings:
        """The places the reader at the door read again: they are said, and
        they stand beside the words of the document (§7.3)."""
        where = sorted({one.page for one in rereadings})
        said = [one for one in rereadings if one.words]
        why = next((one.why for one in rereadings if one.why), "")
        notices.append(document.Notice(document.REREAD, where, why, len(said)))
    if fonts.unreadable:
        """The words a font could not say are not words: the document says so."""
        notices.append(document.Notice(document.UNREADABLE, [], scan.NO_FONT, fonts.unreadable))
    fields = _fields_of(reader, text)
    notes = _notes_of(reader)
    if notes:
        text = f"{text}\n\n### notes\n\n" + "\n".join(notes)
    if fields:
        text = f"{text}\n\n### forms\n\n" + "\n".join(fields)
    carried, unreadable, spent = _carried_of(reader, model, depth)
    if carried:
        text = f"{text}\n\n### embedded\n\n{document.deeper(carried)}"
    if unreadable:
        notices.append(document.Notice(document.EMBEDDED, [], scan.NO_OBJECT, unreadable))
    return document.Document(text, notices, usage + spent, guesses, titles, rereadings)
