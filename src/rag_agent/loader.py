"""The loader: how a file of the disk becomes the text of a document.

Every kind of file has its own reader: the ones of the office live in
`office.py`, the rest live here. A kind the agent does not know is not a
silence: it is an error that says which file and which kind, because a file
the user asked for is a file the user meant.

The readers are a list, and the list is open: a reader says which suffixes
are its own and how to read them, and the agent asks the list which reader
reads this file. A family of files the agent does not know is a family the
user may add with `register()` — the reader that is added reads its suffixes
from then on, and the reader that was there keeps the ones it did not claim.

A pdf is not always there: it needs the extra `rag-agent-lite[pdf]`, and the
error says so. The office documents need the extra `rag-agent-lite[office]`,
and the error says that too. The old formats of the office (`.doc`, `.ppt`)
need the office itself — LibreOffice — which the agent looks for, and names
when it is not there.

What a reader cannot read is said too: a document comes back with its words
and with the notices of what was not read of it. The scan of a pdf is read by
the OCR program of the machine (`ocr.py`): it needs the extra
`rag-agent-lite[scan]` and the program `tesseract`, and the notice says which
of the two is missing. The figures of a pdf are read by the model that sees
(`vision.py`): it is a model of the registry, and a document without one keeps
the mark of its pictures. The pictures of the office documents are read by the
same model, in the same way.
"""

from __future__ import annotations

import csv
import html.parser
import io
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_agent import chunk, document, office, pdf, scan, table, vision
from rag_agent.protocols import Usage

MARKDOWN = "markdown"
TEXT = "text"
RST = "rst"
HTML = "html"
CSV = "csv"
PDF = "pdf"
WORD = "word"
EXCEL = "excel"
POWERPOINT = "powerpoint"

IMAGE = vision.MARK
"""The mark of a picture: it has no words until the model that sees says them."""

PICTURE = "picture"
"""The kind of the reader of the pictures: the files of the disk that are
pictures, and the words that are said of them."""

PDF_EXTRA = pdf.EXTRA
"""The words that say how to get the reader of a pdf."""

PICTURE_LINK = re.compile(r"!\[([^\]]*)\]\(([^)]*)\)")
"""A picture of a markdown file: the words point at it.

The alt text is the first group and the path is the second: the path is the
name of a file of the disk, next to the document that points at it.
"""


class LoaderError(RuntimeError):
    """The file is of a kind the agent cannot read."""


class Reader:
    """A reader of one family of files.

    The reader says which suffixes are its own, and how to read them. The agent
    holds a list of readers and asks the list which one reads this file: a
    family of files that the agent does not know is a family the user may add,
    and nothing else in the agent has to change.

    The reading is called with three things: the path of the file, the model
    that sees a picture (there may be none), and the folder the user gave —
    the pictures of a document are read inside it.
    """

    def __init__(
        self,
        kind: str,
        suffixes: tuple[str, ...],
        read: Callable[..., document.Document],
        tells_progress: bool = False,
    ) -> None:
        self.kind = kind
        """The kind of the files this reader reads: what the suffix says it is."""
        self.suffixes = tuple(suffixes)
        """The suffixes that are this reader's own."""
        self._read = read
        """The way the files of this family are read."""
        self.tells_progress = tells_progress
        """Whether this reader can say where it is while it reads.

        A reader that can is given the progress to say; a reader that cannot
        is read the way it was before. The list of the readers is open, and
        a reader the user added is not asked to change.
        """

    def reads(self, suffix: str) -> bool:
        """Whether this reader reads the files of that suffix."""
        return suffix.lower() in self.suffixes

    def read(
        self,
        path: Path,
        model: Any = None,
        root: str = "",
        progress: Callable[[int, int | None], None] | None = None,
    ) -> document.Document:
        """The document of the file, and the notices of what was not read of it.

        The root is the folder the user gave: a picture that the document
        points at is read inside it, and nowhere else.

        The progress is where the reader is: a reader that counts its pages
        is given the pages to say. A reader that does not count says that it
        is reading — a minute of silence is a minute of not knowing.
        """
        if progress is None:
            return self._read(path, model, root)
        if self.tells_progress:
            return self._read(path, model, root, progress)
        progress(0, None)
        """The reader does not count its pages: it says that it is reading."""
        return self._read(path, model, root)


class _Text(html.parser.HTMLParser):
    """The words of an html file, without the tags.

    The tags are not the words of the document: they are the way the words
    were marked up. What the reader wants is the text, and the text of a
    paragraph ends where the paragraph ends.

    A picture is not words either: the reader is told about it, and what it
    says stands where the picture stood.
    """

    BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "pre"}
    """The tags that end a line of the text."""

    SKIP = {"script", "style"}
    """The tags whose content is not the text of the document."""

    def __init__(self, on_picture: Callable[[str], str] | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0
        self._on_picture = on_picture
        """The reader of the pictures of the file: it says what is in them."""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            """A picture is not words: the reader of the pictures says what it is."""
            source = str(dict(attrs).get("src") or "")
            self.parts.append(self._on_picture(source) if self._on_picture else IMAGE)
            return
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def _plain(path: Path) -> str:
    """The text of a file of words, without the mark of the byte order.

    The mark is not part of the words of the document: it is the trace of the
    tool that wrote it.
    """
    return path.read_text(encoding="utf-8", errors="replace").removeprefix("\ufeff")


def _csv(path: Path) -> str:
    """The words of a file of comma-separated values: a table of markdown.

    The rows of the file are the rows of a table, and the chunker reads a table
    as a table: the first row is the head that says what the columns are.
    """
    text = _plain(path)
    delimiter = "\t" if suffix_of(path) == ".tsv" else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return table.grid([[table.cell(value) for value in row] for row in rows if any(value.strip() for value in row)])


class _Pictures:
    """The pictures a document points at, and what the model that sees said.

    A markdown file points at its pictures by their path, and an html file by
    the same: the picture is a file of its own, next to the document. The
    model that sees is asked about each of them, and what it says becomes
    words of the document. A picture that could not be read keeps its mark,
    and the reason is said.

    A picture is read inside the folder the user gave, and nowhere else: a
    document does not get to send the files of the machine to a model. A
    document that points outside of that folder is refused, and the reason
    is said like any other.
    """

    def __init__(self, model: Any, path: Path, root: str = "") -> None:
        self.model = model
        """The model that sees: the one that is asked about the pictures."""
        self.base = Path(root) if root else path.parent
        """The folder a picture may be in: the root the user gave, or the
        folder of the document itself."""
        self.usage = Usage()
        """What the reading of the pictures cost."""
        self.reason = ""
        """Why a picture was not read, when the reader knows: a code of the house."""
        self.asked = 0
        """How many pictures the document has."""
        self.seen = 0
        """How many of them the model that sees read."""

    def say(self, source: str) -> str:
        """The words of the picture at that path, or its mark.

        The picture is read by the model that sees, the same way the figures
        of a pdf are read. A picture that is not there, or one that the model
        did not read, keeps its mark: the document says that a picture is
        there, and says why nobody said what is in it.
        """
        self.asked += 1
        place = self._place(source)
        if place is None:
            self.reason = self.reason or scan.NO_PICTURE
            return IMAGE
        mime = vision.KINDS.get(place.suffix.lower(), "")
        if not mime:
            """The file is not of a kind that is a picture."""
            self.reason = self.reason or scan.NO_PICTURE
            return IMAGE
        try:
            picture = place.read_bytes()
        except OSError:
            """The picture is not there: the mark says it was expected."""
            self.reason = self.reason or scan.NO_PICTURE
            return IMAGE
        words, spent, why = vision.of(self.model, picture, mime)
        if not words:
            self.reason = self.reason or why
            return IMAGE
        self.usage = self.usage + spent
        self.seen += 1
        return f"{IMAGE}: {words}"

    def _place(self, source: str) -> Path | None:
        """The file of a picture, if the document may point at it.

        The path of the picture is relative to the document, and it has to
        stay inside the folder the user gave. A picture of another folder is
        not read: the agent does not read the files of the machine because a
        document said so.
        """
        text = str(source or "").strip().split(" ")[0].split("#")[0]
        if not text or "://" in text or text.startswith("data:"):
            """A picture that is not a file of the disk: there is nothing to read."""
            return None
        try:
            root = self.base.resolve()
            place = (root / text).resolve()
        except OSError:
            return None
        if not place.is_relative_to(root):
            """The picture is outside of the folder the user gave."""
            return None
        if not place.is_file():
            return None
        return place


def _notices_of(pictures: _Pictures) -> list[document.Notice]:
    """What was not read of the pictures, and what was read by guessing.

    A picture that the model that sees read is named too: it was read, but
    the words of it come from a picture, and a picture is read by guessing.
    """
    notices: list[document.Notice] = []
    if pictures.seen:
        notices.append(document.Notice(scan.SEEN, [], "", pictures.seen))
    missing = pictures.asked - pictures.seen
    if missing:
        notices.append(document.Notice(scan.PICTURE, [], pictures.reason, missing))
    return notices


def _pdf(
    path: Path,
    model: Any = None,
    root: str = "",
    progress: Callable[[int, int], None] | None = None,
) -> document.Document:
    """The words of a pdf: its titles and its paragraphs.

    A pdf is a picture of a page, so the reader puts the lines back into the
    paragraphs the page meant. The reader of a pdf is not always installed:
    the extra `rag-agent-lite[pdf]` brings it, and the error says so instead
    of failing quietly.

    The model is the one that sees: the figures of the document are read by
    it, when there is one.

    The progress is where the reader is: a pdf of a hundred pages of pictures
    takes a minute, and the page says where it is.
    """
    try:
        return pdf.read(path, model, progress=progress)
    except pdf.PdfError as error:
        raise LoaderError(str(error)) from error


def _office(path: Path, model: Any = None, root: str = "") -> document.Document:
    """The words of an office document: its words, marked for the chunker.

    The reader of the office is not always installed: the extra
    `rag-agent-lite[office]` brings it, and the error says so.
    """
    try:
        return office.read(suffix_of(path), path, model)
    except office.OfficeError as error:
        raise LoaderError(str(error)) from error


def _words(path: Path, model: Any = None, root: str = "") -> document.Document:
    """The words of a file of words: the text of it is the text."""
    return document.Document(_plain(path))


def _markdown(path: Path, model: Any = None, root: str = "") -> document.Document:
    """The words of a markdown file, and the words of the pictures in it.

    A picture of a markdown file is a file of its own: the words point at it
    (`![a picture](a.png)`), and the model that sees reads it, the same way
    it reads the figures of a pdf. The words of the picture stand where the
    picture stood, and a picture that could not be read keeps its mark.

    A picture inside a block of code is not a picture: it is the way of
    writing one down. The block of code is left as it is.
    """
    pictures = _Pictures(model, path, root)
    text = _outside_of_code(
        _plain(path), lambda line: PICTURE_LINK.sub(lambda found: pictures.say(found.group(2)), line)
    )
    return document.Document(text, _notices_of(pictures), pictures.usage)


def _outside_of_code(text: str, say: Callable[[str], str]) -> str:
    """The text of the file, with the lines that are not code changed.

    A block of code is fenced, and what is inside of it is written down, not
    shown: a picture written down in a block of code is not a picture.
    """
    lines = text.split("\n")
    out: list[str] = []
    fenced = False
    for line in lines:
        if chunk.FENCE.match(line):
            fenced = not fenced
            out.append(line)
            continue
        out.append(line if fenced else say(line))
    return "\n".join(out)


def _markup(path: Path, model: Any = None, root: str = "") -> document.Document:
    """The words of an html file, and the words of the pictures in it.

    The tags are not the words: the text is what is left of the file when
    the tags are gone. A picture is not words either: the model that sees is
    asked about it, and what it says stands where the picture stood.
    """
    pictures = _Pictures(model, path, root)
    parser = _Text(pictures.say)
    parser.feed(_plain(path))
    parser.close()
    return document.Document("".join(parser.parts), _notices_of(pictures), pictures.usage)


def _rows(path: Path, model: Any = None, root: str = "") -> document.Document:
    """The words of a file of comma-separated values: a table of markdown."""
    return document.Document(_csv(path))


READERS: list[Reader] = [
    Reader(MARKDOWN, (".md", ".markdown"), _markdown),
    Reader(TEXT, (".txt",), _words),
    Reader(RST, (".rst",), _words),
    Reader(HTML, (".html", ".htm"), _markup),
    Reader(CSV, (".csv", ".tsv"), _rows),
    Reader(PDF, (".pdf",), _pdf, tells_progress=True),
    Reader(WORD, (".docx", ".docm", ".doc"), _office),
    Reader(EXCEL, (".xlsx", ".xlsm", ".xls"), _office),
    Reader(POWERPOINT, (".pptx", ".pptm", ".ppt"), _office),
]
"""The readers the agent ships with: one for every family of files it reads."""


def register(reader: Reader) -> Reader:
    """A reader joins the readers of the agent.

    The reader that is added reads the suffixes it claims, even the ones
    another reader read before: the user who adds a reader means it. The
    reader that was there keeps the suffixes the new one did not claim.
    """
    READERS.insert(0, reader)
    return reader


def picture_reader() -> Reader:
    """The reader of the pictures: the model that is given is asked what it says.

    The reader is not registered by the house: the door is shut by default,
    and the user opens it — with `loader.register(loader.picture_reader())` in
    their own code, or with the flag of the command that asks about the
    pieces (§7.3).

    The model is the one that is given: the agent names no model and opens no
    key. A reader that is given no model says that there is none, and the
    words of it are none.
    """

    def _read(path: Path, model: Any = None, root: str = "", progress: Any = None) -> document.Document:
        """The words of a picture, by the model that sees."""
        try:
            picture = path.read_bytes()
        except OSError:
            return document.Document("", [document.Notice(document.UNREADABLE, [], scan.NO_PICTURE, 1)])
        kind = vision.KINDS.get(path.suffix.lower(), "image/png")
        words, spent, why = vision.of(model, picture, kind, vision.READS)
        notices = [document.Notice(document.UNREADABLE, [], why, 1)] if why else []
        return document.Document(words, notices, spent)

    return Reader(PICTURE, tuple(vision.KINDS), _read)


def unregister(reader: Reader) -> None:
    """A reader leaves the readers of the agent.

    The reader is gone: the files it read are read by another reader, or by
    none of them — and the agent says which.
    """
    if reader in READERS:
        READERS.remove(reader)


def suffix_of(path: Path | str) -> str:
    """The kind of a file: what is after the last dot of its name.

    A name that begins with a dot is a name with a kind: `.pdf` is a pdf, and
    not a file without a kind. The standard library says otherwise, because a
    dot at the start hides a file; the agent reads the name of a file as the
    user wrote it.
    """
    leaf = Path(str(path)).name
    stem, dot, kind = leaf.rpartition(".")
    if not dot or not kind:
        return ""
    return f"{dot}{kind}".lower()


def reader_of(path: Path | str) -> Reader | None:
    """The reader that reads this file, if the agent knows one."""
    suffix = suffix_of(path)
    for reader in READERS:
        if reader.reads(suffix):
            return reader
    return None


def kind_of(path: Path | str) -> str:
    """The kind of a file: what its suffix says it is."""
    reader = reader_of(path)
    return reader.kind if reader is not None else ""


def supports(path: Path | str) -> bool:
    """Whether the agent knows how to read this file."""
    return reader_of(path) is not None


def kinds() -> dict[str, str]:
    """The suffixes the agent reads, and the kind of each of them."""
    found: dict[str, str] = {}
    for reader in READERS:
        for suffix in reader.suffixes:
            found[suffix] = reader.kind
    return found


def accept() -> str:
    """The suffixes the agent reads, as the picker of a browser is told.

    The browser filters the files it offers with this: the user chooses a
    document the agent can read, instead of finding out afterwards that the
    document cannot be read.
    """
    return ",".join(sorted(kinds()))


def read(
    path: Path | str,
    model: Any = None,
    root: str = "",
    progress: Callable[[int, int | None], None] | None = None,
) -> document.Document:
    """A document of the disk: its words, and what could not be read of it.

    The words of a text file are its text. The words of an html file are its
    words. The words of an office document are its words, marked the way the
    chunker understands them. A file of a kind the agent does not know is an
    error with the name of the file in it.

    The reader that reads the file is the one the list of the readers says: a
    reader the user added reads the files it claims, like any other.

    The model is the one that sees: the figures of a pdf, the pictures of the
    office documents and the pictures that a markdown or an html file points
    at are read by it, when there is one, and what the calls cost travels
    with the document.

    The root is the folder the user gave: a picture that the document points
    at is read inside it, and nowhere else.

    The progress is where the reader is: a reader that can say says, and a
    reader that cannot says that it is reading.
    """
    path = Path(path)
    reader = reader_of(path)
    if reader is None:
        kind = suffix_of(path) or "none"
        raise LoaderError(f"the agent cannot read '{path.name}': the kind '{kind}' is not known")
    return reader.read(path, model, root, progress)
