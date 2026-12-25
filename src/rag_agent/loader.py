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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_agent import document, office, pdf, table

MARKDOWN = "markdown"
TEXT = "text"
RST = "rst"
HTML = "html"
CSV = "csv"
PDF = "pdf"
WORD = "word"
EXCEL = "excel"
POWERPOINT = "powerpoint"

PDF_EXTRA = pdf.EXTRA
"""The words that say how to get the reader of a pdf."""


class LoaderError(RuntimeError):
    """The file is of a kind the agent cannot read."""


class Reader:
    """A reader of one family of files.

    The reader says which suffixes are its own, and how to read them. The agent
    holds a list of readers and asks the list which one reads this file: a
    family of files that the agent does not know is a family the user may add,
    and nothing else in the agent has to change.
    """

    def __init__(
        self,
        kind: str,
        suffixes: tuple[str, ...],
        read: Callable[[Path, Any], document.Document],
    ) -> None:
        self.kind = kind
        """The kind of the files this reader reads: what the suffix says it is."""
        self.suffixes = tuple(suffixes)
        """The suffixes that are this reader's own."""
        self._read = read
        """The way the files of this family are read."""

    def reads(self, suffix: str) -> bool:
        """Whether this reader reads the files of that suffix."""
        return suffix.lower() in self.suffixes

    def read(self, path: Path, model: Any = None) -> document.Document:
        """The document of the file, and the notices of what was not read of it."""
        return self._read(path, model)


class _Text(html.parser.HTMLParser):
    """The words of an html file, without the tags.

    The tags are not the words of the document: they are the way the words
    were marked up. What the reader wants is the text, and the text of a
    paragraph ends where the paragraph ends.
    """

    BLOCK = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "pre"}
    """The tags that end a line of the text."""

    SKIP = {"script", "style"}
    """The tags whose content is not the text of the document."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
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


def _html(text: str) -> str:
    """The words of an html file: the text without the tags."""
    parser = _Text()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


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
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return table.grid([[table.cell(value) for value in row] for row in rows if any(value.strip() for value in row)])


def _pdf(path: Path, model: Any = None) -> document.Document:
    """The words of a pdf: its titles and its paragraphs.

    A pdf is a picture of a page, so the reader puts the lines back into the
    paragraphs the page meant. The reader of a pdf is not always installed:
    the extra `rag-agent-lite[pdf]` brings it, and the error says so instead
    of failing quietly.

    The model is the one that sees: the figures of the document are read by
    it, when there is one.
    """
    try:
        return pdf.read(path, model)
    except pdf.PdfError as error:
        raise LoaderError(str(error)) from error


def _office(path: Path, model: Any = None) -> document.Document:
    """The words of an office document: its words, marked for the chunker.

    The reader of the office is not always installed: the extra
    `rag-agent-lite[office]` brings it, and the error says so.
    """
    try:
        return office.read(path.suffix.lower(), path, model)
    except office.OfficeError as error:
        raise LoaderError(str(error)) from error


def _words(path: Path, model: Any = None) -> document.Document:
    """The words of a file of words: the text of it is the text."""
    return document.Document(_plain(path))


def _markup(path: Path, model: Any = None) -> document.Document:
    """The words of an html file: the text of it without the tags."""
    return document.Document(_html(_plain(path)))


def _rows(path: Path, model: Any = None) -> document.Document:
    """The words of a file of comma-separated values: a table of markdown."""
    return document.Document(_csv(path))


READERS: list[Reader] = [
    Reader(MARKDOWN, (".md", ".markdown"), _words),
    Reader(TEXT, (".txt",), _words),
    Reader(RST, (".rst",), _words),
    Reader(HTML, (".html", ".htm"), _markup),
    Reader(CSV, (".csv", ".tsv"), _rows),
    Reader(PDF, (".pdf",), _pdf),
    Reader(WORD, (".docx", ".docm", ".doc"), _office),
    Reader(EXCEL, (".xlsx", ".xlsm", ".xls"), _office),
    Reader(POWERPOINT, (".pptx", ".ppt"), _office),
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


def unregister(reader: Reader) -> None:
    """A reader leaves the readers of the agent.

    The reader is gone: the files it read are read by another reader, or by
    none of them — and the agent says which.
    """
    if reader in READERS:
        READERS.remove(reader)


def reader_of(path: Path | str) -> Reader | None:
    """The reader that reads this file, if the agent knows one."""
    suffix = Path(path).suffix.lower()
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


def read(path: Path | str, model: Any = None) -> document.Document:
    """A document of the disk: its words, and what could not be read of it.

    The words of a text file are its text. The words of an html file are its
    words. The words of an office document are its words, marked the way the
    chunker understands them. A file of a kind the agent does not know is an
    error with the name of the file in it.

    The reader that reads the file is the one the list of the readers says: a
    reader the user added reads the files it claims, like any other.

    The notices are the other half: a page of a pdf that is a scan, and a
    figure that no reader of words can read, are named there.

    The model is the one that sees: the figures of a pdf and the pictures of
    the office documents are read by it, when there is one, and what the
    calls cost travels with the document.
    """
    path = Path(path)
    reader = reader_of(path)
    if reader is None:
        raise LoaderError(f"the agent cannot read '{path.name}': the kind '{path.suffix or 'none'}' is not known")
    return reader.read(path, model)
