"""The loader: how a file of the disk becomes the text of a document.

Every kind of file has its own reader: the ones of the office live in
`office.py`, the rest live here. A kind the agent does not know is not a
silence: it is an error that says which file and which kind, because a file
the user asked for is a file the user meant.

A pdf is not always there: it needs the extra `rag-agent-lite[pdf]`, and the
error says so. The office documents need the extra `rag-agent-lite[office]`,
and the error says that too. The old formats of the office (`.doc`, `.ppt`)
need the office itself — LibreOffice — which the agent looks for, and names
when it is not there.
"""

from __future__ import annotations

import csv
import html.parser
import io
from pathlib import Path

from rag_agent import office, table

MARKDOWN = "markdown"
TEXT = "text"
RST = "rst"
HTML = "html"
CSV = "csv"
PDF = "pdf"
WORD = "word"
EXCEL = "excel"
POWERPOINT = "powerpoint"

SUFFIXES: dict[str, str] = {
    ".md": MARKDOWN,
    ".markdown": MARKDOWN,
    ".txt": TEXT,
    ".rst": RST,
    ".html": HTML,
    ".htm": HTML,
    ".csv": CSV,
    ".tsv": CSV,
    ".pdf": PDF,
    ".docx": WORD,
    ".docm": WORD,
    ".doc": WORD,
    ".xlsx": EXCEL,
    ".xlsm": EXCEL,
    ".xls": EXCEL,
    ".pptx": POWERPOINT,
    ".ppt": POWERPOINT,
}
"""The kind of every suffix the agent reads."""

PDF_EXTRA = "pip install 'rag-agent-lite[pdf]'"
"""The words that say how to get the reader of a pdf."""


class LoaderError(RuntimeError):
    """The file is of a kind the agent cannot read."""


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


def _pdf(path: Path) -> str:
    """The words of a pdf: the pages, one after the other.

    The reader of a pdf is not always installed: the extra `rag-agent-lite[pdf]`
    brings it, and the error says so instead of failing quietly.
    """
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise LoaderError(f"a pdf needs the extra: {PDF_EXTRA}") from error
    try:
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as error:
        raise LoaderError(f"'{path.name}' is not a readable pdf: {error}") from error


def kind_of(path: Path | str) -> str:
    """The kind of a file: what its suffix says it is."""
    suffix = Path(path).suffix.lower()
    return SUFFIXES.get(suffix, "")


def supports(path: Path | str) -> bool:
    """Whether the agent knows how to read this file."""
    return bool(kind_of(path))


def kinds() -> dict[str, str]:
    """The suffixes the agent reads, and the kind of each of them."""
    return dict(SUFFIXES)


def accept() -> str:
    """The suffixes the agent reads, as the picker of a browser is told.

    The browser filters the files it offers with this: the user chooses a
    document the agent can read, instead of finding out afterwards that the
    document cannot be read.
    """
    return ",".join(sorted(SUFFIXES))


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


def read(path: Path | str) -> str:
    """The text of a file of the disk.

    The text of a text file is its text. The text of an html file is its
    words. The text of an office document is its words, marked the way the
    chunker understands them. A file of a kind the agent does not know is an
    error with the name of the file in it.
    """
    path = Path(path)
    kind = kind_of(path)
    if kind == PDF:
        return _pdf(path)
    if kind == HTML:
        raw = _plain(path)
        return _html(raw)
    if kind == CSV:
        return _csv(path)
    if kind in (MARKDOWN, TEXT, RST):
        return _plain(path)
    if kind in (WORD, EXCEL, POWERPOINT):
        try:
            return office.read(path.suffix.lower(), path)
        except office.OfficeError as error:
            raise LoaderError(str(error)) from error
    raise LoaderError(f"the agent cannot read '{path.name}': the kind '{path.suffix or 'none'}' is not known")
