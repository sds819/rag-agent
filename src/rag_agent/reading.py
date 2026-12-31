"""The ruler of the reading: what a reading of a document must show.

The golden set of the questions measures the answers; this one measures the
reading. A document read badly is cut badly, and a piece cut badly is a piece
that no search can find.

The ruler measures the text of a reading and nothing else: the text of the
reader of the pdf, the text of the reader of the markdown, or the markdown of
another program — a layout model writes markdown too, so one file of facts
can measure it. That is the point: the question "should a pdf be read by a
layout model" is answered by two numbers under one ruler, not by taste.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from rag_agent import document, loader, words

TOLERANCE = 0.1
"""How far the number of the letters may be from the number of the document."""

ENDS = document.SENTENCE
"""The marks a sentence may end with: the same marks the reader of a pdf uses."""

TITLE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
"""A title of a reading: the readers write their titles like this."""

NOT_WORDS = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|>|#{1,6}\s|```)")
"""The lines that are not the words of a paragraph: a list, a quote, a title, code."""

PICTURE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
"""A picture in a markdown: the data of the picture, not the words of the document.

A layout model writes the picture of a page into its markdown, and the data
of it is not a word of the document. The ruler counts the words, so the
picture is taken away before the counting.
"""

EMPTY_TAG = re.compile(r"<[/]?[A-Za-z][^<>]*>\s*</[/]?[A-Za-z][^<>]*>")
"""An empty pair of tags in a markdown: an anchor with nothing in it."""

TAG = re.compile(r"<[/]?[A-Za-z][^<>]*>")
"""The tags of a html in a markdown: the marks of the html, not the words.

A program may write its tables in html. The tags are the marks of the html
and not the words of the document, so the words inside a cell have to join
again before the ruler looks for a sentence.

A tag begins with a letter: the `<` of a formula is not a tag, and taking
it for one would swallow the words of the document.
"""

HTML_TABLE = re.compile(r"<table\b|</table>", re.IGNORECASE)
"""The marks of a table in html: the table of a markdown may be in html too."""


@dataclass(frozen=True)
class Expectation:
    """What the reading of a document must show."""

    id: str
    document: str
    """The name of the file (the last part of the path)."""
    sha256: str = ""
    """The hash of the file the annotation was made against."""
    titles: tuple[str, ...] = ()
    """The titles of the document, in the order the document has them."""
    tables: int = 0
    """How many tables the document has."""
    sentences: tuple[str, ...] = ()
    """The sentences that must survive the reading."""
    letters: int = 0
    """How many letters the document has (the spaces do not count)."""
    breaks: int | None = 0
    """How many paragraphs may end in the middle of a sentence.

    Nothing is said about the breaks of a document when there is nothing to
    say: the breaks of a scan are the breaks the OCR program leaves, and
    two programs leave two different ones — the standard of a scan is not
    the document, it is the program (see §13.8).
    """


@dataclass(frozen=True)
class Reading:
    """What a reading says about itself."""

    text: str
    titles: tuple[str, ...]
    tables: int
    paragraphs: int
    breaks: int
    letters: int


@dataclass(frozen=True)
class Measurement:
    """What the ruler says about one reading."""

    id: str
    document: str
    here: bool
    """The document was found at all."""
    stale: bool
    """The file is not the one the annotation was made against."""
    ok: bool
    coverage: float
    missing: tuple[str, ...]
    titles_found: int
    titles_missing: tuple[str, ...]
    titles_extra: tuple[str, ...]
    titles_total: int
    order: bool
    tables: int
    tables_expected: int
    breaks: int
    breaks_allowed: int | None
    letters: int
    letters_expected: int


def bare(text: str) -> str:
    """The text without its spaces: the spaces of a reader are not its words.

    The marks of a table are not its words either: a reader writes the cells
    of a table with `|` between them, and the document has no such marks.
    """
    return "".join(text.split()).replace("|", "")


def folded(text: str) -> str:
    """The text without its spaces and without its case.

    A title is written in the case of the document, and the readers of the
    documents do not all keep the case of the document: the title is the same
    title.
    """
    return bare(text).casefold()


def of_text(text: str) -> Reading:
    """The reading of a text: its titles, its tables, its paragraphs.

    The readers of the agent write markdown: a title stands on a line of its
    own with `#` in front of it, a table is a run of lines that begin with
    `|`, and a paragraph is what stands between them. A paragraph ends where
    the text says it ends: at the empty line, at a title, at a table.

    A picture in the markdown is the data of a picture and not a word of the
    document, so it is taken away before anything is counted. The tags of a
    html are the marks of the html and not words, so they are taken away
    too, and a table in html is a table.
    """
    titles: list[str] = []
    tables = 0
    paragraphs: list[str] = []
    buffer: list[str] = []
    rows = False
    plain = TAG.sub(" ", EMPTY_TAG.sub("", PICTURE.sub("", text)))

    def close() -> None:
        """The paragraph that was being read is a paragraph now."""
        if buffer:
            paragraphs.append(" ".join(buffer))
            buffer.clear()

    inside = False
    for raw in text.split("\n"):
        if PICTURE.search(raw):
            continue
        marks = HTML_TABLE.findall(raw)
        if marks:
            for mark in marks:
                if mark.lower().startswith("<table"):
                    if not inside:
                        tables += 1
                        inside = True
                else:
                    inside = False
            continue
        if inside:
            continue
        line = TAG.sub(" ", EMPTY_TAG.sub("", raw))
        title = TITLE.match(line)
        if title:
            close()
            titles.append(title.group(1))
            continue
        if line.startswith("|"):
            close()
            if not rows:
                tables += 1
            rows = True
            continue
        rows = False
        if not line.strip():
            close()
            continue
        buffer.append(line.strip())
    close()
    letters = sum(1 for char in plain if not char.isspace())
    return Reading(
        text=plain,
        titles=tuple(titles),
        tables=tables,
        paragraphs=len(paragraphs),
        breaks=sum(1 for at in range(len(paragraphs)) if _cut_at(paragraphs, at)),
        letters=letters,
    )


def cut(paragraph: str) -> bool:
    """Whether a paragraph ends in the middle of a sentence.

    A paragraph that ends with a word may go on: the reader cut it in two.
    A paragraph that ends with a mark of a sentence is a whole paragraph,
    and a paragraph that ends with a bracket is a whole paragraph too: the
    bracket closes what came before it.
    """
    if NOT_WORDS.match(paragraph):
        """A list, a quote, a title or code is not a paragraph that was cut."""
        return False
    words = paragraph.rstrip()
    if not words:
        return False
    return words[-1].isalnum()


def goes_on(paragraph: str) -> bool:
    """Whether a paragraph begins like the middle of a sentence.

    A paragraph that begins with a small letter, a digit or a Chinese
    character is the rest of the paragraph before it.
    """
    text = paragraph.lstrip()
    if not text:
        return False
    first = text[0]
    return first.isdigit() or "a" <= first <= "z" or "一" <= first <= "鿿"


def _cut_at(paragraphs: list[str], at: int) -> bool:
    """Whether a paragraph was cut in two.

    A paragraph that ends with a word and whose next paragraph goes on was
    cut in two by the reader. A paragraph that ends with a word and whose
    next paragraph begins a new one is not cut: it is a title that the
    reader did not recognise, or a paragraph that ends where it should.
    """
    if not cut(paragraphs[at]):
        return False
    if at + 1 >= len(paragraphs):
        return False
    return goes_on(paragraphs[at + 1])


def measure(reading: Reading, expectation: Expectation) -> Measurement:
    """What the ruler says about a reading against the facts of a document."""
    text = bare(reading.text)
    missing = tuple(sentence for sentence in expectation.sentences if bare(sentence) not in text)
    wanted = len(expectation.sentences)
    coverage = 1.0 if not wanted else (wanted - len(missing)) / wanted
    titles_missing, order, titles_extra = _titles(reading.titles, expectation.titles)
    tables_ok = reading.tables >= expectation.tables
    breaks_ok = expectation.breaks is None or reading.breaks <= expectation.breaks
    letters_ok = True
    if expectation.letters:
        room = expectation.letters * TOLERANCE
        letters_ok = abs(reading.letters - expectation.letters) <= room
    ok = not missing and not titles_missing and order and tables_ok and breaks_ok and letters_ok
    return Measurement(
        id=expectation.id,
        document=expectation.document,
        here=True,
        stale=False,
        ok=ok,
        coverage=coverage,
        missing=missing,
        titles_found=len(expectation.titles) - len(titles_missing),
        titles_missing=tuple(titles_missing),
        titles_extra=tuple(titles_extra),
        titles_total=len(expectation.titles),
        order=order,
        tables=reading.tables,
        tables_expected=expectation.tables,
        breaks=reading.breaks,
        breaks_allowed=expectation.breaks,
        letters=reading.letters,
        letters_expected=expectation.letters,
    )


def _titles(reading: tuple[str, ...], wanted: tuple[str, ...]) -> tuple[list[str], bool, list[str]]:
    """The titles of the document that the reading does not have, and the order.

    A title of the document that the reading does not have is a title the
    reader lost. The titles that are there must come in the order of the
    document: a reader that read two columns the wrong way round has all the
    titles and none of the order. The titles the reading has and the document
    does not are the marks of the cover and the stamps of the margin: they
    are not a title of the document, and the report says how many there are.
    """
    held = [folded(title) for title in reading]
    missing: list[str] = []
    places: list[int] = []
    for title in wanted:
        key = folded(title)
        if key in held:
            places.append(held.index(key))
        else:
            missing.append(title)
    extra = [title for title in reading if folded(title) not in {folded(one) for one in wanted}]
    return missing, places == sorted(places), extra


def load_golden(path: str | Path) -> list[Expectation]:
    """The golden set of the readings: the facts of the documents."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    items = data.get("items") or []
    found: list[Expectation] = []
    for item in items:
        found.append(
            Expectation(
                id=str(item.get("id") or ""),
                document=str(item.get("document") or ""),
                sha256=str(item.get("sha256") or ""),
                titles=tuple(str(title) for title in item.get("titles") or ()),
                tables=int(item.get("tables") or 0),
                sentences=tuple(str(sentence) for sentence in item.get("sentences") or ()),
                letters=int(item.get("letters") or 0),
                breaks=_breaks_of(item),
            )
        )
    return found


def _breaks_of(item: dict[str, Any]) -> int | None:
    """The breaks the annotation allows: nothing said is nothing judged.

    A number says how many paragraphs may be cut in half. Nothing at all is
    said when the document has no facts about it — the breaks of a scan are
    the breaks the OCR program leaves, and they are not the words of the
    document (§13.8).
    """
    raw = item.get("breaks", 0)
    if raw is None:
        return None
    return int(raw)


def of_file(path: Path, document: str) -> str:
    """The reading of a file: the reader of the agent reads it, or it is one.

    A file whose name is not the name of the document is the reading of
    another program: a layout model writes markdown, and that markdown is
    measured as it is written down.
    """
    if path.suffix.lower() == Path(document).suffix.lower():
        return loader.read(path).text
    return path.read_text(encoding="utf-8", errors="replace")


def file_of(corpus: Path, document: str) -> Path | None:
    """The file of a document: the file itself, or the markdown of another reader."""
    exact = corpus / document
    if exact.is_file():
        return exact
    other = corpus / f"{Path(document).stem}.md"
    if other.is_file():
        return other
    return None


def sha256_of(path: Path) -> str:
    """The hash of a file: the sentinel of an annotation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(expectations: list[Expectation], corpus: str | Path) -> list[Measurement]:
    """The measurements of a folder of documents.

    A document that is not in the folder is not measured: it is not a failure
    and it is not a pass. The golden set holds the books of the user, and the
    books of the user are not in the folder of the project.
    """
    folder = Path(corpus)
    found: list[Measurement] = []
    for expectation in expectations:
        path = file_of(folder, expectation.document)
        if path is None:
            found.append(_absent(expectation))
            continue
        reading = of_text(of_file(path, expectation.document))
        measurement = measure(reading, expectation)
        stale = False
        if expectation.sha256 and path.suffix.lower() == Path(expectation.document).suffix.lower():
            stale = sha256_of(path) != expectation.sha256
        found.append(replace(measurement, stale=stale, ok=measurement.ok and not stale))
    return found


def _absent(expectation: Expectation) -> Measurement:
    """The measurement of a document that is not here."""
    return Measurement(
        id=expectation.id,
        document=expectation.document,
        here=False,
        stale=False,
        ok=False,
        coverage=0.0,
        missing=expectation.sentences,
        titles_found=0,
        titles_missing=expectation.titles,
        titles_extra=(),
        titles_total=len(expectation.titles),
        order=False,
        tables=0,
        tables_expected=expectation.tables,
        breaks=0,
        breaks_allowed=expectation.breaks,
        letters=0,
        letters_expected=expectation.letters,
    )


def table(measurements: list[Measurement], language: str = "en") -> str:
    """The measurements as a table of text: one row per document."""
    head = (
        words.text("the_document", language),
        words.text("the_sentences_that_stayed", language),
        words.text("the_titles", language),
        words.text("the_tables", language),
        words.text("the_breaks", language),
        words.text("the_letters", language),
        "",
    )
    rows: list[tuple[str, ...]] = [head]
    for measurement in measurements:
        if not measurement.here:
            rows.append(
                (
                    measurement.document,
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    words.text("the_document_is_not_here", language),
                )
            )
            continue
        titles = f"{measurement.titles_found}/{measurement.titles_total}"
        mark = words.text("the_reading_is_right" if measurement.ok else "the_reading_is_wrong", language)
        rows.append(
            (
                measurement.document,
                f"{measurement.coverage:.3f}",
                titles,
                f"{measurement.tables}/{measurement.tables_expected}",
                f"{measurement.breaks}/{measurement.breaks_allowed if measurement.breaks_allowed is not None else '-'}",
                f"{measurement.letters}/{measurement.letters_expected}",
                mark,
            )
        )
    widths = [max(width_of(row[at]) for row in rows) for at in range(len(head))]
    lines = []
    for at, row in enumerate(rows):
        cells = [pad(cell, widths[number]) for number, cell in enumerate(row)]
        lines.append("  ".join(cells).rstrip())
        if at == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def width_of(text: str) -> int:
    """The width of a text on the page: a Chinese letter is two places wide."""
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)


def pad(text: str, width: int) -> str:
    """A text that stands in a column of the page."""
    return text + " " * max(0, width - width_of(text))


def words_of(measurement: Measurement) -> dict[str, Any]:
    """The measurement as a file: the numbers, and the names of what is missing."""
    return {
        "id": measurement.id,
        "document": measurement.document,
        "here": measurement.here,
        "stale": measurement.stale,
        "ok": measurement.ok,
        "coverage": measurement.coverage,
        "missing": list(measurement.missing),
        "titles_found": measurement.titles_found,
        "titles_missing": list(measurement.titles_missing),
        "titles_extra": list(measurement.titles_extra),
        "titles_total": measurement.titles_total,
        "order": measurement.order,
        "tables": measurement.tables,
        "tables_expected": measurement.tables_expected,
        "breaks": measurement.breaks,
        "breaks_allowed": measurement.breaks_allowed,
        "letters": measurement.letters,
        "letters_expected": measurement.letters_expected,
    }
