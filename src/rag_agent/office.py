"""The readers of the office documents: the words of a word, a sheet and a slide.

The agent reads the modern formats of the office: the `.docx`, the `.xlsx` and
the `.pptx`. What they have in common is that they are a zip of xml, and what
the agent wants from them is what it wants from a markdown file: the words,
marked the way the chunker understands them — a heading, a list, a table.

The pictures of these documents are read too, by the model that sees
(`vision.py`): what it says about a picture becomes words of the document,
the same way it does in a pdf. A picture that cannot be read keeps its mark,
and the notice of the document says why.

The chart of a sheet is read with the sheet (`chart.py`): a chart points at the
cells that hold its numbers, and those cells are the words of the sheet. The
numbers of a chart are words of the document, and a search finds them.

The old binary formats (`.doc`, `.ppt`) are read by the office itself: it
opens the file and writes the new one, and the reader of the new one reads
the result. What the office does to the tables of an old document is the
office's business.

A document may carry files of their own: a sheet in a word document, a pdf in
a slide. The reader of the kind of the file reads it, and the words of the
object are the words of the document that carries it. An object that cannot be
read is said: it is not a silence.
"""

from __future__ import annotations

import datetime
import importlib
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from rag_agent import chart, convert, document, ole, pdf, scan, table, vision
from rag_agent.protocols import Usage

OFFICE_EXTRA = "pip install 'rag-agent-lite[office]'"
"""The words that say how to get the readers of the office."""

LEGACY_MODULES = {".doc": "docx", ".ppt": "pptx"}
"""The old binary formats, and the format the office writes them in."""

MAX_ROWS = 2000
"""How many rows of a sheet are read: a sheet of a million rows is a data file, not a document."""

MAX_COLS = 100
"""How many columns of a sheet are read."""

HEADING = re.compile(r"^(?:heading|标题|見出し)\s*(\d+)$", re.IGNORECASE)
"""The name of a heading, in the languages a word document is written in."""

WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MATH_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
"""The formulas of a word document (OMML): a thing of their own."""
"""The namespace of the xml of a word document."""

DRAWING_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
"""The namespace of the drawing of the office."""

CHART_URI = "http://schemas.openxmlformats.org/drawingml/2006/chart"
"""The drawing of a chart."""

PICTURE_URI = "http://schemas.openxmlformats.org/drawingml/2006/picture"
"""The drawing of a picture."""

SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
"""The namespace of the xml of a sheet."""

REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
DIAGRAM_NS = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
DRAWING_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
"""The namespace of the id of a relationship."""

VML_NS = "{urn:schemas-microsoft-com:vml}"
"""The namespace of the old drawing of the office."""

PRESENTATION_NS = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
"""The namespace of the xml of a slide show."""

DEPTH = 2
"""How deep the objects inside objects are read: a file that holds itself
does not make the reader read forever."""

IMAGE = vision.MARK
"""The mark of a picture: it has no words, and the reader says where it is."""

CHART = "[chart]"
"""The mark of a chart: its numbers are read as the words of the page."""

VALIDATIONS = {
    "list": "the value must be one of",
    "whole": "the number must be",
    "decimal": "the number must be",
    "date": "the date must be",
    "time": "the time must be",
    "textLength": "the length of the text must be",
    "custom": "the value must follow the rule",
}
"""What a rule of a cell says, by the kind of the rule."""

OPERATORS = {
    "between": "between {} and {}",
    "notBetween": "not between {} and {}",
    "equal": "{}",
    "notEqual": "not {}",
    "greaterThan": "more than {}",
    "lessThan": "less than {}",
    "greaterThanOrEqual": "not less than {}",
    "lessThanOrEqual": "not more than {}",
}
"""How a rule of a cell says it, by the way the rule compares."""


class OfficeError(RuntimeError):
    """The office file cannot be read, and the agent says why."""


def _level(style: Any) -> int:
    """The level of a heading, and zero when the paragraph is not a heading.

    The name of a style is the name of the language of the word: a document
    written in Chinese says "标题 1" and not "Heading 1". The id of the style
    does not change with the language of the interface, and the name is only
    read as a second way.
    """
    for candidate in (getattr(style, "style_id", "") or "", getattr(style, "name", "") or ""):
        found = HEADING.match(str(candidate).strip())
        if found:
            return int(found.group(1))
    name = str(getattr(style, "name", "") or "").strip().lower()
    if name == "title":
        return 1
    if name == "subtitle":
        return 2
    return 0


def _listed(paragraph: Any) -> bool:
    """Whether the paragraph is an item of a list."""
    properties = paragraph._p.pPr
    if properties is not None and properties.numPr is not None:
        return True
    style_id = str(getattr(paragraph.style, "style_id", "") or "")
    return style_id.startswith("List")


@dataclass
class _Counting:
    """The counting of the lists of a document: what every list has said.

    The lists of a document are counted by a part of the file of their own
    (`word/numbering.xml`): every list says where it starts, how it writes
    its numbers and what it puts around them. The paragraph says which list
    it belongs to and at which level of it.
    """

    numbering: dict[str, dict[int, tuple[int, str, str]]]
    """The lists of the document: for every list and every level, the first
    number, the way the number is written and the pattern around it."""

    counters: dict[str, dict[int, int]] = field(default_factory=dict)
    """The numbers the lists have said so far."""


def _numbering_of(path: Path) -> dict[str, dict[int, tuple[int, str, str]]]:
    """The numbering of the lists of a word document: how every list counts."""
    found: dict[str, dict[int, tuple[int, str, str]]] = {}
    try:
        with zipfile.ZipFile(path) as room:
            if "word/numbering.xml" not in room.namelist():
                return found
            root = ElementTree.fromstring(room.read("word/numbering.xml"))
    except Exception:  # noqa: BLE001 - a document without lists has no numbering
        return found
    abstract: dict[str, dict[int, tuple[int, str, str]]] = {}
    for definition in root.iter(f"{WORD_NS}abstractNum"):
        identifier = str(definition.get(f"{WORD_NS}abstractNumId") or "")
        levels: dict[int, tuple[int, str, str]] = {}
        for level in definition.iter(f"{WORD_NS}lvl"):
            index = int(level.get(f"{WORD_NS}ilvl") or 0)
            start, kind, pattern = 1, "decimal", ""
            for child in level:
                name = str(child.tag).rsplit("}", 1)[-1]
                if name == "start":
                    start = int(child.get(f"{WORD_NS}val") or 1)
                elif name == "numFmt":
                    kind = str(child.get(f"{WORD_NS}val") or "decimal")
                elif name == "lvlText":
                    pattern = str(child.get(f"{WORD_NS}val") or "")
            levels[index] = (start, kind, pattern)
        abstract[identifier] = levels
    for number in root.iter(f"{WORD_NS}num"):
        identifier = str(number.get(f"{WORD_NS}numId") or "")
        target = ""
        for child in number:
            if str(child.tag).rsplit("}", 1)[-1] == "abstractNumId":
                target = str(child.get(f"{WORD_NS}val") or "")
        if target in abstract:
            found[identifier] = abstract[target]
    return found


def _num_pr_of(paragraph: Any) -> Any:
    """The numbering of a paragraph: its own, or the one of its style.

    A paragraph of a list may say which list it belongs to, and a paragraph
    that takes the numbering from its style says nothing at all.
    """
    properties = getattr(paragraph._p, "pPr", None)
    if properties is not None and properties.numPr is not None:
        return properties.numPr
    try:
        properties = getattr(paragraph.style.element, "pPr", None)
    except Exception:  # noqa: BLE001 - a paragraph without a style has no numbering
        return None
    if properties is not None and properties.numPr is not None:
        return properties.numPr
    return None


def _roman_of(number: int) -> str:
    """The number of a list that counts in roman numbers."""
    if number < 1:
        return str(number)
    parts: tuple[tuple[int, str], ...] = (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    )
    words = ""
    for value, letters in parts:
        while number >= value:
            words += letters
            number -= value
    return words


def _counted_of(counting: _Counting, paragraph: Any) -> str:
    """The number of a paragraph of a list: the way the list counts.

    The number is counted as the document counts it: the list says where it
    starts, and the lists below a list start over when the list above them
    does.
    """
    numbering = _num_pr_of(paragraph)
    if numbering is None:
        return ""
    try:
        identifier = str(numbering.numId.val)
    except Exception:  # noqa: BLE001 - a paragraph without a list has no number
        return ""
    level = 0
    try:
        level = int(numbering.ilvl.val or 0)
    except Exception:
        level = 0
    levels = counting.numbering.get(identifier)
    if not levels or level not in levels:
        return ""
    start, kind, pattern = levels[level]
    if kind == "bullet":
        """A bullet is a mark and not a number: the list says it itself."""
        return ""
    counters = counting.counters.setdefault(identifier, {})
    for deeper in [key for key in counters if key > level]:
        """The lists below start over when the list above them does."""
        counters.pop(deeper)
    counters[level] = counters.get(level, start - 1) + 1
    if not pattern:
        return ""
    words = pattern
    for depth in sorted(counters):
        count = counters[depth]
        way = levels.get(depth, (1, "decimal", ""))[1]
        words = words.replace(f"%{depth + 1}", _written_of(count, way))
    return words.strip()


def _written_of(count: int, kind: str) -> str:
    """The number of a list, as the list writes it."""
    if kind == "lowerLetter":
        return chr(ord("a") + (count - 1) % 26)
    if kind == "upperLetter":
        return chr(ord("A") + (count - 1) % 26)
    if kind == "lowerRoman":
        return _roman_of(count).lower()
    if kind == "upperRoman":
        return _roman_of(count)
    return str(count)


@dataclass
class _Thing:
    """A thing of a paragraph that has no words: a chart, or a picture."""

    mark: str
    """The mark of it: the reader says where it stands."""

    picture: bytes = b""
    """The bytes of it, when it is a picture."""

    mime: str = ""
    """The kind of the picture it is."""

    chart: bytes = b""
    """The bytes of it, when it is a chart: the xml of the chart."""


@dataclass
class _Figures:
    """The pictures of a document, and what the model that sees said of them.

    The model is asked once for each picture, and what it says becomes words
    of the document. A picture that could not be read keeps its mark, and the
    reason is said: the model that was missing, or the model that refused.
    """

    model: Any = None
    """The model that sees: the one that is asked about the pictures."""

    usage: Usage = field(default_factory=Usage)
    """What the reading of the pictures cost."""

    reason: str = ""
    """Why a picture was not read, when the reader knows: a code of the house."""

    asked: int = 0
    """How many pictures the document has."""

    seen: int = 0
    """How many of them the model that sees read."""

    unreadable: int = 0
    """The objects the document carries that could not be read.

    An object that cannot be read is not a silence: the notice of the
    document says how many there were.
    """

    def say(self, thing: _Thing) -> str:
        """The words of a thing, or its mark when there are no words."""
        if thing.mark != IMAGE:
            return thing.mark
        self.asked += 1
        words, spent, why = vision.of(self.model, thing.picture, thing.mime)
        if not words:
            self.reason = self.reason or why
            return thing.mark
        self.usage = self.usage + spent
        self.seen += 1
        return f"{thing.mark}: {words}"


def _id_of(element: Any) -> str:
    """The id of the relationship of a picture: the way to its bytes.

    The picture of a paragraph is a part of the file of its own — `word/media/…`,
    `ppt/media/…` — and the paragraph says which one it is by the id of a
    relationship. The old drawing of the office says it in another way, and
    both are read here.
    """
    for blip in element.findall(f".//{DRAWING_NS}blip"):
        found = str(blip.get(f"{{{REL_NS}}}embed", "") or "")
        if found:
            return found
    for image in element.findall(f".//{VML_NS}imagedata"):
        found = str(image.get(f"{{{REL_NS}}}id", "") or "")
        if found:
            return found
    return ""


def _blob_of(part: Any, identifier: str) -> tuple[bytes, str]:
    """The bytes of a picture of a part of the document, and the kind of it."""
    if not identifier or part is None:
        return b"", ""
    try:
        related = part.related_parts[identifier]
    except Exception:  # noqa: BLE001 - a picture that cannot be found has no bytes
        return b"", ""
    try:
        return bytes(related.blob), str(related.content_type or "")
    except Exception:  # noqa: BLE001 - a picture that cannot be read has no bytes
        return b"", ""


def _chart_id_of(element: Any) -> str:
    """The id of the relationship of a chart: the way to its part.

    A chart of a word document is a part of the file of its own — `word/charts/…`
    — and the paragraph says which one it is by the id of a relationship, the
    same way a picture says it.
    """
    for node in element.findall(f".//{{{chart.CHART_NS}}}chart"):
        found = str(node.get(f"{{{REL_NS}}}id", "") or "")
        if found:
            return found
    return ""


def _things_of(element: Any, part: Any) -> list[_Thing]:
    """The things of a paragraph that have no words.

    A picture and a chart are not words: the reader says that they are there,
    because a document that leaves them out looks as if they had never been
    in it. The mark of a chart is the mark of a picture — what is inside it
    is not read.
    """
    found: list[_Thing] = []
    if element is None:
        return found
    for drawing in element.findall(f".//{DRAWING_NS}graphicData"):
        uri = drawing.get("uri", "")
        if uri == CHART_URI:
            found.append(_Thing(CHART, chart=_blob_of(part, _chart_id_of(drawing))[0]))
        elif uri == PICTURE_URI:
            picture, mime = _blob_of(part, _id_of(drawing))
            found.append(_Thing(IMAGE, picture, mime))
    for pict in element.findall(f".//{WORD_NS}pict"):
        picture, mime = _blob_of(part, _id_of(pict))
        found.append(_Thing(IMAGE, picture, mime))
    return found


def _chart_words(thing: _Thing) -> str:
    """The words of a chart: its title, its shape and its numbers.

    The chart of a word document or of a slide is a part of the file of its
    own, and it keeps a copy of its numbers — so the numbers are read, the
    same way the numbers of a chart of a sheet are read. A chart that says
    nothing keeps its mark.
    """
    if not thing.chart:
        return CHART
    words = chart.read(thing.chart, {})
    return f"{CHART} {words}" if words else CHART


def _plain(part: str) -> bool:
    """Whether the part is a paragraph of words, and not a table or a title."""
    return bool(part.strip()) and not part.startswith("#") and "|" not in part


def _fold(parts: list[str]) -> list[str]:
    """The mark of a picture rides with the words it belongs to.

    A mark that stands alone is a piece of its own: it says "there is a
    picture here" and nothing else, and a search can find it on its own. It
    is better that the words near it carry it.
    """
    folded: list[str] = []
    for part in parts:
        if part in (IMAGE, CHART):
            if folded and _plain(folded[-1]):
                folded[-1] = f"{folded[-1]} {part}"
                continue
            folded.append(part)
            continue
        if folded and folded[-1] in (IMAGE, CHART) and _plain(part):
            folded[-1] = f"{folded[-1]} {part}"
            continue
        folded.append(part)
    return folded


def _hidden_of(paragraph: Any) -> str:
    """The words of a paragraph that are not in its runs.

    A paragraph may hold words that are not in its runs: the words a writer
    inserted and left there, and the words a field shows (the page number of
    a footer, the date of a letter). A reader that looks only at the runs
    misses them, and the document looks as if they had never been written.

    The words that were taken away are not read: they are not in the
    document any more.
    """
    element = getattr(paragraph, "_p", None)
    if element is None:
        return ""
    words: list[str] = []
    for kind in ("ins", "fldSimple", "sdt"):
        for part in element.findall(f"{WORD_NS}{kind}"):
            for run in part.findall(f"{WORD_NS}r"):
                text = "".join(node.text or "" for node in run.findall(f"{WORD_NS}t")).strip()
                if text:
                    words.append(text)
    return " ".join(words)


def _text_boxes_of(element: Any) -> list[str]:
    """The words of the text boxes of a paragraph.

    A text box is a shape that holds words: the words are in the shape, and
    not in the paragraphs of the body. A reader that looks only at the
    paragraphs misses them, and a document that loses them looks as if they
    had never been written.
    """
    found: list[str] = []
    if element is None:
        return found
    for box in element.findall(f".//{WORD_NS}txbxContent"):
        for paragraph in box.findall(f"{WORD_NS}p"):
            words = "".join(node.text or "" for node in paragraph.iter(f"{WORD_NS}t")).strip()
            if words:
                found.append(words)
    return found


def _formula_of(element: Any) -> str:
    """The words of a formula: the way it is written, as far as it can be.

    A formula is a tree, and the tree says what the formula is: a number
    over another is a fraction, a letter with a small one after it is raised
    to a power. The words are read that way, so that a formula that is
    searched for is the formula as it was written.
    """
    name = str(element.tag).rsplit("}", 1)[-1]
    if name == "t":
        return str(element.text or "")
    parts = list(element)
    if name == "f" and len(parts) >= 2:
        """A fraction: the number over the other."""
        return f"{_formula_of(parts[0])}/{_formula_of(parts[1])}"
    if name == "sSup" and len(parts) >= 2:
        """A power: the letter and what it is raised to."""
        return f"{_formula_of(parts[0])}^{_formula_of(parts[1])}"
    if name == "sSub" and len(parts) >= 2:
        """An index: the letter and what it counts."""
        return f"{_formula_of(parts[0])}_{_formula_of(parts[1])}"
    if name == "rad":
        """A root: what is under it."""
        return "√" + "".join(_formula_of(part) for part in parts[1:])
    return "".join(_formula_of(part) for part in parts)


def _formulas_of(element: Any) -> list[str]:
    """The words of the formulas of a paragraph.

    A formula in a word document is neither a word nor a picture: it is a
    thing of its own (OMML), and the letters of it live in the nodes of the
    formula. A reader that looks only at the paragraphs of the document does
    not see it at all.
    """
    found: list[str] = []
    if element is None:
        return found
    for formula in element.findall(f".//{MATH_NS}oMath"):
        words = _formula_of(formula).strip()
        if words:
            found.append(words)
    return found


def _paragraph(paragraph: Any, part: Any, figures: _Figures, counting: _Counting) -> list[str]:
    """One paragraph of a word document, as the words of a markdown file.

    A picture that the model that sees read becomes a block of its own: what
    the model said about it is words of the document, and a paragraph of the
    document is not a place for a picture of it. The numbers of a chart are
    words of the document too, and they are a block of their own.
    """
    text = " ".join(part for part in (str(paragraph.text or "").strip(), _hidden_of(paragraph)) if part)
    marks: list[str] = []
    said: list[str] = []
    for thing in _things_of(getattr(paragraph, "_p", None), part):
        if thing.mark == CHART:
            words = _chart_words(thing)
        else:
            words = figures.say(thing)
        if words == thing.mark:
            marks.append(words)
        else:
            said.append(words)
    boxes = _text_boxes_of(getattr(paragraph, "_p", None))
    formulas = _formulas_of(getattr(paragraph, "_p", None))
    if not text and not marks and not said and not boxes and not formulas:
        return []
    level = _level(paragraph.style)
    if text and level:
        text = f"{'#' * min(level, 6)} {text}"
    elif text and _listed(paragraph):
        number = _counted_of(counting, paragraph)
        text = f"{number} {text}" if number else f"- {text}"
    if marks:
        text = f"{text} {' '.join(marks)}".strip()
    parts = [text] if text else []
    parts.extend(said)
    parts.extend(boxes)
    parts.extend(formulas)
    return parts


def _words_of_cell(cell: Any) -> str:
    """The words of a cell of a table, and of the tables inside it.

    A table inside a cell holds words: they are words of the cell that holds
    it, and a reader that looks only at the paragraphs of the cell loses
    them. The rows of the table inside are read with the cell, row by row.
    """
    words = str(cell.text or "").strip()
    for nested in getattr(cell, "tables", []):
        for row in _rows_of_table(nested):
            line = ", ".join(part for part in row if part)
            if line:
                words = f"{words} {line}".strip()
    return words


def _rows_of_table(table_object: Any) -> list[list[str]]:
    """The rows of cells of a table, as they are.

    A cell that is merged into its neighbour is one cell and not several:
    the reader of the office gives it back once for every column it covers,
    and the words of it are written once.
    """
    rows: list[list[str]] = []
    for row in table_object.rows:
        cells: list[str] = []
        seen: list[Any] = []
        for cell in row.cells:
            if any(cell is other for other in seen):
                """The cell is the one of the column before: it is written already."""
                continue
            seen.append(cell)
            cells.append(table.cell(_words_of_cell(cell)))
        rows.append(cells)
    return rows


def _value(value: Any) -> str:
    """The value of a cell of a sheet, as a word."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return str(value)


def _words_of(part: Any) -> list[str]:
    """The words of a part of the pages of a document: a header, a footer.

    A part that is not there, or that is the one of the section before, has
    no words of its own.
    """
    try:
        if part.is_linked_to_previous:
            """The part is the one of the section before: its words are read already."""
            return []
        found: list[str] = []
        for paragraph in part.paragraphs:
            words = str(paragraph.text or "").strip()
            if words:
                found.append(words)
        return found
    except Exception:  # noqa: BLE001 - a part that cannot be read has no words
        return []


def _around_of(word: Any) -> list[str]:
    """The words around the words: the header, the footer and the notes.

    A word document keeps the header and the footer of its pages in parts of
    the file of their own, and the note at the foot of a page in a third
    one. They are words of the document — the name of the chapter, the
    address of the publisher — and a reader that looks only at the body of
    the document misses them.

    They are read once: the header of a document is one header, and not one
    header for every page.
    """
    headers: list[str] = []
    footers: list[str] = []
    try:
        for section in word.sections:
            for header in (section.header, section.first_page_header, section.even_page_header):
                headers.extend(_words_of(header))
            for footer in (section.footer, section.first_page_footer, section.even_page_footer):
                footers.extend(_words_of(footer))
    except Exception:  # noqa: BLE001 - a document without sections has no words around it
        return []
    parts: list[str] = []
    if headers:
        parts.append("## header\n\n" + "\n\n".join(headers))
    if footers:
        parts.append("## footer\n\n" + "\n\n".join(footers))
    return parts


def _notes_of(path: Path) -> dict[str, list[str]]:
    """The notes of a word document: the notes at the foot of the pages and
    the remarks in the margins.

    They are parts of the file of their own — the way the chart of it is —
    and they are read from there. The notes that are not notes (the
    separators of them) are left out.
    """
    found: dict[str, list[str]] = {}
    parts = (
        ("word/footnotes.xml", "footnote", "notes"),
        ("word/endnotes.xml", "endnote", "notes"),
        ("word/comments.xml", "comment", "comments"),
    )
    try:
        with zipfile.ZipFile(path) as room:
            names = room.namelist()
            for name, tag, kind in parts:
                if name not in names:
                    continue
                root = ElementTree.fromstring(room.read(name))
                for note in root.iter(f"{WORD_NS}{tag}"):
                    if note.get(f"{WORD_NS}type"):
                        """The separator of the notes is not a note."""
                        continue
                    words: list[str] = []
                    for paragraph in note.iter(f"{WORD_NS}p"):
                        text = "".join(node.text or "" for node in paragraph.iter(f"{WORD_NS}t")).strip()
                        if text:
                            words.append(text)
                    if words:
                        found.setdefault(kind, []).append(" ".join(words))
    except Exception:  # noqa: BLE001 - a document without notes has no notes
        return {}
    return found


def _docx(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of a word document: the paragraphs, the lists and the tables.

    The paragraphs and the tables keep the order they have in the document: the
    chunker cuts the text where the structure says, and the structure is the
    order of the document.

    The words around the words — the header, the footer and the notes at the
    foot of the pages — come last: they are not part of the flow of the body,
    and a document that is read from the top down says them at the end. The
    files the document carries come last too: they are not in the flow of the
    body either.
    """
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as error:
        raise OfficeError(f"a docx needs the extra: {OFFICE_EXTRA}") from error
    try:
        word = Document(str(path))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable docx: {error}") from error
    parts: list[str] = []
    counting = _Counting(_numbering_of(path))
    try:
        for child in word.element.body.iterchildren():
            if child.tag == WORD_NS + "p":
                parts.extend(_paragraph(Paragraph(child, word), word.part, figures, counting))
            elif child.tag == WORD_NS + "tbl":
                parts.append(table.grid(_rows_of_table(Table(child, word))))
            elif child.tag == WORD_NS + "sdt":
                """A content control holds words: they are not in the flow of
                the body, they are in the control."""
                for held in child.iter(f"{WORD_NS}p"):
                    parts.extend(_paragraph(Paragraph(held, word), word.part, figures, counting))
                for held in child.iter(f"{WORD_NS}tbl"):
                    parts.append(table.grid(_rows_of_table(Table(held, word))))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable docx: {error}") from error
    parts.extend(_around_of(word))
    notes = _notes_of(path)
    for kind, words in notes.items():
        parts.append(f"## {kind}\n\n" + "\n\n".join(words))
    for carried in _carried_of(path, figures, depth):
        parts.append(f"### embedded\n\n{document.deeper(carried)}")
    return "\n\n".join(part for part in _fold(parts) if part)


def _resolve(target: str, base: str) -> str:
    """The name of a part of the file, from the target of a relationship.

    A target says where a part of the file is: sometimes from the root of the
    file (`/xl/charts/chart1.xml`), sometimes from the part that holds the
    relationship (`../charts/chart1.xml`). Both are the same part.
    """
    text = str(target or "").strip()
    if text.startswith("/"):
        return text.lstrip("/")
    folder = base.rpartition("/")[0]
    parts: list[str] = []
    for piece in [*folder.split("/"), *text.split("/")]:
        if piece in ("", "."):
            continue
        if piece == "..":
            if parts:
                parts.pop()
            continue
        parts.append(piece)
    return "/".join(parts)


@dataclass
class _Drawings:
    """What is drawn on a sheet of a book: the charts and the pictures."""

    charts: list[bytes] = field(default_factory=list)
    """The charts of the sheet: a chart is a part of the file of its own."""

    pictures: list[tuple[bytes, str]] = field(default_factory=list)
    """The pictures of the sheet, with the kind of each."""


def _drawings_of(path: Path) -> dict[str, _Drawings]:
    """What is drawn on every sheet of a book, by the name of the sheet.

    A sheet says which drawing it has, and a drawing says which parts of the
    file it uses: a chart (`xl/charts/…`) or a picture (`xl/media/…`). The
    sheets are read the way they are read — in pieces, so that a sheet of a
    million rows does not take all the memory — and the drawings are looked
    for in the small parts of the file that say what is drawn where.
    """
    sheets: dict[str, _Drawings] = {}
    try:
        with zipfile.ZipFile(path) as room:
            names = set(room.namelist())
            book = ElementTree.fromstring(room.read("xl/workbook.xml"))
            rels = _relationships(room, "xl/_rels/workbook.xml.rels")
            for sheet in book.iter(f"{{{SHEET_NS}}}sheet"):
                name = sheet.get("name", "")
                target = rels.get(sheet.get(f"{{{REL_NS}}}id", ""), "")
                part = _resolve(target, "xl/workbook.xml")
                sheets[name] = _drawings_of_sheet(room, names, part)
    except Exception:
        return {}
    return sheets


def _relations_of(room: zipfile.ZipFile, part: str) -> dict[str, dict[str, str]]:
    """Every relationship of a part of the file: what it says about its target.

    A relationship says where a part of the file is, whether the target is
    inside the file or outside it, and what kind of part it is.
    """
    found: dict[str, dict[str, str]] = {}
    if part not in room.namelist():
        return found
    try:
        root = ElementTree.fromstring(room.read(part))
    except Exception:
        return found
    for relation in root:
        identifier = relation.get("Id", "")
        if identifier:
            found[identifier] = {
                "target": relation.get("Target", ""),
                "mode": relation.get("TargetMode", ""),
                "type": relation.get("Type", ""),
            }
    return found


def _relationships(room: zipfile.ZipFile, part: str) -> dict[str, str]:
    """The relationships of a part of the file: what every id points at.

    A target that is outside the file is not a part of the file, so it is not
    here.
    """
    return {
        identifier: relation["target"]
        for identifier, relation in _relations_of(room, part).items()
        if relation["mode"] != "External"
    }


def _drawings_of_sheet(room: zipfile.ZipFile, names: set[str], part: str) -> _Drawings:
    """What is drawn on a sheet of the book: the charts and the pictures."""
    found = _Drawings()
    folder, _, name = part.rpartition("/")
    relations = _relationships(room, f"{folder}/_rels/{name}.rels")
    for target in relations.values():
        drawing = _resolve(target, part)
        if "/drawings/" not in drawing:
            continue
        drawing_folder, _, drawing_name = drawing.rpartition("/")
        for image in _relationships(room, f"{drawing_folder}/_rels/{drawing_name}.rels").values():
            target_part = _resolve(image, drawing)
            if target_part not in names:
                continue
            if "/charts/" in image:
                found.charts.append(room.read(target_part))
            elif "/media/" in image:
                found.pictures.append((room.read(target_part), _kind_of(target_part)))
    return found


def _kind_of(name: str) -> str:
    """The kind of a picture of the office, from the name of its file."""
    suffix = Path(str(name)).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".bmp": "image/bmp",
        ".webp": "image/webp",
    }.get(suffix, f"image{suffix}")


def _place_of(row: int, column: int) -> str:
    """The place of a cell: the letters of the column and the number of the row."""
    letters = ""
    number = column
    while number > 0:
        number, rest = divmod(number - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return f"{letters}{row}"


def _comments_of(path: Path) -> dict[str, dict[str, str]]:
    """The remarks in the cells of every sheet, by the name of the sheet.

    The remarks are a part of the file of their own, and the reader of a
    sheet in the read-only mode does not read them: they are read here, and
    the cell that holds one says what was said about it.
    """
    found: dict[str, dict[str, str]] = {}
    try:
        with zipfile.ZipFile(path) as room:
            names = set(room.namelist())
            book = ElementTree.fromstring(room.read("xl/workbook.xml"))
            rels = _relationships(room, "xl/_rels/workbook.xml.rels")
            for sheet in book.iter(f"{{{SHEET_NS}}}sheet"):
                name = sheet.get("name", "")
                target = rels.get(sheet.get(f"{{{REL_NS}}}id", ""), "")
                part = _resolve(target, "xl/workbook.xml")
                folder, _, leaf = part.rpartition("/")
                remarks: dict[str, str] = {}
                for relation in _relationships(room, f"{folder}/_rels/{leaf}.rels").values():
                    comment_part = _resolve(relation, part)
                    if "/comments" not in comment_part or comment_part not in names:
                        continue
                    root = ElementTree.fromstring(room.read(comment_part))
                    for comment in root.iter(f"{{{SHEET_NS}}}comment"):
                        place = str(comment.get("ref") or "")
                        words = " ".join(node.text or "" for node in comment.iter(f"{{{SHEET_NS}}}t")).strip()
                        if place and words:
                            remarks[place] = words
                if remarks:
                    found[name] = remarks
    except Exception:  # noqa: BLE001 - a book without remarks has no remarks
        return {}
    return found


def _text_of(element: Any, name: str) -> str:
    """The words of a node of the xml of the office."""
    node = element.find(f"{{{SHEET_NS}}}{name}")
    if node is None:
        return ""
    return (node.text or "").strip()


def _said_of(element: Any, name: str) -> str:
    """The words of a rule: they are an attribute of it, or a node of it."""
    words = str(element.get(name) or "").strip()
    if words:
        return words
    return _text_of(element, name)


def _rule_of(validation: Any) -> str:
    """The words of one rule of a cell: where it stands and what it says.

    A rule says what may be written in a cell. The values it allows are
    words of the sheet, and the words the writer left for the person who
    writes it wrong are words too.
    """
    place = str(validation.get("sqref") or "")
    kind = str(validation.get("type") or "")
    operator = str(validation.get("operator") or "")
    first = _text_of(validation, "formula1")
    second = _text_of(validation, "formula2")
    if kind == "list":
        allowed = first.strip('"').replace(",", ", ")
        rule = f"{allowed}" if allowed else ""
    elif operator:
        pattern = OPERATORS.get(operator, "{}")
        rule = pattern.format(first, second) if "{}" in pattern else first
    else:
        rule = first
    said = VALIDATIONS.get(kind, "the value must follow the rule")
    words = f"- {place}: {said}"
    if rule:
        words = f"{words} {rule}"
    messages: list[str] = []
    for title_name, text_name in (("promptTitle", "prompt"), ("errorTitle", "error")):
        title = _said_of(validation, title_name)
        message = _said_of(validation, text_name)
        if message:
            messages.append(f"{title}: {message}" if title else message)
    if messages:
        words = f"{words} ({'; '.join(messages)})"
    return words


def _validations_of(path: Path) -> dict[str, list[str]]:
    """The rules of the cells of every sheet, by the name of the sheet.

    A rule lives in the part of the file that holds the sheet, and the
    reader of a sheet in the read-only mode does not read it: it is read
    here, and the sheet says what may be written in it.
    """
    found: dict[str, list[str]] = {}
    try:
        with zipfile.ZipFile(path) as room:
            names = set(room.namelist())
            book = ElementTree.fromstring(room.read("xl/workbook.xml"))
            rels = _relationships(room, "xl/_rels/workbook.xml.rels")
            for sheet in book.iter(f"{{{SHEET_NS}}}sheet"):
                name = sheet.get("name", "")
                target = rels.get(sheet.get(f"{{{REL_NS}}}id", ""), "")
                part = _resolve(target, "xl/workbook.xml")
                if part not in names:
                    continue
                root = ElementTree.fromstring(room.read(part))
                rules = [
                    words for words in (_rule_of(rule) for rule in root.iter(f"{{{SHEET_NS}}}dataValidation")) if words
                ]
                if rules:
                    found[name] = rules
    except Exception:  # noqa: BLE001 - a book without rules has no rules
        return found
    return found


def _values_of(path: Path) -> dict[str, dict[tuple[int, int], str]]:
    """The values of the cells of a sheet: the numbers behind the formulas.

    A file that a program wrote has no value for its formulas: the value is
    the one of the last time somebody opened the file in a sheet program.
    The file of the office has both, and the value is the number a reader
    looks for.
    """
    values: dict[str, dict[tuple[int, int], str]] = {}
    try:
        from openpyxl import load_workbook
    except ImportError:
        return values
    try:
        book = load_workbook(str(path), read_only=True, data_only=True)
    except Exception:  # noqa: BLE001 - a file without values has no values
        return values
    try:
        for sheet in book.worksheets:
            place: dict[tuple[int, int], str] = {}
            for row in sheet.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS):
                for cell in row:
                    if cell.value is None:
                        continue
                    place[(cell.row, cell.column)] = _value(cell.value)
            values[sheet.title] = place
    except Exception:  # noqa: BLE001 - a file without values has no values
        return values
    finally:
        book.close()
    return values


def _xlsx(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of a sheet: every sheet is a heading, and its rows a table.

    A formula is read with the number it stands for: the value of a formula
    is the value of the last time somebody opened the file, and a document
    that says `=SUM(A1:A9)` says more than a number without its meaning —
    but a number without its meaning is a number nobody can search for. The
    cell says both: the number first, and the formula in brackets.

    The chart of a sheet is read with the sheet: a chart points at the cells
    that hold its numbers, and those cells are the words of the sheet. The
    picture of a sheet is read by the model that sees, the same way the
    picture of a word document is.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise OfficeError(f"an xlsx needs the extra: {OFFICE_EXTRA}") from error
    try:
        book = load_workbook(str(path), read_only=True, data_only=False)
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable xlsx: {error}") from error
    values = _values_of(path)
    drawings = _drawings_of(path)
    remarks = _comments_of(path)
    rules = _validations_of(path)
    parts: list[str] = []
    cells: chart.Cells = {}
    sheets: list[tuple[str, list[list[str]]]] = []
    try:
        for sheet in book.worksheets:
            rows: list[list[str]] = []
            place: dict[tuple[int, int], str] = {}
            numbers = values.get(sheet.title, {})
            said = remarks.get(sheet.title, {})
            for row in sheet.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS):
                line: list[str] = []
                for cell in row:
                    text = _value(cell.value)
                    if cell.value is None:
                        """The empty cell is a place in the row, and no word."""
                        line.append("")
                        continue
                    number = numbers.get((cell.row, cell.column), "")
                    if text.startswith("=") and number:
                        """The formula and the number it stands for are both words."""
                        text = f"{number} ({text})"
                    remark = said.get(_place_of(cell.row, cell.column), "")
                    if remark:
                        """What the writer said about the cell is a word of it."""
                        text = f"{text} [{remark}]".strip()
                    place[(cell.row, cell.column)] = number or text
                    line.append(table.cell(text))
                while line and not line[-1]:
                    line.pop()
                if any(line):
                    rows.append(line)
            cells[sheet.title] = place
            sheets.append((sheet.title, rows))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable xlsx: {error}") from error
    finally:
        book.close()
    for title, rows in sheets:
        parts.append(f"## {title}")
        if rows:
            parts.append(table.grid(rows))
        if rules.get(title):
            """The rules of the cells are words of the sheet: they say what
            may be written in it."""
            parts.append("### validations\n\n" + "\n".join(rules[title]))
        for part in drawings.get(title, _Drawings()).charts:
            words = chart.read(part, cells, title)
            parts.append(f"{CHART} {words}" if words else CHART)
        for picture, mime in drawings.get(title, _Drawings()).pictures:
            parts.append(figures.say(_Thing(IMAGE, picture, mime)))
    for carried in _carried_of(path, figures, depth):
        parts.append(f"### embedded\n\n{document.deeper(carried)}")
    return "\n\n".join(part for part in parts if part)


def _xls(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of a sheet of the old format: the same shape as the new one.

    The office of the machine opens the old sheet and writes the new one, and
    the reader of the new one reads the result: the pictures and the charts
    of an old sheet are read that way too.

    A machine without the office reads the rows with the reader of the old
    format (xlrd): the words are there, and the pictures are not.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="rag-agent-office-") as room:
            found = convert.run(path, "xlsx", Path(room))
            return _xlsx(found, figures, depth)
    except (convert.ConversionError, OfficeError):
        """The office did not open it: the reader of the old format reads the rows."""
        return _rows_of_xls(path)


def _rows_of_xls(path: Path) -> str:
    """The words of a sheet of the old format, read by the reader of it.

    The reader of the old format knows the rows and nothing else: a picture
    and a chart of an old sheet are not in it.
    """
    try:
        import xlrd
    except ImportError as error:
        raise OfficeError(f"an xls needs the extra: {OFFICE_EXTRA}") from error
    try:
        book = xlrd.open_workbook(str(path))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable xls: {error}") from error
    parts: list[str] = []
    for sheet in book.sheets():
        parts.append(f"## {sheet.name}")
        rows: list[list[str]] = []
        for number in range(min(sheet.nrows, MAX_ROWS)):
            cells = [
                table.cell(_value(sheet.cell_value(number, column))) for column in range(min(sheet.ncols, MAX_COLS))
            ]
            while cells and not cells[-1]:
                cells.pop()
            if any(cells):
                rows.append(cells)
        if rows:
            parts.append(table.grid(rows))
    return "\n\n".join(part for part in parts if part)


def _object_of(shape: Any, part: Any) -> tuple[bytes, str] | None:
    """The file of the object that a shape of a slide embeds.

    An object embedded in a slide is a file of its own (`ppt/embeddings/…`),
    and the shape says which one it is by the id of a relationship.
    """
    element = getattr(shape, "_element", None)
    if element is None or part is None:
        return None
    ids: list[str] = []
    for node in element.iter(f"{PRESENTATION_NS}oleObj"):
        for source in (node, *list(node)):
            value = str(source.get(f"{{{REL_NS}}}id", "") or "")
            if value:
                ids.append(value)
    for identifier in ids:
        try:
            target = part.rels[identifier].target_part
        except KeyError:
            continue
        if "embeddings" not in str(target.partname):
            continue
        return target.blob, str(target.content_type)
    return None


def _reader_of(kind: str) -> tuple[str, Any] | None:
    """The reader of an object embedded in a document, by the kind of the object.

    The object is a file of its own, and the reader of its kind reads it: the
    words of an embedded sheet are the words of a sheet, and the words of an
    embedded pdf are the words of a pdf.
    """
    if kind == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
        return ".xlsx", _xlsx
    if kind == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return ".docx", _docx
    if kind == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        return ".pptx", _pptx
    if kind == "application/vnd.ms-excel":
        return ".xls", _xls
    if kind == "application/vnd.ms-word":
        return ".doc", partial(_legacy, suffix=".doc")
    if kind == "application/vnd.ms-powerpoint":
        return ".ppt", partial(_legacy, suffix=".ppt")
    if kind == "application/pdf":
        return ".pdf", _pdf
    if kind == "application/vnd.openxmlformats-officedocument.oleObject":
        return ".bin", _ole
    return None


def _ole(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of an object that a document embeds the old way.

    The object is a compound file: a small file system in a file. The stream
    that holds the object is found, the name of the object says what it is,
    and the reader of that kind reads it.
    """
    try:
        compound = ole.read(path.read_bytes())
    except ole.OleError as error:
        raise OfficeError(str(error)) from error
    stream = compound.stream(ole.NATIVE)
    if stream is None:
        raise OfficeError("the object holds nothing that the agent can read")
    found = ole.native(stream)
    if found is None:
        raise OfficeError("the object is not the shape it says it is")
    label, data = found
    reader = _reader_by_label(label)
    if reader is None:
        raise OfficeError(f"the object is a {label}, which the agent cannot read")
    suffix, name = reader
    with tempfile.TemporaryDirectory() as room:
        inner = Path(room) / f"object{suffix}"
        inner.write_bytes(data)
        return str(name(inner, figures, depth + 1))


def _reader_by_label(label: str) -> tuple[str, Any] | None:
    """The reader of an embedded object, by the name the object carries.

    The name of an object is a file name, and its suffix says what the object
    is: the words of an embedded sheet are the words of a sheet.
    """
    suffix = Path(label).suffix.lower()
    if suffix == ".doc":
        return ".doc", partial(_legacy, suffix=".doc")
    if suffix == ".xls":
        return ".xls", _xls
    if suffix == ".ppt":
        return ".ppt", partial(_legacy, suffix=".ppt")
    if suffix == ".pdf":
        return ".pdf", _pdf
    if suffix in (".txt", ".csv", ".md"):
        return ".txt", _plain_object
    return None


def _plain_object(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of an object that is plain text."""
    return path.read_bytes().decode("utf-8", "replace").strip()


def _pdf(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of a pdf that an office document carries.

    A pdf is a file of its own, and the reader of pdfs reads it. The pictures
    of it are read by the model that sees, the same way they are read when
    the pdf stands on its own, and what that costs is the cost of the document
    that carries it.

    The depth is the depth of the objects inside the pdf: a pdf holds none
    that are read here.
    """
    paper = pdf.read(path, figures.model)
    figures.usage = figures.usage + paper.usage
    return paper.text


@dataclass
class _Kinds:
    """The kinds of the parts of a file: what each part of it is.

    The file says it: the parts that have a kind of their own are named, and
    the parts that share a kind are told by their suffix.
    """

    by_name: dict[str, str] = field(default_factory=dict)
    """The kind of the parts that are named: the charts, the embeddings."""

    by_suffix: dict[str, str] = field(default_factory=dict)
    """The kind of the parts that share a suffix: the pictures, the sheets."""

    def of(self, part: str) -> str:
        """The kind of a part of the file: by its name, or by its suffix."""
        kind = self.by_name.get(part)
        if kind:
            return kind
        return self.by_suffix.get(Path(part).suffix.lower().lstrip("."), "")

    @classmethod
    def of_file(cls, room: zipfile.ZipFile) -> _Kinds:
        """The kinds of the parts of a file, as the file says them."""
        found = cls()
        try:
            root = ElementTree.fromstring(room.read("[Content_Types].xml"))
        except Exception:
            return found
        for node in root:
            tag = node.tag.rpartition("}")[2]
            if tag == "Override":
                name = node.get("PartName", "").lstrip("/")
                kind = node.get("ContentType", "")
                if name and kind:
                    found.by_name[name] = kind
            elif tag == "Default":
                suffix = node.get("Extension", "").lower()
                kind = node.get("ContentType", "")
                if suffix and kind:
                    found.by_suffix[suffix] = kind
        return found


def _embeddings_of(path: Path) -> list[tuple[bytes, str]]:
    """The objects that the office document carries: the files of their own.

    An object embedded in a document is a file of its own (`word/embeddings/…`,
    `xl/embeddings/…`), and a relationship of the document says which file it
    is. The reader of the kind of the file reads it.
    """
    found: list[tuple[bytes, str]] = []
    seen: set[str] = set()
    try:
        with zipfile.ZipFile(path) as room:
            names = set(room.namelist())
            kinds = _Kinds.of_file(room)
            for name in sorted(names):
                if not name.endswith(".rels"):
                    continue
                folder, _, base = name.rpartition("/")
                if not folder.endswith("_rels"):
                    continue
                part = f"{folder[: -len('/_rels')]}/{base[: -len('.rels')]}"
                for relation in _relations_of(room, name).values():
                    if relation["mode"] == "External":
                        continue
                    target = _resolve(relation["target"], part)
                    if "/embeddings/" not in f"/{target}" or target not in names or target in seen:
                        continue
                    seen.add(target)
                    kind = kinds.of(target)
                    if not kind and target.endswith(".bin"):
                        """The file does not say what the part is: a .bin is an object of the old office."""
                        kind = "application/vnd.openxmlformats-officedocument.oleObject"
                    found.append((room.read(target), kind))
    except Exception:
        return found
    return found


def _words_of_object(blob: bytes, kind: str, figures: _Figures, depth: int) -> str:
    """The words of the object a document carries.

    An object that cannot be read is an object without words: the document
    around it is still read, and the notice of the document says that the
    object was there.
    """
    reader = _reader_of(kind)
    if reader is None:
        return ""
    suffix, name = reader
    with tempfile.TemporaryDirectory() as room:
        path = Path(room) / f"object{suffix}"
        path.write_bytes(blob)
        try:
            return str(name(path, figures, depth + 1))
        except Exception:  # noqa: BLE001 - an object that cannot be read has no words
            return ""


def _carried_of(path: Path, figures: _Figures, depth: int) -> list[str]:
    """The words of the files the document carries.

    A word document may carry a sheet, a slide may carry a pdf: the words of
    such a file are the words of the document that carries it. The files are
    found by the relationships of the document — the office looks in the
    slides for the objects a shape points at, and everywhere else for the
    files the document carries.
    """
    if depth >= DEPTH:
        return []
    found: list[str] = []
    for blob, kind in _embeddings_of(path):
        words = _words_of_object(blob, kind, figures, depth)
        if words:
            found.append(words)
        else:
            figures.unreadable += 1
    return found


def _objects_of(slide: Any, figures: _Figures, depth: int) -> list[str]:
    """The words of the objects a slide carries.

    A chart of a slide is often an object embedded in it, and the numbers of
    the chart live in the object: the words of the object are the words of
    the slide.
    """
    if depth >= DEPTH:
        return []
    found: list[str] = []
    for shape in slide.shapes:
        target = _object_of(shape, slide.part)
        if target is None:
            continue
        words = _words_of_object(target[0], target[1], figures, depth)
        if words:
            found.append(words)
        else:
            figures.unreadable += 1
    return found


def _pptx(path: Path, figures: _Figures, depth: int = 0) -> str:
    """The words of a slide show: every slide is a heading, and its words a list.

    The title of the slide is the heading of its words; the words of the slide
    are the items of a list, because that is what they are on the screen.
    """
    try:
        from pptx import Presentation
    except ImportError as error:
        raise OfficeError(f"a pptx needs the extra: {OFFICE_EXTRA}") from error
    try:
        show = Presentation(str(path))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable pptx: {error}") from error
    parts: list[str] = []
    for number, slide in enumerate(show.slides, start=1):
        title = slide.shapes.title
        heading = str(title.text).strip() if title is not None else ""
        if not heading:
            heading = f"slide {number}"
        parts.append(f"## {heading}")
        title_id = title.shape_id if title is not None else None
        _shapes_of(slide.shapes, parts, figures, title_id, slide.part)
        notes = _notes(slide)
        if notes:
            parts.append(f"### notes\n\n{notes}")
        for words in _objects_of(slide, figures, depth):
            parts.append(f"### embedded\n\n{document.deeper(words)}")
    return "\n\n".join(part for part in parts if part)


def _diagram_of(shape: Any, part: Any) -> list[str]:
    """The words of the diagram of a shape of a slide.

    A diagram (SmartArt) is a shape whose words live in another small file
    of the zip (`ppt/diagrams/data1.xml`), and the shape says which one: the
    ids of the relationships are in the shape itself.
    """
    found: list[str] = []
    element = getattr(shape, "_element", None)
    if element is None:
        return found
    ids = element.findall(f".//{DIAGRAM_NS}relIds")
    if not ids:
        return found
    relation = ids[0].get(f"{{{REL_NS}}}dm", "")
    if not relation:
        return found
    try:
        blob = part.rels[relation].target_part.blob
        root = ElementTree.fromstring(blob)
    except Exception:  # noqa: BLE001 - a diagram that cannot be read has no words
        return found
    for paragraph in root.iter(f"{DRAWING_NS}p"):
        words = "".join(node.text or "" for node in paragraph.iter(f"{DRAWING_NS}t")).strip()
        if words:
            found.append(words)
    return found


def _shapes_of(shapes: Any, parts: list[str], figures: _Figures, title_id: Any = None, part: Any = None) -> None:
    """The words of the shapes of a slide, and of the groups inside them.

    A group is a shape of shapes: the words of the group are the words of
    the shapes in it, and a reader that stops at the group loses them.
    """
    for shape in shapes:
        if title_id is not None and shape.shape_id == title_id:
            continue
        if getattr(shape, "shapes", None) is not None:
            """The shape is a group of shapes: the words are in the group."""
            _shapes_of(shape.shapes, parts, figures, title_id, part)
            continue
        if part is not None:
            """The shape may be a diagram: its words are in another file."""
            for words in _diagram_of(shape, part):
                parts.append(f"- {words}")
        if getattr(shape, "has_table", False):
            parts.append(table.grid(_rows_of_table(shape.table)))
            continue
        if getattr(shape, "has_chart", False):
            words = _chart_words(_Thing(CHART, chart=_chart_of(shape)))
            parts.append(f"- {words}" if words != CHART else f"- {CHART}")
            continue
        if _is_picture(shape):
            picture, mime = _picture_of(shape)
            parts.append(f"- {figures.say(_Thing(IMAGE, picture, mime))}")
            continue
        if not getattr(shape, "has_text_frame", False):
            continue
        for paragraph in shape.text_frame.paragraphs:
            text = "".join(run.text for run in paragraph.runs).strip()
            if text:
                parts.append(f"- {text}")


def _chart_of(shape: Any) -> bytes:
    """The bytes of the xml of the chart of a shape of a slide.

    The chart of a slide is a part of the file of its own, and it keeps a
    copy of its numbers: the numbers are read the same way the numbers of a
    chart of a sheet are read.
    """
    try:
        return bytes(shape.chart.part.blob)
    except Exception:  # noqa: BLE001 - a chart that cannot be found has no bytes
        return b""


def _picture_of(shape: Any) -> tuple[bytes, str]:
    """The bytes of the picture of a shape of a slide, and the kind of it."""
    try:
        image = shape.image
        return bytes(image.blob), str(image.content_type or "")
    except Exception:  # noqa: BLE001 - a shape without a picture has no bytes
        return b"", ""


def _is_picture(shape: Any) -> bool:
    """Whether the shape of a slide is a picture."""
    try:
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError:
        return False
    try:
        return bool(shape.shape_type == MSO_SHAPE_TYPE.PICTURE)
    except (AttributeError, ValueError):
        return False


def _notes(slide: Any) -> str:
    """The words of the notes of a slide, when the slide has any."""
    if not getattr(slide, "has_notes_slide", False):
        return ""
    try:
        frame = slide.notes_slide.notes_text_frame
    except (AttributeError, KeyError):
        return ""
    return str(frame.text or "").strip()


def _legacy(path: Path, figures: _Figures, depth: int = 0, suffix: str = "") -> str:
    """The words of an old document: the office opens it, the reader reads it.

    The office turns the `.doc` into a `.docx` and the `.ppt` into a `.pptx`,
    and then the reader that is already here reads the result. The words of
    the document are the words of the document.

    The suffix is the one the caller read from the name of the file: it is
    the kind of the file, and the kind is not read twice.
    """
    target = LEGACY_MODULES[suffix]
    try:
        importlib.import_module(target)
    except ImportError as error:
        raise OfficeError(f"a {suffix} needs the extra: {OFFICE_EXTRA}") from error
    with tempfile.TemporaryDirectory(prefix="rag-agent-office-") as room:
        try:
            found = convert.run(path, target, Path(room))
        except convert.ConversionError as error:
            raise OfficeError(str(error)) from error
        if target == "docx":
            return _docx(found, figures, depth)
        return _pptx(found, figures, depth)


def _notices_of(figures: _Figures) -> list[document.Notice]:
    """What was not read of the pictures, and what was read by guessing.

    A picture that the model that sees read is named too: it was read, but the
    words of it come from a picture, and a picture is read by guessing.

    The objects the document carries that could not be read are named too:
    they are words of the document that are out of reach, and the user has to
    know that they are there.
    """
    notices: list[document.Notice] = []
    if figures.seen:
        notices.append(document.Notice(scan.SEEN, [], "", figures.seen))
    missing = figures.asked - figures.seen
    if missing:
        notices.append(document.Notice(scan.PICTURE, [], figures.reason, missing))
    if figures.unreadable:
        notices.append(document.Notice(document.EMBEDDED, [], scan.NO_OBJECT, figures.unreadable))
    return notices


def read(suffix: str, path: Path, model: Any = None) -> document.Document:
    """The words of an office document of the given suffix.

    The pictures of the document are read by the model that sees, when there
    is one: what it says about them becomes words of the document. A picture
    that could not be read keeps its mark, and the notice of the document
    says why — and what the reading cost.
    """
    figures = _Figures(model)
    if suffix in (".docx", ".docm"):
        text = _docx(path, figures)
    elif suffix == ".doc":
        text = _legacy(path, figures, 0, suffix)
    elif suffix in (".xlsx", ".xlsm"):
        text = _xlsx(path, figures)
    elif suffix == ".xls":
        text = _xls(path, figures)
    elif suffix in (".pptx", ".pptm"):
        text = _pptx(path, figures)
    elif suffix == ".ppt":
        text = _legacy(path, figures, 0, suffix)
    else:
        raise OfficeError(f"the suffix '{suffix}' is not an office document")
    return document.Document(text, _notices_of(figures), figures.usage)
