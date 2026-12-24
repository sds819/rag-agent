"""The readers of the office documents: the words of a word, a sheet and a slide.

The agent reads the modern formats of the office: the `.docx`, the `.xlsx` and
the `.pptx`. What they have in common is that they are a zip of xml, and what
the agent wants from them is what it wants from a markdown file: the words,
marked the way the chunker understands them — a heading, a list, a table.

The old binary formats (`.doc`, `.ppt`) are read by the office itself: it
opens the file and writes the new one, and the reader of the new one reads
the result. What the office does to the tables of an old document is the
office's business.
"""

from __future__ import annotations

import datetime
import importlib
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from rag_agent import convert, table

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
"""The namespace of the id of a relationship."""

IMAGE = "[image]"
"""The mark of a picture: it has no words, and the reader says where it is."""

CHART = "[chart]"
"""The mark of a chart: its numbers are read as the words of the page."""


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


def _marks_of(paragraph: Any) -> list[str]:
    """The marks of the things of a paragraph that have no words.

    A picture and a chart are not words: the reader says that they are there,
    because a document that leaves them out looks as if they had never been
    in it. The mark of a chart is the mark of a picture — what is inside it
    is not read.
    """
    found: list[str] = []
    element = getattr(paragraph, "_p", None)
    if element is None:
        return found
    for drawing in element.findall(f".//{DRAWING_NS}graphicData"):
        uri = drawing.get("uri", "")
        if uri == CHART_URI:
            found.append(CHART)
        elif uri == PICTURE_URI:
            found.append(IMAGE)
    if element.findall(f".//{WORD_NS}pict"):
        found.append(IMAGE)
    return found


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


def _paragraph(paragraph: Any) -> str:
    """One paragraph of a word document, as the words of a markdown file."""
    text = str(paragraph.text or "").strip()
    marks = _marks_of(paragraph)
    if not text and not marks:
        return ""
    level = _level(paragraph.style)
    if text and level:
        text = f"{'#' * min(level, 6)} {text}"
    elif text and _listed(paragraph):
        text = f"- {text}"
    if marks:
        text = f"{text} {' '.join(marks)}".strip()
    return text


def _rows_of_table(table_object: Any) -> list[list[str]]:
    """The rows of cells of a table, as they are."""
    rows: list[list[str]] = []
    for row in table_object.rows:
        rows.append([table.cell(str(cell.text or "")) for cell in row.cells])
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


def _docx(path: Path) -> str:
    """The words of a word document: the paragraphs, the lists and the tables.

    The paragraphs and the tables keep the order they have in the document: the
    chunker cuts the text where the structure says, and the structure is the
    order of the document.
    """
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as error:
        raise OfficeError(f"a docx needs the extra: {OFFICE_EXTRA}") from error
    try:
        document = Document(str(path))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable docx: {error}") from error
    parts: list[str] = []
    try:
        for child in document.element.body.iterchildren():
            if child.tag == WORD_NS + "p":
                parts.append(_paragraph(Paragraph(child, document)))
            elif child.tag == WORD_NS + "tbl":
                parts.append(table.grid(_rows_of_table(Table(child, document))))
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable docx: {error}") from error
    return "\n\n".join(part for part in _fold(parts) if part)


def _charts_of(path: Path) -> dict[str, int]:
    """The charts of every sheet of a book, by the name of the sheet.

    A chart of a sheet is a part of the file of its own, and the sheet says
    which drawing it has. The sheets are read the way they are read — in
    pieces, so that a sheet of a million rows does not take all the memory —
    and the charts are looked for in the small parts of the file that say
    what is drawn where.
    """
    sheets: dict[str, int] = {}
    try:
        with zipfile.ZipFile(path) as room:
            names = set(room.namelist())
            book = ElementTree.fromstring(room.read("xl/workbook.xml"))
            rels = _relationships(room, "xl/_rels/workbook.xml.rels")
            for sheet in book.iter(f"{{{SHEET_NS}}}sheet"):
                name = sheet.get("name", "")
                target = rels.get(sheet.get(f"{{{REL_NS}}}id", ""), "")
                part = "xl/" + target.lstrip("/").removeprefix("xl/")
                sheets[name] = _charts_of_sheet(room, names, part)
    except Exception:
        return {}
    return sheets


def _relationships(room: zipfile.ZipFile, part: str) -> dict[str, str]:
    """The relationships of a part of the file: what every id points at."""
    if part not in room.namelist():
        return {}
    root = ElementTree.fromstring(room.read(part))
    return {relation.get("Id", ""): relation.get("Target", "") for relation in root if relation.get("Id")}


def _charts_of_sheet(room: zipfile.ZipFile, names: set[str], part: str) -> int:
    """How many charts are drawn on a sheet of the book."""
    folder, _, name = part.rpartition("/")
    relations = _relationships(room, f"{folder}/_rels/{name}.rels")
    found = 0
    for target in relations.values():
        if "/drawings/" not in target:
            continue
        drawing = "xl/" + target.lstrip("/").removeprefix("xl/")
        drawing_folder, _, drawing_name = drawing.rpartition("/")
        for image in _relationships(room, f"{drawing_folder}/_rels/{drawing_name}.rels").values():
            if "/charts/" in image:
                part = "xl/" + image.lstrip("/").removeprefix("xl/")
                if part in names:
                    found += 1
    return found


def _xlsx(path: Path) -> str:
    """The words of a sheet: every sheet is a heading, and its rows a table.

    The formulas are read as they are written: the value of a formula is the
    value of the last time somebody opened the file, and a document that says
    `=SUM(A1:A9)` says more than a number without its meaning.
    """
    try:
        from openpyxl import load_workbook
    except ImportError as error:
        raise OfficeError(f"an xlsx needs the extra: {OFFICE_EXTRA}") from error
    try:
        book = load_workbook(str(path), read_only=True, data_only=False)
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable xlsx: {error}") from error
    charts = _charts_of(path)
    parts: list[str] = []
    try:
        for sheet in book.worksheets:
            parts.append(f"## {sheet.title}")
            rows: list[list[str]] = []
            for row in sheet.iter_rows(max_row=MAX_ROWS, max_col=MAX_COLS, values_only=True):
                cells = [table.cell(_value(value)) for value in row]
                while cells and not cells[-1]:
                    cells.pop()
                if any(cells):
                    rows.append(cells)
            if rows:
                parts.append(table.grid(rows))
            for _ in range(charts.get(sheet.title, 0)):
                parts.append(CHART)
    except Exception as error:
        raise OfficeError(f"'{path.name}' is not a readable xlsx: {error}") from error
    finally:
        book.close()
    return "\n\n".join(part for part in parts if part)


def _xls(path: Path) -> str:
    """The words of a sheet of the old format: the same shape as the new one."""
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


def _pptx(path: Path) -> str:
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
        for shape in slide.shapes:
            if title_id is not None and shape.shape_id == title_id:
                continue
            if getattr(shape, "has_table", False):
                parts.append(table.grid(_rows_of_table(shape.table)))
                continue
            if getattr(shape, "has_chart", False):
                parts.append(f"- {CHART}")
                continue
            if _is_picture(shape):
                parts.append(f"- {IMAGE}")
                continue
            if not getattr(shape, "has_text_frame", False):
                continue
            for paragraph in shape.text_frame.paragraphs:
                text = "".join(run.text for run in paragraph.runs).strip()
                if text:
                    parts.append(f"- {text}")
        notes = _notes(slide)
        if notes:
            parts.append(f"### notes\n\n{notes}")
    return "\n\n".join(part for part in parts if part)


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


def _legacy(path: Path) -> str:
    """The words of an old document: the office opens it, the reader reads it.

    The office turns the `.doc` into a `.docx` and the `.ppt` into a `.pptx`,
    and then the reader that is already here reads the result. The words of
    the document are the words of the document.
    """
    target = LEGACY_MODULES[path.suffix.lower()]
    try:
        importlib.import_module(target)
    except ImportError as error:
        raise OfficeError(f"a {path.suffix} needs the extra: {OFFICE_EXTRA}") from error
    with tempfile.TemporaryDirectory(prefix="rag-agent-office-") as room:
        try:
            found = convert.run(path, target, Path(room))
        except convert.ConversionError as error:
            raise OfficeError(str(error)) from error
        if target == "docx":
            return _docx(found)
        return _pptx(found)


def read(suffix: str, path: Path) -> str:
    """The words of an office document of the given suffix."""
    if suffix in (".docx", ".docm"):
        return _docx(path)
    if suffix == ".doc":
        return _legacy(path)
    if suffix in (".xlsx", ".xlsm"):
        return _xlsx(path)
    if suffix == ".xls":
        return _xls(path)
    if suffix == ".pptx":
        return _pptx(path)
    if suffix == ".ppt":
        return _legacy(path)
    raise OfficeError(f"the suffix '{suffix}' is not an office document")
