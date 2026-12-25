"""The words of a chart: the numbers of a chart are words of the document.

A chart of a sheet is a part of the file of its own, and it does not hold its
own numbers: it points at the cells of the sheet that hold them. The cells are
read — a sheet is a table of words — and the chart is read with them: the title
of the chart, the name of every series, the categories and the numbers.

A file that Excel wrote keeps a copy of the numbers in the chart itself; a file
that a library wrote has only the reference. The copy is read first, and the
cells of the sheet after it: a chart that points at nothing is a mark and
nothing more.

The words of a chart are a table of markdown, like the words of a table: the
categories across the top and a series on every row. A chart without
categories is a list of lines, because there is nothing to put across the top.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from xml.etree import ElementTree

from rag_agent import table

CHART_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
"""The namespace of the xml of a chart."""

MAIN_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
"""The namespace of the words of a chart: its title is written in it."""

CELL = re.compile(r"^\$?([A-Z]+)\$?([0-9]+)$")
"""A cell of a sheet: a column of letters and a row of numbers."""

KINDS = {
    "areaChart": "an area chart",
    "barChart": "a bar chart",
    "bubbleChart": "a bubble chart",
    "doughnutChart": "a doughnut chart",
    "lineChart": "a line chart",
    "pieChart": "a pie chart",
    "radarChart": "a radar chart",
    "scatterChart": "a scatter chart",
    "stockChart": "a stock chart",
    "surfaceChart": "a surface chart",
}
"""The kind of a chart, by the name the xml of it uses."""

DIRECTIONS = {"bar": "with bars", "col": "with columns"}
"""The way the bars of a bar chart stand: up or lying down."""

WAY = ("barChart", "lineChart", "areaChart")
"""The kinds of chart whose numbers go up and down: a pie does not go up."""

Cells = dict[str, dict[tuple[int, int], str]]
"""The cells of a book of sheets: the name of a sheet, and its cells by place.

The place of a cell is its row and its column as numbers, because a
reference says `$B$3` and a place says "row three, column two".
"""


@dataclass
class _Series:
    """One series of a chart: a name, the categories, and the numbers."""

    name: str = ""
    categories: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)


def _column(letters: str) -> int:
    """How many columns a letter of a cell stands for: A is the first."""
    number = 0
    for letter in letters:
        number = number * 26 + (ord(letter) - ord("A") + 1)
    return number


def _place(cell: str) -> tuple[int, int] | None:
    """The place of a cell: the row and the column of it, as numbers."""
    found = CELL.match(str(cell or "").strip())
    if not found:
        return None
    return int(found.group(2)), _column(found.group(1))


def _split(formula: str) -> tuple[str, str, str]:
    """The sheet, the first cell and the last cell of a reference.

    A reference says where its numbers are: `'Sheet'!$B$2:$B$9`. The sheet may
    be missing — a reference that says only `$B$2` is a cell of the sheet the
    chart stands on.
    """
    text = str(formula or "").strip()
    sheet = ""
    if "!" in text:
        sheet, _, text = text.rpartition("!")
        sheet = sheet.strip().strip("'")
    first, _, last = text.partition(":")
    return sheet, first.strip(), last.strip()


def _from_cells(formula: str, cells: Cells, sheet: str) -> list[str]:
    """The words of the cells a reference points at.

    The cells are read in the order of the reference: a range is read row by
    row, and the words of a cell that is empty are empty too — a chart that
    points at an empty cell has a hole in it, and the hole is kept.
    """
    where, first, last = _split(formula)
    sheet = where or sheet
    start = _place(first)
    if not start:
        return []
    end = _place(last) if last else start
    if not end:
        return []
    row1, column1 = min(start[0], end[0]), min(start[1], end[1])
    row2, column2 = max(start[0], end[0]), max(start[1], end[1])
    book = cells.get(sheet, {})
    return [book.get((row, column), "") for row in range(row1, row2 + 1) for column in range(column1, column2 + 1)]


def _cache_of(node: ElementTree.Element | None) -> list[str]:
    """The words of the copy of the numbers a chart keeps of itself."""
    if node is None:
        return []
    found: list[str] = []
    for point in node.iter():
        if point.tag in (f"{{{CHART_NS}}}v", f"{{{MAIN_NS}}}t") and point.text:
            found.append(point.text.strip())
    return found


def _reference_of(node: ElementTree.Element | None) -> str:
    """The reference a chart says its numbers are in."""
    if node is None:
        return ""
    for child in node.iter(f"{{{CHART_NS}}}f"):
        if child.text:
            return child.text
    return ""


def _numbers_of(node: ElementTree.Element | None, cells: Cells, sheet: str) -> list[str]:
    """The numbers of a part of a chart: the copy of them, or the cells.

    The copy comes first: it is what the chart shows, and it is written by the
    program that made the file. A chart with no copy has only a reference, and
    the numbers are the cells it points at.
    """
    if node is None:
        return []
    for child in node:
        kind = child.tag.rsplit("}", 1)[-1]
        if kind not in ("numRef", "strRef", "numLit", "strLit"):
            continue
        cached = _cache_of(child)
        if cached:
            return cached
        reference = _reference_of(child)
        if reference:
            return _from_cells(reference, cells, sheet)
    return []


def _name_of(node: ElementTree.Element | None, cells: Cells, sheet: str) -> str:
    """The name of a series: the cell it points at, or the words of it."""
    if node is None:
        return ""
    reference = _reference_of(node)
    if reference:
        words = _from_cells(reference, cells, sheet)
        if words and words[0]:
            return words[0]
    cached = _cache_of(node)
    if cached:
        return cached[0]
    return ""


def _title_of(root: ElementTree.Element) -> str:
    """The title of a chart: the words it was given."""
    title = root.find(f".//{{{CHART_NS}}}title")
    if title is None:
        return ""
    words = [child.text.strip() for child in title.iter(f"{{{MAIN_NS}}}t") if child.text]
    return " ".join(words)


def _series_of(root: ElementTree.Element, cells: Cells, sheet: str) -> list[_Series]:
    """The series of a chart: a name, the categories and the numbers."""
    out: list[_Series] = []
    for element in root.iter(f"{{{CHART_NS}}}ser"):
        name = _name_of(element.find(f"{{{CHART_NS}}}tx"), cells, sheet)
        categories = _numbers_of(element.find(f"{{{CHART_NS}}}cat"), cells, sheet)
        values = _numbers_of(element.find(f"{{{CHART_NS}}}val"), cells, sheet)
        out.append(_Series(name, categories, values))
    return out


def _table_of(series: list[_Series]) -> str:
    """The numbers of a chart as a table of markdown.

    The categories are across the top and a series on every row, because that
    is how a chart is read: a name, and the numbers of it under every
    category. A chart without categories has nothing to put across the top, so
    it is a list of lines instead.
    """
    categories: list[str] = []
    for one in series:
        if one.categories:
            categories = one.categories
            break
    if not categories:
        lines = []
        for one in series:
            if one.name or one.values:
                lines.append(f"{one.name}: {', '.join(one.values)}".strip(": ").strip())
        return "\n".join(lines)
    rows = [[""] + categories]
    for one in series:
        rows.append([one.name] + one.values[: len(categories)])
    return table.grid(rows)


def _kind_of(root: ElementTree.Element) -> tuple[str, str]:
    """The kind of a chart, and the way its bars stand.

    The xml says which kind of chart it is: a bar chart, a line chart, a pie
    chart. The bars of a bar chart say which way they stand, and that is the
    difference between a column chart and a bar chart.
    """
    for child in root.iter():
        name = child.tag.rsplit("}", 1)[-1]
        if name not in KINDS:
            continue
        words = KINDS[name]
        if name == "barChart":
            direction = child.find(f"{{{CHART_NS}}}barDir")
            value = str(direction.get("val", "") or "") if direction is not None else ""
            words = f"{words} {DIRECTIONS.get(value, '')}".strip()
        return name, words
    return "", ""


def _names_of(one: _Series) -> list[str]:
    """The name of the place of every number of a series."""
    return list(one.categories) + [""] * max(0, len(one.values) - len(one.categories))


def _number_of(value: str) -> float | None:
    """The number a word of a chart is, when it is one."""
    text = str(value or "").strip().replace(",", "").replace("%", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        """The words of a chart are not always numbers."""
        return None


def _at(names: list[str], index: int, values: list[str]) -> str:
    """The place of a number: the category it stands on, and the number."""
    value = values[index] if index < len(values) else ""
    if index < len(names) and names[index]:
        return f"{names[index]} at {value}"
    return str(value)


def _way_of(one: _Series, way: bool) -> str:
    """What the numbers of a series do: the highest, the lowest, the way.

    The numbers of a chart are words, and this is said about the words: the
    agent has not seen a picture, so it does not say what the chart looks
    like. A chart with a broken axis does not look the way its numbers say,
    and the agent does not claim to have seen it.
    """
    numbers: list[float] = []
    for value in one.values:
        number = _number_of(value)
        if number is None:
            """The numbers are not numbers: nothing is said about them."""
            return ""
        numbers.append(number)
    if len(numbers) < 2:
        """One number is not a way: there is nothing to say about it."""
        return ""
    names = _names_of(one)
    highest = max(range(len(numbers)), key=lambda index: numbers[index])
    lowest = min(range(len(numbers)), key=lambda index: numbers[index])
    said = [
        f"the highest is {_at(names, highest, one.values)}",
        f"the lowest is {_at(names, lowest, one.values)}",
    ]
    if way:
        said.append(_way(numbers))
    """The name of the series says whose numbers these are."""
    return f"{one.name}: " + ", ".join(said) if one.name else ", ".join(said)


def _way(numbers: list[float]) -> str:
    """The way the numbers go: up all the way, down all the way, or up and down.

    Only what the numbers say is said: a chart that goes up and down twice
    does not "rise all the way", and a chart that stands still does not rise
    either.
    """
    pairs = list(zip(numbers, numbers[1:], strict=False))
    if all(later > earlier for earlier, later in pairs):
        return "the numbers rise all the way"
    if all(later < earlier for earlier, later in pairs):
        return "the numbers fall all the way"
    if all(later == earlier for earlier, later in pairs):
        return "the numbers do not change"
    return "the numbers rise and fall"


def _shape_of(root: ElementTree.Element, series: list[_Series]) -> str:
    """The shape of a chart: what kind it is, and what its numbers do.

    The shape is said about the numbers of the chart, because the numbers are
    what the agent read. The kind of the chart is in the xml of it, and the
    way the numbers go is in the numbers.
    """
    name, kind = _kind_of(root)
    way = name in WAY
    parts: list[str] = []
    if kind:
        parts.append(kind)
    for one in series:
        said = _way_of(one, way)
        if said:
            parts.append(said)
    return ". ".join(parts)


def read(part: bytes, cells: Cells, sheet: str = "") -> str:
    """The words of a chart: its title, its shape and its numbers.

    The chart is a part of the file of its own, and the cells are the words
    of the sheet it stands on. A chart that says nothing — no title, no
    numbers — has no words, and the reader keeps the mark of it.
    """
    try:
        root = ElementTree.fromstring(part)
    except Exception:  # noqa: BLE001 - a chart that cannot be parsed has no words
        return ""
    title = _title_of(root)
    series = _series_of(root, cells, sheet)
    shape = _shape_of(root, series)
    numbers = _table_of(series)
    parts = [piece for piece in (title, shape, numbers) if piece]
    return "\n\n".join(parts)
