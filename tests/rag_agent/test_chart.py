"""The words of a chart: the numbers of a chart are words of the document."""

from __future__ import annotations

from rag_agent import chart

CELLS: chart.Cells = {
    "Data": {
        (1, 1): "quarter",
        (1, 2): "revenue",
        (2, 1): "Q1",
        (2, 2): "10",
        (3, 1): "Q2",
        (3, 2): "20",
    }
}
"""The cells of a sheet: the place of a cell is its row and its column."""


def _chart(values: str = "") -> bytes:
    """A chart of a sheet that points at its cells."""
    return f"""<chartSpace xmlns="http://schemas.openxmlformats.org/drawingml/2006/chart">
<chart><title><tx><rich><a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<a:r><a:t>Revenue by quarter</a:t></a:r></a:p></rich></tx></title>
<plotArea><barChart><ser><idx val="0"/><order val="0"/>
<tx><strRef><f>'Data'!B1</f></strRef></tx>
<cat><numRef><f>'Data'!$A$2:$A$3</f></numRef></cat>
<val><numRef><f>'Data'!$B$2:$B$3</f>{values}</numRef></val>
</ser></barChart></plotArea></chart></chartSpace>""".encode()


def test_a_chart_is_read_with_the_cells_it_points_at():
    """The chart points at the cells, and the cells are the words of the sheet."""
    words = chart.read(_chart(), CELLS, "Data")

    assert "Revenue by quarter" in words
    assert "|  | Q1 | Q2 |" in words
    assert "| revenue | 10 | 20 |" in words


def test_the_copy_of_the_numbers_is_read_first():
    """A file that Excel wrote keeps the numbers of the chart in the chart."""
    values = """<numCache><ptCount val="2"/><pt idx="0"><v>99</v></pt><pt idx="1"><v>98</v></pt></numCache>"""

    words = chart.read(_chart(values), CELLS, "Data")

    assert "| revenue | 99 | 98 |" in words


def test_a_chart_without_numbers_has_only_its_title():
    """A chart that says nothing of its numbers keeps its title and nothing else."""
    part = b"""<chartSpace xmlns="http://schemas.openxmlformats.org/drawingml/2006/chart">
<chart><title><tx><rich><a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<a:r><a:t>Empty</a:t></a:r></a:p></rich></tx></title></chart></chartSpace>"""

    assert chart.read(part, CELLS, "Data") == "Empty"


def test_a_chart_that_cannot_be_parsed_has_no_words():
    """A chart that is not xml is a mark and nothing more."""
    assert chart.read(b"not a chart", CELLS, "Data") == ""


def test_a_chart_without_categories_is_a_list_of_lines():
    """There is nothing to put across the top, so the numbers stand in a line."""
    part = b"""<chartSpace xmlns="http://schemas.openxmlformats.org/drawingml/2006/chart">
<chart><plotArea><barChart><ser><idx val="0"/><order val="0"/>
<tx><strRef><f>'Data'!B1</f></strRef></tx>
<val><numRef><f>'Data'!$B$2:$B$3</f></numRef></val>
</ser></barChart></plotArea></chart></chartSpace>"""

    words = chart.read(part, CELLS, "Data")

    assert words == "revenue: 10, 20"


def test_a_reference_without_a_sheet_is_a_cell_of_the_sheet_it_stands_on():
    """A reference that says only `$B$1` is a cell of the sheet of the chart."""
    part = b"""<chartSpace xmlns="http://schemas.openxmlformats.org/drawingml/2006/chart">
<chart><plotArea><barChart><ser><idx val="0"/><order val="0"/>
<tx><strRef><f>$B$1</f></strRef></tx>
<val><numRef><f>$B$2:$B$3</f></numRef></val>
</ser></barChart></plotArea></chart></chartSpace>"""

    words = chart.read(part, CELLS, "Data")

    assert words == "revenue: 10, 20"
