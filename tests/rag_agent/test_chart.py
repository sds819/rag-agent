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

    assert "| revenue | 10 | 20 |" not in words
    assert "revenue: 10, 20" in words


def test_a_reference_without_a_sheet_is_a_cell_of_the_sheet_it_stands_on():
    """A reference that says only `$B$1` is a cell of the sheet of the chart."""
    part = b"""<chartSpace xmlns="http://schemas.openxmlformats.org/drawingml/2006/chart">
<chart><plotArea><barChart><ser><idx val="0"/><order val="0"/>
<tx><strRef><f>$B$1</f></strRef></tx>
<val><numRef><f>$B$2:$B$3</f></numRef></val>
</ser></barChart></plotArea></chart></chartSpace>"""

    words = chart.read(part, CELLS, "Data")

    assert "revenue: 10, 20" in words


def _chart_of(values: list[str], kind: str = "barChart", direction: str = "col") -> bytes:
    """A chart that keeps a copy of its numbers, the way a program writes it."""
    points = "".join(f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>' for index, value in enumerate(values))
    categories = "".join(f'<c:pt idx="{index}"><c:v>Q{index + 1}</c:v></c:pt>' for index in range(len(values)))
    return f"""<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<c:chart><c:plotArea><c:{kind}><c:barDir val="{direction}"/>
<c:ser><c:idx val="0"/><c:order val="0"/>
<c:tx><c:v>revenue</c:v></c:tx>
<c:cat><c:strLit><c:ptCount val="{len(values)}"/>{categories}</c:strLit></c:cat>
<c:val><c:numLit><c:ptCount val="{len(values)}"/>{points}</c:numLit></c:val>
</c:ser></c:{kind}></c:plotArea></c:chart></c:chartSpace>""".encode()


def test_the_shape_of_a_chart_is_said():
    """The kind of the chart, and what its numbers do, are words of it."""
    words = chart.read(_chart_of(["100", "120", "150", "90"]), {}, "")

    assert "a bar chart with columns" in words
    assert "the highest is Q3 at 150" in words
    assert "the lowest is Q4 at 90" in words
    assert "the numbers rise and fall" in words


def test_the_numbers_that_rise_all_the_way_are_said_to_rise():
    """A chart that only goes up is said to go up: the numbers say so."""
    words = chart.read(_chart_of(["10", "20", "30", "40"]), {}, "")

    assert "the numbers rise all the way" in words
    assert "the highest is Q4 at 40" in words


def test_the_numbers_that_fall_all_the_way_are_said_to_fall():
    """A chart that only goes down is said to go down."""
    words = chart.read(_chart_of(["40", "30", "20", "10"]), {}, "")

    assert "the numbers fall all the way" in words


def test_the_numbers_that_do_not_change_are_said_not_to_change():
    """A chart that stands still does not rise and does not fall."""
    words = chart.read(_chart_of(["10", "10", "10", "10"]), {}, "")

    assert "the numbers do not change" in words


def test_a_line_chart_has_no_bars():
    """A line chart says that it is a line chart, and no direction."""
    words = chart.read(_chart_of(["10", "20", "30", "40"], kind="lineChart"), {}, "")

    assert "a line chart" in words
    assert "with columns" not in words


def test_a_pie_chart_does_not_go_up():
    """A pie has no way: the numbers of a pie are slices, not a line."""
    words = chart.read(_chart_of(["10", "20", "30", "40"], kind="pieChart"), {}, "")

    assert "a pie chart" in words
    assert "the numbers rise" not in words
    assert "the highest is Q4 at 40" in words


def test_the_words_of_a_chart_that_are_not_numbers_say_nothing_about_its_shape():
    """A chart of words has no highest and no way: nothing is said about it."""
    words = chart.read(_chart_of(["many", "few", "some", "none"]), {}, "")

    assert "the highest" not in words
    assert "| revenue | many | few | some | none |" in words


def test_a_chart_with_one_number_has_no_shape():
    """One number is not a way: there is nothing to say about it."""
    words = chart.read(_chart_of(["10"]), {}, "")

    assert "the highest" not in words
    assert "the numbers" not in words
