"""The loader: how a file of the disk becomes the text of a document."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from rag_agent import convert, document, loader

from .documents import (
    pdf_bytes,
    picture_bytes,
    picture_of,
    sheet_with_comment,
    sheet_with_embedded_pdf,
    sheet_with_formula,
    sheet_with_rule,
    slides_with_diagram,
    slides_with_embedded_pdf,
    slides_with_embedded_sheet,
    slides_with_embedded_thing,
    word_with_around,
    word_with_chart,
    word_with_comments,
    word_with_content_control,
    word_with_embedded_ole,
    word_with_embedded_pdf,
    word_with_formula,
    word_with_merged_table,
    word_with_nested_table,
    word_with_numbered_list,
    word_with_text_box,
    word_with_tracked_words,
)
from .fakes import FakeVision


def picture_path(tmp_path):
    """A picture on the disk: the tests write their own documents."""
    path = tmp_path / "a.png"
    path.write_bytes(picture_bytes())
    return path


def big_picture_path(tmp_path):
    """A picture on the disk that a model can look at: it has enough dots."""
    path = tmp_path / "a.png"
    path.write_bytes(picture_of())
    return path


def _has(name: str) -> bool:
    """Whether the reader of an office document is installed."""
    return importlib.util.find_spec(name) is not None


def _has_office() -> bool:
    """Whether the office of the machine is there: LibreOffice."""
    try:
        convert.binary()
    except convert.ConversionError:
        return False
    return True


office_readers = pytest.mark.skipif(
    not all(_has(name) for name in ("docx", "openpyxl", "pptx")),
    reason="the readers of the office are not installed",
)

pdf_reader = pytest.mark.skipif(not _has("pypdf"), reason="the reader of the pdf is not installed")


def test_a_text_file_is_its_own_text(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# The title\n\nThe words.", encoding="utf-8")

    assert loader.read(path).text == "# The title\n\nThe words."


def test_the_mark_of_the_byte_order_is_not_a_word(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("﻿The words.", encoding="utf-8")

    assert loader.read(path).text == "The words."


def test_an_html_file_is_read_as_its_words(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<html><head><title>t</title><style>p{color:red}</style></head>"
        "<body><h1>The title</h1><p>The words.</p><script>evil()</script></body></html>",
        encoding="utf-8",
    )

    text = loader.read(path).text

    assert "The words." in text
    assert "<p>" not in text
    assert "evil()" not in text
    assert "color:red" not in text


def test_a_file_of_a_kind_the_agent_does_not_know_is_an_error(tmp_path):
    """A file the user asked for is a file the user meant: it is not skipped in silence."""
    path = tmp_path / "a.xyz"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "a.xyz" in str(error.value)


@pdf_reader
def test_a_pdf_is_read_as_the_words_of_its_pages(tmp_path):
    """A pdf is read: the words of every page, one page after the other."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes(["The cat sleeps in the room.", "The window is a hole in the wall."]))

    text = loader.read(path).text

    assert "The cat sleeps in the room." in text
    assert "The window is a hole in the wall." in text


@pdf_reader
def test_the_pages_of_a_pdf_keep_their_order(tmp_path):
    """The pages come one after the other, in the order of the document."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes(["first page", "second page", "third page"]))

    text = loader.read(path).text

    assert text.index("first page") < text.index("second page") < text.index("third page")


@pdf_reader
def test_a_pdf_with_no_words_is_read_as_nothing(tmp_path):
    """A page of a pdf that has no words on it is not a mistake."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes([]))

    assert loader.read(path).text.strip() == ""


def test_a_pdf_without_the_extra_says_what_to_install(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4 not really a pdf")

    try:
        import pypdf  # noqa: F401
    except ImportError:
        with pytest.raises(loader.LoaderError) as error:
            loader.read(path)
        assert "rag-agent-lite[pdf]" in str(error.value)
    else:
        with pytest.raises(loader.LoaderError) as error:
            loader.read(path)
        assert "a.pdf" in str(error.value)


def test_the_kinds_the_agent_reads_are_told():
    kinds = loader.kinds()

    assert kinds[".md"] == loader.MARKDOWN
    assert kinds[".txt"] == loader.TEXT
    assert kinds[".rst"] == loader.RST
    assert kinds[".html"] == loader.HTML
    assert kinds[".pdf"] == loader.PDF
    assert kinds[".csv"] == loader.CSV
    assert kinds[".docx"] == loader.WORD
    assert kinds[".xlsx"] == loader.EXCEL
    assert kinds[".xls"] == loader.EXCEL
    assert kinds[".pptx"] == loader.POWERPOINT


def test_the_picker_is_told_the_kinds_the_agent_reads():
    """The suffixes of the picker are the ones the agent can read."""
    accept = loader.accept()

    assert ".md" in accept
    assert ".txt" in accept
    assert ".pdf" in accept
    assert ".doc" in accept
    assert ".xls" in accept
    assert ".ppt" in accept
    assert ".unknown" not in accept
    assert accept == ",".join(sorted(loader.kinds()))


def test_a_file_of_an_unknown_kind_is_not_supported():
    assert loader.supports("a.md") is True
    assert loader.supports("a.docx") is True
    assert loader.supports("a.xyz") is False
    assert loader.kind_of("a.xyz") == ""


def test_a_file_that_hides_its_kind_is_a_file_of_that_kind():
    """A name that begins with a dot is a name with a kind: `.pdf` is a pdf."""
    assert loader.kind_of(".pdf") == loader.PDF
    assert loader.supports(".pdf") is True
    assert loader.reader_of(".pdf") is not None


def test_a_file_without_a_kind_has_no_kind():
    """A name of nothing but a kind is a name without a kind."""
    assert loader.kind_of("a") == ""
    assert loader.kind_of("a.") == ""


def test_a_file_of_commas_is_a_table(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("name,age\nAda,36\n", encoding="utf-8")

    text = loader.read(path).text

    assert "| name | age |" in text
    assert "| Ada | 36 |" in text


@office_readers
def test_a_word_document_is_read_as_the_markdown_of_its_words(tmp_path):
    import docx

    document = docx.Document()
    document.add_heading("The title", level=1)
    document.add_paragraph("The words.")
    document.add_paragraph("one", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "a"
    table.cell(0, 1).text = "b"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"
    path = tmp_path / "a.docx"
    document.save(str(path))

    text = loader.read(path).text

    assert "# The title" in text
    assert "The words." in text
    assert "- one" in text
    assert "| a | b |" in text
    assert "| 1 | 2 |" in text


@office_readers
def test_a_sheet_is_read_as_the_markdown_of_its_rows(tmp_path):
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["a", "b"])
    sheet.append([1, 2])
    path = tmp_path / "a.xlsx"
    book.save(str(path))

    text = loader.read(path).text

    assert "## Data" in text
    assert "| a | b |" in text
    assert "| 1 | 2 |" in text


@office_readers
def test_a_slide_show_is_read_as_the_markdown_of_its_slides(tmp_path):
    from pptx import Presentation
    from pptx.util import Inches

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[1])
    slide.shapes.title.text = "The slide"
    slide.placeholders[1].text = "one"
    box = slide.shapes.add_textbox(Inches(1), Inches(3), Inches(3), Inches(1))
    box.text_frame.text = "two"
    path = tmp_path / "a.pptx"
    show.save(str(path))

    text = loader.read(path).text

    assert "## The slide" in text
    assert "- one" in text
    assert "- two" in text


@office_readers
def test_a_sheet_of_the_old_format_is_read_the_same_way(tmp_path):
    xlwt = pytest.importorskip("xlwt")
    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    sheet.write(0, 0, "a")
    sheet.write(0, 1, "b")
    sheet.write(1, 0, "1")
    sheet.write(1, 1, "2")
    path = tmp_path / "a.xls"
    book.save(str(path))

    text = loader.read(path).text

    assert "## Data" in text
    assert "| a | b |" in text
    assert "| 1 | 2 |" in text


@office_readers
def test_a_picture_of_a_word_document_is_marked(tmp_path):
    """A picture has no words: the reader says that it is there."""
    import docx

    document = docx.Document()
    document.add_paragraph("Before the picture.")
    document.add_picture(str(picture_path(tmp_path)))
    document.add_paragraph("After the picture.")
    path = tmp_path / "a.docx"
    document.save(str(path))

    text = loader.read(path).text

    assert "[image]" in text
    assert "Before the picture." in text
    assert "After the picture." in text


@office_readers
def test_a_picture_of_a_slide_is_marked(tmp_path):
    """A slide with a picture says that the picture is there."""
    from pptx import Presentation
    from pptx.util import Inches

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The slide"
    slide.shapes.add_picture(str(picture_path(tmp_path)), Inches(1), Inches(2), width=Inches(1))
    path = tmp_path / "a.pptx"
    show.save(str(path))

    text = loader.read(path).text

    assert "[image]" in text
    assert "## The slide" in text


@office_readers
def test_a_chart_of_a_sheet_is_marked(tmp_path):
    """A chart of a sheet is a thing of the sheet: the reader says so."""
    import openpyxl
    from openpyxl.chart import BarChart, Reference

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["a", "b"])
    sheet.append([1, 2])
    chart = BarChart()
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=2))
    sheet.add_chart(chart, "D2")
    path = tmp_path / "a.xlsx"
    book.save(str(path))

    text = loader.read(path).text

    assert "[chart]" in text
    assert "| a | b |" in text


@office_readers
def test_the_chart_of_a_sheet_is_read_with_the_sheet(tmp_path):
    """The numbers of a chart are words of the document, and a search finds them."""
    import openpyxl
    from openpyxl.chart import BarChart, Reference

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["quarter", "revenue"])
    sheet.append(["Q1", 10])
    sheet.append(["Q2", 20])
    chart = BarChart()
    chart.title = "Revenue by quarter"
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    chart.set_categories(Reference(sheet, min_col=1, min_row=2, max_row=3))
    sheet.add_chart(chart, "D2")
    path = tmp_path / "a.xlsx"
    book.save(str(path))

    text = loader.read(path).text

    assert "[chart] Revenue by quarter" in text
    assert "|  | Q1 | Q2 |" in text
    assert "| revenue | 10 | 20 |" in text


@office_readers
def test_a_picture_of_a_sheet_is_read_by_the_model_that_sees(tmp_path):
    """The picture of a sheet is read by the model that sees, as every picture is."""
    pytest.importorskip("PIL")
    import io

    import openpyxl
    from openpyxl.drawing.image import Image as SheetPicture

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["a"])
    picture = SheetPicture(io.BytesIO(picture_of()))
    picture.width = 64
    picture.height = 64
    sheet.add_image(picture, "D2")
    path = tmp_path / "a.xlsx"
    book.save(str(path))
    model = FakeVision(answer="a picture of a chart")

    document = loader.read(path, model)

    assert "[image]: a picture of a chart" in document.text
    assert model.calls == 1
    assert document.notices[0].kind == "seen"
    assert document.notices[0].count == 1


@office_readers
def test_a_file_of_the_office_that_is_not_a_document_is_an_error(tmp_path):
    path = tmp_path / "a.docx"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "a.docx" in str(error.value)


def test_the_old_binary_format_without_the_office_says_what_is_missing(tmp_path, monkeypatch):
    """Without the office there is no reader of a `.doc`, and the error says so."""

    def no_office() -> str:
        raise convert.ConversionError("the office is not on this machine")

    monkeypatch.setattr(convert, "binary", no_office)
    path = tmp_path / "a.doc"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "the office is not on this machine" in str(error.value)


@office_readers
def test_an_old_word_document_is_converted_by_the_office_and_read(tmp_path):
    if not _has_office():
        pytest.skip("the office is not on this machine")
    import docx

    document = docx.Document()
    document.add_heading("The title", level=1)
    document.add_paragraph("The words.")
    source = tmp_path / "a.docx"
    document.save(str(source))
    convert.run(source, "doc", tmp_path)

    text = loader.read(tmp_path / "a.doc").text

    assert "# The title" in text
    assert "The words." in text


@office_readers
def test_an_old_slide_show_is_converted_by_the_office_and_read(tmp_path):
    if not _has_office():
        pytest.skip("the office is not on this machine")
    from pptx import Presentation

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[1])
    slide.shapes.title.text = "The slide"
    slide.placeholders[1].text = "one"
    source = tmp_path / "a.pptx"
    show.save(str(source))
    convert.run(source, "ppt", tmp_path)

    text = loader.read(tmp_path / "a.ppt").text

    assert "## The slide" in text
    assert "- one" in text


def test_the_office_without_the_extra_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "docx", None)
    path = tmp_path / "a.docx"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "rag-agent-lite[office]" in str(error.value)


def test_a_reader_the_user_adds_reads_its_own_files(tmp_path):
    """A family of files the agent does not know is a family the user may add."""

    def _read(path, model=None, root=""):
        return document.Document(f"the words of {path.name}")

    reader = loader.register(loader.Reader("notes", (".notes",), _read))
    try:
        path = tmp_path / "a.notes"
        path.write_text("words", encoding="utf-8")

        assert loader.read(path).text == "the words of a.notes"
        assert loader.kind_of(path) == "notes"
        assert loader.supports(path) is True
    finally:
        loader.unregister(reader)


def test_the_reader_that_is_added_reads_the_suffixes_it_claims(tmp_path):
    """The user who adds a reader means it: the reader that was there steps aside."""

    def _read(path, model=None, root=""):
        return document.Document("the words of the reader that was added")

    reader = loader.register(loader.Reader("markdown", (".md",), _read))
    try:
        path = tmp_path / "a.md"
        path.write_text("# The title", encoding="utf-8")

        assert loader.read(path).text == "the words of the reader that was added"
    finally:
        loader.unregister(reader)


def test_the_reader_that_was_there_comes_back_when_the_new_one_leaves(tmp_path):
    """A reader that leaves is a reader that is gone: the old one reads again."""
    path = tmp_path / "a.md"
    path.write_text("# The title", encoding="utf-8")
    before = loader.read(path).text

    def _read(path, model=None, root=""):
        return document.Document("the words of another reader")

    reader = loader.register(loader.Reader("markdown", (".md",), _read))
    loader.unregister(reader)

    assert loader.read(path).text == before


def test_the_picker_is_told_the_suffixes_of_the_readers_that_were_added(tmp_path):
    """The browser offers the files the agent can read, the new ones too."""

    def _read(path, model=None, root=""):
        return document.Document("words")

    reader = loader.register(loader.Reader("notes", (".notes",), _read))
    try:
        assert ".notes" in loader.accept()
        assert loader.kinds()[".notes"] == "notes"
    finally:
        loader.unregister(reader)


def test_a_file_of_a_kind_that_nobody_reads_is_still_an_error(tmp_path):
    """The error says which file and which kind: a file the user meant."""
    path = tmp_path / "a.unknown"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "a.unknown" in str(error.value)
    assert ".unknown" in str(error.value)


def test_the_reader_of_a_file_is_the_one_of_its_suffix():
    """The reader is asked for by the suffix, and it is the one of the family."""
    reader = loader.reader_of("a.pdf")

    assert reader is not None
    assert reader.kind == loader.PDF
    assert loader.reader_of("a.unknown") is None


def test_the_picture_of_a_markdown_file_is_read(tmp_path):
    """The words of the picture stand where the picture stood."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("# 标题\n\n看这张图：\n\n![一张图](a.png)\n", encoding="utf-8")
    model = FakeVision(answer="一张图：柱状图")

    read = loader.read(path, model)

    assert "[image]: 一张图：柱状图" in read.text
    assert "![一张图](a.png)" not in read.text


def test_the_pictures_of_a_markdown_file_that_were_read_are_named(tmp_path):
    """The picture was read, but by guessing: the document says so."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("![一张图](a.png)\n", encoding="utf-8")

    read = loader.read(path, FakeVision())

    assert [notice.kind for notice in read.notices] == ["seen"]
    assert read.notices[0].count == 1


def test_a_markdown_file_without_a_model_that_sees_says_who_would_read_it(tmp_path):
    """There is no model that sees: the picture keeps its mark, and the reason."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("![一张图](a.png)\n", encoding="utf-8")

    read = loader.read(path)

    assert "[image]" in read.text
    assert "![一张图](a.png)" not in read.text
    assert read.notices[0].kind == "picture"
    assert read.notices[0].reason == "no_model"


def test_the_picture_of_an_html_file_is_read(tmp_path):
    """The words of the picture stand where the picture stood."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.html"
    path.write_text('<p>看图</p><img src="a.png" alt="一张图">', encoding="utf-8")
    model = FakeVision(answer="一张图：柱状图")

    read = loader.read(path, model)

    assert "[image]: 一张图：柱状图" in read.text
    assert read.notices[0].kind == "seen"


def test_a_picture_that_is_not_there_keeps_its_mark(tmp_path):
    """The picture is expected and is not there: the mark says it was there."""
    path = tmp_path / "a.md"
    path.write_text("![没有的图](nowhere.png)\n", encoding="utf-8")

    read = loader.read(path, FakeVision())

    assert "[image]" in read.text
    assert read.notices[0].reason == "no_picture"


def test_a_picture_outside_of_the_folder_of_the_user_is_not_read(tmp_path):
    """A document does not get to send the files of the machine to a model."""
    outside = tmp_path / "outside.png"
    outside.write_bytes(picture_bytes())
    root = tmp_path / "the folder"
    root.mkdir()
    path = root / "a.md"
    path.write_text("![别处的图](../outside.png)\n", encoding="utf-8")
    model = FakeVision()

    read = loader.read(path, model, str(root))

    assert "[image]" in read.text
    assert model.calls == 0
    assert read.notices[0].reason == "no_picture"


def test_the_money_of_the_pictures_travels_with_the_document(tmp_path):
    """What the reading of the pictures cost is said with the document."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("![一张图](a.png)\n", encoding="utf-8")

    read = loader.read(path, FakeVision())

    assert read.usage.cost == 0.1
    assert read.usage.tokens > 0


def test_a_picture_of_a_kind_that_no_model_can_see_is_not_a_question(tmp_path):
    """A file that is not a picture is not sent to the model that sees."""
    path = tmp_path / "a.md"
    path.write_text("![不是图](a.txt)\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("words", encoding="utf-8")
    model = FakeVision()

    read = loader.read(path, model)

    assert model.calls == 0
    assert read.notices[0].reason == "no_picture"


def test_the_pictures_of_a_document_of_a_folder_are_read_inside_it(tmp_path):
    """The folder the user gave is the whole world of the pictures."""
    big_picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("![一张图](a.png)\n", encoding="utf-8")

    read = loader.read(path, FakeVision(), str(tmp_path))

    assert read.notices[0].kind == "seen"


def test_a_picture_written_down_in_a_block_of_code_is_not_a_picture(tmp_path):
    """The block of code is written down: the picture in it is not shown."""
    picture_path(tmp_path)
    path = tmp_path / "a.md"
    path.write_text("```markdown\n![一张图](a.png)\n```\n", encoding="utf-8")
    model = FakeVision()

    read = loader.read(path, model)

    assert "![一张图](a.png)" in read.text
    assert model.calls == 0
    assert read.notices == []


@office_readers
def test_the_chart_of_a_word_document_is_read(tmp_path):
    """The numbers of a chart of a word document are words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_chart("Revenue by quarter", "revenue", ["Q1", "Q2", "Q3"], ["100", "120", "90"]))

    text = loader.read(path).text

    assert "[chart] Revenue by quarter" in text
    assert "| revenue | 100 | 120 | 90 |" in text


@office_readers
def test_the_shape_of_the_chart_of_a_word_document_is_said(tmp_path):
    """The kind of the chart and what its numbers do are words of it."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_chart("Revenue by quarter", "revenue", ["Q1", "Q2", "Q3"], ["100", "120", "90"]))

    text = loader.read(path).text

    assert "a bar chart with columns" in text
    assert "the highest is Q2 at 120" in text
    assert "the numbers rise and fall" in text


@office_readers
def test_the_chart_of_a_slide_is_read(tmp_path):
    """The numbers of a chart of a slide are words of the document."""
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    data = CategoryChartData()
    data.categories = ["Q1", "Q2", "Q3"]
    data.add_series("revenue", (100, 120, 90))
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(1), Inches(1), Inches(6), Inches(4), data)
    path = tmp_path / "a.pptx"
    show.save(str(path))

    text = loader.read(path).text

    assert "[chart]" in text
    assert "| revenue | 100 | 120 | 90 |" in text
    assert "the highest is Q2 at 120" in text


@office_readers
def test_a_chart_without_numbers_keeps_its_title(tmp_path):
    """A chart that says nothing about its numbers keeps the title it has."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_chart("Revenue by quarter", "revenue", [], []))

    text = loader.read(path).text

    assert "[chart] Revenue by quarter" in text
    assert "the highest is" not in text


@office_readers
def test_the_notes_of_a_slide_are_read(tmp_path):
    """The notes of a slide are the words of the document."""
    from pptx import Presentation

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The title"
    slide.notes_slide.notes_text_frame.text = "the words of the notes"
    path = tmp_path / "a.pptx"
    show.save(str(path))

    text = loader.read(path).text

    assert "## The title" in text
    assert "### notes" in text
    assert "the words of the notes" in text


@office_readers
def test_the_header_and_the_footer_of_a_word_document_are_read(tmp_path):
    """The words around the pages are words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_around("The words of the body.", header="The header.", footer="The footer."))

    text = loader.read(path).text

    assert "The header." in text
    assert "The footer." in text


@office_readers
def test_the_note_at_the_foot_of_a_page_is_read(tmp_path):
    """The note at the foot of a page is a word of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_around("The words of the body.", note="The words of the note."))

    text = loader.read(path).text

    assert "The words of the note." in text


@office_readers
def test_the_words_of_a_text_box_are_read(tmp_path):
    """A text box holds words, and they are words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_text_box("The words of the body.", "The words of the box."))

    text = loader.read(path).text

    assert "The words of the box." in text


@office_readers
def test_a_merged_cell_is_written_once(tmp_path):
    """A cell that is merged into its neighbour is one cell, not three."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_merged_table("The merged head"))

    text = loader.read(path).text

    assert text.count("The merged head") == 1


@office_readers
def test_a_slide_show_with_macros_is_read(tmp_path):
    """A `.pptm` is a slide show: the words of it are read like any other."""
    from pptx import Presentation

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The title"
    path = tmp_path / "a.pptm"
    show.save(str(path))

    text = loader.read(path).text

    assert "## The title" in text


@office_readers
def test_the_number_of_a_formula_is_a_word_of_the_sheet(tmp_path):
    """A cell of a formula has a number in it, and the number is read."""
    path = tmp_path / "a.xlsx"
    path.write_bytes(sheet_with_formula("=SUM(A1:A2)", "42"))

    text = loader.read(path).text

    assert "42" in text
    assert "SUM(A1:A2)" in text


@office_readers
def test_an_old_sheet_goes_through_the_office(tmp_path, monkeypatch):
    """An old sheet is opened by the office, and the new sheet is read."""
    import openpyxl

    book = openpyxl.Workbook()
    book.active.title = "Data"
    book.active["A1"] = "a"
    book.active["A2"] = "1"
    room = tmp_path / "a.xlsx"
    book.save(str(room))

    def converted(path, target, where):
        assert target == "xlsx"
        return room

    monkeypatch.setattr(convert, "run", converted)
    path = tmp_path / "a.xls"
    path.write_text("the old file", encoding="utf-8")

    text = loader.read(path).text

    assert "## Data" in text
    assert "| a |" in text


@office_readers
def test_an_old_sheet_without_the_office_is_read_by_the_reader_of_it(tmp_path, monkeypatch):
    """Without the office the rows of the old sheet are read all the same."""
    xlwt = pytest.importorskip("xlwt")
    book = xlwt.Workbook()
    sheet = book.add_sheet("Data")
    sheet.write(0, 0, "a")
    sheet.write(0, 1, "b")
    path = tmp_path / "a.xls"
    book.save(str(path))

    def no_office(source, target, where):
        raise convert.ConversionError("the office is not on this machine")

    monkeypatch.setattr(convert, "run", no_office)

    text = loader.read(path).text

    assert "## Data" in text
    assert "| a | b |" in text


@office_readers
def test_the_words_of_a_group_of_shapes_are_read(tmp_path):
    """A group of shapes is shapes: the words of it are the words of the slide."""
    from pptx import Presentation
    from pptx.util import Inches

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The title"
    group = slide.shapes.add_group_shape()
    inside = group.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1))
    inside.text_frame.text = "The words of the group."
    path = tmp_path / "a.pptx"
    show.save(str(path))

    text = loader.read(path).text

    assert "The words of the group." in text


@office_readers
def test_the_words_of_a_table_in_a_cell_are_read(tmp_path):
    """A table in a cell holds words, and they are the words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_nested_table("The inner cell."))

    text = loader.read(path).text

    assert "The outer cell." in text
    assert "The inner cell." in text
    assert "The other inner cell." in text


@office_readers
def test_the_remarks_in_the_margin_are_read(tmp_path):
    """The remarks of the margins are words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_comments("The remark of the writer."))

    text = loader.read(path).text

    assert "The remark of the writer." in text


@office_readers
def test_the_remark_in_a_cell_is_read(tmp_path):
    """The remark of a cell is a word of the sheet."""
    path = tmp_path / "a.xlsx"
    path.write_bytes(sheet_with_comment("The remark of the writer."))

    text = loader.read(path).text

    assert "The remark of the writer." in text


@office_readers
def test_the_words_of_a_formula_are_read(tmp_path):
    """A formula is a word of the document, and its letters are read."""
    path = tmp_path / "a.docx"
    path.write_bytes(
        word_with_formula(
            "The area is",
            "<m:sSup><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>",
        )
    )

    text = loader.read(path).text

    assert "x^2" in text


@office_readers
def test_the_words_of_a_diagram_are_read(tmp_path):
    """The words of a diagram are the words of the slide."""
    path = tmp_path / "a.pptx"
    path.write_bytes(slides_with_diagram("The words of the diagram."))

    text = loader.read(path).text

    assert "The words of the diagram." in text


@office_readers
def test_the_numbers_of_a_list_are_read(tmp_path):
    """The numbers of a list are words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_numbered_list(["The first item.", "The second item."]))

    text = loader.read(path).text

    assert "1. The first item." in text
    assert "2. The second item." in text


@office_readers
def test_the_words_that_are_not_in_the_runs_are_read(tmp_path):
    """The words a writer inserted, and the words a field shows, are words."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_tracked_words("Before the change.", "The inserted words.", "3"))

    text = loader.read(path).text

    assert "The inserted words." in text
    assert "3" in text


@office_readers
def test_the_words_of_a_content_control_are_read(tmp_path):
    """The words of a content control are the words of the document."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_content_control("The words of the control."))

    text = loader.read(path).text

    assert "The words of the control." in text


@office_readers
def test_the_rule_of_a_cell_is_read(tmp_path):
    """What may be written in a cell is a word of the sheet."""
    path = tmp_path / "a.xlsx"
    path.write_bytes(sheet_with_rule("男,女", "Choose one of them."))

    text = loader.read(path).text

    assert "B2:B10" in text
    assert "男, 女" in text
    assert "Choose one of them." in text


@office_readers
def test_the_words_of_an_embedded_object_are_read(tmp_path):
    """The words of an object a slide embeds are the words of the slide."""
    path = tmp_path / "a.pptx"
    path.write_bytes(slides_with_embedded_sheet("The words of the embedded sheet."))

    text = loader.read(path).text

    assert "The words of the embedded sheet." in text
    assert "### embedded" in text


@office_readers
@pdf_reader
def test_the_words_of_an_embedded_pdf_are_read(tmp_path):
    """The words of a pdf a slide embeds are the words of the slide.

    A pdf put into a slide is a file of its own, and the reader of pdfs
    reads it: the words of the pdf are the words of the document that
    carries it.
    """
    path = tmp_path / "a.pptx"
    path.write_bytes(slides_with_embedded_pdf("The words of the embedded pdf."))

    text = loader.read(path).text

    assert "The words of the embedded pdf." in text


@office_readers
@pdf_reader
def test_the_words_of_a_pdf_embedded_in_a_word_document_are_read(tmp_path):
    """A word document may carry a pdf of its own: its words are read too."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_embedded_pdf("The words of the embedded pdf."))

    text = loader.read(path).text

    assert "The words of the embedded pdf." in text


@office_readers
def test_the_words_of_an_object_embedded_the_old_way_are_read(tmp_path):
    """An object embedded the old way is a compound file, and it is read.

    The object is a small file system in a file, and the stream that holds
    it says the name of the object: the reader of that name reads it.
    """
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_embedded_ole(b"The words of the embedded object."))

    text = loader.read(path).text

    assert "The words of the embedded object." in text


@office_readers
@pdf_reader
def test_the_name_of_the_object_says_what_it_is(tmp_path):
    """The name of an embedded object says what it is: a pdf is read as a pdf."""
    path = tmp_path / "a.docx"
    path.write_bytes(word_with_embedded_ole(pdf_bytes(["The words of the embedded pdf."]), "object.pdf"))

    text = loader.read(path).text

    assert "The words of the embedded pdf." in text


@office_readers
@pdf_reader
def test_the_words_of_a_pdf_embedded_in_a_sheet_are_read(tmp_path):
    """A sheet may carry a pdf of its own: its words are read too."""
    path = tmp_path / "a.xlsx"
    path.write_bytes(sheet_with_embedded_pdf("The words of the embedded pdf."))

    text = loader.read(path).text

    assert "The words of the embedded pdf." in text


@office_readers
def test_an_embedded_object_that_cannot_be_read_is_said(tmp_path):
    """An object the agent cannot read is not a silence.

    The notice of the document says that the object is there, and that it was
    not read: the user knows that some of the words of the document are out
    of reach.
    """
    path = tmp_path / "a.pptx"
    path.write_bytes(slides_with_embedded_thing())

    notices = loader.read(path).notices

    said = [notice for notice in notices if notice.kind == document.EMBEDDED]
    assert said
    assert said[0].count == 1


def test_the_reader_of_a_pdf_says_where_it_is(tmp_path):
    """A pdf takes a moment, and the one who waits wants to know it.

    The reader of a pdf says after every page where it is, so that the page
    of the browser can say it too.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_bytes(["The words of the first page.", "The words of the second page."]))

    said = []
    loader.read(path, None, "", lambda done, total: said.append((done, total)))

    assert said
    assert said[-1] == (said[-1][0], said[-1][1])
    assert said[-1][0] == said[-1][1]
    """The last thing the reader says is that it is done."""


def test_a_reader_that_cannot_count_its_pages_says_that_it_is_reading(tmp_path):
    """A document of a minute must not be a minute of silence.

    A reader that does not count its pages cannot say which page it is on,
    but it says that it is reading: the number of the pages is not known,
    and not known is not zero.
    """
    path = tmp_path / "a.md"
    path.write_text("the words of the document", encoding="utf-8")

    said = []
    loader.read(path, None, "", lambda done, total: said.append((done, total)))

    assert said == [(0, None)]
    """The reader says that it is reading, and says no page of nothing."""


def test_a_reader_the_user_added_is_not_asked_to_change(tmp_path):
    """The list of the readers is open, and a reader is read the way it was.

    A reader that cannot say where it is is read the way it always was: the
    user is not asked to change the reader they wrote.
    """

    def _read(path, model=None, root=""):
        return document.Document("the words of the reader that was added")

    reader = loader.register(loader.Reader("notes", (".notes",), _read))
    try:
        path = tmp_path / "a.notes"
        path.write_text("words", encoding="utf-8")

        assert loader.read(path, None, "", lambda done, total: None).text == "the words of the reader that was added"
    finally:
        loader.unregister(reader)
