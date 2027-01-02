"""The reader of the pdf: the words of a page, put back into paragraphs.

A pdf is a picture of a page. The reader of the agent looks at where the
words stand: an indented line starts a paragraph, bigger letters are a
title, and the words of a paragraph are the lines that belong together.
"""

from __future__ import annotations

import importlib.util
import threading
import time

import pytest

from rag_agent import chunk, document, loader, pdf, scan, stream

from .documents import (
    pdf_bytes,
    pdf_placed,
    pdf_with_attachment,
    pdf_with_button,
    pdf_with_characters,
    pdf_with_field,
    pdf_with_note,
)
from .fakes import FakeVision

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pypdf") is None,
    reason="the reader of the pdf is not installed",
)


def _page(lines: list[tuple[float, float, float, str]]) -> bytes:
    """A pdf of one page, whose lines stand where the test puts them."""
    return pdf_placed([lines])


def test_the_lines_of_a_page_are_put_back_into_a_paragraph(tmp_path):
    """The lines of a paragraph are one paragraph, not three lines."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The first line of the paragraph"),
                (70, 580, 20, "the second line of the paragraph"),
                (70, 560, 20, "and the third one"),
            ]
        )
    )

    text = loader.read(path).text

    assert text == "The first line of the paragraph the second line of the paragraph and the third one"


def test_an_indented_line_starts_a_new_paragraph(tmp_path):
    """The page indents the line: a new paragraph starts there."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The first line of the paragraph"),
                (70, 580, 20, "and the second line"),
                (100, 540, 20, "The line of a new paragraph"),
                (70, 520, 20, "and the line that follows it"),
            ]
        )
    )

    text = loader.read(path).text

    assert text.split("\n\n") == [
        "The first line of the paragraph and the second line",
        "The line of a new paragraph and the line that follows it",
    ]


def test_a_line_that_does_not_end_a_sentence_does_not_start_a_paragraph(tmp_path):
    """The line stands further right, but the sentence went on: it is the same paragraph.

    A first line that stands further right and a hanging line that stands
    further right look the same to the reader. Only the words tell them
    apart: the line above a hanging one has not finished its sentence.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The reference of the book is on the line"),
                (85, 585, 20, "below, and it goes on here"),
                (70, 570, 20, "and the paragraph goes on."),
            ]
        )
    )

    text = loader.read(path).text

    assert text == "The reference of the book is on the line below, and it goes on here and the paragraph goes on."


def test_an_indented_line_after_a_sentence_starts_a_new_paragraph(tmp_path):
    """The page indents the line and the words ended: a new paragraph starts there."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The first paragraph ends here."),
                (85, 585, 20, "The second paragraph begins here and it"),
                (70, 570, 20, "goes on until the end of it."),
            ]
        )
    )

    text = loader.read(path).text

    assert text.split("\n\n") == [
        "The first paragraph ends here.",
        "The second paragraph begins here and it goes on until the end of it.",
    ]


def test_the_number_of_a_page_is_not_a_word_of_the_document(tmp_path):
    """The number of the page stands alone at the bottom: it is not a word."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The words of the page."),
                (70, 585, 20, "and the words that follow them."),
                (70, 570, 20, "and the words after those."),
                (70, 555, 20, "and the last words of the page."),
                (300, 470, 20, "12"),
            ]
        )
    )

    text = loader.read(path).text

    assert (
        text
        == "The words of the page. and the words that follow them. and the words after those. and the last words of the page."
    )


def test_bigger_letters_are_a_title(tmp_path):
    """The letters of a title are bigger: the title is a title."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 40, "The title of the chapter"),
                (70, 540, 20, "The words of the page."),
            ]
        )
    )

    text = loader.read(path).text

    assert text.startswith("# The title of the chapter")
    assert "The words of the page." in text


def test_a_title_that_stands_on_two_lines_is_one_title(tmp_path):
    """The title of a page is often too long: it stands on two lines."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 40, "The title of the"),
                (70, 560, 40, "chapter"),
                (70, 500, 20, "The words of the page."),
                (70, 480, 20, "and the words that follow them."),
                (70, 460, 20, "and the words after those."),
            ]
        )
    )

    text = loader.read(path).text

    assert text.startswith("# The title of the chapter")
    assert text.count("#") == 1


def test_the_words_of_a_page_keep_their_spaces(tmp_path):
    """A space between two words is a space: the reader knows the width."""
    path = tmp_path / "a.pdf"
    path.write_bytes(_page([(70, 600, 20, "the cat sleeps")]))

    assert loader.read(path).text == "the cat sleeps"


def test_a_page_of_a_pdf_that_has_no_words_is_skipped(tmp_path):
    """A page of pictures has no words: it says nothing."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[], [(70, 600, 20, "The words of the page.")]]))

    assert loader.read(path).text == "The words of the page."


def test_a_picture_of_a_page_is_marked_where_it_stands(tmp_path):
    """A picture has no words: the reader says that it is there."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [(70, 600, 20, "The words of the page.")],
                [(70, 600, 20, "The words of the second page.")],
            ],
            pictures=[(1, 100, 300, 200, 150)],
        )
    )

    text = loader.read(path).text

    assert "[image (page 2)]" in text
    assert text.index("The words of the page.") < text.index("[image (page 2)]")


def test_a_page_of_a_picture_alone_is_a_scan_and_says_where_it_is(tmp_path):
    """A page that is a picture of a page is a scan: it says so."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    assert loader.read(path).text == "[scan (page 1)]"


def test_the_pages_of_a_book_are_read_at_the_same_time(tmp_path, monkeypatch):
    """The pages of a book do not wait for each other.

    The program of the machine is the wall, and the machine of the user is
    not: a few pages are read at once.
    """
    flying = 0
    most = 0
    lock = threading.Lock()

    def counted(path, number, dpi=None):
        """The program is reading a page: it takes a moment."""
        nonlocal flying, most
        with lock:
            flying += 1
            most = max(most, flying)
        time.sleep(0.2)
        with lock:
            flying -= 1
        return []

    monkeypatch.setattr(pdf.ocr, "read", counted)
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[], [], [], []],
            pictures=[(0, 0, 0, 500, 700), (1, 0, 0, 500, 700), (2, 0, 0, 500, 700), (3, 0, 0, 500, 700)],
        )
    )

    loader.read(path)

    assert most > 1
    """More than one page was read at the same time."""


def test_a_scan_is_named_in_the_notices_of_the_document(tmp_path):
    """A scan has no words to give: the pages of it are said."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[], []], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert read.notices
    assert read.notices[0].kind == scan.SCAN
    assert read.notices[0].pages == [1]


def test_a_figure_inside_a_page_of_words_is_named_too(tmp_path):
    """A picture big enough to be a figure is a picture that was not read."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page.")]],
            pictures=[(0, 50, 100, 300, 300)],
        )
    )

    read = loader.read(path)

    assert "[image (page 1)]" in read.text
    assert read.notices[0].kind == scan.PICTURE
    assert read.notices[0].pages == [1]


def test_a_small_picture_is_not_a_notice(tmp_path):
    """A small picture is a mark: it is said where it stands, and nothing more."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page.")]],
            pictures=[(0, 100, 300, 200, 150)],
        )
    )

    read = loader.read(path)

    assert "[image (page 1)]" in read.text
    assert read.notices == []


def test_the_letters_of_a_chart_are_not_paragraphs_of_their_own(tmp_path):
    """The labels of a chart are read as labels, not as pieces of their own."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 20, "The words of the page, the first line."),
                (150, 560, 12, "120"),
                (150, 540, 12, "90"),
                (150, 520, 12, "60"),
                (70, 480, 20, "The words of the page, the second line."),
                (70, 460, 20, "The words of the page, the third line."),
                (70, 440, 20, "The words of the page, the fourth line."),
            ]
        )
    )

    text = loader.read(path).text

    assert text.count("\n\n") == 1
    assert "120 90 60" in text


def test_a_pdf_that_is_not_a_pdf_says_its_name(tmp_path):
    """A file that will not open is named: the user knows which one."""
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4 not really a pdf")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "a.pdf" in str(error.value)


def test_a_pdf_without_the_extra_says_what_to_install(tmp_path, monkeypatch):
    """The reader of a pdf is an extra: without it, the error says so."""
    import sys

    monkeypatch.setitem(sys.modules, "pypdf", None)
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "rag-agent-lite[pdf]" in str(error.value)


def test_the_reader_of_a_pdf_is_its_own_module():
    """The pdf has a module of its own, like the office does."""
    assert pdf.EXTRA == "pip install 'rag-agent-lite[pdf]'"
    assert issubclass(pdf.PdfError, RuntimeError)


def test_the_drawing_of_a_page_is_marked_where_it_stands(tmp_path):
    """A chart drawn as curves is a drawing: the reader says that it is there."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 600, 20, "Chart")]], drawings=[(0, 50, 100, 400, 500)]))

    read = loader.read(path)

    assert "[image (page 1)]" in read.text
    assert read.notices[0].kind == scan.PICTURE


def test_the_model_is_asked_about_the_page_of_a_drawing(tmp_path):
    """A drawing has no bytes of its own: the page is drawn, and the model is asked."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 600, 20, "Chart")]], drawings=[(0, 50, 100, 400, 500)]))
    model = FakeVision(answer="a chart of the revenue by quarter")

    read = loader.read(path, model)

    assert "a chart of the revenue by quarter" in read.text
    assert model.calls == 1


def test_a_page_of_words_with_a_drawing_is_not_asked_about(tmp_path):
    """A page of words is not a drawing: the money of a call is not spent on it."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page are many enough to be a page.")]],
            drawings=[(0, 50, 100, 400, 500)],
        )
    )
    model = FakeVision()

    read = loader.read(path, model)

    assert "[image (page 1)]" not in read.text
    assert model.calls == 0
    assert read.notices == []


def test_a_page_of_curves_that_the_program_could_not_read_is_looked_at(tmp_path):
    """A page of curves has no letters: the model is asked about the page."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], drawings=[(0, 20, 40, 480, 660)]))
    model = FakeVision(answer="a drawing of a house")

    read = loader.read(path, model)

    assert "a drawing of a house" in read.text
    assert "[image (page 1)]" in read.text
    assert read.notices[0].kind == scan.SEEN


def test_a_drawing_that_the_model_could_not_read_keeps_its_mark(tmp_path):
    """Without an answer the drawing keeps its mark, and the reason is said."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 600, 20, "Chart")]], drawings=[(0, 50, 100, 400, 500)]))

    read = loader.read(path, FakeVision(fails=True))

    assert "[image (page 1)]" in read.text
    assert read.notices[0].reason == scan.NO_VISION


def test_the_columns_of_a_table_that_stand_close_together(tmp_path):
    """The columns of a table may stand close: they are told apart anyway.

    The space between two cells of a table of numbers is narrower than two
    letters. One small space is not a column — but the same small space comes
    again in the next row, and that is what a column is.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 580, 10, "Name"),
                (140, 580, 10, "Qty"),
                (220, 580, 10, "Price"),
                (60, 560, 10, "Apple"),
                (97, 560, 10, "3"),
                (225, 560, 10, "1.50"),
                (60, 540, 10, "Pear"),
                (97, 540, 10, "7"),
                (225, 540, 10, "2.25"),
            ]
        )
    )

    text = loader.read(path).text

    assert "| Name | Qty | Price |" in text
    assert "| Apple | 3 | 1.50 |" in text
    assert "| Pear | 7 | 2.25 |" in text


def test_the_small_space_of_the_words_of_a_label_is_not_a_column(tmp_path):
    """The words of a label stand close together: they are one cell.

    The space between the words of a label is narrower than a letter, and it
    is the same space in every label of the page. A reader that takes it for
    a column cuts every label of the page into pieces.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 580, 10, "Fig"),
                (80, 580, 10, "1:"),
                (200, 580, 10, "The first label"),
                (60, 560, 10, "Fig"),
                (80, 560, 10, "2:"),
                (200, 560, 10, "The second label"),
                (60, 540, 10, "Fig"),
                (80, 540, 10, "3:"),
                (200, 540, 10, "The third label"),
            ]
        )
    )

    text = loader.read(path).text

    assert "| Fig 1: | The first label |" in text
    assert "| Fig | 1: |" not in text


def test_the_cells_of_a_table_are_a_table(tmp_path):
    """The cells of a table stand apart: the reader says them as a table."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 620, 10, "The table of the page."),
                (60, 580, 10, "Name"),
                (200, 580, 10, "Qty"),
                (320, 580, 10, "Price"),
                (60, 560, 10, "Apple"),
                (200, 560, 10, "3"),
                (320, 560, 10, "1.50"),
                (60, 540, 10, "Pear"),
                (200, 540, 10, "7"),
                (320, 540, 10, "2.25"),
            ]
        )
    )

    text = loader.read(path).text

    assert "| Name | Qty | Price |" in text
    assert "| --- | --- | --- |" in text
    assert "| Apple | 3 | 1.50 |" in text
    assert "| Pear | 7 | 2.25 |" in text
    assert "The table of the page." in text


def test_the_words_of_a_table_are_not_a_paragraph(tmp_path):
    """The cells of a table are not the words of a line."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 580, 10, "Name"),
                (200, 580, 10, "Qty"),
                (320, 580, 10, "Price"),
                (60, 560, 10, "Apple"),
                (200, 560, 10, "3"),
                (320, 560, 10, "1.50"),
            ]
        )
    )

    text = loader.read(path).text

    assert "Name Qty" not in text
    assert "Apple 3" not in text


def test_the_table_of_a_page_is_a_block_of_its_own(tmp_path):
    """A table is not cut: the chunker keeps the whole of it."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 580, 10, "Name"),
                (200, 580, 10, "Qty"),
                (320, 580, 10, "Price"),
                (60, 560, 10, "Apple"),
                (200, 560, 10, "3"),
                (320, 560, 10, "1.50"),
            ]
        )
    )

    blocks = chunk.blocks_of(loader.read(path).text)

    tables = [block for block in blocks if block.kind == "table"]
    assert len(tables) == 1
    assert "Apple" in tables[0].text


def test_the_lines_of_a_page_are_not_a_table(tmp_path):
    """The words of a line stand together: they are not a table."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 10, "The first line of the paragraph"),
                (70, 580, 10, "and the second line of it"),
            ]
        )
    )

    text = loader.read(path).text

    assert "|" not in text


def test_a_citation_in_a_cell_does_not_hide_the_row(tmp_path):
    """A cell that runs into the next column is still a row of the table."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 580, 10, "Name"),
                (200, 580, 10, "Qty"),
                (320, 580, 10, "Price"),
                (60, 560, 10, "Apple"),
                (200, 560, 10, "3"),
                (320, 560, 10, "1.50"),
                (60, 540, 10, "Pear (Smith et al., 2020)"),
                (200, 540, 10, "7"),
                (320, 540, 10, "2.25"),
            ]
        )
    )

    text = loader.read(path).text

    assert "| Pear (Smith et al., 2020) | 7 | 2.25 |" in text


def test_the_head_of_a_table_may_be_written_in_two_lines(tmp_path):
    """The name of the first column may stand above the rest of the head."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (60, 600, 10, "Prompt Method"),
                (200, 580, 10, "(EM)"),
                (320, 580, 10, "(Acc)"),
                (60, 560, 10, "Standard"),
                (200, 560, 10, "28.7"),
                (320, 560, 10, "57.1"),
            ]
        )
    )

    text = loader.read(path).text

    assert "| Prompt Method | (EM) | (Acc) |" in text
    assert "| Standard | 28.7 | 57.1 |" in text


def test_the_two_columns_of_a_page_are_two_flows_of_words(tmp_path):
    """Two columns are two rivers of words, and not one long line."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (72.0, 600.0, 10.0, "The left column."),
                (280.0, 600.0, 10.0, "The right column."),
                (72.0, 580.0, 10.0, "The left column again."),
                (280.0, 580.0, 10.0, "The right column again."),
            ]
        )
    )

    text = loader.read(path).text

    assert "The left column. The right column." not in text
    assert "The left column. The left column again." in text
    assert "The right column. The right column again." in text
    assert text.index("The left column.") < text.index("The right column.")


def test_an_indented_block_is_not_a_column(tmp_path):
    """A block that is indented is not a column: the words keep their order."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (72.0, 600.0, 10.0, "The first line."),
                (72.0, 580.0, 10.0, "The second line."),
                (200.0, 560.0, 10.0, "The indented line."),
                (200.0, 540.0, 10.0, "The indented line again."),
                (72.0, 520.0, 10.0, "The last line."),
            ]
        )
    )

    text = loader.read(path).text

    assert text.index("The indented line.") < text.index("The last line.")


def test_the_picture_inside_a_form_is_a_picture_of_the_page(tmp_path):
    """A form is a page of its own: the picture in it is a picture of the page."""
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], forms=[(0, 100.0, 100.0, 200.0, 200.0)]))

    text = loader.read(path).text

    assert "[image (page 1)]" in text


def test_the_words_of_a_form_stand_where_the_form_puts_them(tmp_path):
    """A form is a page of its own: its words stand where the form puts them.

    A form has a matrix of its own, and the page that draws it has a matrix
    too. A reader that knows only the first one puts the words of the form
    at the bottom of the page, and reads the page in the wrong order.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 100, 20, "The words of the page.")]],
            form_words=[(0, 70.0, 600.0, 2.0, 2.0, "The words of a form.")],
        )
    )

    text = loader.read(path).text

    assert text.index("The words of a form.") < text.index("The words of the page.")


def test_the_drawing_inside_a_form_is_a_drawing_of_the_page(tmp_path):
    """The curves of a form are the curves of the page.

    A chart that a program put into a form is a chart of the page, and the
    reader has to say that it is there: the page is drawn, and the model that
    sees is asked about the page.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page are many enough to be a page.")]],
            form_curves=[(0, 50.0, 100.0, 3.0, 3.0, "")],
        )
    )
    model = FakeVision(answer="a chart of the revenue by quarter")

    read = loader.read(path, model)

    assert "[image (page 1)]" in read.text
    assert "a chart of the revenue by quarter" in read.text
    assert model.calls == 1


def test_the_curves_of_a_form_that_holds_the_words_are_not_a_drawing(tmp_path):
    """The curves of a form that holds the words of the page are the words.

    The letters of a book that is drawn and not typed are curves too, and
    the money of a call is not spent on every page that has a line in it.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 100, 20, "A line of the page.")]],
            form_curves=[(0, 70.0, 600.0, 2.0, 2.0, "The words of a form are many enough to be a page.")],
        )
    )
    model = FakeVision()

    read = loader.read(path, model)

    assert read.text.index("The words of a form are many enough to be a page.") < read.text.index("A line of the page.")
    assert "[image (page 1)]" not in read.text
    assert model.calls == 0


def test_the_letters_of_a_form_are_the_size_they_stand_at(tmp_path):
    """A chart is drawn big and shrunk into its place: its letters are small.

    The font of a chart may be a big one, and the letters of it stand small
    on the page. What the reader compares is what stands on the page: the
    letters of a chart are labels, and a label is not a title.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 100, 10, "The words of the page are many enough to be a page.")]],
            form_curves=[(0, 70.0, 600.0, 0.2, 0.2, "65.0")],
            form_size=24.0,
        )
    )

    text = loader.read(path).text

    assert "65.0" in text
    assert "#" not in text


def test_the_words_of_a_file_the_pdf_carries_are_read(tmp_path):
    """A pdf may carry a file of its own: the words of it are the words of it.

    The attachment of a pdf is a pdf of its own, and the reader of pdfs reads
    it: the words of the attached file are found by a search.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_attachment("inner.pdf", pdf_bytes(["The words of the attached pdf."])))

    text = loader.read(path).text

    assert "The words of the attached pdf." in text
    assert "### embedded" in text


def test_a_file_the_pdf_carries_that_cannot_be_read_is_said(tmp_path):
    """A file that is not a pdf is a file the agent cannot read.

    Its words are out of reach, and the user has to know that they are there.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_attachment("notes.txt", b"the words of a file that is not a pdf"))

    notices = loader.read(path).notices

    said = [notice for notice in notices if notice.kind == document.EMBEDDED]
    assert said
    assert said[0].count == 1


def test_the_words_of_a_font_that_cannot_say_are_not_words(tmp_path):
    """A font of characters that says nothing about its letters has no words.

    The codes of such a font say which character of the font is drawn, and
    nothing more. A reader that takes them for letters says words that the
    document does not have, and the words of the document are then wrong.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_characters("Hello"))

    read = loader.read(path)

    assert "Hello" not in read.text
    said = [notice for notice in read.notices if notice.kind == document.UNREADABLE]
    assert said
    assert said[0].count == 1


def test_the_words_of_a_note_are_read(tmp_path):
    """A note stands beside the page: its words are words of the document.

    A note is what a person wrote on the page, and the reader of a document
    reads it as well as the words that are printed there.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_note("the words of the note"))

    text = loader.read(path).text

    assert "the words of the note" in text
    assert "### notes" in text


def test_the_words_of_a_form_are_read(tmp_path):
    """The value of a field stands in the file of the form, not on the page.

    The page shows the picture of the field, and that picture is drawn by the
    program that opens the pdf: a reader of words finds nothing there.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_field("the name of the field", "the value of the field"))

    text = loader.read(path).text

    assert "the value of the field" in text
    assert "the name of the field" in text
    assert "### forms" in text


def test_the_value_of_a_field_the_page_already_says_is_not_said_twice(tmp_path):
    """A form that was flattened shows its value on the page already.

    The document says a word once: the picture of the field is the value
    itself, and the value is not a second word.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_field("the name of the field", "The words of the page."))

    text = loader.read(path).text

    assert text.count("The words of the page.") == 1


def test_the_state_of_a_box_is_not_a_word(tmp_path):
    """A button is not a word: nobody wrote "off" in it.

    The state of a box that nobody ticked is a word of nobody, and a form
    full of boxes would fill the index with it.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_with_button("the name of the box", "Off"))

    text = loader.read(path).text

    assert "Off" not in text
    assert "the name of the box" not in text


def test_the_stream_of_a_page_is_read_once(tmp_path, monkeypatch):
    """The words of a page and the drawings of a page share one read.

    The stream of a page is big — the letters of a book that is drawn and
    not typed are curves, and there are megabytes of them — and the reader
    of the words and the reader of the drawings used to parse it each for
    themselves. Parsing it twice is reading the book twice.

    The tokenizer of the agent reads it now: pypdf does not parse the stream
    of a page at all.
    """
    from pypdf.generic import _data_structures

    original = _data_structures.ContentStream._parse_content_stream
    parsed: list[int] = []

    def counting(self, stream):
        parsed.append(1)
        return original(self, stream)

    monkeypatch.setattr(_data_structures.ContentStream, "_parse_content_stream", counting)

    read: list[bytes] = []
    ours = stream.operations_of

    def counting_ours(data: bytes, keep: frozenset[bytes]):
        read.append(data)
        return ours(data, keep)

    monkeypatch.setattr(stream, "operations_of", counting_ours)

    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 100, 20, "The words of the page.")], [(70, 100, 20, "The words of page two.")]]))

    loader.read(path)

    assert len({id(one) for one in read}) == 2, "the two pages of the document were not read once each"
    assert not parsed, "pypdf parsed a stream that our tokenizer had read"


def test_the_words_of_a_page_do_not_move_when_our_tokenizer_reads_the_stream(tmp_path, monkeypatch):
    """The tokenizer of the agent must not move a word of the page.

    The words of a page are the words of its text operators, and the
    operands of those operators are what pypdf's reader expects. A tokenizer
    that reads the stream another way moves every word of the book.
    """
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 100, 20, "The words of the page.")]]))

    ours = loader.read(path).text

    def not_ours(data: bytes, keep: frozenset[bytes]):
        return None

    monkeypatch.setattr(stream, "operations_of", not_ours)

    assert loader.read(path).text == ours


def test_the_fonts_of_a_document_are_read_once(tmp_path, monkeypatch):
    """The fonts of a document are read once, and not once a page.

    pypdf reads the fonts of a page again for every page: a book of four
    fonts has its four fonts read four hundred times, and that is a third
    of the reading of the book. The reader lends pypdf the fonts it has
    read.
    """
    from pypdf.generic import _font

    original = _font.Font.from_font_resource
    built: list[int] = []

    def counting(cls, font_resource):
        built.append(1)
        return original(font_resource)

    monkeypatch.setattr(_font.Font, "from_font_resource", classmethod(counting))
    house = _font.Font.__dict__["from_font_resource"]
    """The house of pypdf as it is now: the reader must leave it as it was."""

    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 100, 20, "The words of the page.")], [(70, 100, 20, "The words of page two.")]]))

    loader.read(path)

    assert len(built) == 1, "the font of the document was read once a page"
    assert _font.Font.__dict__["from_font_resource"] is house, "the house of pypdf was left patched"


def test_the_text_of_a_document_is_not_a_title_when_an_appendix_is_smaller(tmp_path):
    """The body of a document is the text that takes the most room.

    An appendix written in a small font has more lines than the text of the
    document, and more words, but it takes less room on the page, and it must
    not take the body away from the text: the text of the document is a
    paragraph, not a pile of titles.
    """
    text = [(70, 700 - 14 * n, 12, "The text of the document stands here.") for n in range(5)]
    appendix = [(70, 700 - 9 * n, 8, "The appendix stands here.") for n in range(9)]
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([text, appendix]))

    read = loader.read(path).text

    assert "The text of the document stands here." in read, "the text of the document was lost"
    assert "# The text of the document stands here." not in read, "the text of the document is a title"


def test_the_page_is_given_back_the_stream_it_had(tmp_path):
    """The reader lends the page the stream it parsed, and takes it back.

    The page is not ours to keep: the reader of the page after this one
    must find the stream that was there, and not the one we parsed.
    """
    from pypdf import PdfReader

    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(70, 100, 20, "The words of the page.")]]))

    reader = PdfReader(str(path))
    page = reader.pages[0]
    before = page["/Contents"]

    pdf._lines_of(page, 1, reader, pdf._Fonts())

    assert page["/Contents"] is before


def test_a_stamp_in_the_margin_of_the_page_does_not_cut_the_paragraph(tmp_path):
    """A stamp stands in the margin of a page: it is not the margin of the words."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (30, 600, 10, "A stamp of the margin"),
                (70, 580, 10, "The first line of the paragraph"),
                (70, 560, 10, "the second line of the paragraph"),
            ]
        )
    )

    text = loader.read(path).text

    assert text.split("\n\n") == [
        "A stamp of the margin The first line of the paragraph the second line of the paragraph"
    ]


def test_a_block_that_stands_further_right_is_one_paragraph(tmp_path):
    """A block that is indented as a whole is a block, and not two paragraphs."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 600, 10, "The first line of the page"),
                (70, 580, 10, "the second line of the page"),
                (100, 540, 10, "The first line of the block"),
                (100, 520, 10, "the second line of the block"),
            ]
        )
    )

    text = loader.read(path).text

    assert "The first line of the block the second line of the block" in text


def test_a_title_that_is_used_once_is_not_a_level_of_its_own(tmp_path):
    """A cover that says its name in a size of its own does not push the chapters down."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        _page(
            [
                (70, 620, 30, "The name of the book"),
                (70, 560, 25, "The title that stands alone"),
                (70, 500, 20, "The first chapter"),
                (70, 480, 10, "The words of the first chapter"),
                (70, 440, 20, "The second chapter"),
                (70, 420, 10, "The words of the second chapter"),
            ]
        )
    )

    text = loader.read(path).text

    assert "## The title that stands alone" in text
    assert "## The first chapter" in text


def test_a_stamp_that_stands_sideways_is_not_a_word_of_the_page():
    """A stamp of the margin of a page stands sideways: the reader does not read it."""
    page = pdf._Page(
        number=1,
        lines=[
            pdf._Line(x=70, y=600, size=10, text="The first line of the paragraph."),
            pdf._Line(x=70, y=580, size=10, text="The second line of the paragraph."),
            pdf._Line(x=30, y=560, size=20, text="A stamp of the margin", sideways=True),
            pdf._Line(x=70, y=540, size=10, text="The third line of the paragraph."),
        ],
    )

    text, _titles = pdf._markdown([page], 10.0, 20.0, {20.0: 1})

    assert "A stamp" not in text
    assert text == (
        "The first line of the paragraph. The second line of the paragraph. The third line of the paragraph."
    )
