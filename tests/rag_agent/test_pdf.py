"""The reader of the pdf: the words of a page, put back into paragraphs.

A pdf is a picture of a page. The reader of the agent looks at where the
words stand: an indented line starts a paragraph, bigger letters are a
title, and the words of a paragraph are the lines that belong together.
"""

from __future__ import annotations

import importlib.util

import pytest

from rag_agent import loader, pdf, scan

from .documents import pdf_placed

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
