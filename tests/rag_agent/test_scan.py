"""The judgment of a page: the words it has, and the pictures that cover it.

A page is not always a page of words. The agent judges the page and routes
it: a scan goes to the OCR program, a figure goes to the model that sees.
"""

from __future__ import annotations

from rag_agent import scan


def test_a_page_of_words_is_a_page_of_words():
    """A page with words and no picture is read by the reader of words."""
    assert scan.judge(500, 0.0) == scan.TEXT


def test_a_page_of_a_picture_of_a_page_is_a_scan():
    """Few words and a picture that covers the page: the words are in the picture."""
    assert scan.judge(0, 1.0) == scan.SCAN


def test_a_page_with_a_few_words_and_a_picture_is_not_a_scan():
    """A page that has words of its own is not a scan: its words are read."""
    assert scan.judge(scan.WORDS + 1, 1.0) == scan.PICTURE


def test_a_figure_inside_a_page_of_words_is_a_picture():
    """A picture big enough to be a figure goes to the model that sees."""
    assert scan.judge(500, scan.FIGURE) == scan.PICTURE


def test_a_small_picture_is_not_a_figure():
    """A picture too small to be a figure is a mark, and nothing more."""
    assert scan.judge(500, scan.FIGURE - 0.01) == scan.TEXT


def test_every_road_names_the_tools_of_its_reader():
    """A road that is named is a road that can be read: the tools are with it."""
    scan_road = scan.road_of(scan.SCAN)
    picture_road = scan.road_of(scan.PICTURE)

    assert scan_road.reader == "ocr"
    assert scan_road.program == scan.PROGRAM
    assert scan_road.extra
    assert picture_road.reader == "vision"
    assert picture_road.role == scan.VISION


def test_a_scan_that_was_read_is_a_page_of_the_document():
    """A scan that the program read is a page like any other: it says so."""
    read_road = scan.road_of(scan.READ)

    assert read_road.reader == "ocr"
    assert read_road.program == scan.PROGRAM
    assert read_road.kind == scan.READ


def test_an_unknown_kind_of_page_is_a_page_of_words():
    """A kind the agent does not know is read as words: the reader does not guess."""
    assert scan.road_of("something else").kind == scan.TEXT
