"""The checks of a document: the code looks at the words and says what does not add up."""

import importlib.util

import pytest

from rag_agent import check, cli, crop, ocr, pdf

from .documents import pdf_placed


def _line(text: str, page: int = 1) -> ocr.Line:
    """A line of a page: the words of it, and where it stands."""
    return ocr.Line(x=10.0, y=100.0, size=12.0, text=text, width=200.0, top=100.0)


def test_a_sum_that_does_not_hold_is_a_doubt():
    """The words that say 3 + 4 = 8 were read wrong."""
    found = check.arithmetics_of([_line("The year was 3 + 4 = 8 and nobody said so.")])

    assert len(found) == 1
    assert found[0].kind == check.ARITHMETIC
    assert found[0].words == "3 + 4 = 8"


def test_a_sum_that_holds_is_not_a_doubt():
    """The words that say 3 + 4 = 7 are all right."""
    found = check.arithmetics_of([_line("The year was 3 + 4 = 7 and nobody said so.")])

    assert found == []


def test_a_sum_with_two_decimals_is_rounded():
    """A hundredth of a difference is a rounding, not a mistake."""
    found = check.arithmetics_of([_line("The price was 10 / 3 = 3.33 yuan.")])

    assert found == []


def test_a_date_that_cannot_be_is_a_doubt():
    """The thirteenth month is not a date."""
    found = check.shapes_of([_line("The book was printed on 2024-13-02 in the north.")])

    assert len(found) == 1
    assert found[0].kind == check.SHAPE
    assert found[0].words == "2024-13-02"


def test_an_hour_that_cannot_be_is_a_doubt():
    """The twenty-fifth hour is not an hour."""
    found = check.shapes_of([_line("The meeting was at 25:00 of the day.")])

    assert len(found) == 1
    assert found[0].words == "25:00"


def test_a_date_and_an_hour_that_can_be_are_not_doubts():
    """The words of a day are the words of a day."""
    found = check.shapes_of([_line("The book was printed on 2024-01-02 at 09:30 in the north.")])

    assert found == []


def test_a_doubt_says_where_it_stands():
    """The doubt is a place of the page, and the crop is made with it."""
    found = check.doubts_of([_line("The year was 3 + 4 = 8 and nobody said so.")], 7)

    assert found[0].page == 7
    assert found[0].left == 10.0
    assert found[0].top == 100.0
    assert found[0].width == 200.0


def test_the_doubts_of_the_code_are_the_places_to_look_at():
    """A line that does not add up is worth another look."""
    doubts = check.doubts_of([_line("The year was 3 + 4 = 8 and nobody said so.")], 1)

    found = crop.suspects_of([_line("The words of the page")], [], 1, doubts)

    assert len(found) == 1
    assert found[0].top == 100.0


def test_the_command_says_how_many_doubts_the_code_found(monkeypatch, capsys, tmp_path):
    """The code looks at the words, and the command says what it found."""
    if importlib.util.find_spec("pymupdf") is None:
        pytest.skip("the rasterizer is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(50, 600, 12, "The words of the page of the document.")]]))
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(
        ocr,
        "readings_of",
        lambda path, number, dpi=None: [("/bin/one", [_line("The year was 3 + 4 = 8 and nobody said so.")])],
    )

    assert cli.main(["reread", str(path)]) == 0

    out = capsys.readouterr().out
    assert "doubts the code found: 1" in out
