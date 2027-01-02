"""The places of a page that are worth reading again, and the pieces they make."""

import importlib.util

import pytest

from rag_agent import agree, cli, crop, ocr, pdf

from .documents import pdf_placed


def _place(
    page: int = 1, left: float = 10.0, top: float = 100.0, width: float = 20.0, height: float = 12.0
) -> crop.Place:
    """A place of a page: a rectangle of it."""
    return crop.Place(page, left, top, width, height)


def test_two_places_that_stand_close_are_one_piece():
    """The places that stand close together are one piece to look at."""
    found = crop.regions_of([_place(left=10.0), _place(left=25.0)])

    assert len(found) == 1
    assert found[0].left == 10.0
    assert found[0].width == 35.0


def test_two_places_that_stand_far_are_two_pieces():
    """The places that stand far apart are two pieces."""
    found = crop.regions_of([_place(top=100.0), _place(top=400.0)])

    assert len(found) == 2


def test_the_words_of_the_same_line_are_one_piece():
    """Two words of one line are one piece: the piece of a line is the line."""
    found = crop.regions_of([_place(left=10.0), _place(left=300.0)])

    assert len(found) == 1


def test_the_pieces_of_two_pages_are_two_pieces():
    """A piece does not cross a page."""
    found = crop.regions_of([_place(page=1), _place(page=2)])

    assert len(found) == 2


def test_a_piece_carries_the_words_above_and_below_it():
    """A word is read in the company of the words around it."""
    region = crop.regions_of([_place(top=100.0, height=12.0)])[0]

    grown = crop.with_neighbours(region)

    assert grown.top < region.top
    assert grown.height > region.height


def test_the_places_of_the_guesses_and_of_the_disagreements_are_the_places():
    """A guess and a disagreement are both a rectangle worth another look."""
    guesses = [ocr.Guess("a", 60.0, 1, 10.0, 100.0, 20.0, 12.0)]
    disagreements = [agree.Disagreement(1, 40.0, 200.0, 20.0, 12.0, "a", "b")]

    found = crop.places_of(guesses, disagreements)

    assert len(found) == 2
    assert found[0].page == 1
    assert found[0].top == 100.0
    assert found[1].top == 200.0


def test_the_picture_of_a_piece_is_a_picture(tmp_path):
    """The piece is drawn by the rasterizer of the house, and only that piece."""
    if importlib.util.find_spec("pymupdf") is None:
        pytest.skip("the rasterizer is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(50, 600, 12, "The words of the page of the document.")]]))
    region = crop.Region(1, 40.0, 100.0, 200.0, 40.0, 12.0)

    found = crop.picture_of(path, 1, region)

    assert found[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_suspects_of_a_page_are_the_guesses_and_the_disagreements():
    """The words the program was not sure of and the words the two readers
    do not agree about are both worth another look."""
    guesses = [ocr.Guess("a", 60.0, 1, 10.0, 100.0, 20.0, 12.0)]
    one = [
        ocr.Line(
            x=10.0, y=100.0, size=12.0, text="The words of the page", width=100.0, top=100.0, guesses=tuple(guesses)
        )
    ]
    other = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of a page", width=100.0, top=100.0)]

    found = crop.suspects_of(one, other, 1)

    assert len(found) == 2


def test_the_command_cuts_the_doubtful_places_out(monkeypatch, capsys, tmp_path):
    """The pieces are written out, and the command says how many there are."""
    if importlib.util.find_spec("pymupdf") is None:
        pytest.skip("the rasterizer is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(50, 600, 12, "The words of the page of the document.")]]))
    folder = tmp_path / "pieces"
    one = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of the page", width=100.0, top=100.0)]
    other = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of a page", width=100.0, top=100.0)]
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("/bin/one", one), ("/bin/two", other)])

    assert cli.main(["reread", str(path), "--crops", str(folder)]) == 0

    out = capsys.readouterr().out
    assert "doubtful places" in out
    assert list(folder.glob("*.png"))
