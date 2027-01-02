"""The reading of the doubtful places again, by the reader at the door."""

import importlib.util

import pytest

from rag_agent import cli, crop, loader, ocr, pdf, reread

from .documents import pdf_placed, picture_of
from .fakes import FakeVision


class _Models:
    """The models of the command: the one that sees is the fake of the test."""

    def __init__(self, model: object) -> None:
        self._model = model

    def vision_model(self) -> object:
        """The model that sees a picture."""
        return self._model


def _piece(page: int = 1, top: float = 100.0) -> crop.Region:
    """A piece of a page: a rectangle of it, and the size of the words."""
    return crop.Region(page, 40.0, top, 200.0, 40.0, 12.0)


def _written(tmp_path, name: str = "piece.png"):
    """A piece that is written out: a file of it, and where it stands."""
    target = tmp_path / name
    target.write_bytes(picture_of())
    return (target, _piece())


def test_the_door_is_shut_when_there_is_no_reader(tmp_path):
    """Without a reader of the pictures nobody is asked."""
    found = reread.of(FakeVision(), [_written(tmp_path)])

    assert len(found) == 1
    assert found[0].words == ""
    assert found[0].why == reread.NO_READER


def test_the_model_that_sees_is_asked_about_the_pieces(tmp_path):
    """The reader at the door is asked, and what it says comes back."""
    model = FakeVision(answer="the words of the piece")

    found = reread.of(model, [_written(tmp_path)], reread.reader())

    assert found[0].words == "the words of the piece"
    assert model.calls == 1


def test_the_money_of_the_asking_is_counted(tmp_path):
    """Every piece is a question, and every question costs."""
    model = FakeVision(cost=0.25)

    found = reread.of(model, [_written(tmp_path, "one.png"), _written(tmp_path, "two.png")], reread.reader())

    spent = reread.spent_of(found)
    assert spent.cost == pytest.approx(0.5)
    assert spent.priced


def test_the_money_of_a_model_without_a_price_is_unknown(tmp_path):
    """A model without a price says that its money is unknown: unknown is not zero."""
    model = FakeVision(priced=False)

    found = reread.of(model, [_written(tmp_path)], reread.reader())

    spent = reread.spent_of(found)
    assert spent.cost is None
    assert not spent.priced


def test_there_is_no_model_to_ask(tmp_path):
    """A reader with no model says that there is none."""
    found = reread.of(None, [_written(tmp_path)], reread.reader())

    assert found[0].words == ""
    assert found[0].why


def test_the_reader_of_the_user_wins(tmp_path):
    """A reader of the pictures of the user is asked, and not the one of the house."""
    given = []

    def _read(path, model=None, root="", progress=None):
        """The words of the picture, by the reader of the user."""
        given.append(path)
        return reread.reader().read(path, model)

    reader = loader.Reader(reread.KIND, reread.SUFFIXES, _read)
    loader.register(reader)
    try:
        found = reread.of(FakeVision(), [_written(tmp_path)])
    finally:
        loader.unregister(reader)

    assert len(given) == 1
    assert found[0].words == "a picture of a chart"


def test_the_readings_are_the_data_of_a_script(tmp_path):
    """The words of the pieces, as data."""
    found = reread.of(FakeVision(), [_written(tmp_path)], reread.reader())

    data = reread.words_of(found)
    assert data[0]["page"] == 1
    assert data[0]["words"] == "a picture of a chart"
    assert data[0]["cost"] == pytest.approx(0.1)


def test_the_command_asks_the_door_when_the_flag_is_given(monkeypatch, capsys, tmp_path):
    """The pieces are asked about, and the money of the asking is said."""
    if importlib.util.find_spec("pymupdf") is None:
        pytest.skip("the rasterizer is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(50, 600, 12, "The words of the page of the document.")]]))
    one = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of the page", width=100.0, top=100.0)]
    other = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of a page", width=100.0, top=100.0)]
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("/bin/one", one), ("/bin/two", other)])
    monkeypatch.setattr(cli, "_models", lambda embedding="": _Models(FakeVision(answer="the words of the piece")))

    assert cli.main(["reread", str(path), "--see"]) == 0

    out = capsys.readouterr().out
    assert "the words of the piece" in out
    assert "money of the reading" in out


def test_the_command_asks_nobody_without_the_flag(monkeypatch, capsys, tmp_path):
    """Without the flag the door is shut, and nothing costs money."""
    if importlib.util.find_spec("pymupdf") is None:
        pytest.skip("the rasterizer is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[(50, 600, 12, "The words of the page of the document.")]]))
    one = [ocr.Line(x=10.0, y=100.0, size=12.0, text="The words of the page", width=100.0, top=100.0)]
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("/bin/one", one)])
    model = FakeVision()
    monkeypatch.setattr(cli, "_models", lambda embedding="": _Models(model))

    assert cli.main(["reread", str(path)]) == 0

    assert model.calls == 0
