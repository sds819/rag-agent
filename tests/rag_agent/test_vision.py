"""The reading of a figure: the model that sees is asked what is in it.

The model of the test is a model of its own: it writes what it was told to
write, and it keeps the messages it was given, so that the test can see that
the picture really went into the message.

The figures of a pdf and the pictures of the office documents are read the
same way: the model is asked, and what it says becomes words of the document.
"""

from __future__ import annotations

import base64
import importlib.util

import pytest

from rag_agent import document, loader, scan, vision

from .documents import pdf_placed, picture_of
from .fakes import FakeVision

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("PIL") is None,
    reason="the reader of the pictures is not installed",
)

office_readers = pytest.mark.skipif(
    not all(importlib.util.find_spec(name) is not None for name in ("docx", "pptx")),
    reason="the readers of the office are not installed",
)


def _figure(tmp_path, size: tuple[int, int, int, int] = (0, 50, 100, 300, 300)) -> str:
    """A pdf of a page of words with a figure on it."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page.")]],
            pictures=[size],
        )
    )
    return str(path)


def test_the_words_of_the_model_are_the_words_of_the_document(tmp_path):
    """A figure has no words: what the model says about it is found."""
    path = _figure(tmp_path)

    read = loader.read(path, FakeVision(answer="a chart of the revenue by quarter"))

    assert "a chart of the revenue by quarter" in read.text
    assert "[image (page 1)]" in read.text


def test_the_model_is_asked_with_the_picture_in_the_message(tmp_path):
    """The picture goes into the message as the picture it is."""
    path = _figure(tmp_path)
    model = FakeVision()

    loader.read(path, model)

    assert model.calls == 1
    parts = model.messages[0]["content"]
    assert parts[0]["type"] == "text"
    assert parts[1]["type"] == "image_url"
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1])


def test_the_page_of_a_figure_that_was_read_is_named(tmp_path):
    """The words of a picture are words of a picture: the page is named."""
    path = _figure(tmp_path)

    read = loader.read(path, FakeVision())

    assert read.notices[0].kind == scan.SEEN
    assert read.notices[0].pages == [1]
    assert "read by the model that sees" in document.notice_words(read.notices[0])
    assert "由看图的模型读出" in document.notice_words(read.notices[0], "zh")


def test_a_figure_that_the_model_could_not_read_keeps_its_mark(tmp_path):
    """Without an answer the picture keeps its mark, and the reason is said."""
    path = _figure(tmp_path)

    read = loader.read(path, FakeVision(fails=True))

    assert "[image (page 1)]" in read.text
    assert "a chart of the revenue by quarter" not in read.text
    assert read.notices[0].kind == scan.PICTURE
    assert read.notices[0].reason == scan.NO_VISION
    assert "the model that sees did not answer" in document.notice_words(read.notices[0])
    assert "看图的模型没有回答" in document.notice_words(read.notices[0], "zh")


def test_a_figure_that_is_too_small_is_not_a_question(tmp_path):
    """A small picture is a mark: it is not worth the money of a call."""
    path = _figure(tmp_path, (0, 100, 300, 200, 150))
    model = FakeVision()

    read = loader.read(path, model)

    assert model.calls == 0
    assert "[image (page 1)]" in read.text
    assert read.notices == []


def test_a_figure_with_too_few_dots_is_not_a_question(tmp_path):
    """A picture of one dot is a picture of nothing: the model is not asked."""
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [[(70, 600, 20, "The words of the page.")]],
            pictures=[(0, 50, 100, 300, 300)],
            side=1,
        )
    )
    model = FakeVision()

    read = loader.read(path, model)

    assert model.calls == 0
    assert "[image (page 1)]" in read.text
    assert read.notices[0].reason == scan.NO_TINY
    assert "the picture is too small to be read" in document.notice_words(read.notices[0])
    assert "图片太小" in document.notice_words(read.notices[0], "zh")


def test_a_figure_without_a_model_that_sees_says_who_would_read_it(tmp_path):
    """Nobody was asked: the notice says the model that would read it."""
    path = _figure(tmp_path)

    read = loader.read(path)

    assert read.notices[0].kind == scan.PICTURE
    assert read.notices[0].reason == scan.NO_MODEL
    assert "there is no model that sees" in document.notice_words(read.notices[0])
    assert "没有能看图的模型" in document.notice_words(read.notices[0], "zh")


def test_the_money_of_the_reading_travels_with_the_document(tmp_path):
    """What the call cost is said: the cost of a model without a price is unknown."""
    path = _figure(tmp_path)

    read = loader.read(path, FakeVision(cost=0.25))

    assert read.usage.cost == 0.25
    assert read.usage.model == "fake-vision"


def test_the_words_of_the_model_are_one_line(tmp_path):
    """The model answers in lines, and the lines are one line in the text."""
    path = _figure(tmp_path)

    read = loader.read(path, FakeVision(answer="a chart\nof the revenue\n"))

    assert "a chart of the revenue" in read.text
    assert "\n" not in read.text.split("[image (page 1)]")[1]


def test_the_reader_of_a_picture_is_its_own_module():
    """The picture has a module of its own, like the scan has."""
    assert vision.ROLE == scan.VISION
    assert issubclass(vision.VisionError, RuntimeError)


def _word_document(tmp_path, side: int = 64) -> str:
    """A word document with a picture in it."""
    import docx

    picture = tmp_path / "a.png"
    picture.write_bytes(picture_of(side))
    document = docx.Document()
    document.add_paragraph("Before the picture.")
    document.add_picture(str(picture))
    document.add_paragraph("After the picture.")
    path = tmp_path / "a.docx"
    document.save(str(path))
    return str(path)


def _slide_show(tmp_path, side: int = 64) -> str:
    """A slide show with a picture on its slide."""
    from pptx import Presentation
    from pptx.util import Inches

    picture = tmp_path / "a.png"
    picture.write_bytes(picture_of(side))
    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The slide"
    slide.shapes.add_picture(str(picture), Inches(1), Inches(2), width=Inches(1))
    path = tmp_path / "a.pptx"
    show.save(str(path))
    return str(path)


@office_readers
def test_the_words_of_the_model_are_the_words_of_a_word_document(tmp_path):
    """A picture has no words: what the model says about it is found."""
    path = _word_document(tmp_path)

    read = loader.read(path, FakeVision(answer="a chart of the revenue by quarter"))

    assert "a chart of the revenue by quarter" in read.text
    assert "[image]" in read.text
    assert "Before the picture." in read.text


@office_readers
def test_the_picture_of_a_word_document_goes_into_the_message(tmp_path):
    """The picture goes into the message as the picture it is."""
    path = _word_document(tmp_path)
    model = FakeVision()

    loader.read(path, model)

    assert model.calls == 1
    parts = model.messages[0]["content"]
    assert parts[1]["type"] == "image_url"
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1])


@office_readers
def test_the_pictures_of_a_word_document_that_were_read_are_named(tmp_path):
    """The words of a picture are words of a picture: they are named."""
    path = _word_document(tmp_path)

    read = loader.read(path, FakeVision())

    assert read.notices[0].kind == scan.SEEN
    assert read.notices[0].count == 1
    assert "read by the model that sees" in document.notice_words(read.notices[0])
    assert "由看图的模型读出" in document.notice_words(read.notices[0], "zh")


@office_readers
def test_a_word_document_without_a_model_that_sees_says_who_would_read_it(tmp_path):
    """Nobody was asked: the notice says the model that would read it."""
    path = _word_document(tmp_path)

    read = loader.read(path)

    assert read.notices[0].kind == scan.PICTURE
    assert read.notices[0].reason == scan.NO_MODEL
    assert read.notices[0].count == 1
    assert "there is no model that sees" in document.notice_words(read.notices[0])
    assert "没有能看图的模型" in document.notice_words(read.notices[0], "zh")


@office_readers
def test_a_picture_the_model_could_not_read_keeps_its_mark(tmp_path):
    """Without an answer the picture keeps its mark, and the reason is said."""
    path = _word_document(tmp_path)

    read = loader.read(path, FakeVision(fails=True))

    assert "[image]" in read.text
    assert read.notices[0].kind == scan.PICTURE
    assert read.notices[0].reason == scan.NO_VISION
    assert "the model that sees did not answer" in document.notice_words(read.notices[0])


@office_readers
def test_a_picture_with_too_few_dots_is_not_a_question(tmp_path):
    """A picture of one dot is a picture of nothing: the model is not asked."""
    path = _word_document(tmp_path, side=1)
    model = FakeVision()

    read = loader.read(path, model)

    assert model.calls == 0
    assert "[image]" in read.text
    assert read.notices[0].reason == scan.NO_TINY


@office_readers
def test_the_picture_of_a_slide_is_read_too(tmp_path):
    """A slide show is a document of the office, and its pictures are read."""
    path = _slide_show(tmp_path)

    read = loader.read(path, FakeVision(answer="a photograph of a harbour"))

    assert "a photograph of a harbour" in read.text
    assert "## The slide" in read.text
    assert read.notices[0].kind == scan.SEEN


@office_readers
def test_the_money_of_the_reading_of_a_word_document_travels_with_it(tmp_path):
    """What the call cost is said: the cost of a model without a price is unknown."""
    path = _word_document(tmp_path)

    read = loader.read(path, FakeVision(cost=0.25))

    assert read.usage.cost == 0.25
    assert read.usage.model == "fake-vision"


def test_a_picture_of_a_kind_that_no_model_can_see_is_not_a_question():
    """A drawing of the old office is not a picture a model can look at."""
    picture, mime, reason = vision.prepare(b"\x00\x01\x02", "image/x-emf")

    assert picture == b""
    assert mime == ""
    assert reason == scan.NO_PICTURE
