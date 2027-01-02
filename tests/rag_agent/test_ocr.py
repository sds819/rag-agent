"""The reading of a scan: the words of a picture of a page.

The OCR program is a program of the machine, and it is not always there. The
tests write one of their own: a program that answers with the table of the
test, on the path of the machine. The table is parsed as a table, so the
words of a scan can be read without a program at all.
"""

from __future__ import annotations

import importlib.util

import pytest

from rag_agent import config, document, loader, ocr, scan

from .documents import pdf_placed
from .programs import PAGE, SCALE, on_the_path, paddle_program, program, table, without_the_path

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pymupdf") is None,
    reason="the rasterizer of a page is not installed",
)


def test_the_words_of_the_table_are_the_ones_the_program_is_sure_of():
    """The program says how sure it is: a word it is not sure of is left out."""
    answer = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "4\t1\t1\t1\t1\t0\t100\t200\t200\t20\t-1\t\n"
        "5\t1\t1\t1\t1\t0\t100\t200\t60\t20\t95.0\tHello\n"
        "5\t1\t1\t1\t1\t1\t170\t200\t60\t20\t12.0\tguessed\n"
    )

    found = ocr.parse(answer)

    assert [word.text for word in found] == ["Hello"]
    assert found[0].left == 100
    assert found[0].confidence == 95.0


def test_the_words_the_program_is_not_sure_of_are_guesses():
    """A word the program is not sure of is a word, and it is marked as one.

    The reading does not change: the word is in the line. But it says that it
    is a guess, and where it stands, so that the region of it may be cut out
    of the page and read again (§7.3).
    """
    answer = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t0\t100\t200\t60\t20\t95.0\tHello\n"
        "5\t1\t1\t1\t1\t1\t170\t200\t60\t20\t40.0\tworld\n"
    )

    lines = ocr.lines_of(ocr.parse(answer), SCALE, PAGE[1], 3)

    assert lines[0].text == "Hello world"
    assert [guess.text for guess in lines[0].guesses] == ["world"]
    assert lines[0].guesses[0].confidence == 40.0
    assert lines[0].guesses[0].page == 3
    assert lines[0].guesses[0].left == pytest.approx(170 / SCALE, abs=1)


def test_a_word_the_program_is_sure_of_is_not_a_guess():
    """The gate is a gate: the words above it are words and nothing more."""
    words = ocr.parse(table([(70, 600, 20, "the words of the line")]))

    lines = ocr.lines_of(words, SCALE, PAGE[1], 1)

    assert lines[0].guesses == ()


def test_the_gate_is_the_share_of_the_user(monkeypatch):
    """The user pins the share of the words that have to be sure of themselves."""
    assert ocr.gate() == pytest.approx(75.0)

    monkeypatch.setattr(config, "numbers", lambda: {"ocr_confidence": 0.5})

    assert ocr.gate() == pytest.approx(50.0)


def test_a_share_that_is_not_a_share_is_not_pinned(monkeypatch):
    """The file of the user does not get to break the reading of a scan."""
    monkeypatch.setattr(config, "numbers", lambda: {"ocr_confidence": 7})

    assert ocr.gate() == pytest.approx(75.0)


def test_the_gate_of_the_ruler_is_the_gate_of_the_house():
    """The ruler measures the house's standard, and the knob of the user comes back."""
    with ocr.forced(50.0):
        assert ocr.gate() == 50.0

    assert ocr.gate() == pytest.approx(75.0)


def test_the_words_of_a_line_are_one_line():
    """The words that stand on one height are one line of the page."""
    words = ocr.parse(table([(70, 600, 20, "the cat sleeps")]))

    lines = ocr.lines_of(words, SCALE, PAGE[1])

    assert len(lines) == 1
    assert lines[0].text == "the cat sleeps"
    assert lines[0].x == pytest.approx(70, abs=1)
    assert lines[0].y == pytest.approx(600, abs=1)
    assert lines[0].size == pytest.approx(20, abs=1)


def test_the_lines_come_out_in_the_order_they_are_read():
    """The page is read from the top down: the highest line comes first."""
    words = ocr.parse(table([(70, 600, 20, "the first line"), (70, 500, 20, "the second line")]))

    lines = ocr.lines_of(words, SCALE, PAGE[1])

    assert [line.text for line in lines] == ["the first line", "the second line"]


def test_the_page_is_drawn_and_the_program_reads_it(tmp_path, monkeypatch):
    """The page is a picture of a page: it is drawn, and the program reads it."""
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    lines = ocr.read(path, 1)

    assert [line.text for line in lines] == ["the words of the scan"]


def test_a_language_that_is_not_there_is_asked_again(tmp_path, monkeypatch):
    """The program does not know every language: it is asked again."""
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]), missing="chi_sim+eng")
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    lines = ocr.read(path, 1)

    assert [line.text for line in lines] == ["the words of the scan"]


def test_a_program_that_does_not_answer_says_so(tmp_path, monkeypatch):
    """A program that stops says what it said: the page is not read."""
    program(tmp_path, "", always=True)
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    with pytest.raises(ocr.OcrError) as error:
        ocr.read(path, 1)

    assert "tesseract" in str(error.value)


def test_the_program_of_the_environment_is_found(tmp_path, monkeypatch):
    """The machine keeps its programs in the bin of its environments.

    The path of the process may hold nothing — the page may be started from
    a room of its own — but the environments of the machine keep the program
    of the machine, and they are looked in.
    """
    without_the_path(monkeypatch, tmp_path)
    bin_of_the_environment = tmp_path / "bin"
    bin_of_the_environment.mkdir()
    program(bin_of_the_environment, table([(70, 600, 20, "the words of the scan")]))
    monkeypatch.setattr(ocr, "directories", lambda: [bin_of_the_environment])

    assert ocr.available()
    assert ocr.program() == str(bin_of_the_environment / "tesseract")


def test_the_program_the_user_pinned_is_the_program_that_is_used(tmp_path, monkeypatch):
    """The user may name the program: the path of the user is asked first."""
    without_the_path(monkeypatch, tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("RAG_AGENT_HOME", str(home))
    pinned = tmp_path / "elsewhere"
    pinned.mkdir()
    program(pinned, table([(70, 600, 20, "the words of the scan")]))
    (home / "settings.yaml").write_text(f"ocr_program: {pinned / 'tesseract'}\n", encoding="utf-8")

    assert ocr.program() == str(pinned / "tesseract")


def test_without_the_program_the_page_says_what_is_missing(tmp_path, monkeypatch):
    """The program is a program of the machine: without it, the page says so."""
    without_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    with pytest.raises(ocr.OcrError) as error:
        ocr.read(path, 1)

    assert "tesseract" in str(error.value)
    assert not ocr.available()


def test_a_scan_that_the_program_reads_is_a_page_of_the_document(tmp_path, monkeypatch):
    """The words of a scan go through the same reader: they are a page."""
    pytest.importorskip("pypdf")
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert "the words of the scan" in read.text
    assert read.notices[0].kind == scan.READ
    assert read.notices[0].pages == [1]


def test_the_guessed_words_of_a_document_are_said(tmp_path, monkeypatch):
    """The document says how many of its words are guesses, and where they are.

    A guess is a word of the document — the reading does not change — but it
    may be a word that was never written, and the user has to know which ones
    (§7.3).
    """
    pytest.importorskip("pypdf")
    program(tmp_path, table([(70, 600, 20, "the words of the scan", 1, 40.0)]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    said = [notice for notice in read.notices if notice.kind == document.GUESSED]
    assert said
    assert said[0].pages == [1]
    assert said[0].count == 17
    assert len(read.guesses) == 5
    assert {guess.page for guess in read.guesses} == {1}
    assert "17" in document.notice_words(said[0], "en")
    assert "17" in document.notice_words(said[0], "zh")


def test_the_words_of_a_scan_are_joined_the_way_the_words_of_a_page_are(tmp_path, monkeypatch):
    """The letters of the CJK are not separated by a space: the page joins them."""
    pytest.importorskip("pypdf")
    program(tmp_path, table([(70, 600, 20, "存储 的 版本 是 几")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert "存储的版本是几" in read.text


def test_the_words_of_a_scan_that_do_not_stand_in_a_column_are_a_picture(tmp_path, monkeypatch):
    """The cover of a book is a picture: the marks of it are not words.

    The program reads the marks of the cover — its name in the middle of it
    and its price at the bottom — and the words of a picture are scattered.
    A page of scattered words is a picture, and the model that sees reads it.
    """
    pytest.importorskip("pypdf")
    program(
        tmp_path,
        table(
            [
                (70, 600, 20, "the name of the book"),
                (300, 400, 30, "the price of it"),
                (200, 200, 25, "the publisher of it"),
            ]
        ),
    )
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert "the name of the book" not in read.text
    assert read.notices[0].kind == scan.SCAN
    assert read.notices[0].reason == scan.NO_FEW


def test_the_blocks_of_the_program_are_the_paragraphs_of_a_scan(tmp_path, monkeypatch):
    """The program says where a block of the layout ends: that is a paragraph.

    The program reads the words of a picture and it knows the blocks of the
    layout they stand in. Two blocks are two paragraphs, even when the words
    of them stand at the same place.
    """
    pytest.importorskip("pypdf")
    program(
        tmp_path,
        table(
            [
                (70, 600, 20, "the first paragraph of the page.", 1),
                (70, 580, 20, "and the words that follow them", 1),
                (70, 540, 20, "the second paragraph of the page.", 2),
                (70, 520, 20, "and the words that follow it", 2),
            ]
        ),
    )
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert read.text.split("\n\n") == [
        "the first paragraph of the page. and the words that follow them",
        "the second paragraph of the page. and the words that follow it",
    ]


def test_the_program_that_speaks_paddle_is_the_program_that_reads(tmp_path, monkeypatch):
    """A program that speaks another tongue is asked in that tongue.

    The program of paddle takes a file and not a pipe, and it writes its
    answer in a file of json. The agent asks the program of the machine in
    the ways it knows, and the way that answers is the way it speaks.
    """
    pinned = paddle_program(tmp_path, [(70, 600, 20, "the words of the scan")])
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("RAG_AGENT_HOME", str(home))
    (home / "settings.yaml").write_text(f"ocr_program: {pinned}\n", encoding="utf-8")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    lines = ocr.read(path, 1)

    assert [line.text for line in lines] == ["the words of the scan"]
    assert lines[0].x == pytest.approx(70, abs=1)
    assert lines[0].y == pytest.approx(600, abs=1)


def test_a_line_of_paddle_the_program_is_not_sure_of_is_left_out(tmp_path, monkeypatch):
    """A line the program is not sure of is a guess, and a guess is not a word."""
    pinned = paddle_program(tmp_path, [(70, 600, 20, "a word of the page")], sure=0.2)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("RAG_AGENT_HOME", str(home))
    (home / "settings.yaml").write_text(f"ocr_program: {pinned}\n", encoding="utf-8")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    assert ocr.read(path, 1) == []


def test_the_lines_of_paddle_are_blocks_of_their_own(tmp_path, monkeypatch):
    """The program of paddle says a line at a time: the blocks are made here.

    A line that stands far from the line above it begins a block of its
    own: the blank between two lines is the loudest of the signs of the
    layout, and the words decide whether the sentence ended there.
    """
    pinned = paddle_program(
        tmp_path,
        [
            (70, 600, 20, "the first paragraph of the page."),
            (70, 580, 20, "and the words that follow them"),
            (70, 520, 20, "the second paragraph of the page."),
        ],
    )
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("RAG_AGENT_HOME", str(home))
    (home / "settings.yaml").write_text(f"ocr_program: {pinned}\n", encoding="utf-8")
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    lines = ocr.read(path, 1)

    assert [line.block for line in lines] == [0, 0, 1]


def test_the_page_is_not_drawn_when_the_program_is_not_on_the_machine(tmp_path, monkeypatch):
    """A page drawn for a program that is not there buys nothing.

    The drawing of a page is the expensive part of a book of pictures, and
    the program is looked for before the page is drawn.
    """
    without_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    drawn: list[int] = []

    def counting(source: object, number: int) -> None:
        """The page was drawn: it should not have been."""
        drawn.append(number)
        raise AssertionError("the page was drawn for a program that is not there")

    monkeypatch.setattr(ocr, "_draw", counting)

    with pytest.raises(ocr.OcrError) as error:
        ocr.read(path, 1)

    assert not drawn
    assert "tesseract" in str(error.value)


def test_a_scan_that_the_program_cannot_read_keeps_its_mark_and_says_why(tmp_path, monkeypatch):
    """Without the program the page keeps its mark, and the reason is said."""
    pytest.importorskip("pypdf")
    without_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))

    read = loader.read(path)

    assert read.text == "[scan (page 1)]"
    assert read.notices[0].kind == scan.SCAN
    assert read.notices[0].reason == scan.NO_PROGRAM
    said = document.notice_words(read.notices[0])
    assert "the OCR program tesseract is not on this machine" in said
    assert "rag-agent config set ocr_program" in said
    said_zh = document.notice_words(read.notices[0], "zh")
    assert "OCR 程序 tesseract 不在这台机器上" in said_zh
    assert "rag-agent config set ocr_program" in said_zh


def test_the_dpi_of_the_user_is_the_dpi_of_the_page(tmp_path, monkeypatch):
    """The user may say how many dots an inch of a page is drawn with.

    The dpi is the wall of a book of pictures: the program reads the dots,
    and the dots are the money. The default is the one the program is
    happiest with, and the user may ask for another.
    """
    from rag_agent import config

    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    config.write_knob("ocr_dpi", "144")

    assert ocr.dpi() == 144
    _picture, scale, _height = ocr._draw(path, 1, ocr.dpi())
    assert scale == pytest.approx(144 / 72)


def test_the_dpi_of_nobody_is_the_dpi_of_the_program(tmp_path, monkeypatch):
    """Nobody says anything: the dpi is the one the program is happiest with."""
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]]))

    assert ocr.dpi() == ocr.DPI


def test_the_reader_of_a_scan_is_asked_with_the_dpi_of_the_user(tmp_path, monkeypatch):
    """The reader of a pdf hands the dpi of the user to the program."""
    from rag_agent import config, pdf

    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    config.write_knob("ocr_dpi", "144")

    asked: list[int] = []
    original = ocr.read

    def watching(read_path: object, number: int, dpi: int | None = None) -> list[ocr.Line]:
        asked.append(ocr.dpi())
        return original(read_path, number, dpi)

    monkeypatch.setattr(ocr, "read", watching)

    pdf.read(path)

    assert asked, "the program was never asked about the scan"
    assert asked[0] == 144


def test_the_reader_of_a_scan_is_its_own_module():
    """The scan has a module of its own, like the pdf does."""
    assert ocr.PROGRAM == "tesseract"
    assert ocr.EXTRA == "pip install 'rag-agent-lite[scan]'"
    assert issubclass(ocr.OcrError, RuntimeError)


def test_the_program_of_the_machine_is_asked_in_the_tongue_it_speaks(monkeypatch):
    """A program that has answered once is asked in that way first.

    The program of paddle loads its models before it looks at the page:
    asking it in the tongue of tesseract buys the load of the models and
    nothing else.
    """
    asked: list[str] = []

    def _no_answer(picture: bytes, program_path: str) -> list[ocr.Word]:
        asked.append("tesseract")
        raise ocr._NoAnswer("the program did not answer")

    def _answer(picture: bytes, program_path: str) -> list[ocr.Word]:
        asked.append("paddle")
        return [ocr.Word("a", 0.0, 0.0, 1.0, 1.0, 90.0)]

    monkeypatch.setattr(ocr, "_tesseract", _no_answer)
    monkeypatch.setattr(ocr, "_paddle", _answer)
    ocr._TONGUE.clear()

    assert ocr._run(b"", "/bin/program")
    assert ocr._run(b"", "/bin/program")

    assert asked == ["tesseract", "paddle", "paddle"]
