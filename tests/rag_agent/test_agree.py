"""The two readers of the machine, and the places where they do not agree."""

from pathlib import Path

from rag_agent import agree, cli, ocr, pdf


def _line(
    text: str,
    y: float = 100.0,
    x: float = 10.0,
    size: float = 12.0,
    width: float = 100.0,
    top: float = 700.0,
) -> ocr.Line:
    """A line of a reading: the words of it and the place of them."""
    return ocr.Line(x=x, y=y, size=size, text=text, width=width, top=top)


def test_two_readings_that_say_the_same_thing_do_not_disagree():
    """Two readers that read the same words have nothing to quarrel about."""
    one = [_line("The words of the page.")]
    other = [_line("The words of the page.")]

    assert agree.of_lines(one, other) == []


def test_a_word_that_one_reader_read_differently_is_a_disagreement():
    """The place where the two do not say the same thing is said out loud."""
    one = [_line("The words of the page")]
    other = [_line("The words of a page")]

    found = agree.of_lines(one, other)

    assert len(found) == 1
    assert found[0].one != found[0].other
    assert found[0].left == 10.0
    assert found[0].top == 700.0
    assert found[0].width == 100.0
    assert found[0].height == 12.0


def test_a_mark_between_the_words_is_not_a_word():
    """A reader that puts a full stop where the other one does not has not misread a word."""
    one = [_line("一样的文字。")]
    other = [_line("一样的文字.")]

    assert agree.of_lines(one, other) == []


def test_a_line_that_one_reader_did_not_see_is_a_disagreement():
    """One reader found words where the other one found nothing."""
    one = [_line("The words of the page", top=700.0)]
    other = [_line("The words of the page", top=700.0), _line("A line alone", top=600.0)]

    found = agree.of_lines(one, other)

    assert len(found) == 1
    assert found[0].one == ""
    assert found[0].other == "Alinealone"


def test_the_number_of_the_page_is_not_a_disagreement(monkeypatch):
    """The number of the page is not a word of the document."""
    one = [_line("The words of the page", top=700.0)]
    other = [_line("The words of the page", top=700.0), _line("7", top=790.0, size=9.0, width=5.0)]
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("a", one), ("b", other)])

    found = agree.of_page("book.pdf", 1)

    assert found.disagreements == ()


def test_one_reader_is_not_a_quarrel(monkeypatch):
    """There is nothing to quarrel about with one reader."""
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("a", [_line("The words")])])

    found = agree.of_page("book.pdf", 1)

    assert found.disagreements == ()
    assert found.programs == ("a",)


def test_the_command_says_where_the_two_readers_do_not_agree(monkeypatch, capsys, tmp_path):
    """The command of the house says the places, and it says where they are."""
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    one = [_line("The words of the page")]
    other = [_line("The words of a page")]
    monkeypatch.setattr(ocr, "programs_of", lambda: ["/bin/one", "/bin/two"])
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("/bin/one", one), ("/bin/two", other)])

    assert cli.main(["agree", str(path)]) == 0

    out = capsys.readouterr().out
    assert "do not say the same thing" in out
    assert "one" in out
    assert "two" in out


def test_the_command_says_when_there_is_only_one_reader(monkeypatch, capsys, tmp_path):
    """One reader is not a quarrel, and the command says so."""
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(ocr, "programs_of", lambda: ["/bin/one"])

    assert cli.main(["agree", str(path)]) == 1

    assert "only one reader" in capsys.readouterr().out


def test_the_command_says_when_the_document_has_no_scans(monkeypatch, capsys, tmp_path):
    """A page of words has no picture, and there is nothing to quarrel about."""
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(ocr, "programs_of", lambda: ["/bin/one", "/bin/two"])
    monkeypatch.setattr(pdf, "scans_of", lambda given: [])

    assert cli.main(["agree", str(path)]) == 1

    assert "no scanned pages" in capsys.readouterr().out


def test_the_places_are_written_to_a_file(monkeypatch, tmp_path):
    """The data of the places is data, and a script may read it."""
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    out = tmp_path / "places.json"
    one = [_line("The words of the page")]
    other = [_line("The words of a page")]
    monkeypatch.setattr(ocr, "programs_of", lambda: ["/bin/one", "/bin/two"])
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1])
    monkeypatch.setattr(ocr, "readings_of", lambda path, number, dpi=None: [("/bin/one", one), ("/bin/two", other)])

    assert cli.main(["agree", str(path), "--json", str(out)]) == 0

    assert out.exists()
    assert "places" in out.read_text(encoding="utf-8")


def test_the_pages_the_user_asked_for_are_the_pages_that_are_read(monkeypatch, tmp_path):
    """The pages of the user are the pages that are read, and no others."""
    path = tmp_path / "book.pdf"
    path.write_bytes(b"%PDF-1.4")
    one = [_line("The words of the page")]
    other = [_line("The words of a page")]
    asked: list[int] = []
    monkeypatch.setattr(ocr, "programs_of", lambda: ["/bin/one", "/bin/two"])
    monkeypatch.setattr(pdf, "scans_of", lambda given: [1, 2, 3])

    def _readings(path: Path, number: int, dpi: int | None = None):
        asked.append(number)
        return [("/bin/one", one), ("/bin/two", other)]

    monkeypatch.setattr(ocr, "readings_of", _readings)

    cli.main(["agree", str(path), "--pages", "2"])

    assert asked == [2]
