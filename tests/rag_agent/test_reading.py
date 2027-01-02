"""The ruler of the reading: what a reading of a document must show.

A document read badly is cut badly, and a piece cut badly is a piece that no
search can find. The ruler measures the text of a reading — the text of the
reader of the agent, or the markdown of another program — against the facts
of the document.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from rag_agent import cli, config, loader, reading, words

from .documents import pdf_placed

TEXT = """# The title of the document

The first paragraph of the document says a whole thing.

## A little title

The second paragraph stands under the little title.

| A | B |
| --- | --- |
| 1 | 2 |
"""


def _golden(tmp_path, name: str, body: str) -> str:
    """A golden set of one document, written to a file of its own."""
    path = tmp_path / f"{name}.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_a_reading_says_what_it_has():
    """A reading has titles, tables, paragraphs and letters."""
    found = reading.of_text(TEXT)

    assert found.titles == ("The title of the document", "A little title")
    assert found.tables == 1
    assert found.paragraphs == 2
    assert found.letters == len("".join(TEXT.split()))


def test_a_picture_in_a_reading_is_not_a_word_of_the_document():
    """The data of a picture is not a word: the ruler does not count it."""
    found = reading.of_text("The words of the page.\n\n![a figure](data:image/png;base64,AAAABBBBCCCC)\n")

    assert found.letters == len("Thewordsofthepage.")
    assert found.paragraphs == 1


def test_a_table_in_a_html_is_a_table_of_the_document():
    """A program may write its tables in html: the ruler reads them.

    The tags of the html are the marks of the html and not the words of the
    document, so the words of a cell have to join again before the ruler
    looks for a sentence.
    """
    found = reading.of_text(
        "# The title\n\n"
        "<table><tbody><tr><td>Standard</td><td>28.7</td><td>57.1</td></tr></tbody></table>\n\n"
        "The words of the page.\n"
    )

    assert found.tables == 1
    assert found.paragraphs == 1
    assert reading.bare("Standard 28.7 57.1") in reading.bare(found.text)


def test_a_paragraph_that_ends_in_the_middle_of_a_sentence_is_a_break():
    """A paragraph that ends with a word may go on: the reader cut it."""
    assert reading.cut("The sentence is not over")
    assert not reading.cut("The sentence is over.")
    assert reading.cut("这句话没有说完")
    assert not reading.cut("这句话说完了。")
    assert not reading.cut("- a list is not a paragraph that was cut")


def test_the_words_of_a_reading_are_counted_without_their_spaces():
    """The spaces of a reader are not its words: a Chinese book is counted the same way."""
    assert reading.bare("一 二 三") == "一二三"
    assert reading.folded("Introduction") == reading.folded("I NTRODUCTION")


def test_the_sentences_that_are_not_there_are_named():
    """A reading that lost a sentence says which one it lost."""
    expectation = reading.Expectation(
        id="r001",
        document="a.md",
        sentences=("The first paragraph of the document says a whole thing.", "A sentence that is not there."),
    )

    measurement = reading.measure(reading.of_text(TEXT), expectation)

    assert measurement.coverage == 0.5
    assert measurement.missing == ("A sentence that is not there.",)
    assert not measurement.ok


def test_the_breaks_of_a_document_are_not_judged_when_nothing_is_said():
    """Nothing said about the breaks is nothing judged.

    The breaks of a scan are the breaks the OCR program leaves, and two
    programs leave two different ones — the standard of a scan is not the
    document, it is the program (§13.8).
    """
    cut = "The paragraph is not over\n\nand the words go on\n"
    expectation = reading.Expectation(id="r003", document="a.md", breaks=None)

    measurement = reading.measure(reading.of_text(cut), expectation)

    assert measurement.breaks == 1
    assert measurement.breaks_allowed is None
    assert measurement.ok

    strict = reading.Expectation(id="r003", document="a.md", breaks=0)

    assert not reading.measure(reading.of_text(cut), strict).ok


def test_the_annotation_that_says_nothing_about_the_breaks_is_read_as_it_is(tmp_path):
    """The golden of the readings says what it says: nothing is nothing."""
    path = _golden(
        tmp_path,
        "nothing",
        "items:\n"
        "  - id: r001\n"
        "    document: a.md\n"
        "    sentences:\n"
        "      - The first paragraph of the document says a whole thing.\n"
        "    breaks:\n",
    )

    expectations = reading.load_golden(path)

    assert expectations[0].breaks is None
    assert expectations[0].sentences == ("The first paragraph of the document says a whole thing.",)


def test_the_titles_must_come_in_the_order_of_the_document():
    """A reader that read two columns the wrong way round has all the titles and none of the order."""
    reading_text = "# Second\n\n# First\n"
    expectation = reading.Expectation(id="r001", document="a.md", titles=("First", "Second"))

    measurement = reading.measure(reading.of_text(reading_text), expectation)

    assert measurement.titles_found == 2
    assert not measurement.titles_missing
    assert not measurement.order
    assert not measurement.ok


def test_the_titles_that_the_document_does_not_have_are_told():
    """The marks of the cover are not the titles of the document."""
    expectation = reading.Expectation(id="r001", document="a.md", titles=("The title of the document",))

    measurement = reading.measure(reading.of_text(TEXT), expectation)

    assert measurement.titles_missing == ()
    assert measurement.titles_extra == ("A little title",)


def test_a_document_that_is_not_here_is_not_measured(tmp_path):
    """The books of the user are not in the folder of the project: they are skipped."""
    expectation = reading.Expectation(id="r001", document="the_book.pdf")

    found = reading.run([expectation], tmp_path)

    assert len(found) == 1
    assert not found[0].here
    assert not found[0].ok


def test_the_annotation_is_stale_when_the_file_is_another_one(tmp_path):
    """The facts were written against that file: another file is another document."""
    (tmp_path / "a.md").write_text(TEXT, encoding="utf-8")
    expectation = reading.Expectation(id="r001", document="a.md", sha256="0" * 64)

    found = reading.run([expectation], tmp_path)

    assert found[0].here
    assert found[0].stale
    assert not found[0].ok


def test_the_reading_of_a_pdf_is_measured(tmp_path):
    """A pdf is read by the reader of the agent, and the ruler measures what it read."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The first paragraph of the document says a whole thing."),
                    (70, 540, 12, "The second paragraph stands under the little title."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(
        id="r001",
        document="a.pdf",
        titles=("The title of the document",),
        sentences=("The first paragraph of the document says a whole thing.",),
    )

    found = reading.run([expectation], tmp_path)

    assert found[0].here
    assert found[0].titles_found == 1
    assert found[0].coverage == 1.0


def test_the_guessed_letters_of_a_reading_are_measured(tmp_path):
    """A reading says how many of its letters are guesses, and the ruler measures it."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The words of the paragraph of the document."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(id="r001", document="a.pdf", guessed=0)

    found = reading.run([expectation], tmp_path)

    assert found[0].guessed == 0
    assert found[0].guessed_expected == 0
    assert found[0].ok


def test_the_guessed_letters_are_judged_when_the_annotation_says_how_many(tmp_path):
    """A reading that guesses more than the document says is not the document."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The words of the paragraph of the document."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(id="r001", document="a.pdf", guessed=12)

    found = reading.run([expectation], tmp_path)

    assert found[0].guessed == 0
    assert not found[0].ok


def test_the_pages_of_the_titles_are_measured(tmp_path):
    """The reading says the page every title stands on, and the ruler judges it."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The words of the paragraph of the document."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(
        id="r001",
        document="a.pdf",
        titles=("The title of the document",),
        title_pages={"The title of the document": 1},
    )

    found = reading.run([expectation], tmp_path)

    assert found[0].pages_right == 1
    assert found[0].pages_total == 1
    assert found[0].ok


def test_a_title_on_the_wrong_page_is_not_right(tmp_path):
    """The page of a title is a fact about the document, and it is judged."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The words of the paragraph of the document."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(
        id="r001",
        document="a.pdf",
        titles=("The title of the document",),
        title_pages={"The title of the document": 7},
    )

    found = reading.run([expectation], tmp_path)

    assert found[0].pages_right == 0
    assert found[0].pages_total == 1
    assert not found[0].ok


def test_the_ruler_measures_with_the_gate_of_the_house(tmp_path, monkeypatch):
    """The knob of the user is not allowed to change the ruler (§7.3)."""
    if importlib.util.find_spec("pypdf") is None:
        pytest.skip("the reader of the pdf is not installed")
    monkeypatch.setattr(config, "numbers", lambda: {"ocr_confidence": 0.01})
    path = tmp_path / "a.pdf"
    path.write_bytes(
        pdf_placed(
            [
                [
                    (50, 600, 20, "The title of the document"),
                    (50, 560, 12, "The words of the paragraph of the document."),
                ]
            ]
        )
    )
    expectation = reading.Expectation(id="r001", document="a.pdf", guessed=0)

    found = reading.run([expectation], tmp_path)

    assert found[0].guessed == 0


def test_the_command_measures_the_documents_of_the_folder(tmp_path, capsys):
    """The command is the gate: it says what it measured, and it says that it is over."""
    (tmp_path / "a.md").write_text(TEXT, encoding="utf-8")
    golden = _golden(
        tmp_path,
        "golden",
        f"""
items:
  - id: r001
    document: a.md
    sha256: {hashlib.sha256(TEXT.encode("utf-8")).hexdigest()}
    titles: ["The title of the document"]
    sentences: ["The first paragraph of the document says a whole thing."]
""",
    )

    code = cli.main(["--lang", "en", "reading", "--golden", golden, "--corpus", str(tmp_path), "--check"])

    out = capsys.readouterr().out
    assert code == 0
    assert "1 of 1 documents were here" in out


def test_the_command_fails_when_the_reading_is_not_what_the_document_says(tmp_path, capsys):
    """A reading that lost a sentence is not the document."""
    (tmp_path / "a.md").write_text(TEXT, encoding="utf-8")
    golden = _golden(
        tmp_path,
        "golden",
        """
items:
  - id: r001
    document: a.md
    sentences: ["A sentence that is not there."]
""",
    )

    code = cli.main(["--lang", "en", "reading", "--golden", golden, "--corpus", str(tmp_path), "--check"])

    assert code == 1


def test_the_command_says_that_it_measured_nothing(tmp_path, capsys):
    """A ruler that measures nothing is not a ruler."""
    golden = _golden(
        tmp_path,
        "golden",
        """
items:
  - id: r001
    document: a.md
""",
    )

    code = cli.main(["--lang", "en", "reading", "--golden", golden, "--corpus", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 1
    assert "no document was measured" in out


def test_the_words_of_the_command_are_in_both_languages():
    """Every word of the command exists in English and in Chinese."""
    for key in (
        "reading",
        "the_golden_of_the_reading",
        "the_corpus_of_the_reading",
        "nothing_was_measured",
        "the_document",
        "the_titles",
        "the_breaks",
    ):
        assert words.WORDS[key]["en"]
        assert words.WORDS[key]["zh"]


def test_the_table_of_the_readings_speaks_both_languages():
    """The table is words of the command too: they stand in both languages."""
    expectation = reading.Expectation(id="r001", document="a.md")
    measurements = reading.run([expectation], Path("/nowhere"))

    english = reading.table(measurements)
    chinese = reading.table(measurements, "zh")

    assert "document" in english
    assert "文档" in chinese
    assert "not here" in english
    assert "不在这台机器上" in chinese


def test_the_columns_of_the_table_stand_in_a_row():
    """A Chinese letter is two places wide: the table lines up anyway."""
    assert reading.width_of("文档") == 4
    assert reading.width_of("a.md") == 4
    assert reading.width_of(reading.pad("文档", 10)) == 10
    assert reading.width_of(reading.pad("a.md", 10)) == 10


def test_the_reading_of_a_markdown_file_is_the_file(tmp_path):
    """The reader of the markdown keeps the words of the file."""
    path = tmp_path / "a.md"
    path.write_text(TEXT, encoding="utf-8")

    assert loader.read(path).text == TEXT
