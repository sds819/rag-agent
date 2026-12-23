"""The loader: how a file of the disk becomes the text of a document."""

from __future__ import annotations

import pytest

from rag_agent import loader


def test_a_text_file_is_its_own_text(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# The title\n\nThe words.", encoding="utf-8")

    assert loader.read(path) == "# The title\n\nThe words."


def test_the_mark_of_the_byte_order_is_not_a_word(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("﻿The words.", encoding="utf-8")

    assert loader.read(path) == "The words."


def test_an_html_file_is_read_as_its_words(tmp_path):
    path = tmp_path / "a.html"
    path.write_text(
        "<html><head><title>t</title><style>p{color:red}</style></head>"
        "<body><h1>The title</h1><p>The words.</p><script>evil()</script></body></html>",
        encoding="utf-8",
    )

    text = loader.read(path)

    assert "The words." in text
    assert "<p>" not in text
    assert "evil()" not in text
    assert "color:red" not in text


def test_a_file_of_a_kind_the_agent_does_not_know_is_an_error(tmp_path):
    """A file the user asked for is a file the user meant: it is not skipped in silence."""
    path = tmp_path / "a.docx"
    path.write_text("words", encoding="utf-8")

    with pytest.raises(loader.LoaderError) as error:
        loader.read(path)

    assert "a.docx" in str(error.value)


def test_a_pdf_without_the_extra_says_what_to_install(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4 not really a pdf")

    try:
        import pypdf  # noqa: F401
    except ImportError:
        with pytest.raises(loader.LoaderError) as error:
            loader.read(path)
        assert "rag-agent-lite[pdf]" in str(error.value)
    else:
        assert loader.read(path) == ""


def test_the_kinds_the_agent_reads_are_told():
    kinds = loader.kinds()

    assert kinds[".md"] == loader.MARKDOWN
    assert kinds[".txt"] == loader.TEXT
    assert kinds[".rst"] == loader.RST
    assert kinds[".html"] == loader.HTML
    assert kinds[".pdf"] == loader.PDF


def test_a_file_of_an_unknown_kind_is_not_supported():
    assert loader.supports("a.md") is True
    assert loader.supports("a.docx") is False
    assert loader.kind_of("a.docx") == ""
