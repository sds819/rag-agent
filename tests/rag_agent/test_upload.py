"""The uploads: the documents the user brings, and the names they keep.

A browser sends the name of a file in UTF-8, and the name may be in any
language. The agent reads the name as it was sent: a name that lost its
letters is a document that cannot be found, and a name that lost its kind is
a document that cannot be read.
"""

from __future__ import annotations

from pathlib import Path

from rag_agent import loader, upload

BOUNDARY = "----rag-agent-boundary"


def _body(filename: str, data: bytes = b"%PDF-1.4 the words of a document") -> bytes:
    """The body of a browser that brings a file."""
    return (
        (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + data
        + f"\r\n--{BOUNDARY}--\r\n".encode()
    )


def _parts(filename: str) -> dict[str, tuple[str, bytes]]:
    """The parts of the body of a browser that brings a file."""
    return upload.parts(_body(filename), f"multipart/form-data; boundary={BOUNDARY}")


def test_the_name_of_a_file_is_read_in_the_language_it_was_sent():
    """A browser sends the name of a file in UTF-8: the agent reads it so."""
    parts = _parts("论文报告.pdf")

    assert parts["file"][0] == "论文报告.pdf"


def test_the_name_of_a_file_of_another_language_says_what_kind_it_is():
    """The kind of a name is in its suffix, whatever language the name is."""
    name = upload.clean_name("论文报告.pdf")

    assert name == "论文报告.pdf"
    assert Path(name).suffix == ".pdf"


def test_a_name_that_is_only_a_kind_keeps_that_kind():
    """A name that is only a kind is a name of that kind, and not a nameless one."""
    name = upload.clean_name(".pdf")

    assert name == ".pdf"
    assert loader.suffix_of(name) == ".pdf"


def test_a_name_of_nothing_but_dots_is_not_a_name():
    """A name that says nothing is not a name: the agent gives it one."""
    assert upload.clean_name("..") == upload.DEFAULT_NAME
    assert upload.clean_name("") == upload.DEFAULT_NAME


def test_the_path_of_the_other_machine_is_not_kept():
    """A name that came from a browser may hold a path: only the name is kept."""
    assert upload.clean_name("a/b/报告.pdf") == "报告.pdf"


def test_the_marks_that_a_file_may_not_have_are_taken_away():
    """A name that is safe to be a name of a file, and no more."""
    assert upload.clean_name("my report.pdf") == "my-report.pdf"
    assert upload.clean_name("report.pdf.") == "report.pdf"


def test_the_words_of_a_document_do_not_go_through_a_link(tmp_path, monkeypatch):
    """A name that is a link is taken away before the words are written.

    The home of the agent keeps names, and the file on the other side of a
    link is the one of the reader: writing through the link would put the
    words of the reader into a file that is not theirs to write.
    """
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path / "home"))
    outside = tmp_path / "introduction.txt"
    outside.write_text("THE WORDS OF THE READER", encoding="utf-8")
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    (home / "introduction.txt").symlink_to(outside)

    path = upload.save("introduction.txt", b"THE WORDS OF THE AGENT")

    """The file of the reader is as it was."""
    assert outside.read_text(encoding="utf-8") == "THE WORDS OF THE READER"
    """The name in the home is a file now, and it holds the words brought in."""
    assert not path.is_symlink()
    assert path.read_bytes() == b"THE WORDS OF THE AGENT"


def test_a_link_is_a_name_of_the_home(tmp_path, monkeypatch):
    """A link is a name of the home, whole or broken."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path / "home"))
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    whole = home / "whole.txt"
    whole.symlink_to(tmp_path / "there.txt")
    broken = home / "broken.txt"
    broken.symlink_to(tmp_path / "nowhere.txt")

    assert upload.is_link(whole)
    assert upload.is_link(broken)
    assert not upload.is_link(home / "plain.txt")
