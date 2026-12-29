"""The parses of the documents: they run in the background, and the page says where they are.

The read of a document takes a while, and the page must not be kept waiting
for it. So the read is a thing of its own, and the page asks for it.
"""

from __future__ import annotations

import threading
import time

from rag_agent import parsing


def test_a_parse_begins_and_is_running():
    """The parse of a document begins, and it is running."""
    parses = parsing.Parses()

    parse, begun = parses.start("/tmp/a.md")

    assert begun
    assert parse.state == "running"
    assert parse.wait(0.01) is False


def test_a_document_that_is_read_is_not_read_again():
    """A parse that is running is not begun again: the document is read once."""
    parses = parsing.Parses()

    first, begun = parses.start("/tmp/a.md")
    again, begun_again = parses.start("/tmp/a.md")

    assert not begun_again
    assert again is first


def test_the_read_says_where_it_is():
    """The progress of the read is kept, so that the page may say it."""
    parses = parsing.Parses()
    parses.start("/tmp/a.md")

    parses.say("/tmp/a.md", "the page is being read: page 3 of 79")

    assert parses.get("/tmp/a.md").progress == "the page is being read: page 3 of 79"


def test_the_read_that_is_over_says_so():
    """The page waits for the read, and the read does not keep it waiting."""
    parses = parsing.Parses()
    parse, _ = parses.start("/tmp/a.md")

    def read() -> None:
        """The document is read, and the words of it are kept."""
        time.sleep(0.05)
        parses.finish("/tmp/a.md", "the words", "the pieces")

    thread = threading.Thread(target=read, daemon=True)
    thread.start()

    assert parse.wait(5)
    assert parse.state == "done"
    assert parse.original == "the words"
    assert parse.parsed == "the pieces"


def test_a_read_that_broke_is_a_read_that_is_over():
    """A document that was not read is said, and it is not waited for again."""
    parses = parsing.Parses()
    parse, _ = parses.start("/tmp/a.md")

    parses.finish("/tmp/a.md", "", "", "the file is broken")

    assert parse.state == "failed"
    assert parse.trouble == "the file is broken"
    assert parse.wait(0.01)


def test_a_file_that_changed_since_it_was_read_is_read_again(tmp_path):
    """The words of a parse are the words of the file as it was read."""
    parses = parsing.Parses()
    path = tmp_path / "a.md"
    path.write_text("the words of the day", encoding="utf-8")
    parse, _ = parses.start(str(path))
    parses.finish(str(path), "the words of the day", "the pieces")

    assert parse.is_fresh(path)

    path.write_text("the words of another day", encoding="utf-8")

    assert not parse.is_fresh(path)


def test_the_oldest_parse_is_let_go():
    """The page keeps a few parses and not all of them: the memory is finite."""
    parses = parsing.Parses(limit=2)

    parses.start("/tmp/a.md")
    parses.start("/tmp/b.md")
    parses.start("/tmp/c.md")

    assert parses.get("/tmp/a.md") is None
    assert parses.get("/tmp/c.md") is not None
