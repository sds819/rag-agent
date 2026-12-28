"""The reader of the old container of the office: the compound file."""

from __future__ import annotations

import pytest

from rag_agent import ole
from tests.rag_agent.documents import compound_file, ole_native


def test_the_streams_of_a_compound_file_are_read():
    """A compound file is a small file system: the reader finds the streams."""
    blob = compound_file({"one": b"the first stream", "two": b"the second stream"})

    found = ole.read(blob)

    assert found.stream("one") == b"the first stream"
    assert found.stream("two") == b"the second stream"


def test_a_stream_that_is_big_is_read_too():
    """A stream that is bigger than the little sectors is a chain of sectors."""
    body = bytes(range(256)) * 40

    found = ole.read(compound_file({"big": body}))

    assert found.stream("big") == body


def test_a_file_that_is_not_a_compound_file_is_an_error():
    """A file without the mark of a compound file is not one."""
    with pytest.raises(ole.OleError):
        ole.read(b"the words of a text file")


def test_a_stream_that_is_not_there_is_nothing():
    """A stream the file does not have: the reader says nothing."""
    found = ole.read(compound_file({"one": b"the first stream"}))

    assert found.stream("two") is None


def test_the_object_of_a_native_stream_is_taken_out():
    """The stream that holds an object: its name and the object itself."""
    stream = ole_native("the sheet.xls", b"the bytes of the sheet")

    found = ole.native(stream)

    assert found == ("the sheet.xls", b"the bytes of the sheet")


def test_a_stream_that_is_not_a_native_one_holds_no_object():
    """A stream of another shape: there is no object in it."""
    assert ole.native(b"the bytes of something else") is None
