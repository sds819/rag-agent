"""The tokenizer of the agent: the stream of a page, read once.

The stream of a page is big, and most of it is the numbers of the lines that
draw the letters of a book. The tokenizer reads an operation at a time and
keeps only the operations that are asked for — but the operations it keeps
must be the operations pypdf would have read, or the words of the page move.
"""

from __future__ import annotations

import importlib.util

import pytest

from rag_agent import stream

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pypdf") is None,
    reason="the reader of the pdf is not installed",
)

STREAM = (
    b"BT /F1 12 Tf 1 0 0 1 20 100 Tm (Hello) Tj ET\n"
    b"0.5 0.5 0.5 rg 1 0 0 RG\n"
    b"10 10 m 20 20 l 30 10 40 20 50 30 c\n"
    b"[ (a) -100 (b) ] TJ\n"
    b"<414243> Tj\n"
    b"q 1 0 0 1 5 5 cm Q\n"
    b"% a comment of the stream\n"
    b"/GS1 gs\n"
    b"100 200 300 400 re\n"
)
"""A stream with a bit of everything: numbers, names, strings, an array."""


def _of_pypdf(data: bytes) -> list[tuple[list[object], bytes]]:
    """The operations of a stream, as pypdf reads them."""
    from pypdf.generic import ContentStream

    parsed = ContentStream(None, None, "bytes")
    parsed.set_data(data)
    return parsed.operations


def _same(ours: list[tuple[list[object], bytes]], theirs: list[tuple[list[object], bytes]]) -> bool:
    """Whether two lists of operations are the same operations."""
    if len(ours) != len(theirs):
        return False
    for (mine, operator), (other, their_operator) in zip(ours, theirs, strict=True):
        if operator != their_operator:
            return False
        if len(mine) != len(other):
            return False
        for one, two in zip(mine, other, strict=True):
            if type(one) is not type(two) or one != two:
                return False
    return True


def test_the_operations_of_a_stream_are_the_operations_of_pypdf():
    """The tokenizer reads what pypdf reads: the same operations, the same operands.

    The words of a page are the words of its text operators, and the operands
    of those operators are what pypdf's reader of the words expects. A
    tokenizer that reads the stream another way moves every word of the book.
    """
    keep = frozenset({b"BT", b"ET", b"Tf", b"Tm", b"Tj", b"TJ", b"q", b"Q", b"cm"})
    ours = stream.operations_of(STREAM, keep)
    theirs = [found for found in _of_pypdf(STREAM) if found[1] in keep]

    assert ours is not None
    assert _same(ours, theirs)


def test_the_operations_that_nobody_reads_are_not_made():
    """The numbers of the lines of a book are bytes, not numbers.

    Most of the stream of a page is the numbers of the curves that draw the
    letters. Nobody reads them, so they are not made into objects: the
    tokenizer keeps the operations it is asked for and drops the rest.
    """
    ours = stream.operations_of(STREAM, frozenset({b"Tj"}))

    assert ours is not None
    assert [operator for _operands, operator in ours] == [b"Tj", b"Tj"]


def test_a_stream_with_an_inline_image_is_left_to_pypdf():
    """A stream with an inline image is not ours to read.

    The image is a picture inside the stream, and its bytes are not the bytes
    of an operation. The tokenizer says it does not know the stream, and the
    reader of pypdf reads it as it always did.
    """
    data = b"BT (a) Tj ET\nBI /W 2 /H 2 ID \x00\x01\x02\x03 EI\n"

    assert stream.operations_of(data, frozenset({b"Tj"})) is None


def test_a_stream_with_a_string_that_has_a_bracket_in_it_is_left_to_pypdf():
    """A string with a bracket in it is not ours to read either."""
    data = b"BT (a (b) c) Tj ET\n"

    assert stream.operations_of(data, frozenset({b"Tj"})) is None


def test_a_stream_with_a_dictionary_is_left_to_pypdf():
    """A dictionary is not ours to read: a tagged pdf has them."""
    data = b"BT /MCID 0 << /MCID 0 >> BDC (a) Tj ET\n"

    assert stream.operations_of(data, frozenset({b"Tj"})) is None


def test_the_words_of_a_stream_are_the_words_of_pypdf():
    """The text of the stream is the text pypdf reads out of it."""
    ours = stream.operations_of(STREAM, frozenset({b"Tj", b"TJ"}))

    assert ours is not None
    theirs = _of_pypdf(STREAM)
    shown = [operands[0] for operands, operator in ours if operator in (b"Tj", b"TJ")]
    their_shown = [operands[0] for operands, operator in theirs if operator in (b"Tj", b"TJ")]

    assert shown == their_shown
