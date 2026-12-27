"""The tokenizer of the agent: the content stream of a page, read once.

The stream of a page is big — a hundred and twenty-eight megabytes for a
hundred and ninety-four pages — and most of it is the numbers of the lines
that draw the letters of a book. Nobody reads those numbers: the words of a
page are the words of its text operators, and the curves of a page are wanted
only when the page is not a page of words.

So the tokenizer reads an operation at a time — the operands and the operator
together — and keeps only the operators it is asked for. The numbers of the
lines are never made into objects: a number that nobody reads is bytes, not a
number.

The operands are made in the shape pypdf knows — the same FloatObject, the
same NameObject, the same ByteStringObject — so the words of a page do not
move when the tokenizer is ours.

A stream that the tokenizer does not know — an inline image, a dictionary, a
string with a bracket in it — is not ours to read: the tokenizer says so, and
the reader of pypdf reads the stream as it always did.
"""

from __future__ import annotations

import binascii
import io
import re
from typing import Any

from pypdf.generic import ByteStringObject, FloatObject, NameObject, NumberObject
from pypdf.generic._data_structures import read_object

WHITESPACES = b"\x00\t\n\x0c\r "
"""The white space of a content stream: pypdf's white space, byte for byte."""

NUMBER = rb"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?![+,\-.0-9])"
"""A number of a content stream: an integer, or a number with a point in it."""

NAME = rb"/[^\x00-\x20\x7f-\xff()<>\[\]{}/%#]{0,4079}(?=[\s()<>\[\]{}/%]|\Z)"
"""The name of a resource: a slash, and the letters that follow it."""

STRING = rb"\((?:[^()\\]|\\.)*\)"
"""A string of a content stream: the words of a page, in brackets."""

HEX = rb"<[0-9A-Fa-f\x00\t\n\f\r ]*>"
"""A string of a content stream, in the face of two kinds of digits."""

ARRAY = rb"\[(?:\((?:[^()\\]|\\.)*\)|[^[\]\\()])*\]"
"""The array of a `TJ`: the words of a line, and the gaps between them.

The words of an array are strings, and a string is tried before the other
things: a bracket that is not the end of the array is a word of it, and a
word that is not closed makes the array unreadable — the tokenizer says so
rather than read half of it.
"""

OPERAND = rb"(?:" + NUMBER + rb"|" + NAME + rb"|" + STRING + rb"|" + HEX + rb"|" + ARRAY + rb")"
"""The things an operation can have before it."""

OPERATOR = rb"[A-Za-z'\"][^\s()<>\[\]{}/%]{0,110}(?=[\s()<>\[\]{}/%]|\Z)"
"""The operator of an operation: the word that says what the operands mean."""

COMMENT = rb"%[^\r\n]*"
"""A comment of a content stream: it runs to the end of its line."""

_PLAIN = re.compile(rb"[ \t\r\n\f\x00]*(?:" + OPERAND + rb"[ \t\r\n\f\x00]*)*(?P<operator>" + OPERATOR + rb")")
"""An operation of a stream that has no comment in it."""

_WITH_COMMENTS = re.compile(
    rb"(?:[ \t\r\n\f\x00]|"
    + COMMENT
    + rb")*(?:"
    + OPERAND
    + rb"(?:[ \t\r\n\f\x00]|"
    + COMMENT
    + rb")*)*(?P<operator>"
    + OPERATOR
    + rb")"
)
"""An operation of a stream that has a comment in it: the comment is a space."""

_TOKEN = re.compile(rb"(?:" + COMMENT + rb"|" + OPERAND + rb")")
"""One operand of an operation: the thing an operation has before it."""

_TAIL = re.compile(rb"(?:[ \t\r\n\f\x00]|" + COMMENT + rb")*\Z")
"""The end of a stream that holds nothing else."""


def operations_of(data: bytes, keep: frozenset[bytes]) -> list[tuple[list[Any], bytes]] | None:
    """The operations of a content stream, and only the ones that are asked for.

    The `keep` is the set of the operators whose operands are worth making:
    the words of a page are made of a few of them, and the curves of a page
    that is not a page of words of a few more. The other operations are
    dropped — the reader of the words does not know them, and the reader of
    the drawings does not want them.

    None when the stream holds something the tokenizer does not know: the
    stream is then read by pypdf, as it was read before.
    """
    found = _scan(data, keep, _PLAIN)
    if found is None and b"%" in data:
        """A stream with a comment in it: the tokenizer reads it the slow way."""
        found = _scan(data, keep, _WITH_COMMENTS)
    return found


def _scan(data: bytes, keep: frozenset[bytes], pattern: re.Pattern[bytes]) -> list[tuple[list[Any], bytes]] | None:
    """The operations of a stream, read with one pattern or another.

    The operations have to follow each other without a gap: a gap means that
    something is in the stream that the pattern does not know, and a stream
    that is not understood is not ours to read.
    """
    operations: list[tuple[list[Any], bytes]] = []
    at = 0
    for found in pattern.finditer(data):
        if found.start() != at:
            return None
        operator = found.group("operator")
        if operator == b"BI" or operator == b"R":
            """An inline image, and an indirect reference, are not ours to read."""
            return None
        at = found.end()
        if operator in keep:
            try:
                operands = _operands_of(data, found)
            except Exception:  # noqa: BLE001 - an operand we cannot make is not ours
                return None
            operations.append((operands, operator))
    if not _TAIL.match(data, at):
        """The end of the stream holds something that we do not know."""
        return None
    return operations


def _operands_of(data: bytes, found: re.Match[bytes]) -> list[Any]:
    """The operands of an operation, in the shape pypdf knows.

    The region of the operands is read where it stands: a copy of the bytes
    of every operation of a book is a copy of the book.
    """
    operands: list[Any] = []
    for text in _TOKEN.findall(data, found.start(), found.start("operator")):
        if text.startswith(b"%"):
            """A comment is not an operand."""
            continue
        operands.append(_object_of(text))
    return operands


def _object_of(token: bytes) -> Any:
    """The object of one operand, in the shape pypdf knows."""
    first = token[:1]
    if first == b"/":
        return NameObject(token.decode())
    if first in b"0123456789+-.":
        if b"." in token:
            return float.__new__(FloatObject, token)
        return int.__new__(NumberObject, token)
    if first == b"<":
        """A string of two kinds of digits: the way pypdf reads it."""
        return _hex_string(token)
    """A string, or an array: pypdf reads them, so that the words do not move."""
    return read_object(io.BytesIO(token), None, "bytes")


def _hex_string(token: bytes) -> ByteStringObject:
    """A string of two kinds of digits, read the way pypdf reads it.

    The white space of the string is not part of it, and a string of an odd
    number of digits has a zero at its end — that is what pypdf does, and the
    words of a page must not move.
    """
    digits = token[1:-1].translate(None, WHITESPACES)
    if len(digits) % 2:
        digits += b"0"
    return ByteStringObject(binascii.unhexlify(digits))
