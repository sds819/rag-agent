"""The reader of the old container of the office: the compound file.

An object that a document embeds the old way is a file of its own
(`word/embeddings/oleObject1.bin`), and that file is a **compound file**: a
small file system inside a file. This module opens it and gives the streams
it holds.

The reader is the house's own: the container is a format of the office, and
the formats of the office are code of the agent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
"""The mark of a compound file at the head of it."""

END = 0xFFFFFFFE
"""The end of a chain of sectors."""

FREE = 0xFFFFFFFF
"""A sector that is not used."""

FATSECT = 0xFFFFFFFD
"""A sector that holds the table of the chains."""

MAXIMUM = 0xFFFFFFFA
"""The biggest number a sector can have.

A number that is bigger than this is not a sector: it says something else
(the end of a chain ✓, or a free sector ✓).
"""

STREAM = 2
"""The kind of a directory entry that holds a stream."""

ROOT = 5
"""The kind of the directory entry that holds the small streams."""

NATIVE = "\x01Ole10Native"
"""The name of the stream that holds an object that was embedded the old way."""


class OleError(Exception):
    """The file is not a compound file, or it is one the reader cannot read."""


@dataclass
class Compound:
    """The streams of a compound file, by their names."""

    streams: dict[str, bytes]

    def stream(self, name: str) -> bytes | None:
        """The bytes of a stream, or nothing when the file has no such stream."""
        return self.streams.get(name)


def read(blob: bytes) -> Compound:
    """The streams of a compound file.

    The file is a small file system: a header that says where the tables
    are, a table that says which sector follows which, and a directory that
    names the streams.
    """
    if len(blob) < 512 or blob[:8] != SIGNATURE:
        raise OleError("the file is not a compound file")
    shift = int.from_bytes(blob[0x1E:0x20], "little")
    mini_shift = int.from_bytes(blob[0x20:0x22], "little")
    if shift not in (9, 12) or mini_shift != 6:
        raise OleError(f"the file has a sector of {1 << shift} bytes, which the reader does not know")
    sector_size = 1 << shift
    mini_size = 1 << mini_shift
    cutoff = int.from_bytes(blob[0x38:0x3C], "little") or 4096

    def sector(number: int) -> bytes:
        """The bytes of one sector of the file."""
        start = (number + 1) * sector_size
        if number > MAXIMUM or start + sector_size > len(blob):
            raise OleError(f"the file has no sector {number}")
        return blob[start : start + sector_size]

    fat = _fat_of(blob, sector)
    mini_fat = _mini_fat_of(blob, sector, fat)

    def chain(start: int) -> list[int]:
        """The sectors of a chain, from its head.

        A chain that comes back to a sector it has been is broken: the reader
        stops there rather than walk in circles.
        """
        out: list[int] = []
        seen: set[int] = set()
        number = start
        while number <= MAXIMUM and number not in seen:
            seen.add(number)
            out.append(number)
            number = fat[number] if number < len(fat) else END
        return out

    def bytes_of(numbers: list[int], length: int) -> bytes:
        """The bytes of a chain of sectors, cut to the length that is wanted."""
        out = bytearray()
        for number in numbers:
            out += sector(number)
        return bytes(out[:length])

    entries = _entries_of(blob, sector, fat)
    root = next((entry for entry in entries if entry[1] == ROOT), None)
    mini_stream = b""
    if root is not None:
        mini_stream = bytes_of(chain(root[2]), root[3])

    def stream_of(start: int, length: int) -> bytes:
        """The bytes of a stream: the big ones are a chain of sectors, the
        small ones live in the stream of the root."""
        if length >= cutoff:
            return bytes_of(chain(start), length)
        out = bytearray()
        seen: set[int] = set()
        number = start
        while number <= MAXIMUM and number not in seen and len(out) < length:
            seen.add(number)
            out += mini_stream[number * mini_size : (number + 1) * mini_size]
            number = mini_fat[number] if number < len(mini_fat) else END
        return bytes(out[:length])

    streams = {name: stream_of(start, length) for name, kind, start, length in entries if kind == STREAM}
    return Compound(streams)


def _fat_of(blob: bytes, sector: Any) -> list[int]:
    """The table of the chains: the sector that follows each sector."""
    entries = [int.from_bytes(blob[0x4C + 4 * number : 0x50 + 4 * number], "little") for number in range(109)]
    """The first table of the chains is in the header itself."""
    first = int.from_bytes(blob[0x44:0x48], "little")
    count = int.from_bytes(blob[0x48:0x4C], "little")
    """The rest of it is in sectors of its own, and they point at each other."""
    number = first
    for _ in range(count):
        if number > MAXIMUM:
            break
        data = sector(number)
        found = [int.from_bytes(data[at : at + 4], "little") for at in range(0, len(data), 4)]
        entries.extend(found[:-1])
        number = found[-1]

    fat: list[int] = []
    for number in entries:
        if number > MAXIMUM:
            continue
        data = sector(number)
        fat.extend(int.from_bytes(data[at : at + 4], "little") for at in range(0, len(data), 4))
    return fat


def _mini_fat_of(blob: bytes, sector: Any, fat: list[int]) -> list[int]:
    """The table of the chains of the small sectors."""
    first = int.from_bytes(blob[0x3C:0x40], "little")
    if first > MAXIMUM:
        return []
    out = bytearray()
    number = first
    seen: set[int] = set()
    while number <= MAXIMUM and number not in seen:
        seen.add(number)
        out += sector(number)
        number = fat[number] if number < len(fat) else END
    return [int.from_bytes(out[at : at + 4], "little") for at in range(0, len(out), 4)]


def _entries_of(blob: bytes, sector: Any, fat: list[int]) -> list[tuple[str, int, int, int]]:
    """The directory of the file: the name of every entry, and where it is."""
    first = int.from_bytes(blob[0x30:0x34], "little")
    out = bytearray()
    number = first
    seen: set[int] = set()
    while number <= MAXIMUM and number not in seen:
        seen.add(number)
        out += sector(number)
        number = fat[number] if number < len(fat) else END

    entries: list[tuple[str, int, int, int]] = []
    for at in range(0, len(out) - 127, 128):
        entry = out[at : at + 128]
        length = int.from_bytes(entry[0x40:0x42], "little")
        name = entry[: max(0, length - 2)].decode("utf-16-le", "replace") if length else ""
        kind = entry[0x42]
        start = int.from_bytes(entry[0x74:0x78], "little")
        size = int.from_bytes(entry[0x78:0x80], "little")
        entries.append((name, kind, start, size))
    return entries


def native(blob: bytes) -> tuple[str, bytes] | None:
    """The name and the bytes of the object of a native stream.

    The stream is a little header, then the name of the object, then the
    object itself. Nothing when the stream is not of that shape.
    """
    if len(blob) < 8 or int.from_bytes(blob[4:6], "little") != 0x0002:
        return None
    label, position = _string(blob, 6)
    _, position = _string(blob, position)
    flags = int.from_bytes(blob[position : position + 2], "little")
    position += 2
    position += 4
    """A field that says nothing and is always there."""
    if flags & 0x0004:
        _, position = _string(blob, position)
        """The command that made the object is here when the flags say so."""
    position += 4
    length = int.from_bytes(blob[position : position + 4], "little")
    position += 4
    if length > len(blob) - position:
        return None
    return label, blob[position : position + length]


def _string(blob: bytes, position: int) -> tuple[str, int]:
    """A string of the stream: the bytes until a null, and where it ends."""
    end = blob.find(b"\x00", position)
    if end < 0:
        return "", len(blob)
    return blob[position:end].decode("latin-1"), end + 1
