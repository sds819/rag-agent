"""The documents of the tests: the files are made here, so the words are known.

A test that reads a document must know exactly what is inside it. The tools
that write pdfs and word documents are not part of the agent, so the tests
do not need them: the files are written here, byte by byte.

The pdf is written by hand (a page is a content stream and a font), and the
word document is written with the reader of the office, which is the extra
`[office]` — a test that wants one skips itself when the extra is missing.
"""

from __future__ import annotations

import io

PICTURE_SIDE = 64
"""How many dots a side of the picture of a test has.

A picture of one dot is not a picture a model can look at: the agent does not
ask about a picture that has too few dots, so the pictures of the tests have
as many as a real one has.
"""


def pdf_bytes(pages: list[str]) -> bytes:
    """A pdf of a few pages, each with one line of words on it.

    The pages follow one another, and the words of a page are drawn with the
    built-in font. A page with no words is a page with an empty stream.
    """
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + number * 3} 0 R" for number in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    for number, words in enumerate(pages):
        page = 3 + number * 3
        content = page + 1
        font = page + 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 20 100 Td ({words}) Tj ET".encode()
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return out


def pdf_placed(
    pages: list[list[tuple[float, float, float, str]]],
    pictures: list[tuple[int, float, float, float, float]] = (),
    side: int = PICTURE_SIDE,
) -> bytes:
    """A pdf whose lines stand where the test puts them.

    A line is a place (x, y), a size of the letters and the words. The place
    is what the reader uses: an indented line starts a paragraph, and bigger
    letters are a title.

    A picture is a page, a place (x, y) and a size (width, height): it is a
    thing of the page without words, and the reader has to say where it is.
    The `side` is how many dots a side of the picture has: a picture of one
    dot is a picture that no model can look at.
    """
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + number * 2} 0 R" for number in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font = 3 + len(pages) * 2
    first_picture = font + 1
    for number, lines in enumerate(pages):
        page = 3 + number * 2
        content = page + 1
        of_page = [p for p in pictures if p[0] == number]
        xobjects = " ".join(f"/Im{index} {first_picture + index} 0 R" for index, picture in enumerate(of_page))
        resources = f"/Font << /F1 {font} 0 R >>"
        if xobjects:
            resources += f" /XObject << {xobjects} >>"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 700] /Contents {content} 0 R "
            f"/Resources << {resources} >> >>".encode()
        )
        stream = ""
        for x, y, size, words in lines:
            stream += f"BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({words}) Tj ET\n"
        for index, (_, x, y, width, height) in enumerate(of_page):
            stream += f"q {width} 0 0 {height} {x} {y} cm /Im{index} Do Q\n"
        raw = stream.encode()
        objects.append(b"<< /Length " + str(len(raw)).encode() + b" >>\nstream\n" + raw + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for _ in pictures:
        objects.append(
            b"<< /Type /XObject /Subtype /Image /Width "
            + str(side).encode()
            + b" /Height "
            + str(side).encode()
            + b" /ColorSpace /DeviceGray /BitsPerComponent 8 /Length "
            + str(side * side).encode()
            + b" >>\nstream\n"
            + b"\x80" * (side * side)
            + b"\nendstream"
        )

    out = b"%PDF-1.4\n"
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return out


def picture_bytes() -> bytes:
    """A picture of one pixel: the smallest picture that is a picture."""
    import base64

    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )


def picture_of(side: int = PICTURE_SIDE) -> bytes:
    """A picture of a few dots: the smallest picture a model can look at.

    The picture is written here, byte by byte: a test that wants a picture
    knows exactly what is in it, and a model that is asked about it gets a
    picture and not a name of one.
    """
    import struct
    import zlib

    raw = b"".join(b"\x00" + b"\x80" * side for _ in range(side))

    def chunk(kind: bytes, body: bytes) -> bytes:
        """One piece of a png: its length, its kind, its body and its mark."""
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def word_bytes(title: str, words: str) -> bytes:
    """A word document: a heading, a paragraph, and nothing else."""
    import docx

    document = docx.Document()
    document.add_heading(title, level=1)
    document.add_paragraph(words)
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()
