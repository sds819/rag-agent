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


def word_bytes(title: str, words: str) -> bytes:
    """A word document: a heading, a paragraph, and nothing else."""
    import docx

    document = docx.Document()
    document.add_heading(title, level=1)
    document.add_paragraph(words)
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()
