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


def _assemble(objects: list[bytes]) -> bytes:
    """The bytes of a pdf: the objects, and the table that says where they are."""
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

    return _assemble(objects)


def pdf_placed(
    pages: list[list[tuple[float, float, float, str]]],
    pictures: list[tuple[int, float, float, float, float]] = (),
    drawings: list[tuple[int, float, float, float, float]] = (),
    forms: list[tuple[int, float, float, float, float]] = (),
    side: int = PICTURE_SIDE,
    form_words: list[tuple[int, float, float, float, float, str]] = (),
    form_curves: list[tuple[int, float, float, float, float, str]] = (),
    form_size: float = 12.0,
) -> bytes:
    """A pdf whose lines stand where the test puts them.

    A line is a place (x, y), a size of the letters and the words. The place
    is what the reader uses: an indented line starts a paragraph, and bigger
    letters are a title.

    A picture is a page, a place (x, y) and a size (width, height): it is a
    thing of the page without words, and the reader has to say where it is.
    The `side` is how many dots a side of the picture has: a picture of one
    dot is a picture that no model can look at.

    A drawing is a page and a box of it: the curves of the page are drawn
    as a path, the way a chart of an old office is drawn. A drawing has no
    bytes of its own: the page is drawn, and the model is asked about it.

    A form is a page of its own inside the page: a form holds a picture, and
    the picture of the form is a picture of the page.

    A form of words holds the words, and a form of curves holds the curves
    of a chart (and the words that stand beside them: a chart and its labels
    are one form). Both are a page, a place (x, y) and a size (width,
    height) — the size is how much the form is stretched by.

    The letters of a form are written with a font of `form_size`: a chart is
    drawn big and shrunk into its place, and the letters of it are small on
    the page even when the font of them is a big one.
    """
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + number * 2} 0 R" for number in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font = 3 + len(pages) * 2
    first_picture = font + 1
    first_form = first_picture + len(pictures)
    first_form_picture = first_form + len(forms)
    first_form_words = first_form_picture + len(forms)
    first_form_curves = first_form_words + len(form_words)
    for number, lines in enumerate(pages):
        page = 3 + number * 2
        content = page + 1
        of_page = [p for p in pictures if p[0] == number]
        of_drawing = [d for d in drawings if d[0] == number]
        of_form = [form for form in forms if form[0] == number]
        of_words = [form for form in form_words if form[0] == number]
        of_curves = [form for form in form_curves if form[0] == number]
        xobjects = [f"/Im{index} {first_picture + index} 0 R" for index, _ in enumerate(of_page)]
        xobjects += [f"/Fm{index} {first_form + index} 0 R" for index, _ in enumerate(of_form)]
        xobjects += [f"/Fw{index} {first_form_words + index} 0 R" for index, _ in enumerate(of_words)]
        xobjects += [f"/Fc{index} {first_form_curves + index} 0 R" for index, _ in enumerate(of_curves)]
        resources = f"/Font << /F1 {font} 0 R >>"
        if xobjects:
            resources += f" /XObject << {' '.join(xobjects)} >>"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 700] /Contents {content} 0 R "
            f"/Resources << {resources} >> >>".encode()
        )
        stream = ""
        for x, y, size, words in lines:
            stream += f"BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({words}) Tj ET\n"
        for index, (_, x, y, width, height) in enumerate(of_page):
            stream += f"q {width} 0 0 {height} {x} {y} cm /Im{index} Do Q\n"
        for index, (_, x, y, width, height) in enumerate(of_form):
            stream += f"q {width} 0 0 {height} {x} {y} cm /Fm{index} Do Q\n"
        for index, (_, x, y, width, height, _words) in enumerate(of_words):
            stream += f"q {width} 0 0 {height} {x} {y} cm /Fw{index} Do Q\n"
        for index, (_, x, y, width, height, _words) in enumerate(of_curves):
            stream += f"q {width} 0 0 {height} {x} {y} cm /Fc{index} Do Q\n"
        for _, x0, y0, x1, y1 in of_drawing:
            stream += f"{x0} {y0} m {x1} {y0} l {x1} {y1} l {x0} {y1} l S\n"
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

    for index, (_, _x, _y, _width, _height) in enumerate(forms):
        inner = b"q 1 0 0 1 0 0 cm /Im0 Do Q\n"
        objects.append(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources << /XObject << /Im0 "
            + str(first_form_picture + index).encode()
            + b" 0 R >> >> /Length "
            + str(len(inner)).encode()
            + b" >>\nstream\n"
            + inner
            + b"\nendstream"
        )
    for _ in forms:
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
    for _, _x, _y, _width, _height, words in form_words:
        inner = f"BT /F1 {form_size} Tf 10 10 Td ({words}) Tj ET\n".encode()
        objects.append(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 300 300] /Resources << /Font << /F1 "
            + str(font).encode()
            + b" 0 R >> >> /Length "
            + str(len(inner)).encode()
            + b" >>\nstream\n"
            + inner
            + b"\nendstream"
        )
    for _, _x, _y, _width, _height, words in form_curves:
        inner = b"10 10 m 110 10 l 110 110 l 10 110 l S\n"
        if words:
            inner += f"BT /F1 {form_size} Tf 10 10 Td ({words}) Tj ET\n".encode()
        objects.append(
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 300 300] /Resources << /Font << /F1 "
            + str(font).encode()
            + b" 0 R >> >> /Length "
            + str(len(inner)).encode()
            + b" >>\nstream\n"
            + inner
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


CHART_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<c:chart><c:title><c:tx><c:rich><a:p><a:r><a:t>{title}</a:t></a:r></a:p></c:rich></c:tx></c:title>
<c:plotArea><c:barChart><c:barDir val="col"/>
<c:ser><c:idx val="0"/><c:order val="0"/>
<c:tx><c:v>{name}</c:v></c:tx>
<c:cat><c:strLit><c:ptCount val="{count}"/>{categories}</c:strLit></c:cat>
<c:val><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{count}"/>{values}</c:numLit></c:val>
</c:ser></c:barChart></c:plotArea></c:chart></c:chartSpace>"""
"""The xml of a chart of a word document: it keeps a copy of its numbers."""

DRAWING = """<w:p xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:r><w:drawing xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
<wp:inline distT="0" distB="0" distL="0" distR="0">
<wp:extent cx="5486400" cy="3200400"/><wp:docPr id="1" name="Chart 1"/>
<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">
<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="rIdChart1"/>
</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"""
"""The drawing of a chart in a word document: it says which chart it is."""


def word_with_chart(title: str, name: str, categories: list[str], values: list[str]) -> bytes:
    """A word document with a chart in it.

    The chart is a part of the file of its own, and the paragraph says which
    one it is by the id of a relationship — the same way a picture says it.
    The chart keeps a copy of its numbers, the way a program that wrote the
    file keeps it.
    """
    import zipfile

    import docx

    document = docx.Document()
    document.add_heading("The title", level=1)
    document.add_paragraph("Before the chart.")
    room = io.BytesIO()
    document.save(room)

    points = "".join(f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>' for index, value in enumerate(values))
    names = "".join(f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>' for index, value in enumerate(categories))
    part = CHART_XML.format(
        title=title,
        name=name,
        count=len(values),
        categories=names,
        values=points,
    ).encode()
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "word/document.xml":
                text = data.decode("utf-8")
                data = text.replace("</w:body>", f"{DRAWING}</w:body>").encode("utf-8")
            elif item.filename == "word/_rels/document.xml.rels":
                text = data.decode("utf-8")
                relation = (
                    '<Relationship Id="rIdChart1" Type="http://schemas.openxmlformats.org'
                    '/officeDocument/2006/relationships/chart" Target="charts/chart1.xml"/>'
                )
                data = text.replace("</Relationships>", f"{relation}</Relationships>").encode("utf-8")
            elif item.filename == "[Content_Types].xml":
                text = data.decode("utf-8")
                override = (
                    '<Override PartName="/word/charts/chart1.xml" ContentType="application'
                    '/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>'
                )
                data = text.replace("</Types>", f"{override}</Types>").encode("utf-8")
            target.writestr(item, data)
        target.writestr("word/charts/chart1.xml", part)
    return out.getvalue()


def word_with_around(words: str, header: str = "", footer: str = "", note: str = "") -> bytes:
    """A word document with words around its words.

    The header and the footer of a document are parts of the file of their
    own, and so is the note at the foot of a page: they are words of the
    document, and a reader that only looks at the body of it misses them.
    """
    import zipfile

    import docx

    document = docx.Document()
    document.add_paragraph(words)
    if header:
        document.sections[0].header.paragraphs[0].text = header
    if footer:
        document.sections[0].footer.paragraphs[0].text = footer
    room = io.BytesIO()
    document.save(room)

    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            target.writestr(item, source.read(item.filename))
        if note:
            target.writestr("word/footnotes.xml", _footnotes_of(note).encode())
    return out.getvalue()


def _footnotes_of(note: str) -> str:
    """The xml of the notes at the foot of the pages of a word document."""
    return (
        '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:footnote w:type="separator" w:id="-1"><w:p/></w:footnote>'
        '<w:footnote w:type="continuationSeparator" w:id="0"><w:p/></w:footnote>'
        f'<w:footnote w:id="1"><w:p><w:r><w:t>{note}</w:t></w:r></w:p></w:footnote>'
        "</w:footnotes>"
    )


def word_with_text_box(words: str, inside: str) -> bytes:
    """A word document with a text box in it.

    A text box is a shape that holds words: the words are in the shape, not
    in the paragraphs of the body.
    """
    import docx

    document = docx.Document()
    document.add_paragraph(words)
    box = (
        '<w:r xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:pict xmlns:v="urn:schemas-microsoft-com:vml">'
        "<v:shape><v:textbox><w:txbxContent>"
        f"<w:p><w:r><w:t>{inside}</w:t></w:r></w:p>"
        "</w:txbxContent></v:textbox></v:shape></w:pict></w:r>"
    )
    document.add_paragraph()._p.append(docx.oxml.parse_xml(box))
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def word_with_merged_table(head: str) -> bytes:
    """A word document with a table whose head is merged over three columns."""
    import docx

    document = docx.Document()
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2)).text = head
    table.cell(1, 0).text = "a"
    table.cell(1, 1).text = "b"
    table.cell(1, 2).text = "c"
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def sheet_with_formula(formula: str, value: str) -> bytes:
    """A sheet with a formula in it, and the number the formula stands for.

    A file that a program wrote has no number for its formulas: the number
    is the one of the last time somebody opened the file in a sheet program.
    The file of the test has both, the way the file of the office has.
    """
    import io as _io
    import zipfile

    import openpyxl

    book = openpyxl.Workbook()
    book.active["A1"] = 10
    book.active["A2"] = 20
    book.active["A3"] = formula
    room = _io.BytesIO()
    book.save(room)

    out = _io.BytesIO()
    with (
        zipfile.ZipFile(_io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = data.decode("utf-8").replace("<v></v>", f"<v>{value}</v>").encode("utf-8")
            target.writestr(item, data)
    return out.getvalue()


def word_with_nested_table(inside: str) -> bytes:
    """A word document with a table inside a cell of a table.

    The words of the table inside are words of the cell that holds it, and a
    reader that looks only at the paragraphs of the cell loses them.
    """
    import docx

    document = docx.Document()
    table = document.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    cell.text = "The outer cell."
    nested = cell.add_table(rows=1, cols=2)
    nested.cell(0, 0).text = inside
    nested.cell(0, 1).text = "The other inner cell."
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def word_with_comments(remark: str) -> bytes:
    """A word document with a remark in the margin of it.

    The remarks of the margins are a part of the file of their own, and they
    are words of the document: the talk of the writer about the words.
    """
    import io as _io
    import zipfile

    import docx

    document = docx.Document()
    document.add_paragraph("The words of the body.")
    room = _io.BytesIO()
    document.save(room)

    out = _io.BytesIO()
    with (
        zipfile.ZipFile(_io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            target.writestr(item, source.read(item.filename))
        target.writestr("word/comments.xml", _comments_of(remark).encode())
    return out.getvalue()


def _comments_of(remark: str) -> str:
    """The xml of the remarks in the margins of a word document."""
    return (
        '<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:comment w:id="1" w:author="the writer"><w:p><w:r><w:t>{remark}</w:t></w:r></w:p></w:comment>'
        "</w:comments>"
    )


def sheet_with_rule(values: str, prompt: str = "") -> bytes:
    """A sheet with a rule in it: what may be written in a cell.

    A rule is a part of the file of the sheet, and the reader of a sheet in
    the read-only mode does not read it.
    """
    import io as _io

    import openpyxl
    from openpyxl.worksheet.datavalidation import DataValidation

    book = openpyxl.Workbook()
    book.active["A1"] = "a"
    rule = DataValidation(type="list", formula1=f'"{values}"', allow_blank=True)
    if prompt:
        rule.promptTitle = "the writer"
        rule.prompt = prompt
        rule.showInputMessage = True
    book.active.add_data_validation(rule)
    rule.add("B2:B10")
    room = _io.BytesIO()
    book.save(room)
    return room.getvalue()


def sheet_with_comment(remark: str) -> bytes:
    """A sheet with a remark in the margin of one of its cells.

    The remark of a cell is the talk of the writer about the cell: it is a
    part of the file of its own, and the reader of the sheet in the
    read-only mode does not read it.
    """
    import io as _io

    import openpyxl
    from openpyxl.comments import Comment

    book = openpyxl.Workbook()
    book.active["A1"] = 42
    book.active["A1"].comment = Comment(remark, "the writer")
    room = _io.BytesIO()
    book.save(room)
    return room.getvalue()


def word_with_formula(before: str, formula: str) -> bytes:
    """A word document with a formula in it.

    A formula is neither a word nor a picture: it is a thing of its own
    (OMML), and the letters of it live in the nodes of the formula. A reader
    that looks only at the paragraphs of the document does not see it.
    """
    import docx

    document = docx.Document()
    document.add_paragraph(before)
    math = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<m:oMath>{formula}</m:oMath>"
        "</m:oMathPara>"
    )
    document.add_paragraph()._p.append(docx.oxml.parse_xml(math))
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def slides_with_diagram(words: str) -> bytes:
    """A slide show with a diagram in it (SmartArt).

    A diagram is a shape whose words live in another small file of the zip
    (`ppt/diagrams/data1.xml`), and the shape says which one: the ids of the
    relationships (`dgm:relIds`) are in the shape itself.
    """
    import io as _io
    import zipfile

    from pptx import Presentation

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The title"
    room = _io.BytesIO()
    show.save(room)

    frame = (
        '<p:graphicFrame xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:nvGraphicFramePr>"
        '<p:cNvPr id="9" name="Diagram 8"/><p:cNvGraphicFramePr/><p:nvPr/>'
        "</p:nvGraphicFramePr>"
        '<p:xfrm><a:off xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" x="0" y="0"/>'
        '<a:ext xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" cx="100" cy="100"/></p:xfrm>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/diagram">'
        '<dgm:relIds xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'r:dm="rId90"/>'
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )
    data = (
        '<dgm:dataModel xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><dgm:ptLst>'
        '<dgm:pt modelId="1"><dgm:t><a:bodyPr/><a:p><a:r>'
        f"<a:t>{words}</a:t>"
        "</a:r></a:p></dgm:t></dgm:pt>"
        "</dgm:ptLst></dgm:dataModel>"
    )
    relation = (
        '<Relationship Id="rId90" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/diagramData" '
        'Target="../diagrams/data1.xml"/>'
    )

    out = _io.BytesIO()
    with (
        zipfile.ZipFile(_io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            body = source.read(item.filename)
            if item.filename == "ppt/slides/slide1.xml":
                body = body.decode("utf-8").replace("</p:spTree>", f"{frame}</p:spTree>").encode("utf-8")
            if item.filename == "ppt/slides/_rels/slide1.xml.rels":
                body = body.decode("utf-8").replace("</Relationships>", f"{relation}</Relationships>").encode("utf-8")
            target.writestr(item, body)
        target.writestr("ppt/diagrams/data1.xml", data.encode())
    return out.getvalue()


def _embedded_in(source: bytes, part: str, blob: bytes, kind: str, rels_of: str, target: str) -> bytes:
    """An office file with a file of its own embedded in it.

    The object is a part of the file of its own (`word/embeddings/…`), and a
    relationship of the file says which part it is. The kind of the part is
    said too, in the file that holds the parts.
    """
    import zipfile

    relation = (
        '<Relationship Id="rId91" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/package" '
        f'Target="{target}"/>'
    )
    kinds = f'<Override PartName="/{part}" ContentType="{kind}"/>'
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(source)) as room,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as written,
    ):
        names = set(room.namelist())
        for item in room.infolist():
            body = room.read(item.filename)
            if item.filename == rels_of:
                body = body.decode("utf-8").replace("</Relationships>", f"{relation}</Relationships>").encode("utf-8")
            if item.filename == "[Content_Types].xml":
                body = body.decode("utf-8").replace("</Types>", f"{kinds}</Types>").encode("utf-8")
            written.writestr(item, body)
        if rels_of not in names:
            """The file had no relations of its own: they are written now."""
            written.writestr(
                rels_of,
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f"{relation}</Relationships>",
            )
        written.writestr(part, blob)
    return out.getvalue()


def _slides_with_embedded(name: str, blob: bytes, kind: str, prog: str) -> bytes:
    """A slide show with an object embedded in one of its slides.

    An object embedded in a slide is a file of its own (`ppt/embeddings/…`),
    and the shape says which one it is by the id of a relationship. The chart
    of a slide is often such an object, and the numbers of the chart live in
    it.
    """
    import zipfile

    from pptx import Presentation

    show = Presentation()
    slide = show.slides.add_slide(show.slide_layouts[5])
    slide.shapes.title.text = "The title"
    room = io.BytesIO()
    show.save(room)

    frame = (
        '<p:graphicFrame xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:nvGraphicFramePr>"
        '<p:cNvPr id="9" name="Object 8"/><p:cNvGraphicFramePr/><p:nvPr/>'
        "</p:nvGraphicFramePr>"
        '<p:xfrm><a:off xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" x="0" y="0"/>'
        '<a:ext xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" cx="100" cy="100"/></p:xfrm>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/presentationml/2006/ole">'
        '<p:oleObj xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        f'spid="_x0000_s1026" name="Object 8" r:id="rId91" progId="{prog}" showAsIcon="1">'
        "<p:embed/>"
        "</p:oleObj>"
        "</a:graphicData></a:graphic></p:graphicFrame>"
    )
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(room.getvalue())) as source,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as written,
    ):
        for item in source.infolist():
            body = source.read(item.filename)
            if item.filename == "ppt/slides/slide1.xml":
                body = body.decode("utf-8").replace("</p:spTree>", f"{frame}</p:spTree>").encode("utf-8")
            written.writestr(item, body)
    return _embedded_in(
        out.getvalue(),
        f"ppt/embeddings/{name}",
        blob,
        kind,
        "ppt/slides/_rels/slide1.xml.rels",
        f"../embeddings/{name}",
    )


def slides_with_embedded_sheet(words: str) -> bytes:
    """A slide show with a sheet embedded in it.

    An object embedded in a slide is a file of its own
    (`ppt/embeddings/oleObject1.xlsx`), and the shape says which one it is
    by the id of a relationship. The chart of a slide is often such an
    object, and the numbers of the chart live in it.
    """
    import openpyxl

    book = openpyxl.Workbook()
    book.active["A1"] = words
    sheet = io.BytesIO()
    book.save(sheet)
    return _slides_with_embedded(
        "oleObject1.xlsx",
        sheet.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "Excel.Sheet.12",
    )


def slides_with_embedded_pdf(words: str) -> bytes:
    """A slide show with a pdf embedded in it.

    A pdf put into a slide is a file of its own (`ppt/embeddings/oleObject1.pdf`),
    and the reader of pdfs reads it: the words of the pdf are the words of
    the slide that carries it.
    """
    return _slides_with_embedded("oleObject1.pdf", pdf_bytes([words]), "application/pdf", "Acrobat.Document.DC")


def slides_with_embedded_thing() -> bytes:
    """A slide show with an object of a kind the agent does not know in it.

    Such an object is an object without words: the notice of the document
    says that it is there, and that it was not read.
    """
    return _slides_with_embedded(
        "oleObject1.bin",
        b"\xd0\xcf\x11\xe0",
        "application/vnd.openxmlformats-officedocument.oleObject",
        "Package",
    )


def word_with_embedded_pdf(words: str) -> bytes:
    """A word document with a pdf embedded in it.

    The object is a part of the file of its own (`word/embeddings/oleObject1.pdf`),
    and the relationship of the document says which part it is.
    """
    return _embedded_in(
        word_bytes("The title", "The words of the document."),
        "word/embeddings/oleObject1.pdf",
        pdf_bytes([words]),
        "application/pdf",
        "word/_rels/document.xml.rels",
        "embeddings/oleObject1.pdf",
    )


def sheet_with_embedded_pdf(words: str) -> bytes:
    """A sheet with a pdf embedded in it.

    The object is a part of the file of its own (`xl/embeddings/oleObject1.pdf`),
    and the relationship of the sheet says which part it is.
    """
    import openpyxl

    book = openpyxl.Workbook()
    book.active["A1"] = "The words of the sheet."
    room = io.BytesIO()
    book.save(room)
    return _embedded_in(
        room.getvalue(),
        "xl/embeddings/oleObject1.pdf",
        pdf_bytes([words]),
        "application/pdf",
        "xl/worksheets/_rels/sheet1.xml.rels",
        "../embeddings/oleObject1.pdf",
    )


def pdf_with_characters(text: str) -> bytes:
    """A pdf whose words are drawn with a font of characters.

    The font is a Type0 font with an identity encoding: its codes say which
    character of the font is drawn, and the file says nothing about what the
    characters are. A reader that cannot ask the font has no words to give:
    the codes are not words.
    """
    codes = "".join(f"{ord(character):04x}" for character in text)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
    ]
    stream = f"BT /F1 12 Tf 20 100 Td <{codes}> Tj ET".encode()
    objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(
        b"<< /Type /Font /Subtype /Type0 /BaseFont /AAAAAA+Characters /Encoding /Identity-H /DescendantFonts [6 0 R] >>"
    )
    objects.append(
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /AAAAAA+Characters "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
        b"/FontDescriptor 7 0 R /DW 1000 /W [1 [500]] >>"
    )
    objects.append(
        b"<< /Type /FontDescriptor /FontName /AAAAAA+Characters /Flags 4 /FontBBox [0 0 1000 1000] "
        b"/ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
    )
    return _assemble(objects)


def pdf_with_note(text: str) -> bytes:
    """A pdf with a note on its page.

    A note stands beside the page, not on it: it is what a person wrote on
    the page, and the words of it are words of the document all the same.
    """
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>",
    ]
    stream = b"BT /F1 12 Tf 20 100 Td (The words of the page.) Tj ET"
    objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Annot /Subtype /Text /Rect [20 150 60 180] /Contents (" + text.encode() + b") >>")
    return _assemble(objects)


def pdf_with_field(name: str, value: str) -> bytes:
    """A pdf with a form on its page, and something written in the form.

    The value of a field stands in the file of the form, not in the words of
    the page: the page shows the picture of the field, and the picture is
    drawn by the program that opens the pdf.
    """
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>",
    ]
    stream = b"BT /F1 12 Tf 20 100 Td (The words of the page.) Tj ET"
    objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (" + name.encode() + b") /V (" + value.encode() + b") "
        b"/Rect [20 40 200 60] >>"
    )
    return _assemble(objects)


def pdf_with_button(name: str, state: str) -> bytes:
    """A pdf with a box on its page, and the state of the box.

    A box holds a state, not a word: the state of a box that nobody ticked
    is a word of nobody.
    """
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>",
    ]
    stream = b"BT /F1 12 Tf 20 100 Td (The words of the page.) Tj ET"
    objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(
        b"<< /Type /Annot /Subtype /Widget /FT /Btn /T ("
        + name.encode()
        + b") /V /"
        + state.encode()
        + b" /Rect [20 40 40 60] >>"
    )
    return _assemble(objects)


def pdf_with_attachment(name: str, blob: bytes) -> bytes:
    """A pdf with a file attached to it.

    A pdf may carry files of its own: the attachments of the pdf are files in
    the file of the pdf, and the reader of the kind reads them.
    """
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.append(io.BytesIO(pdf_bytes(["The words of the pdf."])))
    writer.add_attachment(name, blob)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def word_with_numbered_list(items: list[str]) -> bytes:
    """A word document with a numbered list in it.

    The list counts in its own way (the numbering is a part of the file of
    its own) and the paragraph says which list it belongs to.
    """
    import docx

    document = docx.Document()
    for item in items:
        document.add_paragraph(item, style="List Number")
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def word_with_tracked_words(before: str, inserted: str, field: str) -> bytes:
    """A word document with words that are not in the runs of a paragraph.

    The words a writer inserted and left there, and the words a field shows
    (the page number of a footer, the date of a letter), live in the
    paragraph but not in its runs.
    """
    import docx

    document = docx.Document()
    paragraph = document.add_paragraph(before)
    inserted_xml = (
        '<w:ins xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'w:id="1" w:author="the writer">'
        f"<w:r><w:t>{inserted}</w:t></w:r></w:ins>"
    )
    paragraph._p.append(docx.oxml.parse_xml(inserted_xml))
    other = document.add_paragraph()
    field_xml = (
        '<w:fldSimple xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'w:instr=" PAGE ">'
        f"<w:r><w:t>{field}</w:t></w:r></w:fldSimple>"
    )
    other._p.append(docx.oxml.parse_xml(field_xml))
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


def word_with_content_control(words: str) -> bytes:
    """A word document with a paragraph inside a content control.

    A content control is a box the document puts words in, and the words
    are not in the flow of the body: they live in the control itself.
    """
    import docx

    document = docx.Document()
    document.add_paragraph("The words of the body.")
    control = (
        '<w:sdt xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:sdtPr/>"
        "<w:sdtContent><w:p><w:r>"
        f"<w:t>{words}</w:t>"
        "</w:r></w:p></w:sdtContent></w:sdt>"
    )
    document.element.body.append(docx.oxml.parse_xml(control))
    room = io.BytesIO()
    document.save(room)
    return room.getvalue()


OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
"""The mark of a compound file at the head of it."""

OLE_END = 0xFFFFFFFE
"""The end of a chain of sectors."""

OLE_FREE = 0xFFFFFFFF
"""A sector that is not used."""

OLE_FAT = 0xFFFFFFFD
"""A sector that holds the table of the chains."""


def _ole_entry(name: str, kind: int, start: int, size: int, child: int) -> bytes:
    """One entry of the directory of a compound file: a name and where it is."""
    entry = bytearray(128)
    encoded = name.encode("utf-16-le") + b"\x00\x00"
    entry[0 : len(encoded)] = encoded
    entry[0x40:0x42] = len(encoded).to_bytes(2, "little")
    entry[0x42] = kind
    entry[0x43] = 1
    entry[0x44:0x48] = OLE_FREE.to_bytes(4, "little")
    entry[0x48:0x4C] = OLE_FREE.to_bytes(4, "little")
    entry[0x4C:0x50] = child.to_bytes(4, "little")
    entry[0x74:0x78] = start.to_bytes(4, "little")
    entry[0x78:0x80] = size.to_bytes(8, "little")
    return bytes(entry)


def compound_file(streams: dict[str, bytes]) -> bytes:
    """A compound file: the small file system that holds streams.

    The shape is the shape of the real thing: a header that says where the
    tables are, the table of the chains of the sectors, a directory that
    names the streams, and the streams themselves. The small streams live in
    the stream of the root, and the table of their chains is the table of the
    small sectors.
    """
    sector_size = 512
    mini_size = 64
    cutoff = 4096
    sectors: list[bytes] = []
    fat: list[int] = []

    def allocate(data: bytes) -> int:
        """Put the data in sectors of its own, chained, and give the first."""
        if not data:
            return OLE_END
        first = len(sectors)
        count = -(-len(data) // sector_size)
        padded = data.ljust(count * sector_size, b"\x00")
        for number in range(count):
            sectors.append(padded[number * sector_size : (number + 1) * sector_size])
            fat.append(len(sectors) if number < count - 1 else OLE_END)
        return first

    mini_data = bytearray()
    mini_fat: list[int] = []
    starts: dict[str, tuple[int, int]] = {}
    for name, blob in streams.items():
        if len(blob) >= cutoff:
            starts[name] = (allocate(blob), len(blob))
            continue
        first = len(mini_data) // mini_size
        count = max(1, -(-len(blob) // mini_size))
        mini_data += blob.ljust(count * mini_size, b"\x00")
        for number in range(count):
            mini_fat.append(first + number + 1 if number < count - 1 else OLE_END)
        starts[name] = (first, len(blob))

    mini_start = allocate(bytes(mini_data))
    mini_fat_start = allocate(b"".join(number.to_bytes(4, "little") for number in mini_fat))
    mini_fat_sectors = 1 if mini_fat else 0

    entries = [_ole_entry("Root Entry", 5, mini_start, len(mini_data), 1 if streams else OLE_FREE)]
    for name in streams:
        start, size = starts[name]
        entries.append(_ole_entry(name, 2, start, size, OLE_FREE))
    directory_start = allocate(b"".join(entries))

    fat_sector = len(sectors)
    entries_of_fat = fat + [OLE_FAT]
    while len(entries_of_fat) * 4 % sector_size:
        entries_of_fat.append(OLE_FREE)
    sectors.append(b"".join(number.to_bytes(4, "little") for number in entries_of_fat))

    header = bytearray(512)
    header[0:8] = OLE_SIGNATURE
    header[0x18:0x1A] = (0x3E).to_bytes(2, "little")
    header[0x1A:0x1C] = (3).to_bytes(2, "little")
    header[0x1C:0x1E] = (0xFFFE).to_bytes(2, "little")
    header[0x1E:0x20] = (9).to_bytes(2, "little")
    header[0x20:0x22] = (6).to_bytes(2, "little")
    header[0x2C:0x30] = (1).to_bytes(4, "little")
    header[0x30:0x34] = directory_start.to_bytes(4, "little")
    header[0x38:0x3C] = cutoff.to_bytes(4, "little")
    header[0x3C:0x40] = mini_fat_start.to_bytes(4, "little")
    header[0x40:0x44] = mini_fat_sectors.to_bytes(4, "little")
    header[0x44:0x48] = OLE_END.to_bytes(4, "little")
    header[0x48:0x4C] = (0).to_bytes(4, "little")
    header[0x4C:0x50] = fat_sector.to_bytes(4, "little")
    return bytes(header) + b"".join(sectors)


def ole_native(label: str, blob: bytes, name: str = "") -> bytes:
    """The stream that holds an object that a document embeds the old way.

    The stream is a little header, the name of the object, and the object
    itself.
    """
    data = label.encode("latin-1") + b"\x00" + (name or label).encode("latin-1") + b"\x00"
    body = (2).to_bytes(2, "little") + data
    body += (3).to_bytes(2, "little") + (0).to_bytes(4, "little")
    body += (0).to_bytes(4, "little") + len(blob).to_bytes(4, "little") + blob
    return (4 + len(body)).to_bytes(4, "little") + body


def word_with_embedded_ole(blob: bytes, label: str = "object.txt") -> bytes:
    """A word document with an object embedded in it the old way.

    The object is a compound file (`word/embeddings/oleObject1.bin`), and the
    stream that holds it says the name of the object.
    """
    return _embedded_in(
        word_bytes("The title", "The words of the document."),
        "word/embeddings/oleObject1.bin",
        compound_file({"\x01Ole10Native": ole_native(label, blob)}),
        "application/vnd.openxmlformats-officedocument.oleObject",
        "word/_rels/document.xml.rels",
        "embeddings/oleObject1.bin",
    )
