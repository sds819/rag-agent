"""The cut of a document into pieces."""

from rag_agent.chunk import chunk_text, pieces, sections


def test_a_heading_opens_a_section():
    text = "# One\n\nthe first\n\n# Two\n\nthe second\n"

    assert sections(text) == [("One", "the first"), ("Two", "the second")]


def test_a_document_without_a_heading_is_one_section():
    assert sections("just a text") == [("", "just a text")]


def test_the_paragraphs_of_a_short_section_stay_in_one_piece():
    body = "one\n\ntwo"

    assert pieces(body) == ["one\n\ntwo"]


def test_the_paragraphs_of_a_long_section_are_gathered_into_pieces():
    body = "x" * 50 + "\n\n" + "y" * 50

    gathered = pieces(body, size=120)

    assert gathered == ["x" * 50 + "\n\n" + "y" * 50]


def test_a_long_paragraph_is_cut_and_the_pieces_overlap():
    body = "z" * 250

    cut = pieces(body, size=100, overlap=20)

    assert len(cut) > 1
    assert cut[0][-20:] == cut[1][:20]


def test_the_pieces_of_a_document_are_numbered():
    chunks = chunk_text("# One\n\n" + "a" * 900 + "\n\n# Two\n\nsecond", "doc.md", size=400, overlap=50)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].source == "doc.md"
    assert chunks[0].title == "One"


def test_an_empty_document_has_no_piece():
    assert chunk_text("", "doc.md") == []
