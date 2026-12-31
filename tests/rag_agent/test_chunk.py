"""The cut of a document into pieces: the shape of the document is kept."""

from rag_agent import chunk
from rag_agent.chunk import CHILD, OVERLAP, PARENT, blocks_of, chunk_document, outline, sentences, sizes_of
from rag_agent.tokenize import counted


def _children(text: str, source: str = "doc.md"):
    """The children of a document: the pieces that are embedded and found."""
    return [child for piece in chunk_document(text, source) for child in piece.children]


def test_a_heading_opens_a_section():
    text = "# One\n\nthe first\n\n# Two\n\nthe second\n"

    found = outline(text)

    assert [(section.title, section.path) for section in found] == [("One", "One"), ("Two", "Two")]


def test_a_document_without_a_heading_is_one_section():
    assert [section.path for section in outline("just a text")] == [""]


def test_the_path_of_a_section_is_the_titles_above_it():
    text = "# Design\n\n## Storage\n\n### Vectors\n\nthe text\n"

    found = outline(text)

    assert found[0].path == "Design > Storage > Vectors"


def test_the_old_style_of_a_heading_is_understood():
    text = "Design\n======\n\nthe text\n"

    assert [section.title for section in outline(text)] == ["Design"]


def test_the_pieces_of_a_document_are_numbered():
    pieces = _children("# One\n\n" + "a" * 900 + "\n\n# Two\n\nsecond")

    assert [child.ordinal for child in pieces] == list(range(len(pieces)))
    assert pieces[0].source == "doc.md"
    assert pieces[0].title == "One"


def test_an_empty_document_has_no_piece():
    assert chunk_document("", "doc.md") == []


def test_a_piece_is_worth_a_hundred_and_sixty_tokens():
    """The pieces are cut by tokens, not by characters: the Chinese is not eight hundred wide."""
    text = "。".join("这是一个很长的句子" * 12 for _ in range(20))
    sentence = "这是一个很长的句子" * 12 + "。"

    pieces = _children(text)

    assert pieces
    assert all(child.token_count <= CHILD for child in pieces)
    """A piece is never worth more than the budget says."""
    assert all(counted(child.text) == child.token_count for child in pieces)
    """The piece says what it is worth, in the tokens of the industry."""
    assert counted(pieces[0].text) + counted(sentence) > CHILD
    """The piece is as full as it can be: one more sentence does not fit."""


def test_a_code_block_is_never_cut():
    """Half a code block is not a code block."""
    code = "\n".join(f"print({at})" for at in range(10))
    text = f"# Title\n\n```python\n{code}\n```\n"

    pieces = _children(text)

    assert len(pieces) == 1
    assert code in pieces[0].text


def test_a_code_block_bigger_than_a_piece_is_broken_at_its_words():
    """A code block that does not fit in a piece is broken, and no line of it is lost."""
    code = "\n".join(f"print({at})" for at in range(60))
    text = f"## Title\n\n```python\n{code}\n```\n"

    pieces = _children(text)

    assert len(pieces) > 1
    assert all(piece.token_count <= CHILD for piece in pieces)
    said = " ".join(piece.text for piece in pieces)
    assert all(line in said for line in code.split("\n"))


def test_a_table_is_never_cut():
    table = "\n".join(f"| a | b | {at} |" for at in range(10))
    text = f"# Title\n\n{table}\n"

    pieces = _children(text)

    assert len(pieces) == 1
    assert table in pieces[0].text


def test_two_pieces_that_follow_each_other_overlap():
    """A sentence on the border is in two pieces."""
    text = "。".join("这是一个很长的句子" * 12 for _ in range(20))

    pieces = _children(text)

    assert len(pieces) > 1
    assert pieces[0].text[-OVERLAP:] in pieces[1].text


def test_the_piece_carries_the_path_of_its_section():
    text = "# Design\n\n## Storage\n\nthe text of the section\n"

    pieces = _children(text)

    assert pieces[0].title == "Design > Storage"
    assert pieces[0].header == "[《doc》 > Design > Storage]"


def test_the_header_is_embedded_with_the_piece():
    """The vector of a piece knows the section it belongs to."""
    text = "# Design\n\nthe text of the section\n"

    piece = _children(text)[0]

    assert piece.embed_text.startswith("[《doc》 > Design]")
    assert piece.embed_text.endswith(piece.text)


def test_a_parent_is_the_context_of_its_children():
    """The small piece finds the place; the big piece gives the context."""
    text = "# Title\n\n" + "\n\n".join(f"paragraph {at} " + "x" * 300 for at in range(10))

    pieces = chunk_document(text, "doc.md")

    assert len(pieces) == 1
    parent = pieces[0].parent
    assert parent.token_count > CHILD
    assert len(pieces[0].children) > 1
    assert parent.ordinal < 0
    """The parents are numbered backwards: they are not pieces of their own."""


def test_the_children_of_a_parent_are_in_it():
    text = "# Title\n\n" + "\n\n".join(f"paragraph {at} " + "x" * 300 for at in range(10))

    pieces = chunk_document(text, "doc.md")

    parent = pieces[0].parent
    for child in pieces[0].children:
        assert child.text in parent.text


def test_a_list_keeps_its_own_kind():
    text = "# Title\n\n- one\n- two\n- three\n"

    sections = outline(text)

    assert [block.kind for block in sections[0].blocks] == ["list"]


def test_the_sentences_of_a_text_keep_their_white_space():
    """The pieces of a text can be put back together."""
    text = "第一句。第二句！ 第三句？"

    found = sentences(text)

    assert "".join(found) == text
    assert found[0] == "第一句。"
    assert found[1] == "第二句！ "


def test_the_boundary_of_a_piece_falls_on_a_sentence():
    """Half a sentence is not a piece of a document."""
    text = "。".join(f"这是第{at}个句子" for at in range(80)) + "。"

    pieces = _children(text)

    assert len(pieces) > 1
    for piece in pieces:
        assert piece.text.startswith("这是第")
        assert piece.text.endswith("。")


def test_the_overlap_is_inside_the_child():
    """The words on the border are in the child, and the child is still a child."""
    text = "\n\n".join("这一段话有五十个字左右，长度是差不多的，讲的是同一件事。" * 6 for _ in range(20))

    pieces = _children(text)

    assert len(pieces) > 1
    assert all(piece.token_count <= CHILD for piece in pieces)


def test_a_text_that_fits_in_a_piece_is_not_cut():
    """A small text is one piece: it is not cut in two to make room for the overlap."""
    text = "这是一个很长的句子" * 20 + "。"

    pieces = _children(text)

    assert counted(text) <= CHILD
    assert len(pieces) == 1
    assert pieces[0].text == text


def test_the_last_parent_is_not_a_scrap():
    """The end of a section is not a few words: the last parent goes into the one before it."""
    text = "\n\n".join(["alpha " * 600, "alpha " * 600, "alpha " * 60])

    pieces = chunk_document(text, "doc.md")

    assert len(pieces) == 2
    assert all(piece.parent.token_count > PARENT // 2 for piece in pieces)


def test_a_piece_never_crosses_a_heading():
    """The words of a section stay in the section they are in."""
    text = "# One\n\n" + "\n\n".join(f"paragraph {at} " + "x" * 300 for at in range(10)) + "\n\n# Two\n\nsecond\n"

    pieces = _children(text)

    assert any(piece.title == "One" for piece in pieces)
    assert any(piece.title == "Two" for piece in pieces)
    assert all("second" not in piece.text for piece in pieces if piece.title == "One")


def test_a_section_that_fits_in_a_piece_is_one_piece():
    """A small section is one piece: it is not cut in two to make room for the overlap."""
    text = "# One\n\n## Small\n\n" + "alpha " * 80 + "\n\n## Big\n\n" + "beta " * 300

    pieces = _children(text)

    small = [piece for piece in pieces if piece.title == "One > Small"]
    assert len(small) == 1


def test_the_context_of_a_piece_is_the_section_it_is_in():
    """The big piece that goes into the answer is the section of the piece."""
    text = "# One\n\n" + "\n\n".join(f"paragraph {at} " + "x" * 300 for at in range(10)) + "\n\n# Two\n\nsecond\n"

    pieces = chunk_document(text, "doc.md")

    for piece in pieces:
        if piece.parent.title == "Two":
            assert "second" in piece.parent.text
            assert "paragraph" not in piece.parent.text


def test_the_context_of_a_piece_is_not_the_section_under_it():
    """The parent holds the words of its own section: the section under it is cut by itself."""
    text = "# One\n\nthe words of one\n\n## Two\n\nthe words of two\n"

    pieces = chunk_document(text, "doc.md")

    one = [piece for piece in pieces if piece.parent.title == "One"]
    assert one
    assert all("the words of two" not in piece.parent.text for piece in one)


def test_the_title_of_a_plain_text_is_a_heading():
    """A file of plain text has its titles in the book marks of the Chinese."""
    text = "第一段。\n\n《预训练数据》\n\n这里说的是预训练。\n\n《强化学习》\n\n这里说的是强化学习。\n"

    found = outline(text)

    assert [section.path for section in found] == ["", "预训练数据", "强化学习"]


def test_a_line_of_dashes_is_not_in_the_words():
    """The line of dashes ends a part of the document: it is not a part of the text."""
    text = "# One\n\nthe words\n\n--------\n\n# Two\n\nthe other words\n"

    pieces = _children(text)

    assert pieces
    assert all("----" not in piece.text for piece in pieces)


def test_a_heading_in_a_code_block_is_not_a_heading():
    """A heading in a code block is a comment: the shape of the document is not in it."""
    text = "# One\n\n```python\n# not a heading\nprint(1)\n```\n\nthe words\n"

    found = outline(text)

    assert [section.title for section in found] == ["One"]


def test_the_boundary_falls_where_the_words_share_the_least():
    """A piece holds one thing: the boundary falls where the subject changes."""
    first = "".join(f"第{at}句说的是苹果，红色的苹果在秋天成熟。" for at in range(8))
    second = "".join(f"第{at}句说的是汽车，红色的汽车停在门口。" for at in range(8))
    text = f"## 水果和车\n\n{first}\n\n{second}\n"

    pieces = _children(text)

    assert len(pieces) > 1
    for piece in pieces:
        assert not ("苹果" in piece.text and "汽车" in piece.text)


def test_the_pieces_of_a_section_are_even():
    """No piece is a scrap of a few words at the end of a section."""
    text = "\n\n".join(f"第{at}段话，这一段话有五十个字左右。" for at in range(12))

    pieces = _children(text)

    assert len(pieces) > 1
    assert all(piece.token_count > CHILD // 2 for piece in pieces)


def test_a_sentence_that_is_longer_than_a_child_is_broken_at_its_words():
    """The last level of the cut: a word, when the sentence is too long."""
    text = "。".join("这是一个没有标点的句子" * 20 for _ in range(4)) + "。"

    pieces = _children(text)

    assert len(pieces) > 1
    assert all(piece.token_count <= CHILD for piece in pieces)
    assert pieces[0].text.startswith("这是一个")
    assert pieces[-1].text.endswith("。")


def test_the_size_of_a_piece_follows_the_level_of_its_heading():
    """The deeper the heading, the smaller the pieces."""
    words = "第一句话，第二句话。" * 30
    text = f"# 一\n\n{words}\n\n## 二\n\n{words}\n\n### 三\n\n{words}\n"

    pieces = chunk_document(text, "doc.md")
    children = {piece.parent.title: [child.token_count for child in piece.children] for piece in pieces}

    assert max(children["一"]) <= 320
    assert max(children["一 > 二"]) <= 160
    assert max(children["一 > 二 > 三"]) <= 100


def test_the_parent_of_a_section_follows_the_level_of_its_heading():
    """The context of a piece is as big as the level of the section says."""
    words = "第一句话，第二句话。" * 30
    text = f"# 一\n\n{words}\n\n## 二\n\n{words}\n"

    pieces = chunk_document(text, "doc.md")
    parents = {piece.parent.title: piece.parent.token_count for piece in pieces}

    assert parents["一"] <= sizes_of(1)[0]
    assert parents["一 > 二"] <= sizes_of(2)[0]


def test_a_deeper_heading_has_smaller_pieces():
    """The same words under a deeper heading are cut into more and smaller pieces."""
    words = "第一句话，第二句话。" * 30

    shallow = _children(f"# 一\n\n{words}\n")
    deep = _children(f"# 一\n\n## 二\n\n{words}\n")

    assert len(deep) > len(shallow)
    assert max(child.token_count for child in shallow) <= 320
    assert max(child.token_count for child in deep) <= 160


def test_a_document_without_a_heading_is_the_second_level():
    """A document without a shape is read in the size that is used most."""
    words = "第一句话，第二句话。" * 30

    pieces = chunk_document(words, "doc.md")

    assert all(child.token_count <= CHILD for piece in pieces for child in piece.children)
    assert all(piece.parent.token_count <= PARENT for piece in pieces)


def test_the_titles_of_a_plain_text_are_the_second_level():
    """A plain text has no depth: its sections are the size that is used most."""
    words = "第一句话，第二句话。" * 30
    text = f"《第一》\n\n{words}\n\n《第二》\n\n{words}\n"

    pieces = chunk_document(text, "doc.txt")

    assert all(child.token_count <= CHILD for piece in pieces for child in piece.children)


def test_the_paragraphs_that_continue_each_other_are_one_paragraph():
    """The reader of a document guesses where a paragraph ends: the guess is wrong now and then."""
    body = "The words of a page end in the middle of a sentence\n\nand the next block goes on with them."

    found = _children(body)

    assert len(found) == 1
    assert found[0].text == body


def test_a_paragraph_that_ends_a_sentence_is_not_joined_with_the_next_one():
    """A paragraph that is over is a paragraph of its own."""
    body = "The words of a page end a sentence here.\n\nThe next paragraph begins."

    found = _children(body)

    assert len(found) == 1
    assert found[0].text.count("\n\n") == 1


def test_a_list_is_not_joined_with_the_paragraph_before_it():
    """A list is a kind of its own: the words of it are not the words of a paragraph."""
    body = "The words of a page end in the middle of a sentence\n\n- the first item\n- the second item"

    found = chunk._joined(blocks_of(body), counted, PARENT)

    assert [block.kind for block in found] == ["para", "list"]


def test_a_joined_paragraph_still_fits_in_a_parent():
    """A block that is bigger than a parent is a parent of its own: it is not joined."""
    text = "\n\n".join(["alpha " * 600, "alpha " * 600, "alpha " * 60])

    pieces = chunk_document(text, "doc.md")

    assert len(pieces) == 2
    assert all(piece.parent.token_count <= PARENT for piece in pieces)
