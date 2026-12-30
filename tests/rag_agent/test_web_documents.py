"""The page of the documents: what the user brings, and what it becomes.

The documents come in two ways — a file, or words (a text that was pasted, or
the path of a file of this machine) — and the page shows the same two things
for all of them: the original, and the pieces the document was cut into.
"""

from __future__ import annotations

import http.client
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlencode

import pytest

from rag_agent import document, index, upload, web
from rag_agent import page as markup
from rag_agent.chunk import CHUNKER
from rag_agent.store import Store

from .documents import pdf_placed
from .fakes import FakeEmbedder
from .programs import on_the_path, program, table

BOUNDARY = "----rag-agent-boundary"

DOCUMENT = """# The room

The cat sleeps in the room of the context.

## The window

The window is a hole in the wall.
"""


@pytest.fixture
def served(tmp_path, monkeypatch):
    """The page, served on a port of the machine, and the token of it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path / "home"))
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(address: str, path: str = "/") -> str:
    with urllib.request.urlopen(address + path, timeout=10) as response:
        return response.read().decode("utf-8")


def _body(fields: dict[str, str], files: dict[str, tuple[str, bytes]] | None = None) -> tuple[str, bytes]:
    """A body of a browser: the fields, and the files that came with them."""
    body = b""
    for name, value in fields.items():
        body += f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    for name, (filename, data) in (files or {}).items():
        body += (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            "Content-Type: text/plain\r\n\r\n"
        ).encode()
        body += data + b"\r\n"
    body += f"--{BOUNDARY}--\r\n".encode()
    return f"multipart/form-data; boundary={BOUNDARY}", body


def _post(
    address: str,
    token: str,
    path: str = "/",
    fields: dict[str, str] | None = None,
    files: dict[str, tuple[str, bytes]] | None = None,
) -> str:
    """A post of the page: a form, or a form with a file in it."""
    given = dict(fields or {})
    given["token"] = token
    if files:
        content_type, body = _body(given, files)
    else:
        content_type = "application/x-www-form-urlencoded"
        body = urlencode(given).encode()
    request = urllib.request.Request(address + path, data=body, method="POST")
    request.add_header("Content-Type", content_type)
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


class _FakeModels:
    """The models of a collection, without the layer: one fake embedder."""

    def __init__(self, embedder: FakeEmbedder) -> None:
        self._embedder = embedder

    def embedder(self) -> FakeEmbedder:
        """The model that embeds."""
        return self._embedder

    def spec(self, role: str) -> SimpleNamespace:
        """What the agent sees of the model of a role."""
        return SimpleNamespace(model="fake/embed", name="fake", priced=True)


def test_the_home_page_links_to_the_documents(served):
    """The page of the documents is one click away."""
    _, address = served
    page = _get(address)
    assert 'href="/documents"' in page
    assert "the documents" in page


def test_the_documents_page_has_one_way_in(served):
    """The document comes in as a file, and that is the whole of it."""
    _, address = served
    page = _get(address, "/documents")
    assert 'enctype="multipart/form-data"' in page
    assert 'type="file"' in page
    assert 'name="text"' not in page
    assert 'name="path"' not in page
    assert 'name="name"' not in page
    assert "textarea" not in page


def test_the_picker_takes_the_line_and_the_button_stands_at_the_right(served):
    """The way in: the picker takes the line, the button the bottom right.

    The label of the picker is quiet: the button of the browser already says
    what the picker is for, and the name of the chosen file stands beside it.
    """
    _, address = served
    page = _get(address, "/documents")
    form = page.split('class="way-in"')[1].split("</form>")[0]
    assert 'type="file"' in form
    assert '<label class="quiet" for="file">' in form
    assert '<div class="act">' in form
    assert "justify-content: flex-end" in page


def test_the_picker_offers_only_the_kinds_the_agent_reads(served):
    """The browser is told what the agent can read: the choice is filtered."""
    _, address = served
    page = _get(address, "/documents")
    assert 'accept="' in page
    for suffix in (".md", ".txt", ".pdf", ".doc", ".xls", ".ppt", ".csv"):
        assert suffix in page


def test_the_documents_the_user_brought_say_whether_they_are_in_the_index(served, monkeypatch, tmp_path):
    """The mark of a document: a tick when it is in the index, a dash when it is not.

    The list of the documents the user brought is the list of the index too:
    the mark says where each document stands.
    """
    _, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    brought = _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert '<span class="mark" title="not in the index">-</span>' in page

    _post(address, "the-token", "/documents/ingest", fields={"source": page_source(brought)})

    page = _get(address, "/documents")
    assert '<span class="mark on" title="in the index">☑</span>' in page


def test_the_card_of_the_documents_the_user_brought_takes_the_room_of_its_column(served, tmp_path):
    """The list of the documents is the tall part of the column.

    The card takes the room that is left in the column of it, and the list
    scrolls inside it when there are more documents than the column holds.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert 'class="glass card uploads"' in page
    assert ".docs .col.left > .card.uploads {" in page
    assert ".docs .card.uploads > .files {" in page


def test_every_document_the_user_brought_has_a_way_out_of_the_list(served, tmp_path):
    """The list can be shortened: every document has a delete of its own.

    The link asks first, and the page asks the reader.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert '<a class="kill" href="/documents/delete?document=a.md" data-name="a.md" title="delete">❌</a>' in page


def test_the_messages_of_the_documents_are_popups(served, tmp_path):
    """The messages of the page float over it: they do not stand in the middle.

    A message never pushes the columns around: the page keeps its shape, and
    the message is a box at the top right, under the head.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<div class="toasts">' in page
    assert ".toasts {" in page
    assert "position: fixed;" in page

    """The message is inside the box of the popups, and the columns are after it."""
    start = page.index('<div class="toasts">')
    end = page.index('<div class="docs">')
    assert "delete this document?" in page[start:end]
    assert page.index('<div class="toasts">') < page.index('<div class="docs">')


def test_the_page_asks_before_a_document_is_deleted(served, tmp_path):
    """Nothing is deleted by the asking: the card is the way out of the list.

    The page has no script, so the reader is asked: the card says what goes
    away, and the button is the only way to say yes.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert "delete this document?" in page
    assert '<form class="delete" method="post"' in page
    assert "keep it" in page

    """The document is still there: the asking deleted nothing."""
    assert "a.md" in _get(address, "/documents")


def test_the_script_of_the_page_never_moves_the_address(served):
    """The script asks for the page and takes the parts that changed.

    The reader stays where they are: the browser is not sent anywhere.
    """
    _, address = served
    page = _get(address, "/documents")
    assert "location.reload()" not in page
    assert "location.href=" not in page
    assert "document.addEventListener('submit'" in page
    assert "post(form,event)" in page
    assert "question(kill.getAttribute('data-name'))" in page


def test_the_upload_answers_with_the_page_and_not_with_a_move(served, tmp_path):
    """Bringing a document in answers with the page: the address stays."""
    server, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    content_type, body = _body({"token": "the-token"}, {"file": (source.name, source.read_bytes())})
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    connection.request("POST", "/documents", body=body, headers={"Content-Type": content_type})
    response = connection.getresponse()
    page = response.read().decode("utf-8")
    assert response.status == 200
    assert "Location" not in response.getheaders()
    assert "a.md" in page


def test_the_deletion_answers_with_the_page_and_not_with_a_move(served, tmp_path):
    """The deletion answers with the page: the address stays."""
    server, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    body = urlencode({"token": "the-token", "document": "a.md", "delete": "1"}).encode()
    connection.request("POST", "/documents", body=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    response = connection.getresponse()
    page = response.read().decode("utf-8")
    assert response.status == 200
    assert "Location" not in response.getheaders()
    assert "the document is gone" in page


def test_the_question_of_the_deletion_looks_like_a_warning(served, tmp_path):
    """The question says what goes, and the two ways stand side by side.

    The safe way and the way that takes it away are two buttons of the same
    row: the reader sees both of them at once.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<div class="ask">' in page
    assert "delete this document?" in page
    assert "the file goes, and its pieces leave the index" in page
    assert '<div class="name">a.md</div>' in page
    assert '<div class="ways">' in page
    assert 'class="quiet"' in page
    assert 'class="danger"' in page
    """The way out of the question keeps the document of the reader."""
    assert "quiet=1" in page


def test_the_box_of_the_messages_is_three_rows(served, tmp_path):
    """The popup is three rows: what it is about, what it says, and what can be done.

    The first row says what the message is about and holds the way out, the
    second row holds the words of the message, and the third row holds the
    ways of the message on the right.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<div class="msg-head">' in page
    assert '<div class="msg-body">' in page
    assert '<div class="msg-acts">' in page
    """The rows stand in the order they are read: the head, the body, the ways."""
    assert page.index('<div class="msg-head">') < page.index('<div class="msg-body">')
    assert page.index('<div class="msg-body">') < page.index('<div class="msg-acts">')
    """The first row says what the message is about."""
    assert '<span class="msg-about">delete this document?</span>' in page
    """The second row holds the words of the message."""
    assert '<div class="name">a.md</div>' in page
    """The third row holds the ways of the message."""
    assert "delete it" in page
    assert "keep it" in page


def test_the_question_of_a_deletion_is_the_first_row(served, tmp_path):
    """The question stands in the first row, the name in the second, the button in the third.

    The reader reads the question first, then the name of the document it
    is about, and then the way to say yes.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    head = page[page.index('<div class="msg-head">') : page.index('<div class="msg-body">')]
    body = page[page.index('<div class="msg-body">') : page.index('<div class="msg-acts">')]
    acts = page[page.index('<div class="msg-acts">') :]
    assert "delete this document?" in head
    assert '<div class="name">a.md</div>' in body
    assert "delete it" in acts


def test_the_deletion_says_that_it_is_going_on(served, tmp_path):
    """While the document is deleted, the box says so before the button.

    The work of the deletion is not a moment the reader can see: a ring
    that turns and the words of it stand before the button, and the button
    cannot be pressed twice.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<span class="working" hidden>' in page
    assert '<span class="spin"' in page
    assert "the document is being deleted" in page
    """The ring that turns is an animation of the page, and not a script."""
    assert "@keyframes spin" in page
    """The script shows the work and holds the button."""
    assert "working.hidden=false;" in page
    assert "button.disabled=true;" in page


def test_the_box_closes_when_the_deletion_is_over(served, tmp_path):
    """The box of the question closes by itself when the document is gone.

    The reader asked for the deletion and the page says it is done: the box
    goes, and the list of the documents is the one that is left.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert "function remove(form,event){" in page
    assert "shut_box();" in page
    assert "swap('.col.left'" in page


def test_the_page_takes_the_stream_of_the_read_from_the_new_page(served, tmp_path):
    """The page watches the read of the document that is going on.

    The server says where the read is, and it says it with the new page. The
    script takes that address and puts it on the body of the page it is
    already in — without that, the stream is never opened, and the reader
    waits for words that never come.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert "function carry(doc){" in page
    assert "document.body.setAttribute('data-watch',watch);" in page
    """The address of the stream is taken before the page listens."""
    assert page.index("carry(doc);") < page.index("listen();")


def test_the_page_asks_for_the_document_again_when_the_read_is_over(served, tmp_path):
    """The words of the document come back to the page that is waiting.

    The address of the page does not move, so the page has to say which
    document it is about — and it says it with the name the server gave it.
    Without that name the page asks for itself, and the columns of the
    original and of the pieces stay empty.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    assert '<body data-watch="" data-document="" data-header="X-Rag-Document">' in page
    """The script carries the name of the document over to the live page."""
    assert "document.body.setAttribute('data-document',name);" in page
    """And it asks for that document when the read is over."""
    assert "'/documents?document='+encodeURIComponent(name)" in page


def test_the_page_says_which_document_it_is_about(served, tmp_path):
    """The page says the name of the document it is about.

    The server knows it, and the page writes it down on the body: that is
    where the script looks for it when the read is over.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents?document=a.md")
    assert '<body data-watch="" data-document="a.md" data-header="X-Rag-Document">' in page


def test_the_name_of_a_document_travels_in_a_header(served, tmp_path):
    """The name of a document does not go into the address of the reader.

    The page asks for the document it is about, and the name travels in the
    header the server named. The address of the reader stays the address of
    the reader.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    request = urllib.request.Request(address + "/documents")
    request.add_header("X-Rag-Document", "a.md")
    with urllib.request.urlopen(request, timeout=10) as response:
        page = response.read().decode("utf-8")

    """The document that was asked for is the one that is shown."""
    assert '<body data-watch="" data-document="a.md"' in page
    assert "The cat sleeps in the room of the context." in page


def test_the_list_of_the_documents_opens_without_moving_the_address(served, tmp_path):
    """A click on a document of the list asks for it and changes that part only.

    The reader's address does not move, and the page is not drawn again:
    the two columns of the document and the message are what change.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents")
    """The name of the document stands in the link, for the script to pick up."""
    assert 'data-name="a.md"' in page
    """The script asks with a header and swaps the two columns of the document."""
    assert "fetch('/documents',{headers:header(name)})" in page
    assert "swap('.col.center'" in page
    assert "swap('.col.right'" in page
    """The list of the documents is not touched: it did not change."""
    opened = page.split("function open(name){")[1].split("document.addEventListener")[0]
    assert "'.col.left'" not in opened


def test_the_box_of_the_messages_has_a_close_button(served, tmp_path):
    """The popup has a way out: a button in the corner of the first row.

    The reader closes the box with it, and the words behind it go away. The
    question of a deletion has it too: the reader may close the box and keep
    the document.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<a class="toasts-close" href="/documents?document=a.md&amp;quiet=1"' in page
    assert 'title="close"' in page
    """The button is in the first row, beside the kind of the message."""
    head = page[page.index('<div class="msg-head">') : page.index('<div class="msg-body">')]
    assert "toasts-close" in head
    assert "msg-about" in head


def test_the_words_of_the_message_stand_on_the_left(served, tmp_path):
    """The words of the message are flush to the left, and they may wrap.

    A message that is centred reads like a title; a message that is said
    like a sentence stands at the left of its row, and a long one takes the
    lines it needs.
    """
    _, address = served
    page = _get(address, "/documents")
    assert ".toasts-box .notice {" in page
    assert "text-align: left;" in page
    assert "text-align: center;" not in page[page.index(".toasts-box .notice {") :][:300]


def test_the_actions_of_the_message_do_not_span_the_rows(served):
    """The ways of the message stand on one row, on the right.

    A button that wraps over two lines is a button that is hard to hit, and
    the ways of the message are the actions of the reader.
    """
    _, address = served
    page = _get(address, "/documents")
    assert ".msg-acts {" in page
    assert "justify-content: flex-end;" in page
    assert "flex-wrap: nowrap;" in page
    assert ".msg-acts a, .msg-acts button { white-space: nowrap; }" in page


def test_a_document_is_deleted_with_its_pieces(served, monkeypatch, tmp_path):
    """The file goes from the disk, and the pieces go from the index.

    The two are one thing in the reader's eye: a document that is in the
    list and in the index at the same time.
    """
    server, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "gone.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    brought = _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})
    _post(address, "the-token", "/documents/ingest", fields={"source": page_source(brought)})

    store = Store(server.db, "default")
    try:
        assert any("gone.md" in str(row["source"]) for row in store.sources())
    finally:
        store.close()

    page = _post(address, "the-token", "/documents/delete", fields={"document": "gone.md"})
    assert "the document is gone" in page

    """The file is away, and so are the pieces of it."""
    assert not (upload.uploads_dir() / "gone.md").exists()
    page = _get(address, "/documents")
    assert "gone.md" not in page
    store = Store(server.db, "default")
    try:
        assert not any("gone.md" in str(row["source"]) for row in store.sources())
    finally:
        store.close()


def test_a_document_that_is_not_of_the_user_is_not_deleted(served, tmp_path):
    """The list is the boundary: a name from elsewhere finds nothing.

    The name of a document comes from the address of the page, and the
    address can be written by anyone.
    """
    _, address = served
    outside = tmp_path / "outside.md"
    outside.write_text(DOCUMENT, encoding="utf-8")

    page = _post(address, "the-token", "/documents/delete", fields={"document": str(outside)})
    assert outside.exists()
    assert "is not there" in page


def test_the_deletion_needs_the_token_of_the_page(served, tmp_path):
    """A request that does not come from the page deletes nothing."""
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    with pytest.raises(urllib.error.HTTPError) as caught:
        _post(address, "the-wrong-token", "/documents/delete", fields={"document": "a.md"})
    assert caught.value.code == 403
    assert "a.md" in _get(address, "/documents")


def test_a_link_that_points_at_nothing_does_not_empty_the_list(served, tmp_path):
    """One name that cannot be read does not take the others away.

    A link that points at nothing is a name of the list all the same: the
    reader has to be able to see it, and to take it away.
    """
    _, address = served
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    (home / "a.md").write_text(DOCUMENT, encoding="utf-8")
    (home / "broken.md").symlink_to(tmp_path / "nowhere.md")

    page = _get(address, "/documents")
    assert "a.md" in page
    assert "broken.md" in page
    assert "no document was brought yet" not in page


def test_a_link_that_points_at_nothing_can_be_deleted(served, tmp_path):
    """The name of a broken link is found by its name, and it goes away.

    A link that points at nothing cannot be read, but it can be taken away:
    the list is the boundary, and the name is in it.
    """
    _, address = served
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    link = home / "broken.md"
    link.symlink_to(tmp_path / "nowhere.md")

    page = _post(address, "the-token", "/documents/delete", fields={"document": "broken.md"})
    assert "the link and its pieces are away" in page
    assert not link.is_symlink()
    assert "broken.md" not in _get(address, "/documents")


def test_the_deletion_of_a_link_leaves_the_file_it_points_at(served, tmp_path):
    """The link goes, and the file of the reader stays where it is.

    The home of the agent keeps names; the file on the other side of a link
    is the one of the reader, and the agent does not touch it.
    """
    _, address = served
    outside = tmp_path / "introduction.txt"
    outside.write_text(DOCUMENT, encoding="utf-8")
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    link = home / "introduction.txt"
    link.symlink_to(outside)

    page = _post(address, "the-token", "/documents/delete", fields={"document": "introduction.txt"})
    assert "the link and its pieces are away" in page
    assert "the file it pointed at is left alone" in page
    assert outside.read_text(encoding="utf-8") == DOCUMENT
    assert not link.is_symlink()


def test_the_question_of_a_link_says_the_link_goes(served, tmp_path):
    """The card of a link says what goes: the link, and not the file.

    The reader is asked before anything is taken away, and the question of
    a link is not the question of a file.
    """
    _, address = served
    outside = tmp_path / "introduction.txt"
    outside.write_text(DOCUMENT, encoding="utf-8")
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    (home / "introduction.txt").symlink_to(outside)

    page = _get(address, "/documents/delete?document=introduction.txt")
    assert "the link goes, and its pieces leave the index" in page
    assert "the file it points at is left alone" in page


def test_the_pieces_of_a_link_go_with_the_link(served, monkeypatch, tmp_path):
    """The pieces of a linked document leave the index with the link.

    The link is the name the index knows the document by, and the name goes
    away, and the pieces go with it.
    """
    server, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    outside = tmp_path / "introduction.txt"
    outside.write_text(DOCUMENT, encoding="utf-8")
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    link = home / "introduction.txt"
    link.symlink_to(outside)

    shown = _get(address, "/documents?document=introduction.txt")
    _post(address, "the-token", "/documents/ingest", fields={"source": page_source(shown)})

    store = Store(server.db, "default")
    try:
        assert any("introduction.txt" in str(row["source"]) for row in store.sources())
    finally:
        store.close()

    _post(address, "the-token", "/documents/delete", fields={"document": "introduction.txt"})

    store = Store(server.db, "default")
    try:
        assert not any("introduction.txt" in str(row["source"]) for row in store.sources())
    finally:
        store.close()
    assert outside.read_text(encoding="utf-8") == DOCUMENT
    assert not link.is_symlink()


def test_the_documents_of_the_index_are_not_a_list_of_their_own(served):
    """The list of the index is gone: the mark of a document says it.

    A list of the documents of the index was a second list of the same
    things, and the reader had to look in two places to know a document.
    """
    _, address = served
    page = _get(address, "/documents")
    assert "the documents of the index" not in page
    assert "nothing is indexed yet" not in page


def test_the_button_that_writes_into_the_index_stands_at_the_bottom_right(served):
    """The button that writes the document into the index is at the bottom right.

    The button is the last thing the reader does with a document, and the eye
    goes there last: it stands at the bottom right of the card of the pieces.
    """
    _, address = served
    page = _post(address, "the-token", "/documents", files={"file": ("notes.md", DOCUMENT.encode())})
    assert '<div class="act"><form class="ingest" method="post" action="/documents">' in page
    assert ".act { display: flex; justify-content: flex-end; margin-top: auto; }" in page


def test_the_page_of_the_documents_has_a_mask_for_the_write(served):
    """While the document goes into the index, a mask says so.

    The page does not move: the reader watches the work behind a mask, and
    the mask has a bar of how far the work is.
    """
    _, address = served
    page = _get(address, "/documents")
    assert '<div class="veil" hidden' in page
    assert "the document goes into the index" in page
    assert '<div class="bar"><div class="fill"></div></div>' in page
    assert "close" in page


def test_the_script_of_the_page_does_not_move_the_page(served):
    """The click on the button does not move the page: the script does the work.

    The script takes the form, keeps the page where it is, and draws the bar
    of the work while the document goes into the index.
    """
    _, address = served
    page = _get(address, "/documents")
    assert "document.addEventListener('submit'" in page
    assert "event.preventDefault();" in page
    assert "fetch(form.action,{method:'POST'" in page
    assert "fill.style.width=(100*now/all)" in page
    assert 'mark.textContent="☑"' in page


def test_the_line_of_the_progress_carries_the_numbers_of_the_work():
    """The bar of the mask is drawn of the numbers of the work.

    The numbers are in the line of the progress, so that the script does not
    have to read the words of the reader to know how far the work is: the
    words are in a language, the numbers are the same in every language.
    """
    line = markup.progress_line("the page is being read: page 1 of 79", 1, 79)
    assert 'data-done="1"' in line
    assert 'data-total="79"' in line
    assert markup.progress_line("the document is being read") == (
        '<div class="progress-line">the document is being read</div>'
    )


def test_a_file_that_was_chosen_is_shown_and_cut(served):
    """The file is shown as it was, and as it was cut."""
    _, address = served
    page = _post(address, "the-token", "/documents", files={"file": ("notes.md", DOCUMENT.encode())})
    assert "The cat sleeps in the room of the context." in page
    assert "the document after the cut" in page
    assert "The window" in page
    assert "tokens" in page
    assert "write it into the index" in page


def test_a_scan_that_was_not_read_is_said_on_the_page(served, tmp_path):
    """A page of a scan has no words: the page says which pages they are."""
    pytest.importorskip("pypdf")
    _, address = served
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    page = _post(address, "the-token", "/documents", files={"file": ("a.pdf", path.read_bytes())})
    assert "scan pages: 1" in page
    assert "tesseract" in page


def test_a_scan_that_the_ocr_program_read_is_said_on_the_page(served, tmp_path, monkeypatch):
    """A scan that the program read is a page: the page says that it may be wrong."""
    pytest.importorskip("pypdf")
    pytest.importorskip("pymupdf")
    _, address = served
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    page = _post(address, "the-token", "/documents", files={"file": ("a.pdf", path.read_bytes())})
    assert "read by the OCR program" in page
    assert "the words of the scan" in page


def test_a_file_whose_name_is_in_another_language_is_shown_and_cut(served):
    """The name of the file is read in the language the browser sent it."""
    _, address = served
    page = _post(address, "the-token", "/documents", files={"file": ("论文报告.md", DOCUMENT.encode())})
    assert "The cat sleeps in the room of the context." in page
    assert "the document after the cut" in page


def test_a_file_that_is_brought_again_is_found_by_its_name(served):
    """The document that was brought is on the disk: it is found by its name."""
    _, address = served
    _post(address, "the-token", "/documents", files={"file": ("报告.md", DOCUMENT.encode())})
    opened = _get(address, "/documents?document=" + quote("报告.md", safe=""))
    assert "The cat sleeps in the room of the context." in opened


def test_a_kind_that_is_not_known_says_which_file(served, tmp_path):
    """A file of a kind the agent does not know is an error with its name in it."""
    _, address = served
    path = tmp_path / "notes.unknown"
    path.write_text(DOCUMENT, encoding="utf-8")
    page = _post(address, "the-token", "/documents", files={"file": ("notes.unknown", path.read_bytes())})
    assert "the document was not read" in page
    assert "notes.unknown" in page


def test_a_document_without_a_body_says_there_is_nothing_to_read(served):
    """Nothing was brought: the page says so."""
    _, address = served
    page = _post(address, "the-token", "/documents")
    assert "there is nothing to read" in page


def test_a_document_that_is_too_big_is_answered(served, monkeypatch):
    """A document that is too big is refused with words, not with a silence.

    The browser must get an answer: a body that is dropped without being
    read leaves the connection broken, and the browser cannot tell a
    refusal from a failure.
    """
    _, address = served
    monkeypatch.setattr(web, "MAX_UPLOAD", 100)
    content_type, body = _body({"token": "the-token"}, {"file": ("big.pdf", b"x" * 500)})
    request = urllib.request.Request(address + "/documents", data=body, method="POST")
    request.add_header("Content-Type", content_type)

    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=10)

    assert error.value.code == 413
    assert "bigger" in error.value.read().decode("utf-8")


def test_the_body_that_is_refused_is_read_to_the_end():
    """The body is read and dropped, so that the client gets an answer.

    A body that is dropped without being read leaves the client with a
    broken connection, and the client cannot tell a refusal from a failure.
    """

    class Body:
        """The body of a request: it counts what is read of it."""

        def __init__(self) -> None:
            self.taken = 0

        def read(self, count: int) -> bytes:
            self.taken += count
            return b"x" * count

    handler = web.Handler.__new__(web.Handler)
    body = Body()
    handler.rfile = body

    handler._drain(100 << 20)

    assert body.taken >= 100 << 20


def test_the_page_says_the_document_is_being_parsed(served, monkeypatch, tmp_path):
    """The user does not wait for the document: the page says it is being parsed.

    A book of pictures takes a minute to be read, and a page that waits for
    it looks frozen. So the read runs in the background, and the page says
    where the read is — and it comes back for the words by itself.
    """
    _, address = served
    release = threading.Event()

    def slow_read(path, model=None, root="", progress=None):
        if progress is not None:
            progress(1, 79)
        release.wait(10)
        return document.Document(DOCUMENT)

    monkeypatch.setattr(web.loader, "read", slow_read)
    path = tmp_path / "a-parse.pdf"
    path.write_bytes(pdf_placed([[]]))
    page = _post(address, "the-token", "/documents", files={"file": ("a-parse.pdf", path.read_bytes())})

    """The page is at once, and it says that the document is being parsed."""
    assert "the document is being parsed" in page
    assert "the page is being read: page 1 of 79" in page
    assert '<meta http-equiv="refresh"' not in page
    assert "/documents/progress?document=" in page

    release.set()
    for _ in range(50):
        page = _get(address, "/documents?document=" + quote("a-parse.pdf", safe=""))
        if "The cat sleeps in the room of the context." in page:
            break
        time.sleep(0.1)

    """The words of the document are there when the read is over."""
    assert "The cat sleeps in the room of the context." in page
    assert "the document after the cut" in page
    assert '<meta http-equiv="refresh"' not in page


def test_the_progress_comes_over_a_stream(served, monkeypatch, tmp_path):
    """The read says where it is, and the stream says it to the page.

    The page does not ask for itself again every two seconds: it watches a
    stream, and the stream ends when the read is over.
    """
    _, address = served
    release = threading.Event()

    def slow_read(path, model=None, root="", progress=None):
        if progress is not None:
            progress(1, 79)
        release.wait(10)
        return document.Document(DOCUMENT)

    monkeypatch.setattr(web.loader, "read", slow_read)
    path = tmp_path / "a-stream.pdf"
    path.write_bytes(pdf_placed([[]]))
    _post(address, "the-token", "/documents", files={"file": ("a-stream.pdf", path.read_bytes())})

    response = urllib.request.urlopen(
        address + "/documents/progress?document=" + quote("a-stream.pdf", safe=""), timeout=10
    )
    try:
        kind = response.headers.get("Content-Type", "")
        first = response.readline().decode("utf-8")
        release.set()
        rest = response.read().decode("utf-8")
    finally:
        response.close()

    assert kind.startswith("text/event-stream")
    assert "data: the page is being read: page 1 of 79" in first
    assert rest.rstrip().endswith("data: done")


def test_the_list_of_the_documents_is_paged_and_the_newest_first(served):
    """The list shows ten documents at a time, the newest first.

    The pages of the list are under it, and the page that is asked for is
    the page that is shown.
    """
    _, address = served
    home = upload.uploads_dir()
    home.mkdir(parents=True, exist_ok=True)
    for number in range(11):
        path = home / f"document-{number:02d}.md"
        path.write_text(DOCUMENT, encoding="utf-8")
        os.utime(path, (1_600_000_000 + number, 1_600_000_000 + number))

    page = _get(address, "/documents")
    names = re.findall(r'href="/documents\?document=([^"&]+)"', page)
    assert len(names) == 10
    """The newest is the first one of the list."""
    assert names[0] == "document-10.md"
    assert "document-01.md" in names
    assert "document-00.md" not in names
    """The pages of the list are there."""
    assert "page 1 of 2" in page
    assert "the next page" in page
    assert "the page before" not in page

    """The second page holds the rest, and the way back is there."""
    page = _get(address, "/documents?page=2")
    names = re.findall(r'href="/documents\?document=([^"&]+)"', page)
    assert names == ["document-00.md"]
    assert "page 2 of 2" in page
    assert "the page before" in page
    assert "the next page" not in page


def test_the_messages_of_the_documents_are_a_popup_in_the_middle(served, tmp_path):
    """The messages stand in the middle of the screen, over a mask.

    The reader sees the message and not the page, and the page does not
    move under it: the box is in the middle and the mask is over
    everything.
    """
    _, address = served
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    page = _get(address, "/documents/delete?document=a.md")
    assert '<div class="toasts-box glass">' in page
    assert ".toasts {" in page
    assert "position: fixed;" in page
    assert "inset: 0;" in page
    assert "align-items: center;" in page
    assert "justify-content: center;" in page
    assert "backdrop-filter: blur(3px);" in page
    """The way out of the box is there: a link that leaves the words behind."""
    assert "quiet=1" in page


def test_the_mask_of_the_messages_is_not_there_when_there_is_nothing_to_say(served):
    """A page without a message is not held by a mask that says nothing."""
    _, address = served
    page = _get(address, "/documents")
    assert ".toasts:has(.notice, .progress-line, .ask) { display: flex; }" in page
    assert '<div class="notice' not in page


def test_the_page_updates_the_parts_that_changed_and_not_the_page(served):
    """When the read is over, only the words of the document come in.

    The page is not drawn again: the reader keeps the place they were at,
    and only the two columns and the message change.
    """
    _, address = served
    page = _get(address, "/documents")
    assert "location.reload()" not in page
    assert "fetch(url)" in page
    """The page asks for the document it is about, and not for itself."""
    assert "var url=name?('/documents?document='+encodeURIComponent(name)):location.href;" in page
    assert "swap('.col.center'" in page
    assert "swap('.col.right'" in page
    assert "swap('.toasts'" in page


def test_a_stream_of_a_document_that_is_not_read_is_over_at_once(served):
    """A document that is not being read has nothing to say: it says so at once.

    The browser opens the stream again by itself when it ends, so the stream
    must be able to say "done" as many times as the browser asks.
    """
    _, address = served

    with urllib.request.urlopen(address + "/documents/progress?document=nothing.pdf", timeout=10) as response:
        body = response.read().decode("utf-8")

    assert body.strip() == "data: done"


def test_a_document_that_cannot_be_read_at_all_is_said(served, monkeypatch):
    """A document that breaks the reader is said, and the page is still a page.

    The page must not fall over: the user brought a file, and the page
    says what happened to it.
    """
    _, address = served

    def broken(path, model=None, root="", progress=None):
        raise RuntimeError("the file is broken in a way nobody knows")

    monkeypatch.setattr(web.loader, "read", broken)
    page = _post(address, "the-token", "/documents", files={"file": ("notes.md", DOCUMENT.encode())})

    assert "the file is broken in a way nobody knows" in page
    assert "the documents" in page.lower()


def test_the_document_is_written_into_the_index(served, monkeypatch):
    """The button writes the document into the index: the model is asked."""
    server, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    page = _post(
        address,
        "the-token",
        "/documents",
        files={"file": ("written.md", DOCUMENT.encode())},
    )
    written = _post(address, "the-token", "/documents/ingest", fields={"source": page_source(page)})
    assert "indexed" in written
    assert "pieces" in written
    store = Store(server.db, "default")
    try:
        sources = [row["source"] for row in store.sources()]
    finally:
        store.close()
    assert any("written.md" in source for source in sources)


def test_the_page_says_the_progress_of_the_write_into_the_index(served, monkeypatch, tmp_path):
    """The user waits for the document to go into the index, and the page says where it is.

    The reading of the document takes a minute for a book of pictures, and the
    model is asked for the pieces after that. The answer comes in pieces: the
    head of the page at once, and the progress while the work goes on.
    """
    _, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    release = threading.Event()

    def slow_read(path, model=None, root="", progress=None):
        if progress is not None:
            progress(1, 79)
        release.wait(10)
        return document.Document(DOCUMENT)

    monkeypatch.setattr(index, "read_file", slow_read)
    source = tmp_path / "written.md"
    source.write_text(DOCUMENT, encoding="utf-8")

    port = int(address.rsplit(":", 1)[1])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body = urlencode({"token": "the-token", "source": str(source)}).encode()
        connection.request(
            "POST",
            "/documents/ingest",
            body=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        response = connection.getresponse()
        assert response.status == 200
        first = ""
        while "the page is being read" not in first:
            chunk = response.read1(4096).decode("utf-8")
            if not chunk:
                break
            first += chunk
        """The head of the page is at once, and the reading is said in it."""
        assert "the page is being read: page 1 of 79" in first
        release.set()
        rest = response.read().decode("utf-8")
    finally:
        release.set()
        connection.close()

    """The model is asked for the pieces, and that is said too."""
    assert "the pieces are being asked of the model" in rest
    assert "indexed" in rest


def test_the_document_is_not_read_again_when_it_is_written_into_the_index(served, monkeypatch, tmp_path):
    """The document is read to show its words, and then it is written into
    the index: it is not read a second time.

    A book of forty-two megabytes takes a minute to read, and reading it
    twice for nothing is a minute the user waits for.
    """
    _, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")

    brought = _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})

    read: list[Path] = []
    original = index.read_file

    def counted(path, model=None, root="", progress=None):
        """The document was read again: it should not have been."""
        read.append(path)
        return original(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)

    page = _post(address, "the-token", "/documents/ingest", fields={"source": page_source(brought)})

    assert not read
    assert "the words of the parse are used" in page
    assert "indexed" in page


def test_a_document_that_changed_after_the_parse_is_read_again(served, monkeypatch, tmp_path):
    """The words that were read are the words of the file that was read.

    A file that has changed since the parse is read again: its words are
    not the words that were read.
    """
    _, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")

    brought = _post(address, "the-token", "/documents", files={"file": (source.name, source.read_bytes())})
    where = Path(page_source(brought))
    where.write_text(DOCUMENT + "\n\nThe cat wakes up.\n", encoding="utf-8")

    read: list[Path] = []
    original = index.read_file

    def counted(path, model=None, root="", progress=None):
        """The document was read again: the file has changed, so it should be."""
        read.append(path)
        return original(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)

    page = _post(address, "the-token", "/documents/ingest", fields={"source": str(where)})

    assert read == [where]
    assert "the words of the parse are used" not in page


def test_a_document_that_cannot_be_written_into_the_index_is_said(served, monkeypatch, tmp_path):
    """The user pressed the button, and the file cannot be read.

    The page must not fall over: the user brought a file, and the page says
    what happened to it.
    """
    _, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "a.kind-the-agent-does-not-know"
    source.write_text("the words of the document", encoding="utf-8")

    page = _post(address, "the-token", "/documents/ingest", fields={"source": str(source)})

    assert "the document was not read" in page
    assert "is not known" in page


def test_the_mirror_of_the_collection_gets_the_document_too(served, monkeypatch, tmp_path):
    """The page writes into the mirror too: the two do not drift apart."""
    server, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    source = tmp_path / "a.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    store = Store(server.db, "default")
    store.bind("fake/embed", CHUNKER)
    store.set_mirror("green")
    store.close()

    page = _post(address, "the-token", "/documents/ingest", fields={"source": str(source)})

    assert "indexed" in page
    default = Store(server.db, "default")
    green = Store(server.db, "green")
    assert default.count() > 0
    assert green.count() > 0
    default.close()
    green.close()


def test_the_write_into_the_index_needs_the_token(served, monkeypatch):
    """A request that does not come from the page is refused."""
    server, address = served
    monkeypatch.setattr(web, "models_of", lambda db, name: _FakeModels(FakeEmbedder()))
    with pytest.raises(urllib.error.HTTPError) as caught:
        _post(address, "the-wrong-token", "/documents/ingest", fields={"source": str(Path.home())})
    assert caught.value.code == 403


def test_a_document_that_was_brought_can_be_opened_again(served):
    """The original is on the disk: it can be shown again."""
    _, address = served
    _post(address, "the-token", "/documents", files={"file": ("again.md", DOCUMENT.encode())})
    page = _get(address, "/documents")
    assert "again.md" in page
    opened = _get(address, "/documents?document=again.md")
    assert "The cat sleeps in the room of the context." in opened


def test_the_page_does_not_list_the_documents_of_the_index(served):
    """The documents are not listed once for the whole page.

    A document belongs to the answer that needed it: the page names it at
    the end of that turn. The list of every document is on its own page.
    """
    server, address = served
    store = Store(server.db, "default")
    try:
        for number in range(7):
            store.put_document(f"doc{number}.md", f"hash-{number}")
        store.commit()
    finally:
        store.close()
    page = _get(address)
    assert "doc6.md" not in page
    assert "doc0.md" not in page


def test_the_page_has_a_fixed_size_and_does_not_scroll_itself(served):
    """The page is 80% wide and one screen tall: the columns scroll, not it."""
    _, address = served
    page = _get(address)
    assert "width: 80%;" in page
    assert "height: 100vh;" in page
    assert "overflow: hidden;" in page
    assert page.index('class="aurora"') > page.index('class="page"')
    assert "the aurora is inside the page" not in page


def test_the_page_of_the_documents_takes_the_whole_screen(served):
    """The documents page is wide: the whole screen, and no scrollbar of its own."""
    _, address = served
    page = _get(address, "/documents")
    assert 'class="page wide"' in page
    assert ".page.wide { width: 100%;" in page
    assert "overflow-x: hidden;" in page


def test_every_column_of_the_documents_page_scrolls_on_its_own(served):
    """A column that is too long scrolls itself: the screen does not move."""
    _, address = served
    page = _get(address, "/documents")
    assert ".col {" in page
    assert "overflow-y: auto;" in page
    assert ".docs .cut {" in page
    assert ".docs .raw {" in page


def test_the_original_and_the_parsed_are_columns_of_their_own(served):
    """The original and the pieces stand side by side, each in its own column."""
    _, address = served
    page = _post(address, "the-token", "/documents", files={"file": ("notes.md", DOCUMENT.encode())})
    assert 'class="col center"' in page
    assert 'class="col right"' in page
    assert '<div class="docs">' in page
    assert 'class="pair"' not in page


def test_the_page_of_the_documents_is_three_columns_from_the_start(served):
    """No document yet, and the three columns are already there, waiting."""
    _, address = served
    page = _get(address, "/documents")
    assert '<div class="docs">' in page
    assert 'class="col left"' in page
    assert 'class="col center"' in page
    assert 'class="col right"' in page
    assert "bring a document: its words will be here" in page
    assert "bring a document: the pieces it is cut into will be here" in page


def page_source(page: str) -> str:
    """The path of the document that is shown on the page."""
    start = page.index('name="source" value="') + len('name="source" value="')
    return page[start : page.index('"', start)]
