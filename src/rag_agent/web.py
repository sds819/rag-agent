"""The page of the agent: a question, an answer, and the pieces behind it.

The page is served by the standard library: the agent carries no web framework.
It listens on the machine of the user, it refuses a request that comes from
another site, and it never shows a key.

The settings of the page belong to the server that serves it, and the index is
opened for the length of a request and closed after it: a page that is asked a
thousand questions does not hold a thousand connections to the file.

The models of the roles may be chosen on the page. The choices are written to
the settings of the agent — the same file the command line reads — because the
agent is one agent with one home, and two faces of it must not disagree.
"""

from __future__ import annotations

import errno
import mimetypes
import re
import secrets
import shutil
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import closing, nullcontext, suppress
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, quote, unquote, urlsplit

from rag_agent import compat, config, country, document, fusion, kept, loader, memory, page, parsing, upload, words
from rag_agent.agent import RagAgent
from rag_agent.chunk import CHUNKER, chunk_document, identifier
from rag_agent.collection import embedding_model, entry_of_embedding, mirror_of, models_of
from rag_agent.index import Asked, Documents, Indexer, Progress, read_documents
from rag_agent.models import MissingModelError, ModelFailure, ModelTimeout
from rag_agent.protocols import Usage
from rag_agent.retrieve import TOP_K, TOP_N, Retriever
from rag_agent.store import DEFAULT_COLLECTION, Run, Series, Store, StoreMismatchError

MAX_BODY = 1 << 20
"""How many bytes a request may bring. A question is not a file."""

MAX_UPLOAD = 64 << 20
"""How many bytes a document may bring. A document is not a question.

A book of a hundred pages of pictures is a document of the user, and the
page has to take it: the limit is on what the agent reads, not on what
the user has.
"""

MAX_QUESTIONS = 4
"""How many questions the page answers at the same time.

The models of the layer are the shared thing: a page that asks ten questions
at once spends ten times the money of one question. The page says "wait" to
the ones that do not fit.
"""

REQUEST_TIMEOUT = 30.0
"""How long the page waits for the words of a request. A client that stops
talking does not hold a thread of the page forever."""

DRAIN = 256 << 20
"""How many bytes of a body that is too big are read and dropped.

A body that is dropped without being read leaves the client with a broken
connection instead of an answer, and the answer is what the client wants.
The drain must be bigger than the limit: a body that is refused is a body
that the client sent, and the client waits for the answer until it is
read.
"""

ROLES = ("chat", "rerank", "embedding", "vision")
"""The roles the page lets the user choose a model for."""

HISTORY = 20
"""How many answers the left column shows. The newest first."""

SESSION_COOKIE = "rag-agent-session"

SESSION_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
"""The name of a session that the user may choose: short, and no surprises.

A name that is not of this shape is not a name: it is ignored, and the
browser keeps the talk it had.
"""
"""The name of the cookie that says which talk the browser is having.

The cookie is not a secret: it says whose talk this is, and nothing else. The
token of the page is the secret, and it is a different thing.
"""

SESSION_AGE = 365 * 24 * 3600
"""How long the cookie of a session lives: a year, so that the talk of the
user is still there when the browser comes back."""

LANGUAGE_COOKIE = "rag_lang"
"""The name of the cookie that says which language the reader chose.

The cookie is not a secret: it says which language the page speaks to this
reader, and nothing else. The button of the page writes it, and it wins
over the address of the reader — the reader knows better than a table.
"""

PER_PAGE = 10
"""The documents of a page of the list: ten at a time, the newest first."""
"""How many documents the page names. The newest first."""

DOCUMENT_HEADER = "X-Rag-Document"
"""The header that carries the name of the document.

The name of a document does not go into the address of the reader: the page
asks for the document it is about, and the name travels in the request. The
address of the reader stays the address of the reader.
"""

STREAM_WAIT = 0.2
"""How many seconds the stream waits before it looks at the read again.

The read says where it is every now and then, and the stream looks at that
now and then too: the page sees the read move on without being asked again.
"""

STREAM_LIMIT = 600
"""How many seconds a stream may hold itself open.

A read that takes longer than ten minutes is a read that is broken: the
stream says that it is over, and the page asks for itself again.
"""


def _number(value: Any) -> float | None:
    """A number of a piece, or None when it is not there.

    A score that is not there is not a zero: the page leaves it out.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _escape(text: str) -> str:
    """The text of the user, as the browser may show it."""
    return page.escape(text)


def _size_of(count: int) -> str:
    """How big a number of bytes is said to be."""
    if count % (1 << 20) == 0:
        return f"{count >> 20} MB"
    return f"{count} bytes"


def _disposition(name: str, kind: str) -> str:
    """How the browser is told to show a file: in the page, or as a file.

    A pdf and a text are shown by the browser itself; anything else is handed
    over as a file, because the browser does not know what to do with it.
    """
    shown = (
        kind.startswith("text/")
        or kind.startswith("image/")
        or kind
        in (
            "application/pdf",
            "application/json",
        )
    )
    how = "inline" if shown else "attachment"
    return f"{how}; filename*=UTF-8''{quote(name, safe='')}"


def _the_moment_of_a_name(item: Path) -> float:
    """When a name was brought: the moment of the name itself, not of its target.

    A link is a name the reader made, and the moment of the name is the
    moment the link was made. The file it points at is not read to know it:
    a link that points at nothing is a name all the same.
    """
    try:
        return item.lstat().st_mtime
    except OSError:
        return 0.0


def _language_of(handler: Any) -> str:
    """The language of the page for this reader: the choice, the address, the start.

    The choice of the reader comes first: the button of the page writes it
    in a cookie, and the reader knows their own language better than a
    table does. Then the address of the reader: an address in China gets
    the Chinese page. Then what the page was started with.
    """
    chosen = _cookie_of(handler, LANGUAGE_COOKIE)
    if chosen in words.LANGUAGES:
        return chosen
    where = country.country_of(_address_of(handler))
    if where == country.CHINA:
        return "zh"
    if where == country.ELSEWHERE:
        return "en"
    return str(getattr(handler.server, "language", "en"))


def _address_of(handler: Any) -> str:
    """The address of the reader: the one a proxy says, or the one of the socket.

    A proxy in front of the page knows the address of the reader and says
    it in a header; the socket only knows the address of the proxy.
    """
    headers = getattr(handler, "headers", None)
    forwarded = str(headers.get("X-Forwarded-For", "") if headers is not None else "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    try:
        return str(handler.client_address[0])
    except (AttributeError, IndexError, TypeError):
        return ""


def _cookie_of(handler: Any, name: str) -> str:
    """The value of a cookie of the browser, when the browser has one."""
    headers = getattr(handler, "headers", None)
    jar = SimpleCookie()
    try:
        jar.load(str(headers.get("Cookie", "") if headers is not None else ""))
    except Exception:  # noqa: BLE001 - a cookie that cannot be read is no cookie
        return ""
    morsel = jar.get(name)
    return str(morsel.value).strip() if morsel is not None else ""


def _notices_of(read: Any, language: str) -> str:
    """The notices of a document: the pages that were not read.

    A page of a scan and a figure inside a page of words: the words are
    there, the picture is not, and the page says which pages they are.
    """
    return "".join(page.note(_escape(document.notice_words(notice, language))) for notice in read.notices)


Said = Callable[[str, int, int], None]
"""The words of the progress, and the numbers of the work behind them.

The numbers let the page draw a bar of the work without reading the words:
the words are in the language of the reader, the numbers are the same in
every language.
"""


def _pages_of(say: Said | None, language: str) -> Callable[[int, int | None], None] | None:
    """The pages of a document, said as they are read.

    A reader that counts its pages says which page it is on. A reader that
    does not count says that it is reading: the pages are not known, and not
    known is not zero.
    """
    if say is None:
        return None

    def pages(done: int, total: int | None) -> None:
        if total is None:
            say(words.text("the_document_is_being_read", language), 0, 0)
            return
        say(words.text("the_page_is_being_read", language).format(done=done, total=total), done, total)

    return pages


def _asked(say: Said | None, language: str) -> Asked | None:
    """The texts the model is asked for, said while it is asked."""
    if say is None:
        return None

    def progress(done: int, total: int) -> None:
        say(words.text("the_pieces_are_being_asked", language).format(done=done, total=total), done, total)

    return progress


def _reading(say: Said | None, language: str) -> Progress | None:
    """The pages of the document, said while it is read."""
    if say is None:
        return None

    def progress(source: str, done: int, total: int | None) -> None:
        if total is None:
            say(words.text("the_document_is_being_read", language), 0, 0)
            return
        say(words.text("the_page_is_being_read", language).format(done=done, total=total), done, total)

    return progress


class Handler(BaseHTTPRequestHandler):
    """The requests of the page: the form, the answer, and the models."""

    timeout = REQUEST_TIMEOUT
    """The page waits for the words of the client, and not forever."""

    def log_message(self, format: str, *args: object) -> None:
        """The page says nothing on the console: the agent is a library first."""

    @property
    def token(self) -> str:
        """The token of the page: it belongs to the server that serves it."""
        return str(getattr(self.server, "token", ""))

    @property
    def db(self) -> str:
        """The file of the index."""
        return str(getattr(self.server, "db", ""))

    @property
    def language(self) -> str:
        """The language of the words of the page.

        The reader's own choice comes first: the button of the page says
        it, and the browser keeps it. Then the address of the reader: an
        address in China gets the Chinese page. Then what the page was
        started with.
        """
        said = str(getattr(self, "_said_language", "") or "")
        if said:
            return said
        said = _language_of(self)
        self._said_language = said
        return said

    def handle_one_request(self) -> None:
        """A request is read at a time, and the language is settled again.

        The browser may keep the connection open and ask again on it, and
        the reader may have changed their mind in between: the language of
        the request is the language of that request.
        """
        self._said_language = ""
        super().handle_one_request()

    @property
    def parses(self) -> parsing.Parses | None:
        """The parses of the documents, if the server keeps them."""
        return cast("parsing.Parses | None", getattr(self.server, "parses", None))

    @property
    def collection(self) -> str:
        """The collection the page reads.

        What the page was started with comes first, then what the user
        pinned, then the default. The pinned one is the blue-green switch:
        the old collection stays in the index, and the page follows the
        setting until it is told otherwise.
        """
        given = str(getattr(self.server, "collection", "") or "").strip()
        return given or config.collection() or DEFAULT_COLLECTION

    @property
    def collection_is_given(self) -> bool:
        """Whether the page was started with a collection of its own."""
        return bool(str(getattr(self.server, "collection", "") or "").strip())

    def _refuse(self) -> None:
        """The request is not from this machine: it is refused."""
        self.send_response(403)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"forbidden")

    def _too_big(self, limit: int) -> None:
        """The body of the request is not a question: it is too big to be one.

        The answer is words, not a silence: a client that gets a broken
        connection cannot tell a refusal from a failure, and the browser
        says "the site cannot be reached" instead of saying what happened.
        """
        self.send_response(413)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        said = words.text("the_body_is_too_big", self.language).format(size=_size_of(limit))
        self.wfile.write(page.note(_escape(said), "bad").encode("utf-8"))

    def _drain(self, length: int) -> None:
        """The body is read and dropped, so that the client gets an answer.

        A body that is dropped without being read leaves the client with a
        broken connection, and the client cannot tell a refusal from a
        failure. The whole body is read: the client waits for the answer
        until it has said everything, and it cannot read the answer while
        it is still sending.
        """
        left = min(length, DRAIN)
        while left > 0:
            chunk = self.rfile.read(min(65536, left))
            if not chunk:
                break
            left -= len(chunk)

    def _send(self, body: str) -> None:
        """The page is sent."""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_the_cookie()
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def _not_found(self, body: str) -> None:
        """The thing that was asked for is not there: the browser is told.

        The body says why in the words of the house: a piece that is not
        there is not a failure of the page, it is an answer.
        """
        self.send_response(404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def _redirect(self, where: str) -> None:
        """The browser is sent somewhere else, and it keeps its talk.

        The page asks for itself again, without the question that asked for
        the change: the address of the page then holds the talk, and a
        refresh of it does not make another one.
        """
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_the_cookie()
        self.end_headers()

    def _send_the_cookie(self) -> None:
        """The talk of the browser is given a name, when it has none, and the language is kept."""
        if getattr(self, "_new_session", False):
            """The browser had no talk of its own: it is given one, and it keeps it."""
            self.send_header(
                "Set-Cookie",
                f"{SESSION_COOKIE}={self._session}; Path=/; Max-Age={SESSION_AGE}; SameSite=Lax",
            )
        chosen = str(getattr(self, "_chosen_language", "") or "")
        if chosen:
            """The reader chose the language of the page: the browser keeps it."""
            self.send_header(
                "Set-Cookie",
                f"{LANGUAGE_COOKIE}={chosen}; Path=/; Max-Age={SESSION_AGE}; SameSite=Lax",
            )

    def _send_the_head_of_a_page(self) -> None:
        """The answer of a page that is written while the document is read.

        The page comes in pieces: the head of it goes out first, and the
        browser paints it at once. The rest follows while the document is
        still being read, and the length of it is not known before — so the
        answer ends when the connection ends.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._send_the_cookie()
        self.end_headers()
        self.close_connection = True
        """The answer has no length: the browser reads it until the end."""

    def _say(self, body: str) -> None:
        """A piece of the page is written out, and the browser sees it now."""
        self.wfile.write(body.encode("utf-8"))

    def session(self) -> str:
        """The talk this browser is having.

        The name of the session comes from the query of the page
        (`?session=`) or from the cookie of the browser, and a browser that
        has neither is given a name of its own. The name is not a secret: it
        says whose talk this is, and the talk of another browser is not read.

        The user may name the talk, so that the page and the command line
        have the same one: `rag-agent talk --session NAME` goes on with the
        talk the page is having. On the machine of one person that is a
        convenience, not a lock — whoever knows the name has the talk.
        """
        found = getattr(self, "_session", "")
        if found:
            return found
        named = self._wanted_session()
        if named:
            self._session = named
            self._new_session = True
            """The cookie takes the name the user chose, so that it stays."""
            return named
        headers = getattr(self, "headers", None)
        jar = SimpleCookie()
        try:
            jar.load(str(headers.get("Cookie", "") if headers is not None else ""))
        except Exception:  # noqa: BLE001 - a cookie that cannot be read is no cookie
            jar = SimpleCookie()
        morsel = jar.get(SESSION_COOKIE)
        found = str(morsel.value).strip() if morsel is not None else ""
        if not found:
            found = secrets.token_urlsafe(9)
            self._new_session = True
        self._session = found
        return found

    def _host_is_local(self) -> bool:
        """The host of the request is this machine — unless the page is for the world.

        The page binds the loopback by default, and then only this machine
        may ask it: a name that resolves to this machine is not this
        machine. When the user tells the page to serve the world, the check
        follows the bind — the name of the reader is no reason to refuse
        him then.
        """
        if getattr(self.server, "public", False):
            return True
        host = self.headers.get("Host", "").split(":")[0]
        return host in ("127.0.0.1", "localhost", "::1", "")

    def do_GET(self) -> None:
        """The page comes up: empty, or with the turn of the history that is asked for."""
        if not self._host_is_local():
            self._refuse()
            return
        path = self._path()
        if self._wants_another_language():
            """The reader chose the language of the page: the browser keeps it."""
            self._choose_the_language()
            return
        if self._wants_a_new_talk():
            """The reader wants another conversation: the talk of the browser
            is a new one, and the page comes up empty."""
            self._start_a_new_talk()
            return
        if path == "/documents":
            """The page of the documents: what the user brought, and what it
            became. The document that is asked for is read in the background,
            so that the page is not kept waiting for it."""
            self._send(self._documents_page(shown=self._wanted_document()))
            return
        if path == "/documents/delete":
            """A document is deleted only if the reader says so: the page asks first."""
            question, ways = self._delete_card(self._wanted_document())
            self._send(
                self._documents_page(
                    notice=question,
                    acts=ways,
                    about=words.text("delete_this_document", self.language),
                )
            )
            return
        if path == "/documents/progress":
            """The progress of a read comes over a stream: the page watches it."""
            self._stream_the_progress(self._wanted_document())
            return
        if path.startswith("/piece/"):
            """The piece behind a citation: the words of it, and what is around it."""
            self._show_piece(path[len("/piece/") :])
            return
        if path == "/source":
            """The file of a document of the index, as the browser may show it."""
            self._send_the_source()
            return
        self._send(self._render(run=self._wanted_run()))

    def _path(self) -> str:
        """The path of the request, without the query and without the last slash."""
        path = urlsplit(self.path).path
        return path.rstrip("/") or "/"

    def _wants_another_language(self) -> bool:
        """The reader asks for the page in another language."""
        query = parse_qs(urlsplit(self.path).query)
        return "lang" in query

    def _choose_the_language(self) -> None:
        """The language of the page is the one the reader chose, and the browser keeps it.

        The reader may ask for a language the page does not speak: the
        choice is then not made, and the page says what it says. The
        reader comes back to the page they were on, in the language they
        chose.
        """
        query = parse_qs(urlsplit(self.path).query)
        wanted = str(query.get("lang", [""])[0]).strip()
        if wanted in words.LANGUAGES:
            self._chosen_language = wanted
        self._redirect(self._path())

    def _wanted_run(self) -> str:
        """The turn of the history that the page is asked to show.

        The name is looked up, not obeyed: a name that is not in the history
        shows nothing, and the page says so.
        """
        query = parse_qs(urlsplit(self.path).query)
        return str(query.get("run", [""])[0]).strip()

    def _address_of_the_page(self) -> str:
        """The address of the page as the reader stands on it.

        The forms of the page go there: the address of the reader does not
        move when the reader does something on the page.
        """
        return str(getattr(self, "path", "") or "/documents")

    def _wanted_document(self) -> str:
        """The document that the page of the documents is asked to show.

        The name comes in a header and not in the address: the address of the
        reader stays clean, and the page asks for the document it is about.
        The name is written down in a way a header can carry — the letters of
        it are plain, and the rest is written as numbers — and it is read
        back here. The address is still read, for the reader whose page has
        no script.
        """
        name = str(self.headers.get(DOCUMENT_HEADER, "") or "").strip()
        if name:
            return unquote(name)
        query = parse_qs(urlsplit(self.path).query)
        return str(query.get("document", [""])[0]).strip()

    def _quiet(self) -> bool:
        """The reader closed the box of the messages: the page comes without them."""
        query = parse_qs(urlsplit(self.path).query)
        return bool(query.get("quiet"))

    def _quiet_url(self, shown: str = "") -> str:
        """The address of the page of the documents without its messages.

        It is the way out of the box: the reader closes the box with it, and
        the page comes back with the same document and without the words that
        were said.
        """
        document = shown or self._wanted_document()
        if document:
            return f"/documents?document={quote(document, safe='')}&quiet=1"
        return "/documents?quiet=1"

    def _wanted_piece(self) -> str:
        """The piece that the page of the documents is asked to point at.

        The reader came from a citation and wants to see the piece among the
        pieces of the document: the name of it is in the address of the page.
        """
        query = parse_qs(urlsplit(self.path).query)
        return str(query.get("piece", [""])[0]).strip()

    def _wanted_series(self) -> str:
        """The conversation the page is asked to show.

        The history holds conversations, not answers: a line of it is a
        series of questions, and the name of the first answer of it is in
        the address of the page.
        """
        query = parse_qs(urlsplit(self.path).query)
        return str(query.get("series", [""])[0]).strip()

    def _wanted_session(self) -> str:
        """The name of the session the page is asked for, when it is a name.

        A handler that was made without a request has no path: it has no
        name either, and it keeps the talk it has.
        """
        query = parse_qs(urlsplit(str(getattr(self, "path", "") or "")).query)
        found = str(query.get("session", [""])[0]).strip()
        return found if SESSION_NAME.match(found) else ""

    def _wants_a_new_talk(self) -> bool:
        """Whether the reader asks for a new conversation.

        The question is in the address of the page: the button beside the
        history is a link, because the page has no script.
        """
        query = parse_qs(urlsplit(str(getattr(self, "path", "") or "")).query)
        return str(query.get("new", [""])[0]).strip() != ""

    def _start_a_new_talk(self) -> None:
        """The browser is given a new talk, and the page comes up empty.

        The talk of the browser is its cookie: a new conversation is a new
        cookie. The page is asked for again without the question, so that
        the address of it holds the talk and a refresh keeps it.
        """
        self._session = secrets.token_urlsafe(9)
        self._new_session = True
        self._redirect("/")

    def do_POST(self) -> None:
        """A question is asked, the models are chosen, or a document is brought."""
        if not self._host_is_local():
            self._refuse()
            return
        path = self._path()
        limit = MAX_UPLOAD if path.startswith("/documents") else MAX_BODY
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > limit:
            """A body that is too big is not a question."""
            self._drain(length)
            self._too_big(limit)
            return
        parts = upload.parts(self.rfile.read(length), str(self.headers.get("Content-Type", "")))
        given = upload.text_of(parts.get("token"))
        if not secrets.compare_digest(given, self.token):
            """The request does not come from the page of the user."""
            self._refuse()
            return
        if path == "/documents/ingest" or parts.get("ingest"):
            """The document goes into the index: the page is written while it goes."""
            self._stream_the_ingest(upload.text_of(parts.get("source")))
            return
        if path == "/documents/delete" or parts.get("delete"):
            """The document the user brought is deleted, and its pieces go with it."""
            self._delete_the_document(upload.text_of(parts.get("document")))
            return
        if path == "/documents":
            try:
                source, notice = self._bring(parts)
            except Exception as error:  # noqa: BLE001 - the page must not fall over
                """The user brought a file and the page could not take it: the
                page says what happened, and the page is still a page."""
                self._send(
                    self._documents_page(
                        notice=page.note(
                            _escape(
                                words.text("cannot_read", self.language).format(
                                    what=str(error) or type(error).__name__,
                                )
                            ),
                            "bad",
                        ),
                        about=words.text("about_the_document", self.language),
                    )
                )
                return
            if not source:
                """There was nothing to read: the page says so."""
                self._send(
                    self._documents_page(
                        notice=notice,
                        about=words.text("about_the_document", self.language),
                    )
                )
                return
            """The document is read in the background, and the page says where
            the read is: it comes back for the words by itself. The answer is
            the page and not a move of the address: the reader stays where
            they are."""
            self._start_a_parse(source)
            self._send(self._documents_page(shown=self._name_of(source)))
            return
        form = {name: [upload.text_of(part)] for name, part in parts.items()}
        if path == "/settings":
            self._send(self._render(notice=self._save(form)))
            return
        question = form.get("question", [""])[0].strip()
        before = form.get("before", [""])[0].strip()
        self._answer_on_the_page(question, before)

    # -- the models of the page ------------------------------------------------

    def _save(self, form: dict[str, list[str]]) -> str:
        """The models the user chose are written down, and the page says so.

        A name that the registry does not have is not written: the page may
        only choose from what the layer offers.
        """
        catalogue = compat.catalogue()
        wanted: dict[str, str] = {}
        lines: list[str] = []
        refused = False
        for role in ROLES:
            name = str(form.get(role, [""])[0]).strip()
            if name and not any(entry["name"] == name for entry in catalogue.get(role, [])):
                lines.append(words.text("not_in_the_registry", self.language).format(name=name))
                refused = True
                continue
            wanted[role] = name
            lines.append(
                words.text("model_saved", self.language).format(
                    role=words.text(f"{role}_model", self.language),
                    name=name or words.text("the_registry_decides", self.language),
                )
            )
        if wanted:
            config.write_roles(wanted)
        embedding = wanted.get("embedding", "")
        if embedding:
            lines.append(self._collection_of(embedding, catalogue))
        if not lines:
            return ""
        lines.append(words.text("the_settings_written", self.language).format(path=config.settings_path()))
        lines.append(words.text("the_command_line_reads_it", self.language))
        kind = "bad" if refused else "good"
        body = "<br>".join(page.escape(line) for line in lines)
        return page.note(body, kind)

    def _collection_of(self, embedding: str, catalogue: dict[str, list[dict[str, Any]]]) -> str:
        """The collection of an embedding model, and what to do when it has none.

        The vectors of a collection are made by one model, so choosing an
        embedding model on the page means choosing the collection it made.
        """
        entry = next((one for one in catalogue.get("embedding", []) if one["name"] == embedding), None)
        if entry is None:
            return ""
        made = self._collections_of(entry.get("model", ""))
        if not made:
            return (
                words.text("no_vectors_yet", self.language)
                + " "
                + words.text("the_ingest_command", self.language).format(name=embedding)
            )
        name = made[0]["name"]
        config.write_collection(name)
        return words.text("collection_set", self.language).format(name=name)

    def _collections_of(self, model: str) -> list[dict[str, Any]]:
        """The collections of the index that were made by a model."""
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            rows = store.collections()
        return [row for row in rows if str(row.get("embedding_model") or "") == model]

    def _catalogue(self) -> dict[str, list[dict[str, Any]]]:
        """The entries of the registry, by the role they can do."""
        try:
            return compat.catalogue()
        except Exception:  # noqa: BLE001 - a registry that cannot be read shows no options
            return {role: [] for role in ROLES}

    def _roles(self, catalogue: dict[str, list[dict[str, Any]]], collections: list[dict[str, Any]]) -> str:
        """The three roles of the page, and what each one is doing now."""
        registry = compat.registry()
        roles = config.roles(registry)
        sources = config.sources(registry)
        rows = []
        for role in ROLES:
            entries = catalogue.get(role, [])
            pinned = roles.of(role)
            source = sources.get(role, config.NONE)
            """What the user pinned is not what the registry picked: only the
            first one is a choice of the user, and only it is written back."""
            chosen = pinned if source == config.USER else ""
            options = [page.option("", words.text("the_registry_decides", self.language), not chosen)]
            for entry in entries:
                options.append(
                    page.option(entry["name"], self._label(role, entry, collections), chosen == entry["name"])
                )
            if pinned and not any(entry["name"] == pinned for entry in entries):
                """A pinned model the registry does not have any more is still shown."""
                options.append(page.option(pinned, pinned, chosen == pinned))
            rows.append(
                page.role_row(
                    role,
                    words.text(f"{role}_model", self.language),
                    "".join(options),
                    self._note(role, pinned, entries, registry, source),
                )
            )
        return "\n".join(rows)

    def _label(self, role: str, entry: dict[str, Any], collections: list[dict[str, Any]]) -> str:
        """One entry of the registry, as the user reads it."""
        label = f"{entry['name']} — {entry['model']}"
        if role == "embedding":
            made = [row["name"] for row in collections if str(row.get("embedding_model") or "") == entry["model"]]
            if made:
                label += " · " + words.text("collections_of_model", self.language).format(names=", ".join(made))
            else:
                label += " · " + words.text("no_collection_yet", self.language)
        return label

    def _note(
        self, role: str, pinned: str, entries: list[dict[str, Any]], registry: dict[str, Any], source: str
    ) -> str:
        """What the page knows of the model of a role right now.

        The note is short: where the model came from, and whether its price
        is known. The name of the model stands in the choice itself: saying
        it again in the note is a repetition and not a fact.
        """
        said = []
        said.append(
            words.text(
                {"user": "source_user", "registry": "source_registry"}.get(source, "source_none"),
                self.language,
            )
        )
        entry = next((one for one in entries if one["name"] == pinned), None)
        model = ""
        priced = True
        if entry is not None:
            model = str(entry.get("model") or "")
            priced = bool(entry.get("priced"))
        elif pinned:
            model = str((registry.get(pinned) or {}).get("model_name") or "")
        if model:
            said.append(words.text("the_price_is_known" if priced else "the_price_is_unknown", self.language))
        return " · ".join(page.escape(part) for part in said)

    def _models_note(self) -> str:
        """What the page says about the models, once, under the roles.

        The collection of the page is a fact of the page and not of one
        role: it is said once, and not under the role of the embedding.
        """
        if not self.collection_is_given:
            return ""
        return page.footnote(words.text("the_page_has_its_own_collection", self.language))

    # -- the question ----------------------------------------------------------

    def _answer_on_the_page(self, question: str, before: str = "") -> None:
        """The answer of the question, written while the model writes it.

        The page is written in pieces: the head of it at once, the words of
        the answer as the model writes them, and the cost of it at the end.
        The reader watches the answer come, and does not wait for the whole
        of it — which is the whole point of the page being written in pieces.
        """
        if not question:
            self._send(self._render(question=question, before=before))
            return
        slots = getattr(self.server, "slots", None)
        if slots is not None and not slots.acquire(blocking=False):
            """The page is already answering as many questions as it may."""
            self._send(self._render(question=question, turn=self._empty(words.text("too_busy", self.language))))
            return
        try:
            self._stream_the_answer(question, before)
        finally:
            if slots is not None:
                slots.release()

    def _stream_the_answer(self, question: str, before: str) -> None:
        """The page of the answer, written while the answer is made.

        The head of the page goes out first, and the browser paints it at
        once. The words of the answer follow as the model writes them, and
        the marks of the turn — the names behind the answer and the
        documents it needed — come last, when the answer is whole.
        """
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            agent, before, problem = self._prepare(store, before)
            if agent is None:
                """The question cannot be asked: the page says why, and waits."""
                self._send(self._render(question=question, turn=problem, before=before))
                return
            view = self._view(question=question, before=before, store=store)
            """The page without the answer: the answer is written into it."""
            known = store.identifiers()
            """The names of the pieces of the index: a name among them is a link."""
            self._send_the_head_of_a_page()
            self._say(page.head(view))
            self._say(page.turn_open(question, anchor="latest"))
            try:
                answer = agent.ask(question, before=before, on_text=self._teller(known))
            except ModelTimeout:
                """The model did not answer in time: the page says so, and does not wait."""
                self._write_talk(store, agent)
                self._say(page.turn_close(self._empty(words.text("model_timeout", self.language))))
                self._say(page.tail(view))
                return
            except ModelFailure as error:
                """The model did not answer at all: the page says so in words."""
                self._write_talk(store, agent)
                self._say(
                    page.turn_close(self._empty(words.text("model_failed", self.language).format(what=str(error))))
                )
                self._say(page.tail(view))
                return
            except Exception as error:  # noqa: BLE001 - the page must not fall over
                """The page has already begun, so it has to end: the notice says
                what happened, and the page is still a page."""
                self._write_talk(store, agent)
                self._say(
                    page.turn_close(
                        self._empty(
                            words.text("the_answer_failed", self.language).format(
                                what=str(error) or type(error).__name__,
                            )
                        )
                    )
                )
                self._say(page.tail(view))
                return
            self._write_talk(store, agent)
            self._name_the_run(store, answer)
            marks = self._marks(answer)
            self._say(page.turn_close(marks, self._documents(self._selected(answer))))
            view.cost = self._cost(answer.priced, answer.cost, answer.tokens, answer.latency_ms)
            self._say(page.tail(view))

    def _teller(self, known: set[str]) -> Callable[[str], None]:
        """The words of the answer, said to the page as they come.

        A name of a piece of the index is a link while the answer is written:
        the reader who doubts the answer follows the name as it is written.
        """

        def said(words: str) -> None:
            self._say(page.cited(words, known))

        return said

    def _prepare(self, store: Store, before: str) -> tuple[Any | None, str, str]:
        """The agent that answers the question, and the question before it.

        The third thing that comes back is the problem: when there is one,
        the page says it and the question is not asked at all.
        """
        if not store.count():
            return None, before, self._empty(words.text("index_empty", self.language))
        model = embedding_model(self.db, self.collection)
        if model and not entry_of_embedding(self.db, self.collection):
            """The model of the collection is not in the registry: the question
            would be asked in a space the vectors are not in."""
            return (
                None,
                before,
                self._empty(words.text("no_such_embedding", self.language).format(name=self.collection, model=model)),
            )
        models = models_of(self.db, self.collection)
        try:
            embedder = models.embedder()
        except MissingModelError:
            return None, before, self._empty(words.text("no_model", self.language).format(role="embedding"))
        retriever = Retriever(store, embedder, models.reranker(), **self._tuning())
        talk = memory.from_json(store.talk(self.session()))
        """The talk of the session: the turns that came before, and the state they left."""
        try:
            agent = RagAgent(retriever, models.chatter(), talk=talk, compressor=models.compressor())
        except MissingModelError:
            """The model of the compression is pinned and it is not there."""
            return None, before, self._empty(words.text("no_model", self.language).format(role="compress"))
        before = before or (talk.turns[-1].question if talk.turns else "")
        """The question before is the last turn of the talk: the page asks after itself."""
        return agent, before, ""

    def _name_the_run(self, store: Store, answer: Any) -> None:
        """The answer is put into the conversation it was asked in.

        The agent writes the answer before it knows which conversation it
        belongs to: the session is the name of the talk of this browser, and
        it is written here, after the fact, so that the history can gather
        the turns of one conversation instead of one line per answer.
        """
        trace = str(getattr(answer, "trace", "") or "")
        if not trace:
            return
        with suppress(Exception):
            store.name_the_run(trace, self.session())

    def _write_talk(self, store: Store, agent: Any) -> None:
        """The talk of the session is written down.

        The talk is written even when the answer failed: the compression that
        happened before the question still cost money, and what it wrote down
        is what the agent remembers. A talk that cannot be written is not a
        lost answer: the answer is the answer.
        """
        with suppress(Exception):
            store.write_talk(self.session(), memory.as_json(agent.memory))

    def _empty(self, text: str) -> str:
        """A card that says one thing and nothing else."""
        return page.card(f'<div class="empty">{_escape(text)}</div>')

    def _marks(self, answer: Any) -> str:
        """The marks of a turn: the words once, and the names behind them.

        The names of the answer are many and the words about them are one:
        the words stand once, and the names follow them.
        """
        marks = []
        if not answer.passages:
            marks.append(page.chip(page.escape(words.text("no_pieces", self.language))))
        said, _ = self._marks_of([(item.id, item.valid) for item in answer.citations])
        marks.append(said)
        if answer.abstained:
            marks.append(page.chip(page.escape(words.text("abstained", self.language))))
        for note in answer.degraded:
            marks.append(page.chip(page.escape(words.text(note, self.language))))
        marks.append(page.chip(page.escape(f"{words.text('route', self.language)}: {answer.route}")))
        return "".join(marks)

    # -- the pieces of a turn --------------------------------------------------

    def _selected(self, answer: Any) -> list[dict[str, Any]]:
        """The pieces that went into the answer, as the manifest wrote them down."""
        manifest = getattr(answer, "manifest", None)
        selected = getattr(manifest, "selected", None)
        return list(selected or [])

    def _marks_of(self, citations: list[tuple[str, bool]]) -> tuple[str, list[str]]:
        """The marks of the names of a turn: the words once, and the names.

        A turn names many pieces and says about them the same thing: the
        words stand once, and the names follow them, so that the row does
        not take the room of the answer. A name that points at nothing is
        said apart: it is not a piece of the library.
        """
        names: list[str] = []
        good: list[str] = []
        bad: list[str] = []
        for name, valid in citations:
            if valid:
                good.append(name)
                names.append(name)
            else:
                bad.append(name)
        marks = []
        if good:
            marks.append(page.chip(page.escape(words.text("citation_ok", self.language))))
            marks.append(page.chip(", ".join(page.piece_link(name, f"[{name}]") for name in good), "id"))
        if bad:
            marks.append(page.chip(page.escape(words.text("citation_bad", self.language))))
            marks.append(page.chip(", ".join(page.escape(f"[{name}]") for name in bad), "bad"))
        return "".join(marks), names

    def _documents(self, selected: list[dict[str, Any]]) -> str:
        """The documents a turn needed, one line each, with the pieces of them.

        A turn needed several pieces of the same document: they are one
        line — the name of the document, a colon, and the names of the
        pieces. Where a piece is in the document, and what it scored, is in
        the title of its name, so that the line stays one line long.
        """
        documents: list[tuple[str, list[tuple[str, str]]]] = []
        for entry in selected:
            source = str(entry.get("source") or "")
            name = str(entry.get("id") or "")
            if not source or not name:
                continue
            for one, pieces in documents:
                if one == source:
                    pieces.append((name, self._title_of(entry)))
                    break
            else:
                documents.append((source, [(name, self._title_of(entry))]))
        return page.documents_of(
            documents,
            words.text("the_documents_of_the_turn", self.language),
            words.text("the_scores_are_not_probabilities", self.language),
        )

    def _title_of(self, entry: dict[str, Any]) -> str:
        """What a piece is, in the title of its name.

        The title of a name says where in the document the piece is, what it
        scored, and whether it spoke for itself. The line of the document
        stays short, and the reader who wants the detail hovers over it.
        """
        said = [str(entry.get("title") or "")]
        for label, value in self._scores(entry.get("score_fused"), entry.get("score_rerank"), entry.get("tokens")):
            said.append(f"{label} {value}")
        if entry.get("flagged"):
            said.append(words.text("the_piece_spoke_for_itself", self.language))
        return " · ".join(one for one in said if one)

    def _scores(self, fused: Any, rerank: Any, tokens: Any) -> list[tuple[str, str]]:
        """The scores of a piece, with the words of them.

        The relevance is the score of the reranker: the model that reads the
        piece says how related it is. The confidence is the share of the
        ceiling that the two roads hold: one when both put the piece first,
        a half when only one of them answered.

        A score that is not there is left out: an empty field is not a value,
        and a zero would say the piece scored nothing when nobody asked.
        """
        said = []
        number = _number(rerank)
        if number is not None:
            said.append((words.text("the_relevance", self.language), f"{number:.3f}"))
        number = _number(fused)
        if number is not None:
            share = number / self._ceiling() if self._ceiling() else 0.0
            said.append((words.text("the_confidence", self.language), f"{min(1.0, share):.3f}"))
        if tokens:
            said.append((words.text("tokens", self.language), str(int(tokens))))
        return said

    def _ceiling(self) -> float:
        """The score a piece would get if it were the first of every road.

        It is the scale of the fused score, and the page needs it to say how
        sure the two roads are. The weights are the ones of the settings, for
        the page searches the way the command line searches.
        """
        weights = config.numbers().get("weights")
        return fusion.ceiling(2, weights if isinstance(weights, list) else None)

    def _tuning(self) -> dict[str, Any]:
        """The numbers of the search, as the user pinned them.

        The page is another face of the agent: the knobs of the settings file
        are the knobs of the page too.
        """
        pinned = config.numbers()
        weights = pinned.get("weights")
        return {
            "top_k": int(pinned.get("top_k") or TOP_K),
            "top_n": int(pinned.get("top_n") or TOP_N),
            "weights": weights if isinstance(weights, list) else None,
            "lambda_": float(pinned.get("mmr_lambda") or fusion.LAMBDA),
        }

    # -- the history -----------------------------------------------------------

    def _turn_of(self, one: Run, anchor: str = "") -> str:
        """A turn of the history, read again: the question, the answer, the pieces.

        The anchor is the name of the newest turn of the talk: the page has
        no script, and the anchor is what brings the reader to the answer
        that was just given.
        """
        marks = []
        if not one.citations:
            marks.append(page.chip(page.escape(words.text("no_pieces", self.language))))
        """The names of the turn are many and the words about them are one."""
        said, names = self._marks_of(
            [(str(citation.get("id") or ""), bool(citation.get("valid"))) for citation in one.citations]
        )
        marks.append(said)
        marks.append(page.chip(page.escape(f"{words.text('route', self.language)}: {one.route}")))
        selected = list(one.manifest.get("selected") or []) if isinstance(one.manifest, dict) else []
        return page.turn(
            one.question,
            one.answer,
            "".join(marks),
            self._documents(selected),
            names,
            anchor=anchor,
        )

    def _history(self, series: list[Series], chosen: str) -> str:
        """The conversations of the collection, the newest first.

        A line of the history is a conversation and not an answer: the
        questions of one sitting are gathered, and the line is named by the
        first of them — the name the reader knows the conversation by.
        """
        if not series:
            return f'<li class="empty">{_escape(words.text("the_history_is_empty", self.language))}</li>'
        return "".join(
            page.history_item(one.trace, one.name, self._when_of(one), self._meta_of(one), one.trace == chosen)
            for one in series
        )

    def _when_of(self, one: Series) -> str:
        """The time of a conversation: when its last question was asked."""
        return datetime.fromtimestamp(one.updated_at).strftime("%H:%M")

    def _meta_of(self, one: Series) -> str:
        """What a conversation of the history was, in one line.

        The line is not in the list: it is in the title of the item, where
        the reader looks for the facts of one conversation. The list shows
        the questions, and the questions are what the reader looks for.
        """
        said = [
            f"{one.count} "
            + words.text(
                "the_turns_of_the_conversation" if one.count != 1 else "the_turn_of_the_conversation",
                self.language,
            )
        ]
        if one.routes:
            said.append(", ".join(one.routes))
        said.append(f"{one.latency_ms} ms")
        said.append(f"{one.tokens} {words.text('tokens', self.language)}")
        said.append(f"{one.cost or 0.0:.6f}" if one.priced else words.text("the_cost_is_unknown", self.language))
        if one.session:
            said.append(words.text("the_conversation_is_named", self.language).format(name=one.session))
        else:
            said.append(words.text("the_questions_of_a_sitting", self.language))
        began = datetime.fromtimestamp(one.started_at).strftime("%Y-%m-%d %H:%M")
        said.append(began)
        return " · ".join(said)

    def _cost(self, priced: bool, cost: float | None, tokens: int, latency_ms: int) -> str:
        """What an answer cost, said the way it is."""
        money = (
            f"{words.text('cost', self.language)}: {cost or 0.0:.6f}"
            if priced
            else words.text("cost_unknown", self.language)
        )
        return (
            f"{money}   {words.text('tokens', self.language)}: {tokens}"
            f"   {words.text('latency', self.language)}: {latency_ms} ms"
        )

    def _money(self, usage: Any) -> str:
        """What a call of a model cost, said the way it is.

        A model that has no price has an unknown cost: the page says unknown
        and not a zero.
        """
        money = (
            f"{words.text('cost', self.language)}: {float(usage.cost or 0.0):.6f}"
            if usage.priced
            else words.text("cost_unknown", self.language)
        )
        return f"{money}   {words.text('tokens', self.language)}: {int(usage.tokens)}"

    # -- the page of the documents ----------------------------------------------

    def _words_of_the_documents_page(self) -> dict[str, str]:
        """The words of the page of the documents, in the language of the page."""
        language = self.language
        said = [
            "bring_a_document",
            "the_document",
            "parse",
            "the_original",
            "the_original_waits",
            "the_parsed",
            "the_parsed_waits",
            "the_uploads",
            "the_page_before",
            "the_next_page",
            "the_page_of_the_list",
            "in_the_index",
            "not_in_the_index",
            "back_to_the_talk",
            "tokens",
            "write_into_the_index",
            "the_ingest_costs",
            "the_document_goes_into_the_index",
            "about_the_read",
            "about_the_index",
            "about_the_deletion",
            "about_the_document",
            "the_document_is_being_deleted",
            "close",
            "delete",
            "delete_it",
            "keep_it",
            "delete_this_document",
            "the_file_goes_and_its_pieces_leave",
            "the_link_goes_and_its_pieces_leave",
            "the_document_is_gone",
            "the_link_is_gone",
            "the_other_language",
        ]
        return {name: words.text(name, language) for name in said}

    def _documents_page(self, notice: str = "", shown: str = "", about: str = "", acts: str = "") -> str:
        """The page of the documents: what the user brought, and what it became.

        The document that is shown is shown twice: the words of it, and the
        pieces it was cut into. The two are the same document, and the page
        says so.

        A document that is being read is not waited for: the page says where
        the read is, and it asks again by itself until the document is read.

        The box of the messages is three rows: the kind of the message, the
        words of it, and the ways of it. The kind is said here, because the
        server is the one that knows what the message is about.
        """
        said = self._words_of_the_documents_page()
        original, parsed, trouble, progress, watch = ("", "", "", "", "")
        quiet = self._quiet()
        if not notice and not quiet:
            notice = self._notice_of_a_deletion()
            if notice:
                about = about or words.text("about_the_deletion", self.language)
        name = shown
        if shown:
            shown = self._where(shown)
            wanted = self._wanted_piece()
            parse = self._parse_of(shown)
            if parse is None:
                """The document has not been read here yet: it is read now."""
                parse = self._start_a_parse(shown, wanted)
            elif self.parses is not None:
                """The piece the reader came for is marked among the pieces."""
                self.parses.want(shown, wanted)
            if parse is not None:
                parse.wait(parsing.WAIT)
                """The page waits a moment for the read, and goes on without it
                when the document is a long one."""
                about = about or words.text("about_the_read", self.language)
            if parse is not None and parse.state == "running":
                progress = page.progress_line(parse.progress) if parse.progress else ""
                watch = f"/documents/progress?document={quote(self._name_of(shown), safe='')}"
                """The page watches the read over a stream: the read says where
                it is, and the stream says it to the page."""
                trouble = page.note(
                    _escape(words.text("the_document_is_being_parsed", self.language)),
                    "good",
                )
            elif parse is not None:
                original, parsed, trouble = parse.original, parse.parsed, parse.trouble
        if quiet:
            """The reader closed the box of the messages: the page comes without them."""
            trouble = ""
            notice = ""
            acts = ""
        view = page.Documents(
            token=self.token,
            language=self.language,
            collection=self._collection_chip(),
            notice=trouble or notice,
            about=about,
            acts=acts,
            close=self._quiet_url(name),
            form=page.upload_form(self.token, said, loader.accept(), self._address_of_the_page()),
            original=original,
            parsed=parsed,
            uploads=page.files(self._uploads(), said["the_uploads"], self._pages_of_the_documents()),
            watch=watch,
            document=name,
            header=DOCUMENT_HEADER,
            progress=progress,
            placeholders=said,
        )
        return page.render_documents(view)

    def _stream_the_progress(self, name: str) -> None:
        """The progress of a read, pushed to the page as the read moves on.

        The stream is `text/event-stream`: the page reads it with a script,
        and the script writes the newest line into the box of the progress.
        When the read is over the stream says "done", and the page asks for
        itself once more — once, and not every two seconds.

        A document that is not being read has nothing to say: the stream says
        that it is over at once. The browser opens the stream again by itself
        when it ends, so the stream must be able to say "done" many times.
        """
        source = self._where(name) if name else ""
        parse = self._parse_of(source) if source else None
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        """The stream ends when the read is over: the browser reads it until then."""
        if parse is None:
            self._say_event("done")
            return
        said = ""
        waited = 0.0
        try:
            while waited < STREAM_LIMIT:
                if parse.progress and parse.progress != said:
                    said = parse.progress
                    self._say_event(said)
                if parse.state != "running":
                    break
                time.sleep(STREAM_WAIT)
                waited += STREAM_WAIT
        except OSError:
            """The reader has gone: the stream is closed, and that is all."""
            return
        self._say_event("done")

    def _say_event(self, text: str) -> None:
        """One piece of the stream: the data, and the blank line that ends it.

        A piece of data is one line: the progress of a read is one line, and
        a line that is broken would end the piece early and confuse the
        browser that reads it.
        """
        line = str(text).replace("\r", " ").replace("\n", " ")
        self.wfile.write(f"data: {line}\n\n".encode())
        self.wfile.flush()

    def _parse_of(self, source: str) -> parsing.Parse | None:
        """The parse of the document, if the page has read it.

        The words of a parse are the words of the file as it was read: a
        file that has changed since is not the file that was read, and the
        document is read again.
        """
        parses = self.parses
        if parses is None:
            return None
        found = parses.get(source)
        if found is None:
            return None
        if found.state == "running" or found.is_fresh(source):
            return found
        return None

    def _start_a_parse(self, source: str, wanted: str = "") -> parsing.Parse | None:
        """The document is read in the background, and the page is not kept waiting.

        The read of a book of pictures takes a minute, and the page of the
        user must not stand still for a minute. So the read runs in a thread
        of its own, and the page is told where the read is.
        """
        parses = self.parses
        if parses is None:
            return None
        parse, begun = parses.start(source, wanted)
        if not begun:
            """The document is being read already: it is not read twice."""
            return parse
        thread = threading.Thread(target=self._read_in_the_background, args=(source,), daemon=True)
        thread.start()
        return parse

    def _read_in_the_background(self, source: str) -> None:
        """The document is read, and the words of it are kept for the page.

        The thread of the read holds the handler of the request that began
        it: it reads nothing of the connection and writes nothing to it. The
        words of the read go to the table of the parses, and the page comes
        for them.
        """
        parses = self.parses
        said = self._words_of_the_documents_page()
        try:
            original, parsed, trouble = self._parse(source, said, say=self._say_to_the_parse(source))
        except Exception as error:  # noqa: BLE001 - the page must not fall over
            """A reader that breaks is a document that was not read: the page
            says what happened, and the page is still a page."""
            original, parsed = "", ""
            trouble = page.note(
                _escape(
                    words.text("cannot_read", self.language).format(
                        what=str(error) or type(error).__name__,
                    )
                ),
                "bad",
            )
        if parses is not None:
            parses.finish(source, original, parsed, trouble)

    def _say_to_the_parse(self, source: str) -> Said:
        """The progress of the read goes to the table of the parses."""
        parses = self.parses

        def say(text: str, done: int = 0, total: int = 0) -> None:
            """The read says where it is."""
            if parses is not None:
                parses.say(source, text)

        return say

    def _name_of(self, source: str) -> str:
        """The name the page carries of the document: its name, or its path.

        A document of the home of the agent is named by its name; a document
        of elsewhere is named by where it is, because that is what the page
        can find it by.
        """
        path = Path(source)
        try:
            if path.parent == upload.uploads_dir():
                return path.name
        except OSError:
            pass
        return source

    def _stream_the_ingest(self, source: str) -> None:
        """The document goes into the index, and the page is written while it goes.

        The reading of a book of pictures takes a minute, and the model is
        asked for the pieces after that: the page says where it is, and the
        notice at the end says what it cost.
        """
        said = self._words_of_the_documents_page()
        view = page.Documents(
            token=self.token,
            language=self.language,
            collection=self._collection_chip(),
            notice="",
            about=words.text("about_the_index", self.language),
            form=page.upload_form(self.token, said, loader.accept(), self._address_of_the_page()),
            uploads=page.files(self._uploads(), said["the_uploads"], self._pages_of_the_documents()),
            close=self._quiet_url(self._name_of(source)),
            placeholders=said,
        )
        self._send_the_head_of_a_page()
        self._say(page.documents_head(view))
        view.notice = self._ingest(source, say=self._progress)
        self._say(page.documents_tail(view))

    def _progress(self, text: str, done: int = 0, total: int = 0) -> None:
        """A line of the progress of the parse, said to the one who waits.

        The numbers of the work are in the line as well: the page draws a bar
        of them while a document is written into the index.
        """
        self._say(page.progress_line(text, done, total))

    def _where(self, shown: str) -> str:
        """Where the document that is shown is: a path, or a name in the home.

        The name is what the page carries in its links; the path is where the
        document really is. The name is looked for as it is on the disk first,
        and then as the safe name it would be given: a document that was
        brought before the agent learned to keep the names of the user is
        still there, under the name it was given.
        """
        if Path(shown).is_file():
            return shown
        home = upload.uploads_dir()
        exact = home / Path(shown).name
        if exact.is_file():
            return str(exact)
        candidate = home / upload.clean_name(shown)
        return str(candidate) if candidate.is_file() else shown

    def _bring(self, parts: dict[str, tuple[str, bytes]]) -> tuple[str, str]:
        """The document the user brought: a file.

        The file is written into the home of the agent under its own name,
        so that the original can be shown again and the index can read it
        later.
        """
        given = parts.get("file")
        if given is None or not given[1]:
            return "", page.note(_escape(words.text("nothing_to_read", self.language)), "bad")
        path = upload.save(given[0] or upload.DEFAULT_NAME, given[1])
        return str(path), ""

    def _parse(
        self,
        source: str,
        said: dict[str, str],
        say: Said | None = None,
        wanted: str = "",
    ) -> tuple[str, str, str]:
        """The document is read and cut into its pieces.

        No model is asked: a parse is a cut and a count of tokens, and it is
        free. The words of the document and the pieces it was cut into are
        returned, and a sentence when the document could not be read.

        The say is where the reader is: the page says it while the document
        is read, and while it is cut.

        The wanted is the piece the reader came for: it is marked among the
        pieces, so that the eye finds it without a search. The piece is
        asked of the table of the parses when the document is cut: the
        reader may have come from a citation after the read had begun.
        """
        language = self.language
        path = Path(source)
        if not path.is_file():
            return (
                "",
                "",
                page.note(
                    _escape(words.text("the_file_is_not_there", language).format(name=source)),
                    "bad",
                ),
            )
        try:
            read = loader.read(path, None, "", _pages_of(say, language))
        except loader.LoaderError as error:
            return (
                "",
                "",
                page.note(
                    _escape(words.text("cannot_read", language).format(what=str(error))),
                    "bad",
                ),
            )
        except Exception as error:  # noqa: BLE001 - the page must not fall over
            """A reader that breaks is a document that was not read: the page
            says what happened, and the page is still a page."""
            return (
                "",
                "",
                page.note(
                    _escape(
                        words.text("cannot_read", language).format(
                            what=str(error) or type(error).__name__,
                        )
                    ),
                    "bad",
                ),
            )
        text = read.text
        kept_words = getattr(self.server, "kept", None)
        if kept_words is not None:
            kept_words.put(path, read)
        """The words of the parse are kept: the user may write the document
        into the index, and the document is not read again for that."""
        if say is not None:
            say(words.text("the_document_is_being_cut", language), 0, 0)
        wanted = wanted or self._wanted_piece_of(source)
        items = []
        for piece in chunk_document(text, str(path)):
            for child in piece.children:
                name = identifier(str(path), child.ordinal, self.collection)
                items.append(
                    page.cut(
                        name,
                        child.title,
                        child.token_count,
                        child.text,
                        said["tokens"],
                        on=name == wanted,
                    )
                )
        if say is not None:
            say(words.text("the_document_is_read", language).format(count=len(items)), 0, 0)
        action = page.ingest_form(self.token, str(path), said["write_into_the_index"], self._address_of_the_page())
        return (
            page.original(text, said["the_original"]),
            page.parsed("".join(items), said["the_parsed"], said["the_ingest_costs"], action),
            _notices_of(read, language),
        )

    def _wanted_piece_of(self, source: str) -> str:
        """The piece the reader came for, if the page knows of one."""
        parses = self.parses
        if parses is None:
            return ""
        parse = parses.get(source)
        return parse.wanted if parse is not None else ""

    def _documents_of(
        self,
        path: Path,
        say: Said | None,
        language: str,
    ) -> Documents:
        """The document for the index: the words of the parse, or a new reading.

        The document was read to show the user its words, and the words are
        kept: the document is not read a second time for the index. A file
        that has changed since the parse is read again — its words are not
        the words that were read.

        The reading is the same in both places: no model is asked, and the
        words of a scan are the words the OCR program read.
        """
        kept_words = getattr(self.server, "kept", None)
        read = kept_words.get(path) if kept_words is not None else None
        if read is None:
            return read_documents([path], None, progress=_reading(say, language))
        if say is not None:
            say(words.text("the_words_of_the_parse_are_used", language), 0, 0)
        stat = path.stat()
        found = Documents()
        found.items.append(
            (
                str(path),
                read.text,
                float(stat.st_mtime),
                int(stat.st_size),
                list(read.notices),
                read.usage,
            )
        )
        found.usage = read.usage
        for notice in read.notices:
            found.notices.append((str(path), notice))
        return found

    def _ingest(self, source: str, say: Said | None = None) -> str:
        """The document goes into the index: the embedding model is asked.

        The reading of the document is said while it goes, and so is the
        asking of the model: a book of pictures takes a minute to read, and
        the pieces of it are asked of the model one batch after another.

        The mirror of the collection gets the document too: the two are
        written together, so the collections do not drift apart. The
        document is read once and cut once; each collection embeds it in
        its own space.

        The money of it is said the way it is: a model that has no price has
        an unknown cost, and the page says unknown and not a zero.
        """
        language = self.language
        path = Path(source)
        if not path.is_file():
            return page.note(
                _escape(words.text("the_file_is_not_there", language).format(name=source)),
                "bad",
            )
        try:
            documents = self._documents_of(path, say, language)
            if documents.failures:
                """The document could not be read: the page says why."""
                return page.note(
                    _escape(words.text("cannot_read", language).format(what=documents.failures[0][1])),
                    "bad",
                )
            lines: list[str] = []
            money = Usage()
            for name in self._written_with(self.collection):
                with closing(Store(self.db or config.index_path(), name)) as store:
                    models = models_of(self.db, name)
                    indexer = Indexer(
                        store,
                        models.embedder(),
                        models.spec("embedding").model,
                        CHUNKER,
                        progress=_asked(say, language),
                    )
                    pieces = indexer.add_documents(documents)
                    money = money + indexer.usage
                    lines.append(words.text("indexed", language).format(pieces=pieces, documents=1))
                    lines.append(
                        words.text("embedded", language).format(
                            embedded=indexer.embedded, reused=indexer.reused, skipped=indexer.skipped
                        )
                    )
                    lines.append(f"{words.text('collection', language)}: {name}")
        except MissingModelError:
            return page.note(_escape(words.text("no_model", language).format(role="embedding")), "bad")
        except StoreMismatchError as error:
            return page.note(_escape(str(error)), "bad")
        except Exception as error:  # noqa: BLE001 - the page must not fall over
            """The page has already begun, so it has to end: the notice says
            what happened, and the page is still a page."""
            return page.note(
                _escape(words.text("cannot_read", language).format(what=str(error) or type(error).__name__)),
                "bad",
            )
        lines.append(self._money(money))
        return page.note("<br>".join(_escape(line) for line in lines), "good")

    def _written_with(self, name: str) -> list[str]:
        """The collections a document is written into: the one, and its mirror.

        A mirror is another collection that gets the same documents. The
        mirror of a collection that is its own mirror is not written twice.
        """
        mirror = mirror_of(self.db, name)
        return [name] if not mirror or mirror == name else [name, mirror]

    def _the_files_of_the_user(self) -> list[Path]:
        """The files the user brought, the newest first.

        The order is the order of the bringing: the file that came last is
        the first one of the list.

        A name of the home is looked at without following it: a link that
        points at nothing is a name all the same, and the reader has to be
        able to take it away. One name that cannot be read does not empty
        the list of the others.
        """
        try:
            found = list(upload.uploads_dir().iterdir())
        except OSError:
            return []
        files = []
        for item in found:
            try:
                if item.is_file() or (item.is_symlink() and not item.exists()):
                    """A file, or a link that points at nothing: both are names."""
                    files.append(item)
            except OSError:
                continue
        files.sort(key=_the_moment_of_a_name, reverse=True)
        return files

    def _uploads(self) -> str:
        """The documents the user brought, the newest first, and the state of each.

        The list is paged: ten documents at a time, and the page that is
        asked for is the page that is shown.

        The mark of a document says whether it is in the index of this
        collection: a document that was written into it is ticked, and one
        that was not is a dash.

        Every document has a way out of the list: a link that asks first,
        and the file and the pieces of it go when the reader says yes.
        """
        rows = []
        files = self._the_files_of_the_user()
        page_number = min(self._wanted_page(), self._pages_of_the_list())
        start = (page_number - 1) * PER_PAGE
        files = files[start : start + PER_PAGE]
        indexed = self._in_the_index(files)
        said = self._words_of_the_documents_page()
        for item in files:
            name = _escape(item.name)
            quoted = _escape(quote(item.name, safe=""))
            rows.append(
                f'<li><a href="/documents?document={quoted}" data-name="{name}">{name}</a>'
                f"{page.mark(str(item) in indexed, said)}"
                f'<a class="kill" href="/documents/delete?document={quoted}" data-name="{name}"'
                f' title="{_escape(said["delete"])}">❌</a></li>'
            )
        if not rows:
            return f'<li class="empty">{_escape(words.text("nothing_uploaded", self.language))}</li>'
        return "".join(rows)

    def _pages_of_the_list(self) -> int:
        """How many pages the list of the documents has."""
        files = self._the_files_of_the_user()
        return max(1, -(-len(files) // PER_PAGE))

    def _pages_of_the_documents(self) -> str:
        """The pages of the list of the documents: the way to the others.

        The document the reader is looking at stays with them: the address
        of a page keeps it.
        """
        total = self._pages_of_the_list()
        current = min(self._wanted_page(), total)
        links = {number: self._address_of_a_page(number) for number in range(1, total + 1)}
        return page.pages_of_the_list(current, total, links, self._words_of_the_documents_page())

    def _address_of_a_page(self, number: int) -> str:
        """The address of a page of the list of the documents."""
        parts = []
        document = self._wanted_document()
        if document:
            parts.append(f"document={quote(document, safe='')}")
        parts.append(f"page={number}")
        return "/documents?" + "&".join(parts)

    def _wanted_page(self) -> int:
        """The page of the list the reader asked for."""
        query = parse_qs(urlsplit(self.path).query)
        try:
            number = int(str(query.get("page", ["1"])[0]))
        except ValueError:
            return 1
        return number if number > 0 else 1

    def _upload_of(self, name: str) -> Path | None:
        """The name of the uploads with this name, if the user brought it.

        The list is the boundary: a file that is not in it is not ours to
        delete, and a name that came from anywhere else finds nothing.

        A link is a name of the list as well: the reader may link a file of
        his own machine into the home of the agent, and the name of it is
        found by its name, whole or broken.
        """
        try:
            home = upload.uploads_dir()
        except OSError:
            return None
        try:
            for item in home.iterdir():
                if item.name == name and (item.is_file() or item.is_symlink()):
                    return item
        except OSError:
            return None
        return None

    def _delete_card(self, name: str) -> tuple[str, str]:
        """The card that asks whether a document is deleted.

        Two parts: the question, and the two ways out of it. They stand in
        two rows of the box of the messages — the question in the row of the
        words, and the ways on the right of the row of the actions.

        Nothing is deleted by the asking: the card is the page of the
        reader, and the button on it is the way out of the list.

        A link is asked about in its own words: the link goes, and the file
        it points at is not the one that goes.
        """
        said = self._words_of_the_documents_page()
        path = self._upload_of(name)
        link = path is not None and upload.is_link(path)
        return page.delete_form(
            self.token,
            name,
            said,
            self._quiet_url(name),
            self._address_of_the_page(),
            link=link,
        )

    def _delete_the_document(self, name: str) -> None:
        """The document the user brought is deleted, and its pieces go with it.

        The file goes from the disk, and the pieces of it go from the index
        of this collection and of its mirror: what the page showed is gone
        from both, and the two collections do not drift apart.

        A link is a name, and only the name goes: the file it points at is
        the one of the reader, and it stays where it is.
        """
        path = self._upload_of(name)
        if path is None:
            """There is no such document of the user: the page says so."""
            self._send(
                self._documents_page(
                    notice=page.note(
                        _escape(words.text("the_file_is_not_there", self.language).format(name=name)),
                        "bad",
                    ),
                    about=words.text("about_the_deletion", self.language),
                )
            )
            return
        link = upload.is_link(path)
        for collection in self._written_with(self.collection):
            with closing(Store(self.db or config.index_path(), collection)) as store:
                store.delete(str(path))
        try:
            path.unlink()
        except OSError as error:  # noqa: BLE001 - the page must not fall over
            """The file is not gone: the page says what happened."""
            self._send(
                self._documents_page(
                    notice=page.note(
                        _escape(words.text("cannot_read", self.language).format(what=str(error))),
                        "bad",
                    ),
                    about=words.text("about_the_deletion", self.language),
                )
            )
            return
        self._send(
            self._documents_page(
                notice=self._the_notice_of_a_deletion(name, link),
                about=words.text("about_the_deletion", self.language),
            )
        )

    def _notice_of_a_deletion(self) -> str:
        """The notice of a document that was deleted: the page says what went."""
        query = parse_qs(urlsplit(self.path).query)
        name = str(query.get("deleted", [""])[0]).strip()
        return self._the_notice_of_a_deletion(name)

    def _the_notice_of_a_deletion(self, name: str, link: bool = False) -> str:
        """The notice of a document that is gone: the file and its pieces are away.

        A link is a name that points at another file: the name and its pieces
        go away, and the file it pointed at is the one of the reader and
        stays where it is.
        """
        if not name:
            return ""
        key = "the_link_is_gone" if link else "the_document_is_gone"
        return page.note(
            _escape(words.text(key, self.language).format(name=name)),
            "good",
        )

    def _in_the_index(self, files: list[Path]) -> set[str]:
        """The documents of these files that are in the index of this collection.

        The index knows a document by where it came from, and the place of a
        document the user brought is the path of the file: the file that was
        written into the index is the one the mark ticks.
        """
        if not files:
            return set()
        try:
            with closing(Store(self.db or config.index_path(), self.collection)) as store:
                return {str(item) for item in files if store.document(str(item)) is not None}
        except Exception:  # noqa: BLE001 - an index that cannot be opened is an empty page
            return set()

    # -- the piece behind a citation -------------------------------------------

    def _words_of_the_piece_page(self) -> dict[str, str]:
        """The words of the page of a piece, in the language of the page."""
        language = self.language
        said = [
            "the_piece_of_the_citation",
            "the_piece_before",
            "the_piece_after",
            "the_context_of_the_piece",
            "the_pieces_of_this_document",
            "the_original_file",
            "the_document_page",
            "the_piece_is_not_there",
            "the_file_is_gone",
            "back_to_the_talk",
            "tokens",
        ]
        return {name: words.text(name, language) for name in said}

    def _show_piece(self, name: str) -> None:
        """The piece behind a citation: its words, and what is around it.

        The reader doubts the answer and comes here. The piece is in the
        index, so its words are here even when the file is gone: the file is
        a way to see the document, and the piece is the truth of the claim.
        """
        said = self._words_of_the_piece_page()
        try:
            with closing(Store(self.db or config.index_path(), self.collection)) as store:
                row = store.piece_of_identifier(name)
                if row is None:
                    """A name that names nothing is a name the model made up."""
                    self._not_found(page.missing_piece(name, said, self.language))
                    return
                source = str(row.source)
                pieces = store.pieces_of(source)
                parent = store.parent_text(int(row.id))
        except Exception:  # noqa: BLE001 - an index that cannot be opened has no pieces
            self._not_found(page.missing_piece(name, said, self.language))
            return
        before, after = "", ""
        at = next((i for i, one in enumerate(pieces) if int(one["ordinal"]) == int(row.ordinal)), -1)
        if at > 0:
            before = str(pieces[at - 1]["text"])
        if 0 <= at < len(pieces) - 1:
            after = str(pieces[at + 1]["text"])
        items = "".join(
            page.cut(
                str(one["id"]),
                str(one["title"]),
                0,
                str(one["text"]),
                said["tokens"],
                on=str(one["id"]) == name,
            )
            for one in pieces
        )
        view = page.PieceView(
            name=name,
            source=source,
            title=str(row.title),
            text=str(row.text),
            before=before,
            after=after,
            parent=parent,
            pieces=items,
            original=f"/source?doc={quote(source, safe='')}&token={quote(self.token, safe='')}",
            collection=self._collection_chip(),
            language=self.language,
            placeholders=said,
        )
        self._send(page.render_piece(view))

    def _send_the_source(self) -> None:
        """The file of a document of the index, as the browser may show it.

        Only a file that is in the index is served, and the token of the page
        is asked for: the bytes of a file of the user are not a thing that
        another page may fetch from this machine.
        """
        query = parse_qs(urlsplit(self.path).query)
        source = str(query.get("doc", [""])[0]).strip()
        given = str(query.get("token", [""])[0])
        if not secrets.compare_digest(given, self.token):
            self._refuse()
            return
        said = self._words_of_the_piece_page()
        if not source:
            self._not_found(page.missing_piece("", said, self.language))
            return
        try:
            with closing(Store(self.db or config.index_path(), self.collection)) as store:
                known = store.document(source)
        except Exception:  # noqa: BLE001 - an index that cannot be opened knows nothing
            known = None
        if known is None:
            """A file that is not in the index is not a document of this house."""
            self._refuse()
            return
        path = Path(source)
        try:
            if not path.is_file():
                """The file is gone: the piece is still there, and the page says where."""
                self._not_found(page.missing_file(source, said, self.language))
                return
            size = path.stat().st_size
            kind = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        except OSError:
            self._not_found(page.missing_file(source, said, self.language))
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Content-Disposition", _disposition(path.name, kind))
        self.end_headers()
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile)

    # -- the page --------------------------------------------------------------

    def _render(
        self,
        question: str = "",
        turn: str = "",
        cost: str = "",
        notice: str = "",
        before: str = "",
        run: str = "",
    ) -> str:
        """The page: the rail of the state on the left, the talk on the right."""
        return page.render(self._view(question=question, turn=turn, cost=cost, notice=notice, before=before, run=run))

    def _view(
        self,
        question: str = "",
        turn: str = "",
        cost: str = "",
        notice: str = "",
        before: str = "",
        run: str = "",
        store: Store | None = None,
    ) -> page.View:
        """What the page shows: the rail of the state, and the talk.

        The page may be built while the index is open — the answer of a
        question is written into the page that is already there.
        """
        language = self.language
        answer = ""
        conversation = ""
        state = ""
        series = self._wanted_series()
        opened = store if store is not None else Store(self.db or config.index_path(), self.collection)
        try:
            with closing(opened) if store is None else nullcontext(opened) as held:
                collections = held.collections()
                history = held.series(HISTORY)
                chosen = held.run_of(run) if run else None
                talk = memory.from_json(held.talk(self.session()))
                before = before or (talk.turns[-1].question if talk.turns else "")
                """The question before is the last turn of the talk: the page asks after itself."""
                if series:
                    """A conversation of the history is shown again, in the talk of the page."""
                    conversation, answer, last, bill = self._series_of(series, held)
                    before = last or before
                    cost = bill
                elif chosen is not None:
                    """The turn of the history is shown again, in the talk of the page."""
                    answer = self._turn_of(chosen)
                    cost = self._cost(chosen.priced, chosen.cost, chosen.tokens, chosen.latency_ms)
                elif run:
                    """The name of the turn is not in the history: the page says so."""
                    answer = self._empty(words.text("no_such_turn", language))
                else:
                    conversation, answer = self._conversation(talk, turn, question, held, keep_newest=store is None)
                    cost = cost or self._cost_of(talk, held)
                state = self._state(talk)
        except Exception:  # noqa: BLE001 - an index that cannot be opened is an empty page
            """The page is still a page: it says that there is nothing in it."""
            collections, history, chosen = [], [], None
        catalogue = self._catalogue()
        return page.View(
            token=self.token,
            question=question,
            before=before,
            language=language,
            collection=self._collection_chip(),
            session=self._session_chip(),
            answer=answer,
            conversation=conversation,
            cost=cost,
            roles=self._roles(catalogue, collections),
            models_note=self._models_note(),
            notice=notice,
            history=self._history(history, series),
            state=state,
            placeholders={
                "question": words.text("question", language),
                "ask": words.text("ask", language),
                "save": words.text("save", language),
                "the_models_of_the_page": words.text("the_models_of_the_page", language),
                "the_history": words.text("the_history", language),
                "the_new_conversation": words.text("the_new_conversation", language),
                "the_documents_page": words.text("the_documents_page", language),
                "the_other_language": words.text("the_other_language", language),
            },
        )

    def _conversation(
        self,
        talk: memory.Memory,
        turn: str,
        question: str,
        store: Store,
        keep_newest: bool = True,
    ) -> tuple[str, str]:
        """The talk of the session: the older turns, and the newest one.

        The talk reads downwards: the oldest turn at the top, the newest turn
        at the bottom, right against the question box. The reader asked, and
        the answer is what they came for — so the newest turn is the one the
        page knows the most about: its marks and its pieces are shown with
        it, and the anchor of it is the name the page jumps to.

        The turn that was just given is the one the page knows the most about:
        its marks and its pieces are shown with it. When the page is opened
        again, the pieces of the last turn are read back from the account of
        the answers, and the turn knows the name of its run. A turn that was
        not given at all — the model did not answer — stands alone.

        The newest turn is left out when the answer is still being written:
        the answer that is coming is the newest turn of the talk, and the
        turns that came before it are the ones that scroll.
        """
        older = talk.turns[:-1] if keep_newest else talk.turns
        cards = [page.turn(one.question, one.answer, names=self._names_of(one, store)) for one in older]
        newest = ""
        if turn:
            newest = turn
        elif talk.turns and keep_newest:
            last = talk.turns[-1]
            newest = page.turn(last.question, last.answer, names=self._names_of(last, store), anchor="latest")
            if last.trace:
                one = store.run_of(last.trace)
                if one is not None:
                    newest = self._turn_of(one, anchor="latest")
        if not newest and not cards:
            return "", ""
        return "".join(cards), newest

    def _series_of(self, trace: str, store: Store) -> tuple[str, str, str, str]:
        """A conversation of the history, read again: the turns of it.

        The series is found by the name of its first answer — that is the
        name the history links it by — and its turns are read back from the
        account of the answers, in the order they were asked: the oldest
        first, the newest last. The last question of it is the question the
        page asks after itself: the reader who asks a new question goes on
        with the conversation they are reading.
        """
        for one in store.series(HISTORY):
            if one.trace != trace:
                continue
            cards = []
            for name in one.traces:
                run = store.run_of(name)
                if run is not None:
                    cards.append(self._turn_of(run))
            if not cards:
                break
            newest = store.run_of(one.traces[-1])
            last = newest.question if newest is not None else ""
            bill = (
                self._cost(newest.priced, newest.cost, newest.tokens, newest.latency_ms) if newest is not None else ""
            )
            if newest is not None:
                """The newest turn of a conversation is the one the page jumps to."""
                cards[-1] = self._turn_of(newest, anchor="latest")
            return "".join(cards[:-1]), cards[-1], last, bill
        return self._empty(words.text("no_such_turn", self.language)), "", "", ""

    def _names_of(self, one: memory.Turn, store: Store) -> list[str]:
        """The names of the pieces a turn of the talk points at.

        The turn knows the name of its run, and the run knows the names of
        the pieces the answer cited: the page reads them back and makes them
        links, so that the reader of an older turn may follow them too.
        """
        if not one.trace:
            return []
        try:
            run = store.run_of(one.trace)
        except Exception:  # noqa: BLE001 - a run that cannot be read names nothing
            return []
        if run is None:
            return []
        return [str(citation.get("id") or "") for citation in run.citations if citation.get("valid")]

    def _cost_of(self, talk: memory.Memory, store: Store) -> str:
        """What the newest answer of the talk cost, said the way it is.

        The cost belongs to the answer: it stands under it, and not in the
        history, where it would be one more fact of a line of facts.
        """
        if not talk.turns:
            return ""
        trace = talk.turns[-1].trace
        if not trace:
            return ""
        one = store.run_of(trace)
        if one is None:
            return ""
        return self._cost(one.priced, one.cost, one.tokens, one.latency_ms)

    def _state(self, talk: memory.Memory) -> str:
        """The state of the talk: what the agent remembers of the older turns.

        The state is data: one line per entry, and the kind of it is written
        out, so that the user sees what is remembered and not a summary.
        """
        if not talk.state:
            return ""
        lines = [f"{page.escape(entry.kind)}: {page.escape(entry.words)}" for entry in talk.state]
        return page.state(lines, page.escape(words.text("the_state_of_the_talk", self.language)))

    def _collection_chip(self) -> str:
        """The collection the page reads, shown in its head."""
        said = words.text("the_collection_of_the_page", self.language) + ": " + self.collection
        return page.chip(page.escape(said))

    def _session_chip(self) -> str:
        """The name of the talk, shown in its head.

        The name is there to be taken: the talk of the command line goes on
        with it (`rag-agent talk --session NAME`), and the page takes a name
        of the same shape with `?session=NAME`.
        """
        name = self.session()
        said = words.text("the_session_of_the_page", self.language).format(name=name)
        hint = words.text("the_session_of_the_page_hint", self.language).format(name=name)
        return f'<span class="chip" title="{page.escape(hint)}">{page.escape(said)}</span>'


class Server(ThreadingHTTPServer):
    """The server that serves the page: it holds the settings of the page.

    The settings belong to the server and not to the handler: two requests of
    two threads share one page, and the page has one token.
    """

    token: str = ""
    db: str = ""
    language: str = "en"
    public: bool = False
    """The page is for the world when the user binds it to the world."""
    collection: str = ""
    """The collection the page was started with. Empty means it follows the file."""
    slots: threading.BoundedSemaphore = threading.BoundedSemaphore(MAX_QUESTIONS)
    """How many questions the page answers at the same time."""
    kept: kept.Kept
    """The words of the documents that were read, kept for the writing into
    the index: two requests of two threads share them too."""
    parses: parsing.Parses
    """The parses of the documents that are being read, and the words of the
    ones that were read: two requests of two threads share them too."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """The server is started, and the words of the documents it read are
        kept by it: every server has its own."""
        super().__init__(*args, **kwargs)
        self.kept = kept.Kept()
        self.parses = parsing.Parses()


def _port_is_taken(host: str, port: int) -> bool:
    """Is the port already held by something on this machine?

    The question is asked by connecting, not by binding: on some systems a
    port that is held may be bound a second time (the socket is told to reuse
    the address), and the page would listen beside the other one instead of
    saying that the port is taken.
    """
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((host, port)) == 0


def _is_our_page(host: str, port: int) -> bool:
    """Is the thing that holds the port the page of this agent?

    A port that is taken is not always a failure: when the page of the agent is
    already there, the user asked for the page and the page is up. The question
    is answered by asking the port, not by guessing.
    """
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=1) as response:
            body = response.read(4096).decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return "<title>rag-agent</title>" in body


def _stop_on_terminate() -> Any:
    """A `kill` stops the page the way a Ctrl+C does.

    The page is served until the user stops it, and the user stops it in two
    ways: with the keyboard, or with a signal from the shell. Both end in the
    same sentence, and the socket is closed by the same hands.

    A handler can only be installed in the main thread: a page served from a
    thread of somebody else's is left with the keyboard alone.
    """
    if threading.current_thread() is not threading.main_thread():
        return None

    def _stop(_signum: int, _frame: object | None) -> None:
        raise KeyboardInterrupt

    return signal.signal(signal.SIGTERM, _stop)


def serve(
    host: str = "127.0.0.1",
    port: int = 8787,
    db: str = "",
    language: str = "en",
    collection: str = "",
) -> int:
    """The page is served until the user stops it."""
    if _port_is_taken(host, port):
        """The port is held by something: say so, in a sentence of the agent."""
        url = f"http://{host}:{port}"
        if _is_our_page(host, port):
            print(words.text("the_page_is_already_at", language).format(url=url))
            return 0
        print(words.text("port_taken", language).format(port=port))
        return 7
    try:
        server = Server((host, port), Handler)
    except OSError as error:
        """A port that is taken is said in a sentence, not in a stack of the library."""
        if error.errno != errno.EADDRINUSE:
            raise
        url = f"http://{host}:{port}"
        if _is_our_page(host, port):
            print(words.text("the_page_is_already_at", language).format(url=url))
            return 0
        print(words.text("port_taken", language).format(port=port))
        return 7
    server.token = secrets.token_urlsafe(16)
    server.db = db
    server.language = language
    server.public = host not in ("127.0.0.1", "localhost", "::1")
    """The page is for the world when the user binds it to the world."""

    server.collection = str(collection or "").strip()
    server.slots = threading.BoundedSemaphore(MAX_QUESTIONS)
    print(f"{words.text('the_page_is_at', language)} http://{host}:{port}")
    if server.public:
        """The page is for the world: the user is told, for the bill is his."""
        print(words.text("the_page_is_for_the_world", language).format(url=f"http://{host}:{port}"))
    previous: Any = _stop_on_terminate()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print(words.text("the_page_is_stopped", language))
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        server.server_close()
    return 0
