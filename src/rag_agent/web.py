"""The page of the agent: a question, an answer, and the pieces behind it.

The page is served by the standard library: the agent carries no web framework.
It listens on the machine of the user, it refuses a request that comes from
another site, and it never shows a key.

The settings of the page belong to the server that serves it, and the index is
opened for the length of a request and closed after it: a page that is asked a
thousand questions does not hold a thousand connections to the file.
"""

from __future__ import annotations

import errno
import html
import secrets
import signal
import threading
import urllib.error
import urllib.request
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from string import Template
from typing import Any
from urllib.parse import parse_qs

from rag_agent import config, words
from rag_agent.agent import RagAgent
from rag_agent.collection import embedding_model, entry_of_embedding, models_of
from rag_agent.models import MissingModelError, ModelFailure, ModelTimeout
from rag_agent.retrieve import Retriever
from rag_agent.store import DEFAULT_COLLECTION, Store

MAX_BODY = 1 << 20
"""How many bytes a request may bring. A question is not a file."""

MAX_QUESTIONS = 4
"""How many questions the page answers at the same time.

The models of the layer are the shared thing: a page that asks ten questions
at once spends ten times the money of one question. The page says "wait" to
the ones that do not fit.
"""

REQUEST_TIMEOUT = 30.0
"""How long the page waits for the words of a request. A client that stops
talking does not hold a thread of the page forever."""

DRAIN = 8 << 20
"""How many bytes of a body that is too big are read and dropped.

A body that is dropped without being read leaves the client with a broken
connection instead of an answer, and the answer is what the client wants.
"""

PAGE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>rag-agent</title>
<style>
 body { font: 15px/1.6 system-ui, sans-serif; margin: 2rem auto; max-width: 52rem; color: #222; }
 h1 { font-size: 1.3rem; }
 form { margin: 1rem 0; }
 input[type=text] { width: 100%; padding: .5rem; font-size: 1rem; }
 button { padding: .5rem 1rem; font-size: 1rem; }
 .answer { white-space: pre-wrap; background: #f6f6f6; padding: 1rem; border-radius: 4px; }
 .pieces { font-size: .9rem; color: #555; }
 .pieces li { margin: .3rem 0; }
 .cost { font-size: .85rem; color: #777; margin-top: 1rem; }
 .empty { color: #888; }
</style>
</head>
<body>
<h1>rag-agent</h1>
<form method="post" action="/">
  <input type="hidden" name="token" value="$token">
  <input type="hidden" name="before" value="$before">
  <input type="text" name="question" value="$question" placeholder="$placeholder" autofocus>
  <button type="submit">$ask</button>
</form>
$last
$answer
<div class="cost">$cost</div>
<h2>$documents</h2>
<ul class="pieces">$sources</ul>
</body>
</html>
"""
)


def _escape(text: str) -> str:
    """The text of the user, as the browser may show it."""
    return html.escape(str(text), quote=True)


def _page(token: str, question: str, answer: str, sources: str, cost: str, language: str, before: str = "") -> str:
    """The page: the form, and what the last question brought."""
    return PAGE.substitute(
        token=_escape(token),
        question=_escape(question),
        before=_escape(before),
        placeholder=_escape(words.text("question", language)),
        ask=_escape(words.text("ask", language)),
        answer=answer,
        last=_last(before, language),
        sources=sources,
        cost=cost,
        documents=_escape(words.text("documents", language)),
    )


def _last(before: str, language: str) -> str:
    """The question before, shown above the answer.

    The state of the talk is data: the page carries the question before in
    the form, and it shows it, so that the user sees what the answer is about.
    """
    if not (before or "").strip():
        return ""
    return f'<div class="empty">{_escape(words.text("the_last_question", language))}: {_escape(before)}</div>'


class Handler(BaseHTTPRequestHandler):
    """The requests of the page: the form, and the answer."""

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
        """The language of the words of the page."""
        return str(getattr(self.server, "language", "en"))

    @property
    def collection(self) -> str:
        """The collection of the index the page reads."""
        return str(getattr(self.server, "collection", DEFAULT_COLLECTION))

    def _refuse(self) -> None:
        """The request is not from this machine: it is refused."""
        self.send_response(403)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"forbidden")

    def _too_big(self) -> None:
        """The body of the request is not a question: it is too big to be one."""
        self.send_response(413)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"too large")

    def _drain(self, length: int) -> None:
        """The body is read and dropped, so that the client gets an answer.

        A body that is dropped without being read leaves the client with a
        broken connection, and the client cannot tell a refusal from a
        failure.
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
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def _host_is_local(self) -> bool:
        """The host of the request is this machine."""
        host = self.headers.get("Host", "").split(":")[0]
        return host in ("127.0.0.1", "localhost", "::1", "")

    def do_GET(self) -> None:
        """The page comes up empty: it is for a question that is not asked yet."""
        if not self._host_is_local():
            self._refuse()
            return
        self._send(self._render("", "", "", "", ""))

    def do_POST(self) -> None:
        """A question is asked, and the answer is written on the page."""
        if not self._host_is_local():
            self._refuse()
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_BODY:
            """A body that is too big is not a question."""
            self._drain(length)
            self._too_big()
            return
        form = parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
        given = form.get("token", [""])[0]
        if not secrets.compare_digest(given, self.token):
            """The request does not come from the page of the user."""
            self._refuse()
            return
        question = form.get("question", [""])[0].strip()
        before = form.get("before", [""])[0].strip()
        answer, sources, cost = self._answer(question, before)
        self._send(self._render(question, answer, sources, cost, before))

    def _answer(self, question: str, before: str = "") -> tuple[str, str, str]:
        """The answer of a question, with the pieces behind it and what it cost."""
        if not question:
            return "", "", ""
        slots = getattr(self.server, "slots", None)
        if slots is not None and not slots.acquire(blocking=False):
            """The page is already answering as many questions as it may."""
            return f'<div class="empty">{_escape(words.text("too_busy", self.language))}</div>', "", ""
        try:
            return self._answer_now(question, before)
        finally:
            if slots is not None:
                slots.release()

    def _answer_now(self, question: str, before: str) -> tuple[str, str, str]:
        """The answer of the question, with the index opened for the asking."""
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            if not store.count():
                return f'<div class="empty">{_escape(words.text("index_empty", self.language))}</div>', "", ""
            model = embedding_model(self.db, self.collection)
            if model and not entry_of_embedding(self.db, self.collection):
                """The model of the collection is not in the registry: the question
                would be asked in a space the vectors are not in."""
                return (
                    f'<div class="empty">'
                    f"{_escape(words.text('no_such_embedding', self.language).format(name=self.collection, model=model))}"
                    f"</div>",
                    "",
                    "",
                )
            models = models_of(self.db, self.collection)
            try:
                embedder = models.embedder()
            except MissingModelError:
                return (
                    f'<div class="empty">{_escape(words.text("no_model", self.language).format(role="embedding"))}</div>',
                    "",
                    "",
                )
            retriever = Retriever(store, embedder, models.reranker())
            try:
                answer = RagAgent(retriever, models.chatter()).ask(question, before=before)
            except ModelTimeout:
                """The model did not answer in time: the page says so, and does not wait."""
                return f'<div class="empty">{_escape(words.text("model_timeout", self.language))}</div>', "", ""
            except ModelFailure as error:
                """The model did not answer at all: the page says so in words."""
                return (
                    f'<div class="empty">'
                    f"{_escape(words.text('model_failed', self.language).format(what=str(error)))}</div>",
                    "",
                    "",
                )
        pieces = "".join(
            f"<li>[{_escape(passage.identifier)}] {_escape(passage.where())} — {passage.score:.3f}</li>"
            for passage in answer.passages
        )
        body = f'<div class="answer">{_escape(answer.text)}</div>'
        if not answer.passages:
            body += f'<div class="empty">{_escape(words.text("no_pieces", self.language))}</div>'
        for citation in answer.citations:
            """Every name of the answer is shown with what is behind it."""
            mark = (
                words.text("citation_ok", self.language)
                if citation.valid
                else words.text("citation_bad", self.language)
            )
            body += f'<div class="empty">[{_escape(citation.id)}] {_escape(mark)}</div>'
        for citation in answer.invalid_citations():
            body += (
                f'<div class="empty">'
                f"{_escape(words.text('citation_invalid', self.language).format(id=citation.id))}</div>"
            )
        if answer.abstained:
            body += f'<div class="empty">{_escape(words.text("abstained", self.language))}</div>'
        for note in answer.degraded:
            body += f'<div class="empty">{_escape(words.text(note, self.language))}</div>'
        body += f'<div class="empty">{_escape(words.text("route", self.language))}: {_escape(answer.route)}</div>'
        if answer.priced:
            cost = f"{words.text('cost', self.language)}: {answer.cost or 0.0:.6f}   {words.text('tokens', self.language)}: {answer.tokens}"
        else:
            cost = (
                f"{words.text('cost_unknown', self.language)}   {words.text('tokens', self.language)}: {answer.tokens}"
            )
        cost += f"   {words.text('latency', self.language)}: {answer.latency_ms} ms"
        return body, f'<ul class="pieces">{pieces}</ul>', f'<div class="cost">{_escape(cost)}</div>'

    def _render(self, question: str, answer: str, sources: str, cost: str = "", before: str = "") -> str:
        """The page, with the documents of the index below it."""
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            rows = store.sources()
        if rows:
            items = "".join(f"<li>{_escape(row['source'])} — {row['chunks']}</li>" for row in rows)
        else:
            items = f'<li class="empty">{_escape(words.text("nothing_indexed", self.language))}</li>'
        return _page(self.token, question, answer, items, cost, self.language, before)


class Server(ThreadingHTTPServer):
    """The server that serves the page: it holds the settings of the page.

    The settings belong to the server and not to the handler: two requests of
    two threads share one page, and the page has one token.
    """

    token: str = ""
    db: str = ""
    language: str = "en"
    collection: str = DEFAULT_COLLECTION
    slots: threading.BoundedSemaphore = threading.BoundedSemaphore(MAX_QUESTIONS)
    """How many questions the page answers at the same time."""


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
    collection: str = DEFAULT_COLLECTION,
) -> int:
    """The page is served until the user stops it."""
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
    server.collection = collection
    server.slots = threading.BoundedSemaphore(MAX_QUESTIONS)
    print(f"{words.text('the_page_is_at', language)} http://{host}:{port}")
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
