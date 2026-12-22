"""The page of the agent: a question, an answer, and the pieces behind it.

The page is served by the standard library: the agent carries no web framework.
It listens on the machine of the user, it refuses a request that comes from
another site, and it never shows a key.

The settings of the page belong to the server that serves it, and the index is
opened for the length of a request and closed after it: a page that is asked a
thousand questions does not hold a thousand connections to the file.
"""

from __future__ import annotations

import html
import secrets
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from string import Template
from urllib.parse import parse_qs

from rag_agent import compat, config, words
from rag_agent.agent import RagAgent
from rag_agent.models import MissingModelError, Models, ModelTimeout
from rag_agent.retrieve import Retriever
from rag_agent.store import DEFAULT_COLLECTION, Store

MAX_BODY = 1 << 20
"""How many bytes a request may bring. A question is not a file."""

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
  <input type="text" name="question" value="$question" placeholder="$placeholder" autofocus>
  <button type="submit">$ask</button>
</form>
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


def _page(token: str, question: str, answer: str, sources: str, cost: str, language: str) -> str:
    """The page: the form, and what the last question brought."""
    return PAGE.substitute(
        token=_escape(token),
        question=_escape(question),
        placeholder=_escape(words.text("question", language)),
        ask=_escape(words.text("ask", language)),
        answer=answer,
        sources=sources,
        cost=cost,
        documents=_escape(words.text("documents", language)),
    )


class Handler(BaseHTTPRequestHandler):
    """The requests of the page: the form, and the answer."""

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
        self._send(self._render("", "", ""))

    def do_POST(self) -> None:
        """A question is asked, and the answer is written on the page."""
        if not self._host_is_local():
            self._refuse()
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_BODY:
            """A body that is too big is not a question."""
            self._refuse()
            return
        form = parse_qs(self.rfile.read(length).decode("utf-8", errors="replace"))
        given = form.get("token", [""])[0]
        if not secrets.compare_digest(given, self.token):
            """The request does not come from the page of the user."""
            self._refuse()
            return
        question = form.get("question", [""])[0].strip()
        answer, sources, cost = self._answer(question)
        self._send(self._render(question, answer, sources, cost))

    def _answer(self, question: str) -> tuple[str, str, str]:
        """The answer of a question, with the pieces behind it and what it cost."""
        if not question:
            return "", "", ""
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            if not store.count():
                return f'<div class="empty">{_escape(words.text("index_empty", self.language))}</div>', "", ""
            roles = config.roles(compat.registry())
            models = Models(roles.embedding, roles.rerank, roles.chat)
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
                answer = RagAgent(retriever, models.chatter()).ask(question)
            except ModelTimeout:
                """The model did not answer in time: the page says so, and does not wait."""
                return f'<div class="empty">{_escape(words.text("model_timeout", self.language))}</div>', "", ""
        pieces = "".join(
            f"<li>[{_escape(passage.identifier)}] {_escape(passage.where())} — {passage.score:.3f}</li>"
            for passage in answer.passages
        )
        body = f'<div class="answer">{_escape(answer.text)}</div>'
        if not answer.passages:
            body += f'<div class="empty">{_escape(words.text("no_pieces", self.language))}</div>'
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

    def _render(self, question: str, answer: str, sources: str, cost: str = "") -> str:
        """The page, with the documents of the index below it."""
        with closing(Store(self.db or config.index_path(), self.collection)) as store:
            rows = store.sources()
        if rows:
            items = "".join(f"<li>{_escape(row['source'])} — {row['chunks']}</li>" for row in rows)
        else:
            items = f'<li class="empty">{_escape(words.text("nothing_indexed", self.language))}</li>'
        return _page(self.token, question, answer, items, cost, self.language)


class Server(ThreadingHTTPServer):
    """The server that serves the page: it holds the settings of the page.

    The settings belong to the server and not to the handler: two requests of
    two threads share one page, and the page has one token.
    """

    token: str = ""
    db: str = ""
    language: str = "en"
    collection: str = DEFAULT_COLLECTION


def serve(
    host: str = "127.0.0.1",
    port: int = 8787,
    db: str = "",
    language: str = "en",
    collection: str = DEFAULT_COLLECTION,
) -> int:
    """The page is served until the user stops it."""
    server = Server((host, port), Handler)
    server.token = secrets.token_urlsafe(16)
    server.db = db
    server.language = language
    server.collection = collection
    print(f"{words.text('the_page_is_at', language)} http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0
