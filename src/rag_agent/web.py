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

import secrets
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs

from rag_agent import compat, config, page, words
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

ROLES = ("chat", "rerank", "embedding")
"""The roles the page lets the user choose a model for."""


def _escape(text: str) -> str:
    """The text of the user, as the browser may show it."""
    return page.escape(text)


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
        """The language of the words of the page."""
        return str(getattr(self.server, "language", "en"))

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
        self._send(self._render())

    def do_POST(self) -> None:
        """A question is asked, or the models of the page are chosen."""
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
        if self.path.split("?")[0] == "/settings":
            self._send(self._render(notice=self._save(form)))
            return
        question = form.get("question", [""])[0].strip()
        before = form.get("before", [""])[0].strip()
        answer, sources, cost = self._answer(question, before)
        self._send(self._render(question=question, answer=answer, pieces=sources, cost=cost, before=before))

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
        """What the page knows of the model of a role right now."""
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
            said.append(words.text("the_model_behind", self.language).format(model=model))
            said.append(words.text("price_known" if priced else "price_unknown", self.language))
        if role == "embedding" and self.collection_is_given:
            said.append(words.text("the_page_has_its_own_collection", self.language))
        return " · ".join(page.escape(part) for part in said)

    # -- the question ----------------------------------------------------------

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
        return self._body(answer)

    def _body(self, answer: Any) -> tuple[str, str, str]:
        """The answer on the page, with the pieces behind it and what it cost."""
        marks = []
        if not answer.passages:
            marks.append(page.chip(page.escape(words.text("no_pieces", self.language))))
        for citation in answer.citations:
            """Every name of the answer is shown with what is behind it."""
            mark = (
                words.text("citation_ok", self.language)
                if citation.valid
                else words.text("citation_bad", self.language)
            )
            marks.append(page.chip(f"{page.escape(citation.id)} · {page.escape(mark)}", "id"))
        for citation in answer.invalid_citations():
            marks.append(
                page.chip(page.escape(words.text("citation_invalid", self.language).format(id=citation.id)), "bad")
            )
        if answer.abstained:
            marks.append(page.chip(page.escape(words.text("abstained", self.language))))
        for note in answer.degraded:
            marks.append(page.chip(page.escape(words.text(note, self.language))))
        marks.append(page.chip(page.escape(f"{words.text('route', self.language)}: {answer.route}")))
        body = f'<section class="glass card"><div class="answer">{_escape(answer.text)}</div>'
        body += '<div class="notes">' + "".join(marks) + "</div></section>"
        pieces = "".join(
            page.item(passage.identifier, passage.where(), f"{passage.score:.3f}") for passage in answer.passages
        )
        sources = f'<ul class="pieces">{pieces}</ul>' if pieces else ""
        if answer.priced:
            cost = f"{words.text('cost', self.language)}: {answer.cost or 0.0:.6f}   {words.text('tokens', self.language)}: {answer.tokens}"
        else:
            cost = (
                f"{words.text('cost_unknown', self.language)}   {words.text('tokens', self.language)}: {answer.tokens}"
            )
        cost += f"   {words.text('latency', self.language)}: {answer.latency_ms} ms"
        return body, sources, f'<div class="cost">{_escape(cost)}</div>'

    # -- the page --------------------------------------------------------------

    def _render(
        self,
        question: str = "",
        answer: str = "",
        pieces: str = "",
        cost: str = "",
        notice: str = "",
        before: str = "",
    ) -> str:
        """The page, with the documents of the index and the models below it."""
        language = self.language
        try:
            with closing(Store(self.db or config.index_path(), self.collection)) as store:
                rows = store.sources()
                collections = store.collections()
        except Exception:  # noqa: BLE001 - an index that cannot be opened is an empty page
            """The page is still a page: it says that there is nothing in it."""
            rows, collections = [], []
        if rows:
            items = "".join(f"<li>{_escape(row['source'])} — {row['chunks']}</li>" for row in rows)
        else:
            items = f"<li>{_escape(words.text('nothing_indexed', language))}</li>"
        catalogue = self._catalogue()
        pieces_card = ""
        if pieces:
            pieces_card = (
                f'<section class="glass card"><h2>{_escape(words.text("pieces_of", language))}</h2>{pieces}</section>'
            )
        view = page.View(
            token=self.token,
            question=question,
            before=before,
            language=language,
            collection=self._collection_chip(),
            answer=answer,
            pieces=pieces_card,
            cost=cost,
            roles=self._roles(catalogue, collections),
            notice=notice,
            sources=items,
            last=self._last(before, language),
            placeholders={
                "question": words.text("question", language),
                "ask": words.text("ask", language),
                "save": words.text("save", language),
                "the_models_of_the_page": words.text("the_models_of_the_page", language),
                "documents": words.text("documents", language),
            },
        )
        return page.render(view)

    def _collection_chip(self) -> str:
        """The collection the page reads, shown in its head."""
        said = words.text("the_collection_of_the_page", self.language) + ": " + self.collection
        return page.chip(page.escape(said))

    def _last(self, before: str, language: str) -> str:
        """The question before, shown above the answer.

        The state of the talk is data: the page carries the question before in
        the form, and it shows it, so that the user sees what the answer is about.
        """
        if not (before or "").strip():
            return ""
        return f'<div class="last">{_escape(words.text("the_last_question", language))}: {_escape(before)}</div>'


class Server(ThreadingHTTPServer):
    """The server that serves the page: it holds the settings of the page.

    The settings belong to the server and not to the handler: two requests of
    two threads share one page, and the page has one token.
    """

    token: str = ""
    db: str = ""
    language: str = "en"
    collection: str = ""
    """The collection the page was started with. Empty means it follows the file."""
    slots: threading.BoundedSemaphore = threading.BoundedSemaphore(MAX_QUESTIONS)
    """How many questions the page answers at the same time."""


def serve(
    host: str = "127.0.0.1",
    port: int = 8787,
    db: str = "",
    language: str = "en",
    collection: str = "",
) -> int:
    """The page is served until the user stops it."""
    server = Server((host, port), Handler)
    server.token = secrets.token_urlsafe(16)
    server.db = db
    server.language = language
    server.collection = str(collection or "").strip()
    server.slots = threading.BoundedSemaphore(MAX_QUESTIONS)
    print(f"{words.text('the_page_is_at', language)} http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0
