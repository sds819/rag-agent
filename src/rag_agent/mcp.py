"""The tool surface of the agent, spoken to another client.

The agent has three tools — search, lookup, section — and this module gives
them to a client that speaks the Model Context Protocol: JSON-RPC over the
standard input and the standard output, one object per line.

The house rules hold here too: the secret is never read here (the layer
finds it), every answer says what it cost, and the words of the tools exist
in both languages.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import IO, Any
from urllib.parse import quote, unquote

from rag_agent import words
from rag_agent.protocols import Usage
from rag_agent.tools import Toolbox
from rag_agent.version import VERSION

NAME = "rag-agent"
"""The name of the server, as the client knows it."""

VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
"""The versions of the protocol the server answers with.

The client's own version is answered with when it is one of these: a client
that speaks an older protocol is answered in that protocol, and a client that
speaks a newer one is answered in the newest of these.
"""

PARSE_ERROR = -32700
"""The line was not JSON."""

UNKNOWN_METHOD = -32601
"""The server has no such method."""

INVALID = -32602
"""The method was called with arguments it cannot use."""

INTERNAL = -32603
"""The tool fell over."""

SCHEME = "rag"
"""The name of the resources of the agent: `rag://collection/document`."""


@dataclass
class Server:
    """The tools of the agent, and the answers they give a client.

    The client speaks JSON-RPC: one object per line, in and out. The server
    answers every request with one object, and says nothing at all for a
    notification — a notification is a message, not a question.
    """

    toolbox: Toolbox
    language: str = "en"
    collection: str = ""
    """The collection the server holds: the documents of the resources are its.

    An empty name means the collection of the index the tools hold.
    """

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """The answer of one request of the client.

        None for a notification: the client is not waiting for anything.
        """
        identifier = request.get("id")
        if identifier is None:
            return None
        method = str(request.get("method") or "")
        params = request.get("params")
        try:
            answer = self._answer_of(method, params if isinstance(params, dict) else {})
        except Exception as error:  # noqa: BLE001 - the server must not fall over
            """A tool that falls over says so: the client is told, in words."""
            answer = self._error(INTERNAL, str(error) or type(error).__name__)
        if "error" in answer:
            """An error is an error: it is not in a result."""
            answer["jsonrpc"] = "2.0"
            answer["id"] = identifier
            return answer
        answer = {"result": answer}
        answer["jsonrpc"] = "2.0"
        answer["id"] = identifier
        return answer

    def _answer_of(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """The answer of a method of the protocol."""
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": list(self._tools())}
        if method == "tools/call":
            return self._call(params)
        if method == "resources/list":
            return {"resources": list(self._resources())}
        if method == "resources/read":
            return self._read(params)
        return self._error(UNKNOWN_METHOD, f"the method {method} is not known")

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        """The handshake: the version of the protocol, and what the server has.

        The version of the client is answered with when this server knows it,
        and the newest of the ones it knows when it does not.
        """
        wanted = str(params.get("protocolVersion") or "")
        return {
            "protocolVersion": wanted if wanted in VERSIONS else VERSIONS[-1],
            "capabilities": {"tools": {"listChanged": False}, "resources": {"subscribe": False, "listChanged": False}},
            "serverInfo": {"name": NAME, "version": VERSION},
        }

    # -- the tools ------------------------------------------------------------

    def _tools(self) -> list[dict[str, Any]]:
        """The tools of the agent, as the client wants to know them."""
        return [
            {
                "name": "search",
                "description": words.text("the_tool_search", self.language),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": words.text("the_question", self.language)},
                        "k": {"type": "integer", "description": words.text("how_many_pieces", self.language)},
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "lookup",
                "description": words.text("the_tool_lookup", self.language),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": words.text("the_document", self.language)},
                        "ordinal": {"type": "integer", "description": words.text("the_number", self.language)},
                    },
                    "required": ["source", "ordinal"],
                },
            },
            {
                "name": "section",
                "description": words.text("the_tool_section", self.language),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "description": words.text("the_document", self.language)},
                        "path": {"type": "string", "description": words.text("the_path", self.language)},
                    },
                    "required": ["source", "path"],
                },
            },
        ]

    def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        """The answer of one tool: the words it found, and what it cost."""
        name = str(params.get("name") or "")
        arguments = params.get("arguments")
        arguments = arguments if isinstance(arguments, dict) else {}
        if name == "search":
            return self._search(arguments)
        if name == "lookup":
            return self._lookup(arguments)
        if name == "section":
            return self._section(arguments)
        return self._failed(words.text("no_such_tool", self.language).format(name=name))

    def _search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The pieces that may answer the question, and what the search cost."""
        question = str(arguments.get("question") or "").strip()
        if not question:
            return self._failed(words.text("the_tool_wants_a_question", self.language))
        try:
            count = int(arguments.get("k") or 0)
        except (TypeError, ValueError):
            count = 0
        pieces = self.toolbox.search(question, count)
        if not pieces:
            return self._answered(words.text("no_pieces", self.language))
        said = "\n\n".join(f"[{piece.identifier}] {piece.title}\n{piece.text}" for piece in pieces)
        return self._answered(said)

    def _lookup(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The piece of a document at a number, if it is there."""
        source = str(arguments.get("source") or "").strip()
        try:
            ordinal = int(str(arguments.get("ordinal") or ""))
        except (TypeError, ValueError):
            return self._failed(words.text("the_tool_wants_a_number", self.language))
        piece = self.toolbox.lookup(source, ordinal)
        if piece is None:
            return self._answered(words.text("no_pieces", self.language))
        return self._answered(f"[{piece.identifier}] {piece.title}\n{piece.text}")

    def _section(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The pieces of a section of a document."""
        source = str(arguments.get("source") or "").strip()
        path = str(arguments.get("path") or "").strip()
        pieces = self.toolbox.section(source, path)
        if not pieces:
            return self._answered(words.text("no_pieces", self.language))
        said = "\n\n".join(f"[{piece.identifier}] {piece.title}\n{piece.text}" for piece in pieces)
        return self._answered(said)

    # -- the resources --------------------------------------------------------

    def _resources(self) -> list[dict[str, Any]]:
        """The documents of the collection, as the client wants to know them.

        A resource is a document of the library: a client that can search may
        also read the document a piece came from, and quote it.
        """
        return [
            {
                "uri": self._uri_of(str(row.get("source") or "")),
                "name": str(row.get("source") or ""),
                "mimeType": "text/markdown",
                "description": words.text("the_resources_of_the_agent", self.language),
            }
            for row in self.toolbox.documents()
        ]

    def _read(self, params: dict[str, Any]) -> dict[str, Any]:
        """The words of one document of the collection."""
        uri = str(params.get("uri") or "")
        source = self._source_of(uri)
        if source is None:
            return self._error(INVALID, words.text("no_such_resource", self.language).format(uri=uri))
        pieces = self.toolbox.store.pieces_of(source) if self.toolbox.store is not None else []
        if not pieces:
            return self._error(INVALID, words.text("the_document_is_not_there", self.language))
        said = "\n\n".join(f"## {piece.get('title') or ''}\n{piece.get('text') or ''}".strip() for piece in pieces)
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": said}]}

    def _collection_of(self) -> str:
        """The collection the server holds."""
        if self.collection:
            return self.collection
        return str(getattr(self.toolbox.store, "collection", "") or "")

    def _uri_of(self, source: str) -> str:
        """The name of a document as a name a client can hold.

        The name of a file may hold anything — a Chinese name, a slash — so it
        is quoted: the name of the resource is the name of the document, and
        nothing else.
        """
        return f"{SCHEME}://{quote(self._collection_of(), safe='')}/{quote(source, safe='')}"

    def _source_of(self, uri: str) -> str | None:
        """The document a resource is, or nothing when the name is not ours."""
        if not uri.startswith(f"{SCHEME}://"):
            return None
        rest = uri[len(f"{SCHEME}://") :]
        collection, _, source = rest.partition("/")
        if unquote(collection) != self._collection_of() or not source:
            return None
        return unquote(source)

    # -- the answers ----------------------------------------------------------

    def _answered(self, text: str) -> dict[str, Any]:
        """The answer of a tool that worked: the words, and the money."""
        return {
            "content": [{"type": "text", "text": f"{text}\n\n{self._money()}"}],
            "isError": False,
        }

    def _failed(self, text: str) -> dict[str, Any]:
        """The answer of a tool that could not do its work: the words say why."""
        return {
            "content": [{"type": "text", "text": text}],
            "isError": True,
        }

    def _money(self) -> str:
        """What the call cost, said the way the house says it.

        A model that has no price has an unknown cost: the answer says
        unknown and not a zero.
        """
        retriever = getattr(self.toolbox, "retriever", None)
        usage = Usage()
        for name in ("embed_usage", "rerank_usage"):
            spent = getattr(retriever, name, None)
            if spent is not None:
                usage = usage + spent
        money = (
            f"{words.text('cost', self.language)}: {float(usage.cost or 0.0):.6f}"
            if usage.priced
            else words.text("cost_unknown", self.language)
        )
        return f"{money}   {words.text('tokens', self.language)}: {int(usage.tokens)}"

    def _error(self, code: int, text: str) -> dict[str, Any]:
        """The answer of a request the server cannot answer."""
        return {"error": {"code": code, "message": text}}


def serve(server: Server, reader: IO[str] | None = None, writer: IO[str] | None = None) -> int:
    """The server answers the client until the client stops asking.

    The transport is the standard input and the standard output, one JSON
    object per line. A line that is not JSON is answered with the error of
    the protocol, and the server keeps going: a client that says something
    the server cannot read is not a reason to stop.
    """
    source = reader if reader is not None else sys.stdin
    sink = writer if writer is not None else sys.stdout
    for line in source:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            answer: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": PARSE_ERROR, "message": "the line is not JSON"},
            }
        else:
            if not isinstance(request, dict):
                answer = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": INVALID, "message": "the request is not an object"},
                }
            else:
                answer = server.handle(request)
        if answer is None:
            """A notification: the client is not waiting for an answer."""
            continue
        sink.write(json.dumps(answer, ensure_ascii=False) + "\n")
        sink.flush()
    return 0
