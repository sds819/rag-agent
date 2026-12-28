"""The tool surface of the agent, spoken to another client.

The client speaks the Model Context Protocol: JSON-RPC over the standard
input and the standard output, one object per line.
"""

from __future__ import annotations

import io
import json

import pytest

from rag_agent import mcp
from rag_agent.chunk import Chunk
from rag_agent.retrieve import Retriever
from rag_agent.store import Store
from rag_agent.tokenize import search_text
from rag_agent.tools import Toolbox
from tests.rag_agent.fakes import FakeEmbedder

CAT = [1.0, 0.0, 0.0, 0.0]
DOG = [0.0, 1.0, 0.0, 0.0]


@pytest.fixture
def toolbox(tmp_path):
    """An index of two documents, and the tools that reach it."""
    store = Store(tmp_path / "index.db")
    for source, text, title, vector in (
        ("a.md", "the cat sleeps", "A", CAT),
        ("b.md", "the dog runs", "B", DOG),
        ("中文.md", "the words of a Chinese name", "C", CAT),
    ):
        document_id = store.put_document(source, f"hash-{source}")
        store.add(
            document_id,
            Chunk(source=source, ordinal=0, text=text, title=title, search_text=search_text(text)),
            vector,
        )
    store.commit()
    retriever = Retriever(store, FakeEmbedder({"the cat sleeps": CAT}))
    return Toolbox(retriever, store)


def _asked(server: mcp.Server, method: str, params: dict | None = None, identifier: int = 1) -> dict:
    """The answer of the server to one request of the client."""
    answer = server.handle({"jsonrpc": "2.0", "id": identifier, "method": method, "params": params or {}})
    assert answer is not None
    return answer


def test_the_client_and_the_server_say_hello(toolbox):
    """The handshake: the version of the protocol, and what the server has."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "initialize", {"protocolVersion": "2024-11-05"})

    assert answer["result"]["protocolVersion"] == "2024-11-05"
    assert answer["result"]["serverInfo"]["name"] == "rag-agent"
    assert answer["result"]["capabilities"]["tools"] == {"listChanged": False}


def test_a_client_that_speaks_a_newer_protocol_is_answered_in_the_newest_known(toolbox):
    """A protocol the server does not know: the newest one it knows is used."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "initialize", {"protocolVersion": "2099-01-01"})

    assert answer["result"]["protocolVersion"] == mcp.VERSIONS[-1]


def test_the_client_is_told_what_the_tools_are(toolbox):
    """The tools of the agent, with the shape of their arguments."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "tools/list")

    names = [tool["name"] for tool in answer["result"]["tools"]]
    assert names == ["search", "lookup", "section"]
    search = answer["result"]["tools"][0]
    assert search["description"]
    assert search["inputSchema"]["required"] == ["question"]


def test_the_search_tool_answers_the_question(toolbox):
    """The pieces that may answer the question, and the money they cost."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "tools/call", {"name": "search", "arguments": {"question": "the cat sleeps"}})

    assert answer["result"]["isError"] is False
    text = answer["result"]["content"][0]["text"]
    assert "the cat sleeps" in text
    assert "cost" in text


def test_the_search_tool_that_is_asked_for_nothing_says_so(toolbox):
    """A question that is not there: the tool says so, and it is not an error."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "tools/call", {"name": "search", "arguments": {"question": ""}})

    assert answer["result"]["isError"] is True


def test_the_tool_that_is_not_known_says_so(toolbox):
    """A client that asks for a tool the agent does not have is told."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "tools/call", {"name": "write", "arguments": {}})

    assert answer["result"]["isError"] is True
    assert "write" in answer["result"]["content"][0]["text"]


def test_the_documents_of_the_collection_are_the_resources(toolbox):
    """A client that can search may also read the documents of the library."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "resources/list")

    found = answer["result"]["resources"]
    assert [item["name"] for item in found] == ["a.md", "b.md", "中文.md"]
    assert found[0]["uri"] == "rag://default/a.md"


def test_the_words_of_a_document_are_read(toolbox):
    """The resource of a document: its words."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "resources/read", {"uri": "rag://default/a.md"})

    text = answer["result"]["contents"][0]["text"]
    assert "the cat sleeps" in text


def test_the_name_of_a_document_that_is_not_latin_is_quoted(toolbox):
    """The name of a file may hold anything, so it is quoted in the name."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "resources/read", {"uri": "rag://default/%E4%B8%AD%E6%96%87.md"})

    text = answer["result"]["contents"][0]["text"]
    assert "the words of a Chinese name" in text


def test_a_resource_of_another_collection_is_not_ours(toolbox):
    """A resource of another collection is not ours."""
    server = mcp.Server(toolbox, "en", "blue")

    answer = _asked(server, "resources/read", {"uri": "rag://green/a.md"})

    assert answer["error"]["code"] == mcp.INVALID


def test_a_notification_is_not_answered(toolbox):
    """A notification is a message, not a question: the server says nothing."""
    server = mcp.Server(toolbox)

    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_a_method_the_server_does_not_know_is_an_error(toolbox):
    """The error of the protocol, with its number."""
    server = mcp.Server(toolbox)

    answer = _asked(server, "tools/does-not-exist")

    assert answer["error"]["code"] == mcp.UNKNOWN_METHOD


def test_the_server_answers_over_the_standard_output(toolbox):
    """The transport: one JSON object per line, in and out."""
    server = mcp.Server(toolbox)
    source = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                "this line is not JSON",
            ]
        )
    )
    sink = io.StringIO()

    code = mcp.serve(server, source, sink)

    lines = [line for line in sink.getvalue().split("\n") if line]
    assert code == 0
    assert len(lines) == 3
    answers = [json.loads(line) for line in lines]
    assert answers[0]["id"] == 1
    assert answers[1]["id"] == 2
    assert answers[2]["error"]["code"] == mcp.PARSE_ERROR
