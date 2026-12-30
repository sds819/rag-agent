"""The page: the models of the roles, chosen on the page and written down.

The registry of the layer is a table of the test, and the home of the agent
is a directory of the test: nothing here touches the machine of the user.
"""

from __future__ import annotations

import re
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest
import yaml

from rag_agent import compat, config, web
from rag_agent.chunk import CHUNKER
from rag_agent.store import Store

REGISTRY = {
    "CHAT_A": {"model_name": "openai/chat-a", "mode": "chat"},
    "CHAT_B": {"model_name": "openai/chat-b", "mode": "chat"},
    "EMBED_A": {"model_name": "openai/embed-a", "mode": "embedding"},
    "EMBED_B": {"model_name": "openai/embed-b", "mode": "embedding"},
    "RERANK_A": {"model_name": "openai/rerank-a", "mode": "rerank"},
}


def _entry(name: str, role: str) -> dict:
    """One entry of the registry, as the catalogue of the layer gives it."""
    return {
        "name": name,
        "model": REGISTRY[name]["model_name"],
        "family": "openai",
        "protocol": "openai",
        "priced": True,
        "declared": role,
    }


CATALOGUE = {
    "chat": [_entry("CHAT_A", "chat"), _entry("CHAT_B", "chat")],
    "rerank": [_entry("RERANK_A", "rerank")],
    "embedding": [_entry("EMBED_A", "embedding"), _entry("EMBED_B", "embedding")],
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """The home of the agent is a directory of the test, not of the user."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    """The registry of the layer is a table of the test, not of the user."""
    monkeypatch.setattr(compat, "registry", lambda: dict(REGISTRY))
    monkeypatch.setattr(compat, "catalogue", lambda: {role: list(entries) for role, entries in CATALOGUE.items()})


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(address: str, token: str, path: str = "/", **fields: str) -> str:
    """The page is asked something, and the page is read."""
    body = urllib.parse.urlencode({"token": token, **fields}).encode("utf-8")
    request = urllib.request.Request(address + path, data=body, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


def _get(address: str) -> str:
    """The page comes up, and the page is read."""
    with urllib.request.urlopen(address, timeout=10) as response:
        return response.read().decode("utf-8")


def _written() -> dict:
    """What the settings file of the agent says."""
    path = config.settings_path()
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _collection(db: str, name: str, model: str) -> None:
    """A collection of the index, made by a model."""
    store = Store(db, name)
    store.bind(model, CHUNKER)
    store.commit()
    store.close()


def test_the_page_shows_the_three_roles(served):
    """The models of the roles are chosen on the page."""
    _, address = served

    page = _get(address)

    assert 'name="chat"' in page
    assert 'name="rerank"' in page
    assert 'name="embedding"' in page
    assert "CHAT_A" in page
    assert "EMBED_A" in page
    assert "RERANK_A" in page


def test_the_page_is_glass(served):
    """The glass: a blur, a wall of colour behind it, and two lights."""
    _, address = served

    page = _get(address)

    assert "backdrop-filter: blur" in page
    assert "radial-gradient" in page
    assert "prefers-color-scheme: dark" in page


def test_the_models_are_saved_from_a_page_in_another_language(served):
    """The words of the page are for the reader: the names of the roles are not.

    The page in Chinese names the roles in Chinese, and the form sends the
    names the server knows. Or the page could not save what it chose.
    """
    server, address = served
    server.language = "zh"

    page = _get(address)
    names = re.findall(r'<select id="model-(\w+)" name="(\w+)"', page)
    assert names, "the page has no roles under their own names"

    _post(address, "the-token", "/settings", **{key: "CHAT_B" if key == "chat" else "" for key, _ in names})

    assert _written().get("chat") == "CHAT_B"


def test_a_model_chosen_on_the_page_is_written_down(served):
    """The choice of the page is the choice of the agent."""
    _, address = served

    page = _post(address, "the-token", "/settings", chat="CHAT_B", rerank="", embedding="")

    assert _written().get("chat") == "CHAT_B"
    assert config.roles(REGISTRY).of("chat") == "CHAT_B"
    assert "CHAT_B" in page
    assert str(config.settings_path()) in page


def test_writing_one_role_leaves_the_others_alone(served):
    """Setting one role does not write another role away."""
    _, address = served
    config.write_roles({"chat": "CHAT_A", "rerank": "RERANK_A"})

    _post(address, "the-token", "/settings", chat="CHAT_B", rerank="RERANK_A", embedding="")

    assert _written().get("chat") == "CHAT_B"
    assert _written().get("rerank") == "RERANK_A"


def test_a_model_that_the_registry_does_not_have_is_not_written(served):
    """The page may only choose from what the layer offers."""
    _, address = served

    page = _post(address, "the-token", "/settings", chat="GHOST", rerank="", embedding="")

    assert "GHOST" not in str(_written())
    assert "GHOST" in page


def test_a_request_without_the_token_of_the_page_changes_nothing(served):
    """The page is changed by the page, and by nobody else."""
    _, address = served

    with pytest.raises(urllib.error.HTTPError) as error:
        _post(address, "not-the-token", "/settings", chat="CHAT_B")

    assert error.value.code == 403
    assert "CHAT_B" not in str(_written())


def test_an_embedding_model_with_a_collection_moves_the_page_to_it(served, tmp_path):
    """The vectors of a collection are made by one model: the model leads to it."""
    server, address = served
    _collection(server.db, "green", "openai/embed-a")

    page = _post(address, "the-token", "/settings", chat="", rerank="", embedding="EMBED_A")

    assert config.collection() == "green"
    assert _written().get("embedding") == "EMBED_A"
    assert "green" in page


def test_an_embedding_model_without_a_collection_keeps_the_collection(served):
    """A model without vectors has no collection to move to: the page says so."""
    server, address = served
    _collection(server.db, "green", "openai/embed-a")
    config.write_collection("green")

    page = _post(address, "the-token", "/settings", chat="", rerank="", embedding="EMBED_B")

    assert config.collection() == "green"
    assert _written().get("embedding") == "EMBED_B"
    assert "ingest" in page


def test_the_page_follows_the_collection_that_is_pinned(served, tmp_path):
    """The page reads the collection the user pinned, and not another one."""
    server, address = served
    _collection(server.db, "green", "openai/embed-a")
    config.write_collection("green")

    page = _get(address)

    assert "green" in page


def test_the_page_shows_where_every_model_comes_from(served):
    """A model without a source is a guess: the page says where it comes from."""
    _, address = served
    config.write_roles({"chat": "CHAT_B"})

    page = _get(address)

    assert "you" in page
    assert "the registry" in page


def test_an_unpinned_role_stays_unpinned(served):
    """The page does not pin the model of the registry behind the back of the user."""
    _, address = served

    _post(address, "the-token", "/settings", chat="", rerank="", embedding="")

    assert "chat" not in _written()
    assert '<option value="" selected>' in _get(address)


def test_the_model_that_is_pinned_is_the_one_that_is_shown(served):
    """The page shows what the user chose, not what the registry would pick."""
    _, address = served
    config.write_roles({"chat": "CHAT_B"})

    page = _get(address)

    assert '<option value="CHAT_B" selected>' in page
