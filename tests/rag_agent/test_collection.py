"""The collection of the index: the models of its vectors.

A collection is bound to the model that made its vectors, and the vectors of
two models are not comparable. So the collection decides which model embeds.
"""

from __future__ import annotations

import numpy as np

from rag_agent import collection
from rag_agent.chunk import Chunk
from rag_agent.store import Store


def _collection(tmp_path, name: str, model: str) -> str:
    """A collection in an index, made by a model, with one piece in it."""
    store = Store(tmp_path / "index.db", name)
    store.bind(model, "token-160-800-40")
    document = store.put_document("a.md", "hash-a")
    store.add(
        document,
        Chunk(source="a.md", ordinal=0, text="the cat sleeps", title="", search_text="the cat sleeps"),
        np.zeros(8, dtype=np.float32),
    )
    store.commit()
    store.close()
    return str(tmp_path / "index.db")


def test_the_model_of_a_collection_is_the_one_that_made_its_vectors(tmp_path):
    db = _collection(tmp_path, "green", "openai/green")

    assert collection.embedding_model(db, "green") == "openai/green"


def test_a_collection_that_is_not_there_has_no_model(tmp_path):
    db = _collection(tmp_path, "green", "openai/green")

    assert collection.embedding_model(db, "blue") == ""


def test_an_index_that_cannot_be_read_has_no_model(tmp_path):
    """A collection that cannot be read is a collection of no model."""
    assert collection.embedding_model(str(tmp_path / "nowhere.db"), "green") == ""


def test_the_entry_of_the_embedding_is_found_by_the_model_behind_it(tmp_path, monkeypatch):
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
    }
    monkeypatch.setattr(collection.compat, "registry", lambda: registry)
    db = _collection(tmp_path, "green", "openai/b")

    assert collection.entry_of_embedding(db, "green") == "B_EMBED"


def test_a_collection_of_a_model_the_registry_does_not_have_has_no_entry(tmp_path, monkeypatch):
    registry = {"A_CHAT": {"model_name": "openai/a", "mode": "chat"}}
    monkeypatch.setattr(collection.compat, "registry", lambda: registry)
    db = _collection(tmp_path, "green", "openai/ghost")

    assert collection.entry_of_embedding(db, "green") == ""


def test_the_models_of_a_collection_keep_the_model_of_its_vectors(tmp_path, monkeypatch):
    """Only the embedding model belongs to the collection: the rest are roles."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
        "C_RERANK": {"model_name": "openai/c", "mode": "rerank"},
    }
    monkeypatch.setattr(collection.compat, "registry", lambda: registry)
    db = _collection(tmp_path, "green", "openai/b")

    models = collection.models_of(db, "green")

    assert models.embedding == "B_EMBED"
    assert models.chat == "A_CHAT"
    assert models.rerank == "C_RERANK"


def test_a_collection_with_no_model_takes_the_model_of_the_role(tmp_path, monkeypatch):
    """A collection that has never held a vector has no model of its own yet."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {"B_EMBED": {"model_name": "openai/b", "mode": "embedding"}}
    monkeypatch.setattr(collection.compat, "registry", lambda: registry)
    db = str(tmp_path / "index.db")
    Store(db, "green").close()

    assert collection.models_of(db, "green").embedding == "B_EMBED"
