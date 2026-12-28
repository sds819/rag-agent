"""The collection of the index: the models of its vectors.

A collection is bound to the model that made its vectors, and the vectors of
two models are not comparable. So the collection decides which model embeds:
asking a question in the wrong space finds the wrong pieces.

This module knows the store and the layer's registry; the layer itself is
reached through `compat`, which is the only module that imports it.
"""

from __future__ import annotations

import contextlib

from rag_agent import compat, config
from rag_agent.models import Models
from rag_agent.store import Store


def embedding_model(db: str, name: str) -> str:
    """The model that made the vectors of a collection.

    An empty name means the collection is not there yet, or holds no model.
    """
    with contextlib.suppress(Exception):
        """A collection that cannot be read is a collection of no model."""
        store = Store(db or config.index_path(), name)
        row = store.collection_row()
        store.close()
        if row is not None:
            return str(row["embedding_model"] or "")
    return ""


def mirror_of(db: str, name: str) -> str:
    """The collection that is the mirror of this one, or nothing.

    A mirror is another collection that gets the same documents: they are
    written together, and each of them keeps the model of its own. A
    collection that cannot be read has no mirror.
    """
    with contextlib.suppress(Exception):
        """A collection that cannot be read is a collection of no mirror."""
        store = Store(db or config.index_path(), name)
        other = store.mirror_of()
        store.close()
        return other
    return ""


def entry_of_embedding(db: str, name: str) -> str:
    """The entry of the registry that embeds for a collection.

    It is empty when the registry has no such model: the collection was made
    by a model the registry does not know, and a question cannot be asked in
    its space.
    """
    return compat.entry_of_model(embedding_model(db, name), compat.registry())


def models_of(db: str, name: str, fallback: str = "") -> Models:
    """The models of a collection: the one that made its vectors, and the rest.

    The rerank, the chat and the compression models are the ones of the roles:
    only the embedding model belongs to the collection, because only it makes
    vectors.

    The fallback is the model named on the command line: it is used when the
    collection is new and has no model yet — that is how a new collection is
    made with a new model.
    """
    roles = config.roles(compat.registry())
    entry = entry_of_embedding(db, name)
    return Models(
        entry or fallback or roles.embedding,
        roles.rerank,
        roles.chat,
        compress=config.compress(),
    )
