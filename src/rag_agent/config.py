"""The roles of the models: the one that embeds, the one that reranks, the one that chats.

The agent does not keep a list of models of its own. It asks the registry of the
layer for a model of a role: an entry that says `mode: embedding` is the entry
that embeds. The user may pin one with a file of their own, and then the user wins.

    ~/.rag-agent/settings.yaml

    embedding: QIANWEN_TEXT_EMBEDDING
    rerank: QIANWEN_TEXT_RERANKER
    chat: MiniMax-M2.5
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROLES = ("embedding", "rerank", "chat")
"""The roles of the models. A model of the registry has one of them."""

FILE_NAME = "settings.yaml"
"""The name of the file of the user in the home of the agent."""


def home() -> Path:
    """The home of the agent: `~/.rag-agent`, or what the environment says."""
    return Path(os.environ.get("RAG_AGENT_HOME", Path.home() / ".rag-agent")).expanduser()


def settings_path() -> Path:
    """The file of the user: the roles that are pinned."""
    return home() / FILE_NAME


@dataclass
class Roles:
    """The names of the registry entries of the three roles."""

    embedding: str = ""
    rerank: str = ""
    chat: str = ""

    def of(self, role: str) -> str:
        """The name of the entry of a role."""
        return getattr(self, role, "") if role in ROLES else ""


def _written() -> dict[str, Any]:
    """What the file of the user says. A file that is broken says nothing."""
    path = settings_path()
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _by_role(registry: dict[str, Any]) -> dict[str, str]:
    """The first entry of the registry of each role.

    An entry without a mode chats: that is what the layer says of a model whose
    kind it does not know.
    """
    found: dict[str, str] = {}
    for name in sorted(registry or {}):
        entry = registry[name] or {}
        mode = str(entry.get("mode") or "").strip() or "chat"
        if mode in ROLES and mode not in found:
            found[mode] = name
    return found


def roles(registry: dict[str, Any] | None = None) -> Roles:
    """The roles of the agent: the file of the user first, the registry after."""
    if registry is None:
        from models_access.config import settings as layer_settings

        registry = layer_settings().models or {}
    written = _written()
    found = _by_role(registry)

    def pick(role: str) -> str:
        given = str(written.get(role) or "").strip()
        return given or found.get(role, "")

    return Roles(embedding=pick("embedding"), rerank=pick("rerank"), chat=pick("chat"))


def write_roles(given: dict[str, Any]) -> Path:
    """The roles of the user are written down. The empty ones are left out."""
    payload = {}
    for role in ROLES:
        value = str(given.get(role) or "").strip()
        if value:
            payload[role] = value
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return path


def index_path() -> Path:
    """The file of the index: the chunks of the documents and their vectors."""
    return home() / "index.db"
