"""The log of the agent: one line for every stage, and nothing that is secret.

Two shapes: a line of text for people, and a line of JSON for a machine
(`RAG_AGENT_LOG=json`). The question itself is not written down: only how
long it was and a short name of it. A log is where secrets leak from, and
the agent has no secret to keep — but it has the words of the user, and
those stay out of the log.

The log goes to the error stream: the answer of the agent goes to the
standard stream, and the two do not mix.

`RAG_AGENT_LOG` says what to do: `json` for a line of JSON, `off` for
nothing, and anything else (or nothing at all) for a line of text.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any

ENV = "RAG_AGENT_LOG"
"""The word that says how the log is written."""

JSON = "json"
"""The shape of the log when a machine reads it."""

OFF = ("off", "none", "0", "quiet")
"""The words that turn the log off."""


def mode() -> str:
    """The shape of the log: json when the user asks for it, text otherwise."""
    return (os.environ.get(ENV) or "").strip().lower()


def on() -> bool:
    """Whether anything is written down at all."""
    return mode() not in OFF


def name_of(text: str) -> str:
    """A short name of a text, so that two logs of the same question match.

    The name is a digest, not the text: the log says which question it is
    about without writing the question down.
    """
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:6]


def log(event: str, **fields: Any) -> None:
    """One line of the log."""
    if not on():
        return
    if mode() == JSON:
        print(json.dumps({"event": event, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)
        return
    parts = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"{event} {parts}".strip(), file=sys.stderr, flush=True)
