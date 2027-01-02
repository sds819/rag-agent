"""The roles of the models: the one that embeds, the one that reranks, the one
that chats, the one that sees.

The agent does not keep a list of models of its own. It asks the registry of the
layer for a model of a role: an entry that says `mode: embedding` is the entry
that embeds. The user may pin one with a file of their own, and then the user wins.

    ~/.rag-agent/settings.yaml

    embedding: QIANWEN_TEXT_EMBEDDING
    rerank: QIANWEN_TEXT_RERANKER
    chat: MiniMax-M2.5
    vision: QWEN_VL_MAX

This module knows nothing of the layer: the registry is given to it. The one
that reads the layer is `compat`, and it is the only one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROLES = ("embedding", "rerank", "chat", "vision")
"""The roles of the models. A model of the registry has one of them."""

COLLECTION = "collection"
"""The key of the setting that says which collection of the index is used.

A collection is bound to the model that made its vectors, so two knowledge
bases, or two embedding models, are two collections. The setting says which
one the commands reach for when they are not told.
"""

JUDGE = "judge"
"""The key of the setting that says which model judges the answers.

The judge is the model that reads an answer and the pieces it was written
from, and says which claims of it stand behind them. It is not a role of the
agent: the agent does not judge, the measure does — and the measure asks for
it, because it costs money.
"""

COMPRESS = "compress"
"""The key of the setting that says which model compresses the talk.

The compression of a talk is a job of its own: the state of the talk is
written by a model, and the model that writes the answer need not be it. The
user pins one here, and the user wins; nobody pins one, and the model that
writes the answer compresses the talk too.
"""

KNOBS = ("top_k", "top_n", "weights", "mmr_lambda", "ocr_dpi", "ocr_confidence")
"""The numbers the user may pin.

The defaults are good; a different corpus, or a different question, may want
another. The numbers are written in the file of the user, and the commands
read them before their own defaults: the user wins, as with the roles.

The numbers of the search are the first four; the fifth is the way a page of
a picture is drawn — the dots an inch of it is worth — and the program of the
machine reads the dots; the sixth is the share of the words that have to be
sure of themselves, and the words that are not are marked as guesses (§7.3).
"""

PROGRAMS = ("ocr_program",)
"""The programs of the machine the user may name.

The OCR program is a program of the machine (like the office that reads the
old files), and the machine keeps its programs in the bin of its
environments. The agent looks in those bins. The user may still name the
program: the path is written in the file of the user, and that path is asked
for first. The user wins, as with the roles and the numbers.
"""

REREAD = "reread"
"""The key of the setting that says whether the door is open.

The door is the reader at the door: the model that sees is asked about the
doubtful places of a page, and it costs money. The door is shut by default
(§7.3): the user opens it with `config set reread true`.
"""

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
    """The names of the registry entries of the four roles."""

    embedding: str = ""
    rerank: str = ""
    chat: str = ""
    vision: str = ""
    candidates: dict[str, list[str]] = field(default_factory=dict)
    """Every entry that could do a role, the best one first.

    The user may pin another one: the candidates are what the command shows.
    """

    def of(self, role: str) -> str:
        """The name of the entry of a role."""
        return getattr(self, role, "") if role in ROLES else ""

    def options(self, role: str) -> list[str]:
        """The entries that could do a role, the chosen one first."""
        chosen = self.of(role)
        others = [name for name in self.candidates.get(role, []) if name != chosen]
        return [chosen, *others] if chosen else others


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


def _mode_of(entry: Any) -> str:
    """What an entry of the registry does.

    An entry without a mode chats: that is what the layer says of a model whose
    kind it does not know. An entry that says a mode the agent does not know
    does nothing: the agent does not guess.
    """
    mode = str((entry or {}).get("mode") or "").strip() or "chat"
    return mode


def candidates_by_role(registry: dict[str, Any] | None) -> dict[str, list[str]]:
    """Every entry of the registry that could do a role, the best one first."""
    found: dict[str, list[str]] = {role: [] for role in ROLES}
    for name in sorted(registry or {}):
        mode = _mode_of((registry or {})[name])
        if mode in ROLES:
            found[mode].append(name)
    return found


def _by_role(registry: dict[str, Any] | None) -> dict[str, str]:
    """The first entry of the registry of each role."""
    return {role: names[0] for role, names in candidates_by_role(registry).items() if names}


def roles(registry: dict[str, Any]) -> Roles:
    """The roles of the agent: the file of the user first, the registry after.

    The registry is given: this module does not read the layer.
    """
    written = _written()
    found = _by_role(registry)

    def pick(role: str) -> str:
        given = str(written.get(role) or "").strip()
        return given or found.get(role, "")

    return Roles(
        embedding=pick("embedding"),
        rerank=pick("rerank"),
        chat=pick("chat"),
        vision=pick("vision"),
        candidates=candidates_by_role(registry),
    )


def write_roles(given: dict[str, Any]) -> Path:
    """The roles of the user are written down.

    A role that is not in `given` keeps what it had: setting one role does
    not unpin the others. A role that is in `given` and is empty is unpinned.
    """
    return _write(given)


def _write(given: dict[str, Any]) -> Path:
    """Any setting of the user is written down.

    The same rules for every key: a key that is not in `given` keeps what it
    had, and a key that is given and is empty is unpinned. Writing one thing
    never writes another thing away.
    """
    payload = dict(_written())
    for name, value in given.items():
        text = str(value or "").strip()
        if text:
            payload[name] = text
        else:
            payload.pop(name, None)
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return path


def collection() -> str:
    """The collection the user pinned, or nothing.

    Nothing means the commands use the default collection. A pinned collection
    is the blue-green switch: the old collection stays in the index, and only
    the setting says which one is in use.
    """
    return str(_written().get(COLLECTION) or "").strip()


def write_collection(name: str) -> Path:
    """The collection in use is written down. An empty name unpins it."""
    return _write({COLLECTION: name})


def judge() -> str:
    """The judge the user pinned, or nothing.

    Nothing means the measure looks for one itself: a model of the registry
    that is not the model that writes the answer.
    """
    return str(_written().get(JUDGE) or "").strip()


def write_judge(name: str) -> Path:
    """The judge is written down. An empty name unpins it."""
    return _write({JUDGE: name})


def compress() -> str:
    """The model the user pinned to compress the talk, or nothing.

    Nothing means the model that writes the answer compresses the talk too:
    that is the work it has always done, and it costs nothing extra.
    """
    return str(_written().get(COMPRESS) or "").strip()


def write_compress(name: str) -> Path:
    """The model that compresses the talk is written down. An empty name unpins it."""
    return _write({COMPRESS: name})


def reread() -> bool:
    """Whether the door is open: whether the doubtful places are read again.

    The door is shut by default: the reading of a document costs nothing but
    the time of the program of the machine, and the model that sees is asked
    only when the user opens the door (§7.3).
    """
    return str(_written().get(REREAD) or "").strip().lower() in ("true", "yes", "on", "1")


def write_reread(open_door: bool) -> Path:
    """The door is opened, or shut. The setting of the user is written down."""
    return _write({REREAD: "true" if open_door else ""})


def numbers() -> dict[str, Any]:
    """The numbers the user pinned.

    A number that is not a number is not pinned: the default is used. The
    file of the user does not get to break the shape of the search.
    """
    written = _written()
    out: dict[str, Any] = {}
    for name in ("top_k", "top_n"):
        raw = str(written.get(name) or "").strip()
        if not raw:
            continue
        try:
            out[name] = max(1, int(raw))
        except ValueError:
            continue
    raw = str(written.get("weights") or "").strip()
    if raw:
        try:
            values = [float(part.strip()) for part in raw.split(",") if part.strip()]
        except ValueError:
            values = []
        if len(values) == 2 and all(value >= 0 for value in values):
            out["weights"] = values
    raw = str(written.get("mmr_lambda") or "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = -1.0
        if 0.0 <= value <= 1.0:
            out["mmr_lambda"] = value
    raw = str(written.get("ocr_dpi") or "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if 72 <= value <= 600:
            """A page that is drawn with too few dots has no words in it, and
            one that is drawn with too many is a picture of nothing but dust."""
            out["ocr_dpi"] = value
    raw = str(written.get("ocr_confidence") or "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if 0.0 < value <= 1.0:
            """A share of the words that have to be sure of themselves: a share
            that is not a share is not pinned, and the default is used."""
            out["ocr_confidence"] = value
    return out


def write_knob(name: str, value: Any) -> Path:
    """A number of the search, or the path of a program, is written down.

    An empty value unpins it.
    """
    return _write({name: value})


def programs() -> dict[str, str]:
    """The paths of the programs the user pinned.

    A path that is not written is not pinned: the machine is asked the way
    it was asked before. The file of the user does not get to break the
    reading of a scan.
    """
    written = _written()
    out: dict[str, str] = {}
    for name in PROGRAMS:
        raw = str(written.get(name) or "").strip()
        if raw:
            out[name] = raw
    return out


def index_path() -> Path:
    """The file of the index: the chunks of the documents and their vectors."""
    return home() / "index.db"


USER = "user"
"""The source of a role that the file of the user pinned."""

REGISTRY = "registry"
"""The source of a role that the registry of the layer offers."""

NONE = "none"
"""The source of a role that nobody offers."""

DEFAULT = "default"
"""The source of a number that the user did not pin: the built-in one."""


def sources(registry: dict[str, Any]) -> dict[str, str]:
    """Where the model of every role comes from.

    The file of the user comes first: the user wins. The registry is what is
    left when the user has not said. A role that nobody offers says so.
    """
    written = _written()
    found = _by_role(registry)
    out: dict[str, str] = {}
    for role in ROLES:
        if str(written.get(role) or "").strip():
            out[role] = USER
        elif found.get(role):
            out[role] = REGISTRY
        else:
            out[role] = NONE
    return out


def describe(registry: dict[str, Any] | None = None, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """The configuration of the agent, and the source of every part of it.

    A setting without a source is a guess: the user wants to know which layer
    decided, so that a wrong answer can be put where it belongs.
    """
    the_registry = registry or {}
    chosen = roles(the_registry)
    from_layer = sources(the_registry)
    pinned = collection()
    config_judge = judge()
    pinned_compress = compress()
    pinned_numbers = numbers()
    pinned_programs = programs()
    base = dict(defaults or {})
    return {
        "home": str(home()),
        "settings": str(settings_path()),
        "settings_exists": settings_path().exists(),
        "index": str(index_path()),
        "collection": {"name": pinned, "source": USER if pinned else NONE},
        "judge": {"name": config_judge, "source": USER if config_judge else NONE},
        "compress": {
            "name": pinned_compress or chosen.of("chat"),
            "source": USER if pinned_compress else from_layer.get("chat", NONE),
        },
        "roles": {role: {"name": chosen.of(role), "source": from_layer[role]} for role in ROLES},
        "candidates": {role: chosen.options(role) for role in ROLES},
        "knobs": {
            name: {
                "value": pinned_numbers.get(name, base.get(name)),
                "source": USER if name in pinned_numbers else DEFAULT,
            }
            for name in KNOBS
        },
        "programs": {
            name: {"value": pinned_programs.get(name, ""), "source": USER if name in pinned_programs else NONE}
            for name in PROGRAMS
        },
    }
