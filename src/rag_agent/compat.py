"""The door to the model layer: the only module that knows `model-access`.

The layer owns the models: it holds the registry, it resolves the names, it
finds the keys, it retries, it prices. This module reads the registry and
hands the parameters of a model back to the layer **unchanged**.

What the layer does not have is added here, in the agent, and never in the
layer:

- a **deadline**: the layer has no timeout, so a call that hangs hangs the user;
- **batches**: the layer sends every text in one call, so a whole index would
  be one huge request;
- a **price when the layer has none**: the layer says `priced=False`, and the
  agent says "unknown" instead of a zero;
- **one call surface**: `embed`, `rerank` and `complete` all answer with the
  same `Usage`;
- **the count of the tokens**: the words of the tokenizer live in the layer, so
  the count is asked at this door and not taken on the side.

The layer is read, never written: this module never touches the settings file
of the layer, and never changes the code of the layer.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import yaml
from models_access.backends import LiteLLMBackend, has_price
from models_access.config import settings as layer_settings
from models_access.config import settings_path as layer_settings_path
from models_access.dashscope import VENDOR, embed_face, rerank_face
from models_access.env import load_env
from models_access.gateway import ModelGateway
from models_access.litellm import litellm_module
from models_access.prices import mode_of
from models_access.provider import family_of, provider_of
from models_access.settings import effective_for

from rag_agent.protocols import Ranked, Stream, Usage

ROLES = ("embedding", "rerank", "chat", "vision")
"""The roles of the models. A model of the registry has one of them."""

VISION = "vision"
"""The role of the model that sees a picture.

The layer does not know this role: the layer knows a model that chats, one
that embeds and one that reranks. An entry that says `mode: vision` is a
model that chats and is also asked to look at a picture — the agent asks it
with a picture in the message, and the layer sends it as it is.
"""

DEFAULT_BATCH = 32
"""How many texts are sent to the model at once."""

DEFAULT_TIMEOUT = 60.0
"""How long a call of a model may take before the agent gives up on it."""

ENCODING = "o200k_base"
"""The encoding the agent counts the tokens with.

It is the encoding the models of OpenAI use, and the one the libraries of the
trade count with. It is a standard and not a model: the same book is cut the
same way in every room, whatever model reads it.
"""


@lru_cache(maxsize=1)
def counter() -> Callable[[str], int]:
    """The one who counts the tokens: the tokenizer of the industry.

    The words of the tokenizer live in the layer — litellm ships the file of
    the encoding — so the count needs no key and no network, and is the same
    in every room.
    """
    litellm_module()
    """The layer's way in: it silences litellm and keeps the price table local."""

    tokenizer = cast(Any, importlib.import_module("litellm.rust_bridge.tokenizer"))
    """The bridge of litellm where the encodings live. It is asked by name:
    the agent does not import litellm on its own, the layer does."""

    encoding = tokenizer.get_encoding(ENCODING)

    def count(text: str) -> int:
        """How many tokens the text is worth."""
        return len(encoding.encode(text)) if text else 0

    return count


class MissingModelError(RuntimeError):
    """The role has no model. The registry does not have one of that kind."""


class ModelTimeout(RuntimeError):
    """The model did not answer in time. The agent went on without it."""


class ModelFailure(RuntimeError):
    """The model did not answer at all.

    The layer says why — a key that is not there, a relay that is down, a
    model that refuses the question. The agent says it in its own words: the
    failure of the layer is a failure of the agent, and a user should read a
    sentence and not a stack of somebody else's library.
    """


@dataclass(frozen=True)
class ModelSpec:
    """A model of the registry, as the agent sees it.

    There is no key in here: the key belongs to the layer, and the layer is
    the one that uses it.
    """

    role: str
    name: str
    """The name of the entry in the registry of the layer."""
    model: str
    """The name of the model itself, the one the layer calls."""
    family: str
    """The vendor of the model, by its name."""
    protocol: str
    """The protocol it is called with: openai or anthropic."""
    declared_mode: str
    """The mode the registry says, if it says one."""
    supports: tuple[str, ...]
    """The roles this model can do. Empty when it can do nothing."""
    priced: bool
    """False when the model has no price: the money of its calls is unknown."""
    kwargs: dict[str, Any]
    """The parameters of the model, without any key."""
    endpoint: str = ""
    """The address of the model. It is the one of the layer, unchanged."""
    reasoning: str = ""
    """The thinking budget of the model, in the words of its provider."""
    retries: int = 0
    """How many times the layer tries a call of the model."""
    cache: str = ""
    """The cache marks of the request, as the layer reads them."""
    alias_config: str = ""
    """The file of the aliases of the model, if it has one."""


def registry() -> dict[str, dict[str, Any]]:
    """The registry of the layer: the entries of the models, read only.

    The layer reads three modes and drops the others: an entry that says
    `mode: vision` is a chat model for the layer, and the agent would not see
    that it is the one that sees. The file of the layer is read again here,
    only for that one field: the agent is the one who knows the role.
    """
    entries = dict(layer_settings().models or {})
    for name, mode in _declared_modes().items():
        entry = entries.get(name)
        if entry is not None and not entry.get("mode"):
            entry["mode"] = mode
    return entries


def _declared_modes() -> dict[str, str]:
    """The modes that the file of the layer says, one entry at a time.

    The file is read as it is written: the layer drops a mode it does not
    know, and the agent needs to know that an entry is the one that sees.
    """
    try:
        raw = yaml.safe_load(Path(settings_path()).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        """A file that cannot be read says nothing: the modes stay the ones of the layer."""
        return {}
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict):
        return {}
    found: dict[str, str] = {}
    for name, entry in models.items():
        if not isinstance(entry, dict):
            continue
        mode = str(entry.get("mode") or "").strip()
        if mode:
            found[str(name)] = mode
    return found


def catalogue() -> dict[str, list[dict[str, Any]]]:
    """Every entry of the registry, by the role it can do, with what is known of it.

    The page shows this list, and the page may only choose from it: a name
    that the registry does not have is not a model, and a name that the layer
    cannot use for a role on its own protocol face is not an option for it.
    """
    models = Models()
    found: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLES}
    for name in sorted(models.registry):
        entry = models.entry(name)
        declared = str(entry.get("mode") or "").strip()
        try:
            spec = models.spec_of(name, declared or "chat")
        except Exception:  # noqa: BLE001 - an entry that cannot be read is not an option
            continue
        for role in spec.supports:
            found[role].append(
                {
                    "name": name,
                    "model": spec.model,
                    "family": spec.family,
                    "protocol": spec.protocol,
                    "priced": spec.priced,
                    "declared": declared or spec.declared_mode,
                }
            )
    return found


def entry_of_model(
    model: str,
    entries: dict[str, dict[str, Any]] | None = None,
    saved: Any = None,
) -> str:
    """The name of the entry of the registry that calls the model with that name.

    A collection remembers the model that made its vectors, and the registry
    is written in the names of the entries. The entry is found by the model
    behind it, and the model behind an entry is what the layer resolves it
    to — the layer's own settings may point an entry at another model.

    An entry that embeds wins: only that one may make the vectors.
    """
    if not model:
        return ""
    entries = entries if entries is not None else registry()
    settings = saved if saved is not None else layer_settings()
    found: str = ""
    for name, entry in sorted(entries.items()):
        if model not in _names_of_entry(name, entry, settings):
            continue
        if not found:
            found = name
        if str((entry or {}).get("mode") or "") == "embedding":
            return name
    return found


def _names_of_entry(name: str, entry: dict[str, Any], saved: Any) -> set[str]:
    """The names a model of the registry may be called by.

    The name the entry says, and the name the layer resolves it to: the two
    may differ, and the collection remembers the one that was really called.
    """
    names = {str((entry or {}).get("model_name") or "")}
    with contextlib.suppress(Exception):
        """A registry that cannot be resolved is a registry as it is written."""
        resolved = effective_for(name, saved, entry or {})
        names.add(str((resolved or {}).get("model_name") or ""))
    return names


def settings_path() -> Any:
    """The file of the layer that holds its registry.

    The path is told to the user, and the file is never written by the agent:
    the layer owns it, and the user may change it.
    """
    return layer_settings_path()


def _supports(mode: str, family: str, protocol: str, api_base: str) -> tuple[str, ...]:
    """The roles a model of the registry can do.

    The Anthropic protocol has no embeddings and no rerank — unless the layer
    can move the model to a face of its gateway that has them. A gateway of
    the DashScope family has both, and the layer knows the way to them.

    A model that sees is a model that chats with a picture in the message:
    every protocol of the layer can carry one, so the role is the only thing
    that says what the entry is for.
    """
    if mode == "embedding":
        allowed = protocol != "anthropic" or (family == VENDOR and bool(embed_face(api_base)))
        return ("embedding",) if allowed else ()
    if mode == "rerank":
        allowed = protocol != "anthropic" or (family == VENDOR and bool(rerank_face(api_base)))
        return ("rerank",) if allowed else ()
    if mode == VISION:
        return (VISION,)
    return ("chat",)


def _without_key(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The parameters of a model, without the key. The spec is shown to people."""
    return {name: value for name, value in kwargs.items() if name != "api_key"}


def _batches(texts: list[str], size: int) -> list[list[str]]:
    """The texts, in groups of `size`. The layer sends them all in one call."""
    size = max(1, size)
    return [texts[start : start + size] for start in range(0, len(texts), size)]


def _usage(cost: float | None, tokens: int, priced: bool, model: str, ms: float = 0.0) -> Usage:
    """What a call used. A model without a price says the money is unknown."""
    return Usage(cost=cost if priced else None, tokens=tokens, priced=priced, model=model, ms=ms)


def _too_many(error: Exception) -> bool:
    """The model says the group was too big for it: the words of the complaint."""
    text = str(error).lower()
    return "batch" in text and any(
        word in text for word in ("too large", "invalid", "larger than", "exceed", "limit", "too many")
    )


class Model:
    """One model of one role, seen from the agent.

    Every call goes to the layer. The deadline, the batches and the price that
    the layer does not have are added here.
    """

    def __init__(
        self, spec: ModelSpec, resolved: dict[str, Any], timeout: float = 0.0, batch: int = DEFAULT_BATCH
    ) -> None:
        self.spec = spec
        self.timeout = timeout
        self.batch = batch
        self._resolved = resolved
        self._backend = LiteLLMBackend(
            resolved["model_name"],
            model_kwargs=resolved["model_kwargs"],
            litellm_config=resolved.get("litellm_config", ""),
            reasoning_effort=resolved.get("reasoning_effort", ""),
            set_cache_control=resolved.get("set_cache_control", "") or None,
            max_retries=int(resolved.get("max_retries", 3) or 0),
        )

    @property
    def priced(self) -> bool:
        """False when the model has no price: the money of its calls is unknown."""
        return bool(self.spec.priced)

    def embed(self, texts: list[str]) -> tuple[list[list[float]], Usage]:
        """The vector of every text, in the order of the texts.

        The texts go to the layer in batches: the layer sends them all in one
        call, and a whole index in one request is a request that fails.
        """
        if not texts:
            return [], _usage(0.0, 0, self.priced, self.spec.model)
        vectors: list[list[float]] = []
        usage = _usage(0.0, 0, self.priced, self.spec.model)
        for group in _batches(texts, self.batch):
            found, spent = self._embed_group(group)
            vectors += found
            usage = usage + spent
        return vectors, usage

    def _embed_group(self, group: list[str]) -> tuple[list[list[float]], Usage]:
        """The vectors of a group of texts, and what the call of it cost.

        A model that holds fewer texts than the group is asked again with
        half of it: the layer does not know the limit of the model, and the
        agent finds it out the hard way — once, and then it remembers it.
        """
        started = time.perf_counter()
        try:
            result = self._call(self._backend.embed, group)
        except Exception as error:
            if len(group) <= 1 or not _too_many(error):
                raise
            half = max(1, len(group) // 2)
            self.batch = min(self.batch, half)
            first, spent = self._embed_group(group[:half])
            second, more = self._embed_group(group[half:])
            return first + second, spent + more
        elapsed = (time.perf_counter() - started) * 1000.0
        return list(result.vectors), _usage(result.cost, result.tokens, self.priced, self.spec.model, elapsed)

    def rerank(self, query: str, documents: list[str]) -> tuple[list[Ranked], Usage]:
        """The documents, the best first."""
        if not documents:
            return [], _usage(0.0, 0, self.priced, self.spec.model)
        started = time.perf_counter()
        result = self._call(self._backend.rerank, query, list(documents))
        elapsed = (time.perf_counter() - started) * 1000.0
        ranked = [Ranked(index=int(item.index), score=float(item.score)) for item in result.results]
        usage = _usage(result.cost, result.tokens, self.priced, self.spec.model, elapsed)
        return ranked, usage

    def complete(self, messages: list[dict[str, Any]]) -> tuple[str, Usage]:
        """The answer of the model, and what it cost."""
        gateway = ModelGateway(self._backend)
        started = time.perf_counter()
        text = self._call(gateway.complete, list(messages))
        elapsed = (time.perf_counter() - started) * 1000.0
        priced = bool(gateway.priced)
        usage = _usage(gateway.total_cost, int(gateway.total_tokens), priced, self.spec.model, elapsed)
        return str(text or ""), usage

    def stream(self, messages: list[dict[str, Any]]) -> Stream:
        """The answer as it arrives: the pieces of the text.

        The cost of the call is known when the last piece has come, and it is
        read from the stream then. A stream that was not read to the end has
        no cost to say — the call may still be running.
        """
        gateway = ModelGateway(self._backend)
        started = time.perf_counter()

        def pieces() -> Iterator[str]:
            for event in gateway.query_stream(list(messages)):
                if event.type == "text" and event.content:
                    yield event.content
            elapsed = (time.perf_counter() - started) * 1000.0
            stream.usage = _usage(
                gateway.total_cost,
                int(gateway.total_tokens),
                bool(gateway.priced),
                self.spec.model,
                elapsed,
            )

        stream = Stream(pieces())
        return stream

    def _call(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        """The call of the layer, with a deadline the layer does not have.

        The layer has no timeout. A call that hangs would hang the user, so
        the call is made in a thread and waited for no longer than the
        deadline. A thread cannot be killed: the call may still finish, and
        still cost money, after the agent has given up on it.

        A call that fails is the layer's failure, and the agent says it in
        its own words: the reason is kept, the stack of somebody else's
        library is not.
        """
        if not self.timeout:
            return self._guarded(function, *args, **kwargs)
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["value"] = function(*args, **kwargs)
            except BaseException as error:  # noqa: BLE001 - the error is given back to the caller
                box["error"] = error

        thread = threading.Thread(target=run, daemon=True, name="rag-agent-model")
        thread.start()
        thread.join(self.timeout)
        if "error" in box:
            raise self._failure(box["error"]) from box["error"]
        if "value" not in box:
            raise ModelTimeout(f"the model {self.spec.model} did not answer within {self.timeout:g}s")
        return box["value"]

    def _guarded(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        """The call of the layer, and the failure of it in the words of the agent."""
        try:
            return function(*args, **kwargs)
        except ModelTimeout:
            raise
        except Exception as error:  # noqa: BLE001 - the failure of the layer is the failure of the agent
            raise self._failure(error) from error

    def _failure(self, error: BaseException) -> ModelFailure:
        """The failure of the layer, said in the words of the agent."""
        what = str(error).strip() or error.__class__.__name__
        return ModelFailure(f"the model {self.spec.model} did not answer: {what}")


class Models:
    """The models of the three roles, and the doors to them.

    The names are the names of the entries of the registry of the layer. The
    layer turns them into a model, an address and a key; the agent never sees
    the key.
    """

    def __init__(
        self,
        embedding: str = "",
        rerank: str = "",
        chat: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        batch: int = DEFAULT_BATCH,
        saved: Any = None,
        judge: str = "",
        vision: str = "",
        compress: str = "",
    ) -> None:
        self.embedding = embedding
        self.rerank = rerank
        self.chat = chat
        self.vision = vision
        """The entry of the model that sees a picture. Empty when nobody pinned one."""
        self.judge = judge
        """The entry the user pinned to judge the answers. Empty when nobody did."""
        self.compress = compress
        """The entry the user pinned to compress the talk. Empty when nobody did."""
        self.timeout = timeout
        self.batch = batch
        self.saved = saved if saved is not None else layer_settings()
        """The settings of the layer: the registry of the models, and the session."""
        self.registry: dict[str, dict[str, Any]] = registry() if saved is None else dict(saved.models or {})

    def entry(self, name: str) -> dict[str, Any]:
        """The entry of the registry of a model."""
        return self.registry.get(name) or {}

    def of(self, role: str) -> str:
        """The name of the entry of a role."""
        return {
            "embedding": self.embedding,
            "rerank": self.rerank,
            "chat": self.chat,
            "vision": self.vision,
            "compress": self.compress,
        }.get(role, "")

    def spec(self, role: str) -> ModelSpec:
        """What the agent sees of the model of a role."""
        name = self.of(role)
        if not name:
            raise MissingModelError(f"the agent has no model of the role '{role}'")
        return self.spec_of(name, role)

    def spec_of(self, name: str, role: str = "chat") -> ModelSpec:
        """What the agent sees of the model of a name of the registry.

        The name is given, so that a caller may ask about an entry it did
        not choose: the page asks about every entry there is.
        """
        entry = self.entry(name)
        resolved = effective_for(name, self.saved, entry)
        api_base = str((resolved.get("model_kwargs") or {}).get("api_base") or "")
        model = str(resolved["model_name"])
        family = family_of(model)
        protocol = provider_of(model, api_base)
        declared = str(resolved.get("mode") or "")
        mode = declared if declared == VISION else mode_of(model, declared)
        return ModelSpec(
            role=role,
            name=name,
            model=model,
            family=family,
            protocol=protocol,
            declared_mode=declared,
            supports=_supports(mode, family, protocol, api_base),
            priced=bool(has_price(model)),
            kwargs=_without_key(resolved.get("model_kwargs") or {}),
            endpoint=api_base,
            reasoning=str(resolved.get("reasoning_effort") or ""),
            retries=int(resolved.get("max_retries", 0) or 0),
            cache=str(resolved.get("set_cache_control") or ""),
            alias_config=str(resolved.get("litellm_config") or ""),
        )

    def model(self, role: str) -> Model:
        """The model of a role, ready to be called.

        The keys of the layer are put into the environment here, and not
        before: a command that only reads the registry must not touch them.
        """
        name = self.of(role)
        if not name:
            raise MissingModelError(f"the agent has no model of the role '{role}'")
        return self.model_named(name, role)

    def model_named(self, name: str, role: str = "chat") -> Model:
        """The model of a name of the registry, ready to be called."""
        spec = self.spec_of(name, role)
        if role not in spec.supports:
            raise MissingModelError(_why_not(spec))
        load_env()
        resolved = effective_for(name, self.saved, self.entry(name))
        return Model(spec, resolved, timeout=self.timeout, batch=self.batch)

    def embedder(self) -> Model:
        """The model that turns a text into a vector."""
        return self.model("embedding")

    def reranker(self) -> Model | None:
        """The model that puts the documents in order, if there is one.

        There may be none: the agent then recalls by the vector alone.
        """
        if not self.rerank:
            return None
        try:
            return self.model("rerank")
        except MissingModelError:
            return None

    def chatter(self) -> Model:
        """The model that writes the answer."""
        return self.model("chat")

    def compressor(self) -> Model:
        """The model that compresses the talk of the questions.

        The compression is a job of its own: the state of the talk is written
        by a model, and the model that writes the answer need not be it. The
        user pins it with `config set compress NAME`, and the user wins; a
        name that the registry does not have is said so, and not guessed.
        """
        if not self.compress:
            """Nobody pinned one: the model that writes the answer does the work."""
            return self.chatter()
        if self.compress not in self.registry:
            """The name the user pinned is not an entry of the registry."""
            raise MissingModelError(f"the entry {self.compress} is not in the registry of the layer")
        return self.model_named(self.compress, "chat")

    def compressor_name(self) -> str:
        """The name of the entry that compresses the talk.

        It is the name of the writer when nobody pinned another one: the
        compression is then the work of the model that writes the answer.
        """
        return self.compress or self.chat

    def vision_model(self) -> Model | None:
        """The model that sees a picture, if there is one.

        There may be none: the agent then reads the words of a document and
        leaves the mark of its figures where they stand.
        """
        if not self.vision:
            return None
        try:
            return self.model(VISION)
        except MissingModelError:
            return None

    def judge_model(self, generator: str = "") -> tuple[Model | None, str]:
        """The model that judges the answers, and what to say of it.

        A model that grades its own words is not a judge: the judge is never
        the entry that wrote the answer. The user may pin one with
        `config set judge NAME`; otherwise the first other entry of the
        registry that chats is taken.

        The judge is of another family than the writer when the registry has
        one, and the second part of the answer says whether it is: a judge of
        the same family is the model telling itself that it is right, and the
        number has to be read with that in mind.
        """
        writer = self.chat
        name = self.judge
        if name and name == writer:
            raise MissingModelError("the judge is the model that writes the answer: a model does not judge itself")
        if not name:
            name = self._another_chatter(writer)
            if not name:
                return None, ""
        family = self._family_of(name)
        note = ""
        writer_model = self._model_name_of(writer)
        judge_model = self._model_name_of(name)
        if writer_model and judge_model and writer_model == judge_model:
            """The same weights behind another name: this is the model judging itself."""
            note = (
                f"the judge {name} is the same model as the one that writes the answer "
                f"({writer_model}), reached by another protocol"
            )
        elif generator and family and family == generator:
            note = f"the judge {name} is of the family {family}, the same as the model that writes the answer"
        return self.model_named(name, "chat"), note

    def _another_chatter(self, writer: str) -> str:
        """The first entry of the registry that chats, and is not the writer."""
        for name in sorted(self.registry):
            if name == writer:
                continue
            declared = str(self.entry(name).get("mode") or "").strip()
            if declared and declared != "chat":
                """An entry that says what it does is not asked to do something else."""
                continue
            try:
                spec = self.spec_of(name, "chat")
            except Exception:  # noqa: BLE001 - an entry that cannot be read is not a judge
                continue
            if "chat" not in spec.supports:
                continue
            return name
        return ""

    def _family_of(self, name: str) -> str:
        """The family of an entry of the registry: the vendor of the model."""
        try:
            return self.spec_of(name, "chat").family
        except Exception:  # noqa: BLE001 - a name that cannot be read has no family
            return ""

    def _model_name_of(self, name: str) -> str:
        """The model behind an entry of the registry, without the protocol.

        The prefix of a name says the relay, not the model: two entries may
        reach the same model by two roads, and a judge that is the writer
        behind another name is still the writer.
        """
        try:
            return str(self.spec_of(name, "chat").model).rsplit("/", 1)[-1]
        except Exception:  # noqa: BLE001 - a name that cannot be read has no model
            return ""


def _why_not(spec: ModelSpec) -> str:
    """Why a model of the registry cannot do the role it was asked for."""
    if spec.declared_mode == "embedding" or spec.declared_mode == "rerank":
        return (
            f"the entry {spec.name} is a {spec.protocol}-protocol {spec.declared_mode} model, "
            f"and the layer has no {spec.declared_mode} on that face"
        )
    return f"the entry {spec.name} cannot be used as a {spec.role} model"
