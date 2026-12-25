"""The compression has a model of its own: the one the user pinned.

The compression of a talk is a job of its own: the state of the talk is
written by a model, and the model that writes the answer need not be it. The
user pins one with `config set compress NAME`, and the user wins; nobody pins
one, and the model that writes the answer does the work, as it always did.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from rag_agent import agent, cli, compat, config, memory
from rag_agent.protocols import Usage
from rag_agent.retrieve import Passage, Retriever

REGISTRY = {
    "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
    "B_CHAT": {"model_name": "openai/b", "mode": "chat"},
    "C_EMBED": {"model_name": "openai/c", "mode": "embedding"},
}
"""The registry of the test: two models that chat, and one that embeds."""


class _Writer:
    """A model that writes, and says how often it was asked."""

    def __init__(self, answer: str = "an answer") -> None:
        self.answer = answer
        self.calls = 0
        self.messages: list[dict] = []

    def complete(self, messages: list[dict]) -> tuple[str, Usage]:
        """The words it was asked for, and the money of the call."""
        self.calls += 1
        self.messages = list(messages)
        return self.answer, Usage(cost=0.0, tokens=10, model="fake")


class _Fixed(Retriever):
    """A search that always gives the same piece."""

    def __init__(self) -> None:
        super().__init__(None, None)

    def retrieve(self, question):
        return [Passage(source="a.md", ordinal=0, title="", text="the words", score=1.0, identifier="c7f3a2")]


def _talk(count: int) -> memory.Memory:
    """A talk of so many turns: enough for the compression to be due."""
    talk = memory.Memory()
    for at in range(count):
        talk.add(f"question {at}", f"answer {at}")
    return talk


def test_the_compression_is_done_by_the_model_of_the_compression():
    """The job of the compression is given to the model of the role."""
    writer = _Writer("the answer")
    compressor = _Writer("goal: know the schema")

    agent.RagAgent(_Fixed(), writer, talk=_talk(memory.KEEP + memory.EVERY), compressor=compressor).ask("a question")

    assert compressor.calls == 1
    """The compressor was asked for the state of the talk."""
    assert writer.calls == 1
    """The writer was asked for the answer, and for nothing else."""


def test_nobody_pinned_a_compressor_and_the_writer_does_the_compression():
    """The old way: the model that writes the answer compresses the talk too."""
    writer = _Writer("goal: know the schema")

    agent.RagAgent(_Fixed(), writer, talk=_talk(memory.KEEP + memory.EVERY)).ask("a question")

    assert writer.calls == 2
    """One for the state of the talk, one for the answer."""


def test_the_account_of_the_run_names_the_model_that_compressed():
    """The compression is a job of its own: the user should know who did it."""
    writer = _Writer("the answer")
    compressor = _Writer("goal: know the schema")
    compressor.spec = SimpleNamespace(name="B_CHAT")

    answer = agent.RagAgent(_Fixed(), writer, talk=_talk(memory.KEEP + memory.EVERY), compressor=compressor).ask(
        "a question"
    )

    assert answer.manifest.history["compressor"] == "B_CHAT"


def test_the_model_of_the_compression_is_the_one_that_writes_when_nobody_pinned_one():
    """Nothing pinned is not an empty value: it is the writer that does the work."""
    writer = _Writer("the answer")
    writer.spec = SimpleNamespace(name="A_CHAT")

    answer = agent.RagAgent(_Fixed(), writer, talk=_talk(memory.KEEP + memory.EVERY)).ask("a question")

    assert answer.manifest.history["compressor"] == "A_CHAT"


def test_the_compressor_of_the_registry_is_the_one_that_is_pinned():
    """The user pins an entry of the registry, and the user wins."""
    models = compat.Models(chat="A_CHAT", compress="B_CHAT", saved=_saved(REGISTRY))

    assert models.compressor_name() == "B_CHAT"
    assert models.compressor().spec.name == "B_CHAT"


def test_a_compressor_that_is_not_in_the_registry_is_refused():
    """A name that is not there is said so, and not guessed."""
    models = compat.Models(chat="A_CHAT", compress="NOPE", saved=_saved(REGISTRY))

    with pytest.raises(compat.MissingModelError):
        models.compressor()


def test_a_model_that_cannot_chat_is_not_a_compressor():
    """The compression is a job of a model that talks: an embedder cannot do it."""
    models = compat.Models(chat="A_CHAT", compress="C_EMBED", saved=_saved(REGISTRY))

    with pytest.raises(compat.MissingModelError):
        models.compressor()


def _saved(models: dict[str, dict]) -> SimpleNamespace:
    """The settings of the layer, written by hand: no file, no key."""
    return SimpleNamespace(
        model_name="",
        model_kwargs={},
        api_key="",
        api_base="",
        litellm_config="",
        reasoning_effort="",
        max_retries=1,
        set_cache_control="",
        mode="",
        models=models,
    )


def test_the_user_pins_the_model_that_compresses_the_talk(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    config.write_compress("B_CHAT")

    assert config.compress() == "B_CHAT"


def test_an_empty_name_unpins_the_model_that_compresses(tmp_path, monkeypatch):
    """Writing one thing never writes another thing away."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_compress("B_CHAT")

    config.write_compress("")

    assert config.compress() == ""


def test_the_command_pins_the_model_that_compresses(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["--lang", "en", "config", "set", "compress", "B_CHAT"])

    assert code == 0
    assert config.compress() == "B_CHAT"
    assert "B_CHAT" in capsys.readouterr().out


def test_a_model_that_the_registry_does_not_have_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["--lang", "en", "config", "set", "compress", "NOPE"])

    assert code == 1
    assert config.compress() == ""
    assert "NOPE" in capsys.readouterr().out


def test_the_config_says_which_model_compresses_the_talk(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    cli.main(["--lang", "en", "config", "show"])

    out = capsys.readouterr().out
    assert "compress" in out
    assert "A_CHAT" in out
    """Nobody pinned one: the model that writes the answer does the compression."""


def test_the_config_says_where_the_model_that_compresses_came_from(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    config.write_compress("B_CHAT")

    cli.main(["--lang", "en", "config", "show"])

    out = capsys.readouterr().out
    assert "B_CHAT" in out
    assert "user" in out


def test_the_models_of_the_command_take_the_compressor_of_the_user(tmp_path, monkeypatch):
    """The pin of the user reaches the models of the command."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    config.write_compress("B_CHAT")

    models = cli._models()

    assert models.compress == "B_CHAT"


def test_the_command_shows_the_model_that_compresses_the_talk(tmp_path, monkeypatch, capsys):
    """The models of the command are listed, and the compressor is one of them."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setenv("MSWEA_MODEL_HOME", str(tmp_path / "layer"))
    """The home of the layer is a fake one: the test reads no key of the machine."""
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["--lang", "en", "models"])

    assert code == 0
    out = capsys.readouterr().out
    assert "compress" in out
    assert "A_CHAT" in out


class _FakeModels:
    """The models of the command, without the layer."""

    def __init__(self) -> None:
        self.embedding = "C_EMBED"
        self.rerank = ""
        self.chat = "A_CHAT"
        self.vision = ""
        self.compress = ""
        self.talker = _Writer("the answer")
        self.squeezer = _Writer("goal: know the schema")

    def embedder(self):
        from tests.rag_agent.fakes import FakeEmbedder

        return FakeEmbedder()

    def spec(self, role):
        """What the agent sees of the model of a role."""
        name = {"embedding": "C_EMBED", "chat": "A_CHAT"}.get(role, "")
        return SimpleNamespace(name=name, model=f"{name or 'fake'}-model", family="fake")

    def reranker(self):
        return None

    def vision_model(self):
        """The model that sees a picture: the fake of the command has none."""
        return

    def chatter(self):
        return self.talker

    def compressor(self):
        """The model that compresses the talk: the fake has one of its own."""
        return self.squeezer


def test_the_talk_is_compressed_by_the_model_that_was_pinned(tmp_path, monkeypatch, capsys):
    """The talk of the command uses the model of the compression."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    models = _FakeModels()
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    monkeypatch.setattr(cli, "_models_of_collection", lambda db, name, fallback="": models)
    monkeypatch.setattr(cli, "_embedding_model_of_collection", lambda db, name: "")
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    db = tmp_path / "index.db"
    assert cli.main(["ingest", str(document), "--db", str(db)]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n第二个问题？\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db)])

    assert code == 0
    assert models.talker.calls == 2
    """The writer wrote the two answers, and nothing else."""
    assert models.squeezer.calls == 0
    """The talk was too young to be compressed: no call was made."""
