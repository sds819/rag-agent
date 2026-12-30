"""The command: the words of the agent, and the files it writes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_agent import cli, config, evaluate, index, memory, words
from rag_agent.chunk import CHUNKER
from rag_agent.protocols import Usage
from rag_agent.store import Store
from tests.rag_agent.documents import pdf_bytes, pdf_placed, picture_of, slides_with_embedded_thing, word_bytes
from tests.rag_agent.fakes import FakeChatter, FakeEmbedder, FakeReranker, FakeVision
from tests.rag_agent.programs import on_the_path, program, table

GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "golden.yaml"
CORPUS = Path(__file__).resolve().parents[2] / "eval" / "corpus"
"""The golden set of the repository: the questions the agent is measured on."""

REGISTRY = {
    "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
    "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
}


def _row(id_: str, cited: bool = True) -> dict:
    """One question of a run, as the file of a run holds it."""
    return {
        "id": id_,
        "question": "q",
        "answer": "the answer [abc123]" if cited else "the answer",
        "retrieved": ["abc123"],
        "context": ["abc123"],
        "relevant": ["abc123"],
        "groups": [["abc123"]],
        "cited": ["abc123"] if cited else [],
        "valid": 1 if cited else 0,
        "abstained": False,
    }


class FakeModels:
    """The models of the command, without the layer.

    The name of the embedding model is the name of the entry with "-model"
    behind it, so that a collection remembers the model that made it.
    """

    def __init__(self, embedding: str = "", rerank: str = "", chat: str = "", vision: str = "") -> None:
        self.embedding = embedding
        self.rerank = rerank
        self.chat = chat
        self.vision = vision

    def embedder(self) -> FakeEmbedder:
        return FakeEmbedder()

    def reranker(self) -> FakeReranker:
        return FakeReranker()

    def chatter(self) -> FakeChatter:
        return FakeChatter()

    def compressor(self) -> FakeChatter:
        """The model that compresses the talk: the fake has one model."""
        return self.chatter()

    def vision_model(self) -> None:
        """The model that sees a picture: the fake of the command has none."""
        return

    def spec(self, role: str) -> SimpleNamespace:
        name = {"embedding": self.embedding, "rerank": self.rerank, "chat": self.chat}.get(role, "")
        return SimpleNamespace(model=f"{name or 'fake'}-model")


def test_the_config_is_shown_with_where_it_came_from(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["--lang", "en", "config", "show"])

    out = capsys.readouterr().out
    assert code == 0
    assert "A_CHAT" in out
    assert "registry" in out


def test_the_config_is_written_as_json(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    path = tmp_path / "config.json"

    cli.main(["config", "show", "--json", str(path)])

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["roles"]["chat"]["name"] == "A_CHAT"


def test_the_path_of_the_ocr_program_is_pinned_by_the_user(monkeypatch, capsys, tmp_path):
    """The program of the machine is a program of the machine: the user may name it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["--lang", "en", "config", "set", "ocr_program", "/opt/bin/tesseract"])

    out = capsys.readouterr().out
    assert code == 0
    assert "/opt/bin/tesseract" in out
    assert config.programs()["ocr_program"] == "/opt/bin/tesseract"


def test_a_role_is_pinned_to_a_model_of_the_registry(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "chat", "A_CHAT"])

    assert code == 0
    assert config.roles(REGISTRY).chat == "A_CHAT"


def test_a_model_that_the_registry_does_not_have_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "chat", "NOT_THERE"])

    assert code == 1
    assert config.roles(REGISTRY).chat == "A_CHAT"


def test_the_judge_is_pinned_to_a_model_of_the_registry(monkeypatch, tmp_path):
    """The judge is a model of the registry, and the user may pin it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "judge", "A_CHAT"])

    assert code == 0
    assert config.judge() == "A_CHAT"


def test_a_judge_that_the_registry_does_not_have_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "judge", "NOT_THERE"])

    assert code == 1
    assert config.judge() == ""


def test_a_number_of_the_search_is_pinned(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "top_n", "3"])

    out = capsys.readouterr().out
    assert code == 0
    assert config.numbers()["top_n"] == 3
    assert "top_n" in out


def test_a_number_that_is_not_a_number_is_refused(monkeypatch, tmp_path, capsys):
    """The file of the user does not get to break the shape of the search."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "top_n", "many"])

    out = capsys.readouterr().out
    assert code == 1
    assert "top_n" not in config.numbers()
    assert "many" in out


def test_the_dpi_of_the_user_is_pinned(monkeypatch, tmp_path, capsys):
    """The user may say how many dots an inch of a page is drawn with."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "ocr_dpi", "200"])

    out = capsys.readouterr().out
    assert code == 0
    assert config.numbers()["ocr_dpi"] == 200
    assert "ocr_dpi" in out


def test_a_dpi_that_is_not_a_number_is_refused(monkeypatch, tmp_path, capsys):
    """The dots of a page are a number, or they are nothing."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    code = cli.main(["config", "set", "ocr_dpi", "many"])

    out = capsys.readouterr().out
    assert code == 1
    assert "ocr_dpi" not in config.numbers()
    assert words.text("bad_knob", "en").format(name="ocr_dpi", value="many") in out


def test_the_user_is_told_what_fewer_dots_cost(monkeypatch, tmp_path, capsys):
    """A page drawn with fewer dots has fewer words: the user is told."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    cli.main(["config", "set", "ocr_dpi", "200"])

    out = capsys.readouterr().out
    assert words.text("fewer_dots_fewer_words", "en") in out


def test_the_weight_of_the_two_roads_is_pinned(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)

    cli.main(["config", "set", "weights", "1.0,0.8"])

    assert config.numbers()["weights"] == [1.0, 0.8]


def test_a_number_is_unpinned_by_an_empty_value(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    cli.main(["config", "set", "top_n", "3"])

    cli.main(["config", "set", "top_n", ""])

    assert "top_n" not in config.numbers()


def test_the_numbers_of_the_search_are_shown_with_where_they_came_from(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY)
    cli.main(["config", "set", "top_n", "3"])

    code = cli.main(["config", "show"])

    out = capsys.readouterr().out
    assert code == 0
    assert "top_n" in out
    assert "user" in out


def test_the_setting_of_a_number_is_used_when_the_flag_is_not_given(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    cli.main(["config", "set", "top_n", "3"])
    args = SimpleNamespace(top_k=0, top_n=0, weights="", mmr_lambda=None)

    tuning = cli._tuning(args)

    assert tuning["top_n"] == 3


def test_the_flag_of_a_number_is_used_before_the_setting(monkeypatch, tmp_path):
    """What the user says now beats what the user wrote down."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    cli.main(["config", "set", "top_n", "3"])
    args = SimpleNamespace(top_k=0, top_n=5, weights="", mmr_lambda=None)

    tuning = cli._tuning(args)

    assert tuning["top_n"] == 5


def test_the_default_of_a_number_is_used_when_nothing_is_pinned(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    args = SimpleNamespace(top_k=0, top_n=0, weights="", mmr_lambda=None)

    tuning = cli._tuning(args)

    assert tuning["top_k"] == cli.TOP_K
    assert tuning["top_n"] == cli.TOP_N


def test_the_weight_of_the_two_roads_is_used_when_it_is_given(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    args = SimpleNamespace(top_k=0, top_n=0, weights="1.0,0.5", mmr_lambda=0.3)

    tuning = cli._tuning(args)

    assert tuning["weights"] == [1.0, 0.5]
    assert tuning["lambda_"] == pytest.approx(0.3)


def test_a_run_is_scored_again_without_the_models(tmp_path, capsys):
    """The measure may change and the answers may not: the run is read back."""
    run = tmp_path / "run.json"
    evaluate.write_json(
        run,
        {
            "golden": str(GOLDEN),
            "items": [
                {
                    "id": "g001",
                    "question": "q",
                    "answer": "the answer [abc123]",
                    "retrieved": ["abc123"],
                    "context": ["abc123"],
                    "relevant": ["abc123"],
                    "groups": [["abc123"]],
                    "cited": ["abc123"],
                    "valid": 1,
                    "abstained": False,
                }
            ],
        },
    )

    code = cli.main(["eval", "--rescore", str(run), "--golden", str(GOLDEN)])

    out = capsys.readouterr().out
    assert code == 0
    assert "factual" in out


def test_a_run_that_is_not_there_is_said_so(capsys):
    code = cli.main(["eval", "--rescore", "no/such/run.json"])

    assert code == 1


def test_a_run_scored_again_keeps_the_subset_it_was_run_with(tmp_path):
    """A run that is scored again is still the run it was."""
    run = tmp_path / "run.json"
    evaluate.write_json(
        run,
        {
            "subset": "full",
            "chunker": CHUNKER,
            "golden": str(GOLDEN),
            "items": [
                {
                    "id": "g001",
                    "question": "q",
                    "answer": "the answer [abc123]",
                    "retrieved": ["abc123"],
                    "context": ["abc123"],
                    "relevant": ["abc123"],
                    "groups": [["abc123"]],
                    "cited": ["abc123"],
                    "valid": 1,
                    "abstained": False,
                }
            ],
        },
    )
    out = tmp_path / "again.json"

    cli.main(["eval", "--rescore", str(run), "--golden", str(GOLDEN), "--json", str(out)])

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["subset"] == "full"
    assert data["chunker"] == CHUNKER


def test_a_run_scored_again_keeps_the_judge_that_made_the_number(tmp_path):
    """The number of the faithfulness is the number of that model: it stays in the file."""
    run = tmp_path / "run.json"
    evaluate.write_json(
        run,
        {
            "judge": "A_CHAT",
            "golden": str(GOLDEN),
            "items": [{**_row("g001"), "faithful": 1.0, "judge_tokens": 10}],
        },
    )
    out = tmp_path / "again.json"

    cli.main(["eval", "--rescore", str(run), "--golden", str(GOLDEN), "--json", str(out)])

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["judge"] == "A_CHAT"
    assert data["items"][0]["faithful"] == 1.0


def test_the_gate_compares_the_run_with_the_baseline_on_the_same_questions(tmp_path, capsys):
    """A run of one question and a baseline of another are not compared."""
    baseline = tmp_path / "baseline.json"
    run = tmp_path / "run.json"
    evaluate.write_json(baseline, {"golden": str(GOLDEN), "items": [_row("g002")]})
    evaluate.write_json(run, {"golden": str(GOLDEN), "items": [_row("g001")]})

    code = cli.main(
        [
            "eval",
            "--rescore",
            str(run),
            "--golden",
            str(GOLDEN),
            "--check",
            "--baseline",
            str(baseline),
        ]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "fell from" not in out


def test_the_gate_says_when_a_metric_of_the_same_question_fell(tmp_path, capsys):
    """The same question, answered worse than the baseline: the gate says so."""
    baseline = tmp_path / "baseline.json"
    run = tmp_path / "run.json"
    evaluate.write_json(baseline, {"golden": str(GOLDEN), "items": [_row("g001")]})
    evaluate.write_json(run, {"golden": str(GOLDEN), "items": [_row("g001", cited=False)]})

    code = cli.main(
        [
            "eval",
            "--rescore",
            str(run),
            "--golden",
            str(GOLDEN),
            "--check",
            "--baseline",
            str(baseline),
        ]
    )

    out = capsys.readouterr().out
    assert code == 1
    assert "fell from" in out


def test_the_collections_of_the_index_are_listed_with_their_models(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    db = tmp_path / "index.db"
    for name, model in (("green", "openai/green"), ("blue", "openai/blue")):
        store = Store(db, name)
        store.bind(model, CHUNKER)
        store.close()

    code = cli.main(["collections", "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "green" in out
    assert "openai/green" in out
    assert "blue" in out


def test_the_collections_are_written_for_a_script(tmp_path, monkeypatch):
    """The listing is also a file: a script wants the same numbers."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    db = tmp_path / "index.db"
    store = Store(db, "green")
    store.bind("openai/green", CHUNKER)
    store.close()
    out = tmp_path / "collections.json"

    cli.main(["collections", "--db", str(db), "--json", str(out)])

    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["current"] == "default"
    assert data["collections"][0]["name"] == "green"


def test_two_models_are_compared_side_by_side(tmp_path, monkeypatch, capsys):
    """The blue-green needs the numbers of both sides before the switch."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    golden = evaluate.load_golden(GOLDEN)
    chosen = [golden[0]]
    item = evaluate.Item(
        golden=chosen[0],
        retrieved=["a"],
        context=["a"],
        relevant={"a"},
        groups=[{"a"}],
        cited=["a"],
        valid=1,
        tokens=12,
        cost=0.25,
    )
    scores = evaluate.score([item])
    monkeypatch.setattr(cli, "_run_golden", lambda *args, **kwargs: (scores, [item]))

    code = cli.main(["eval", "--compare", "A_CHAT,B_EMBED", "--golden", str(GOLDEN), "--subset", "full"])

    out = capsys.readouterr().out
    assert code == 0
    assert "A_CHAT" in out
    assert "B_EMBED" in out
    assert "difference" in out


def test_the_collection_in_use_is_pinned_by_the_user(tmp_path, capsys, monkeypatch):
    """The blue-green switch: the setting says which collection is used."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    code = cli.main(["config", "set", "collection", "blue"])

    out = capsys.readouterr().out
    assert code == 0
    assert config.collection() == "blue"
    assert "blue" in out


def test_the_command_reaches_for_the_collection_the_user_pinned(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_collection("blue")

    args = SimpleNamespace(collection="")

    assert cli._collection(args) == "blue"


def test_a_collection_that_is_named_on_the_command_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_collection("blue")

    args = SimpleNamespace(collection="green")

    assert cli._collection(args) == "green"


def test_the_documents_go_into_two_collections_at_once(tmp_path, monkeypatch, capsys):
    """The blue-green: the new collection and the old one, in one pass."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    green = Store(db, "green")
    green.bind("C_EMBED-model", CHUNKER)
    green.close()

    code = cli.main(
        [
            "ingest",
            str(document),
            "--db",
            str(db),
            "--collection",
            "blue",
            "--embedding",
            "B_EMBED",
            "--also",
            "green",
        ]
    )

    assert code == 0
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert blue.count() > 0
    assert green.count() > 0
    assert str(blue.collection_row()["embedding_model"]) == "B_EMBED-model"
    assert str(green.collection_row()["embedding_model"]) == "C_EMBED-model"
    blue.close()
    green.close()


def _mirrored(tmp_path, monkeypatch, db, name="blue", other="green"):
    """The two collections of a test: they are mirrors of each other."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    for collection, model in ((name, "B_EMBED-model"), (other, "C_EMBED-model")):
        store = Store(db, collection)
        store.bind(model, CHUNKER)
        store.close()
    assert cli.main(["mirror", other, "--db", str(db), "--collection", name]) == 0


def test_two_collections_are_mirrors_of_each_other(tmp_path, monkeypatch, capsys):
    """A mirror is written together with the collection it mirrors."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    db = tmp_path / "index.db"
    store = Store(db, "blue")
    store.bind("B_EMBED-model", CHUNKER)
    store.close()

    code = cli.main(["mirror", "green", "--db", str(db), "--collection", "blue"])

    out = capsys.readouterr().out
    assert code == 0
    assert "green" in out
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert blue.mirror_of() == "green"
    assert green.mirror_of() == "blue"
    blue.close()
    green.close()


def test_the_documents_go_into_the_mirror_too(tmp_path, monkeypatch, capsys):
    """The documents that come later go into both collections."""
    db = tmp_path / "index.db"
    _mirrored(tmp_path, monkeypatch, db)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")

    code = cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"])

    assert code == 0
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert blue.count() > 0
    assert green.count() > 0
    """Each collection keeps the model of its own: the vectors are not comparable."""
    assert str(blue.collection_row()["embedding_model"]) == "B_EMBED-model"
    assert str(green.collection_row()["embedding_model"]) == "C_EMBED-model"
    blue.close()
    green.close()


def test_the_document_is_read_once_for_the_two_collections(tmp_path, monkeypatch, capsys):
    """A book of pictures takes a minute to read: it is not read twice."""
    db = tmp_path / "index.db"
    _mirrored(tmp_path, monkeypatch, db)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    read: list[Path] = []
    original = index.read_file

    def counted(path, model=None, root="", progress=None):
        read.append(path)
        return original(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)

    assert cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"]) == 0

    assert read == [document]
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert blue.count() > 0
    assert green.count() > 0
    blue.close()
    green.close()


def test_a_document_that_changes_goes_into_the_mirror_too(tmp_path, monkeypatch, capsys):
    """The document is read once and cut once: both collections get the same words."""
    db = tmp_path / "index.db"
    _mirrored(tmp_path, monkeypatch, db)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    assert cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"]) == 0

    document.write_text("# 标题\n\n换过的文字。\n", encoding="utf-8")

    assert cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"]) == 0
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert "换过的文字" in " ".join(piece["text"] for piece in blue.pieces_of(str(document)))
    assert "换过的文字" in " ".join(piece["text"] for piece in green.pieces_of(str(document)))
    blue.close()
    green.close()


def test_the_tools_of_the_agent_are_served_to_another_client(tmp_path, monkeypatch, capsys):
    """The client speaks the protocol: the answers are on the standard output."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    assert cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"]) == 0
    monkeypatch.setattr(cli, "_embedding_model_of_collection", lambda db, name: "")
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    monkeypatch.setattr("sys.stdin", io.StringIO(request + "\n"))

    code = cli.main(["mcp", "--db", str(db), "--collection", "blue"])

    out = capsys.readouterr().out
    assert code == 0
    answer = json.loads(out.strip().split("\n")[-1])
    assert answer["id"] == 1
    assert [tool["name"] for tool in answer["result"]["tools"]] == ["search", "lookup", "section"]


def test_the_tools_of_a_collection_of_an_unknown_model_are_not_served(tmp_path, monkeypatch, capsys):
    """The vectors of a collection are in the space of its model.

    A client that asks in another space gets the wrong pieces, so the server
    says the model is not known and serves nothing.
    """
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    assert cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.setattr(cli, "_embedding_model_of_collection", lambda db, name: "B_EMBED")

    code = cli.main(["mcp", "--db", str(db), "--collection", "blue"])

    assert code == 2
    assert "B_EMBED" in capsys.readouterr().err


def test_the_mirror_is_taken_away(tmp_path, monkeypatch, capsys):
    """Without a mirror the two collections are written apart."""
    db = tmp_path / "index.db"
    _mirrored(tmp_path, monkeypatch, db)

    code = cli.main(["mirror", "--db", str(db), "--collection", "blue"])

    assert code == 0
    blue = Store(db, "blue")
    green = Store(db, "green")
    assert blue.mirror_of() == ""
    assert green.mirror_of() == ""
    blue.close()
    green.close()


def test_a_collection_is_not_its_own_mirror(tmp_path, monkeypatch, capsys):
    """A collection that mirrors itself is a collection that is written twice."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    db = tmp_path / "index.db"
    store = Store(db, "blue")
    store.bind("B_EMBED-model", CHUNKER)
    store.close()

    code = cli.main(["mirror", "blue", "--db", str(db), "--collection", "blue"])

    assert code == 1
    blue = Store(db, "blue")
    assert blue.mirror_of() == ""
    blue.close()


def test_the_documents_whose_file_is_gone_are_taken_out_of_the_index(tmp_path, monkeypatch, capsys):
    """The directory is ingested again: the file that is gone goes with it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe text of the document\n", encoding="utf-8")
    (docs / "b.md").write_text("# B\n\nthe text of the other document\n", encoding="utf-8")
    db = tmp_path / "index.db"
    cli.main(["ingest", str(docs), "--db", str(db)])
    (docs / "b.md").unlink()

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    store = Store(db)
    assert code == 0
    assert store.count() == 1
    assert "1" in out
    store.close()


def test_the_documents_that_are_gone_are_kept_when_the_user_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe text of the document\n", encoding="utf-8")
    db = tmp_path / "index.db"
    cli.main(["ingest", str(docs), "--db", str(db)])
    (docs / "a.md").unlink()

    cli.main(["ingest", str(docs), "--db", str(db), "--keep-missing"])

    store = Store(db)
    assert store.count() == 1
    store.close()


def test_a_model_of_the_registry_that_is_not_there_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    document = tmp_path / "a.md"
    document.write_text("text", encoding="utf-8")

    code = cli.main(["ingest", str(document), "--db", str(tmp_path / "index.db"), "--embedding", "NOT_THERE"])

    out = capsys.readouterr().out
    assert code == 1
    assert "NOT_THERE" in out


def test_a_collection_of_another_model_is_said_so(tmp_path, monkeypatch, capsys):
    """The vectors of two models are not comparable: say it, do not crash."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    green = Store(db, "green")
    green.bind("openai/green", CHUNKER)
    green.close()
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")

    code = cli.main(["ingest", str(document), "--db", str(db), "--collection", "green", "--embedding", "B_EMBED"])

    out = capsys.readouterr().out
    assert code == 5
    assert "green" in out


class _FailingAgent:
    """The agent whose model does not answer at all."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """The agent takes the pieces and the model; neither is used here."""

    def ask(self, *args: object, **kwargs: object):
        """The model of the agent says no, in the words of the agent."""
        raise cli.ModelFailure("the model openai/a did not answer: the key is not there")


def test_a_model_that_does_not_answer_is_said_so(tmp_path, monkeypatch, capsys):
    """The layer's failure is a sentence of the agent, and the code is six."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    assert cli.main(["ingest", str(document), "--db", str(db)]) == 0
    monkeypatch.setattr(cli, "_models_of_collection", lambda db, name, fallback="": FakeModels())
    monkeypatch.setattr(cli, "_embedding_model_of_collection", lambda db, name: "")
    monkeypatch.setattr(cli, "RagAgent", _FailingAgent)

    code = cli.main(["ask", "what is it?", "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 6
    assert "the key is not there" in out


def test_a_pdf_and_a_word_document_go_into_the_index(tmp_path, monkeypatch, capsys):
    """The kinds the agent reads are the kinds the index holds, words and all."""
    pytest.importorskip("pypdf")
    pytest.importorskip("docx")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(pdf_bytes(["The cat sleeps in the room of the context."]))
    (docs / "b.docx").write_bytes(word_bytes("The title", "The words of the document."))
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    assert code == 0
    store = Store(db)
    try:
        sources = [row["source"] for row in store.sources()]
        words = []
        for source in sources:
            words += [piece["text"] for piece in store.pieces_of(source)]
    finally:
        store.close()
    assert any("a.pdf" in source for source in sources)
    assert any("b.docx" in source for source in sources)
    assert any("The cat sleeps in the room of the context." in text for text in words)
    assert any("The words of the document." in text for text in words)


def test_a_document_that_cannot_be_read_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    """One file that is not a document must not take the whole folder with it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe text of the document\n", encoding="utf-8")
    (docs / "b.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    store = Store(db)
    assert code == 0
    assert store.count() > 0
    assert "b.pdf" in out
    store.close()


def test_the_objects_of_a_document_that_were_not_read_are_said(tmp_path, monkeypatch, capsys):
    """A file the document carries and nobody could read is said.

    It is not a silence, and it is not a page either: the number of the pages
    that were not read stays out of it.
    """
    pytest.importorskip("pptx")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pptx").write_bytes(slides_with_embedded_thing())
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "objects of the document not read" in out
    assert "not read: 0 pages" not in out


def test_the_pages_of_a_scan_that_were_not_read_are_said(tmp_path, monkeypatch, capsys):
    """A scan has no words to give: the pages of it are said at the end."""
    pytest.importorskip("pypdf")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "a.pdf" in out
    assert "tesseract" in out


def test_the_pages_that_were_not_read_are_said_in_the_language_of_the_user(tmp_path, monkeypatch, capsys):
    """The words of the command exist in both languages, and the notices too."""
    pytest.importorskip("pypdf")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    db = tmp_path / "index.db"

    cli.main(["--lang", "zh", "ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert "扫描件" in out


def test_the_pages_that_the_ocr_program_read_are_said(tmp_path, monkeypatch, capsys):
    """A scan that the program read is a page: it is said that it may be wrong."""
    pytest.importorskip("pypdf")
    pytest.importorskip("pymupdf")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    program(tmp_path, table([(70, 600, 20, "the words of the scan")]))
    on_the_path(monkeypatch, tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(pdf_placed([[]], pictures=[(0, 0, 0, 500, 700)]))
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "read by the OCR program" in out
    assert "not read: 0 pages" not in out


def test_the_figures_that_the_model_that_sees_read_are_said(tmp_path, monkeypatch, capsys):
    """A figure that the model read is a page: it is said that it may be wrong."""
    pytest.importorskip("pypdf")
    pytest.importorskip("PIL")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    models = FakeModels(embedding="B_EMBED")
    models.vision_model = lambda: FakeVision()  # type: ignore[method-assign]
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(
        pdf_placed([[(70, 600, 20, "The words of the page.")]], pictures=[(0, 50, 100, 300, 300)])
    )
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "read by the model that sees" in out


def test_when_every_document_fails_the_command_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "b.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 4
    assert "b.pdf" in out


class _TalkModels(FakeModels):
    """The models of the command, with a model that is kept: the talk is watched."""

    def __init__(self, embedding: str = "") -> None:
        super().__init__(embedding=embedding)
        self.talker = _Talker()

    def chatter(self) -> FakeChatter:
        """The one model of the talk: every question goes to it."""
        return self.talker


class _Talker(FakeChatter):
    """A model that writes the state of a talk when it is asked for one."""

    state: str = "constraint: answer in Chinese"

    def complete(self, messages):
        """The state when the talk is compressed, the answer otherwise."""
        if messages and messages[0].get("content") == memory.PROMPT:
            self.calls += 1
            usage = Usage(cost=self.cost, tokens=len(str(messages)), priced=self.priced, model="fake-chat")
            return self.state, usage
        return super().complete(messages)


def _talk_index(tmp_path, monkeypatch) -> tuple[Path, _TalkModels]:
    """An index with one document in it, and the models of the talk."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    models = _TalkModels()
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    db = tmp_path / "index.db"
    assert cli.main(["ingest", str(document), "--db", str(db)]) == 0
    monkeypatch.setattr(cli, "_models_of_collection", lambda db, name, fallback="": models)
    monkeypatch.setattr(cli, "_embedding_model_of_collection", lambda db, name: "")
    return db, models


def test_the_talk_answers_a_question_after_a_question(tmp_path, monkeypatch, capsys):
    """The talk is a command: the question before is given to the model."""
    db, models = _talk_index(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n第二个问题？\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "第一个问题？" in out
    assert "第二个问题？" in out
    assert "第一个问题？" in models.talker.messages[-1]["content"]


def test_the_state_of_the_talk_is_shown(tmp_path, monkeypatch, capsys):
    """The state is the memory of the talk, and the user sees it."""
    db, _ = _talk_index(tmp_path, monkeypatch)
    questions = "\n".join(f"第{at}个问题？" for at in range(memory.KEEP + memory.EVERY + 1))
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{questions}\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "这场对话的状态" in out
    assert "constraint: answer in Chinese" in out


def test_the_pictures_of_a_document_are_said_at_the_end_of_the_ingest(tmp_path, monkeypatch, capsys):
    """The picture was read by guessing, and the command says so."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.png").write_bytes(picture_of())
    (docs / "a.md").write_text("# A\n\n![一张图](a.png)\n", encoding="utf-8")

    code = cli.main(["ingest", str(docs), "--db", str(tmp_path / "index.db")])

    assert code == 0
    out = capsys.readouterr().out
    assert "pictures not read" in out
    assert "no model that sees" in out


def test_the_talk_of_a_session_is_written_down(tmp_path, monkeypatch, capsys):
    """A talk with a session is written down, and it outlives the process."""
    db, _ = _talk_index(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db), "--session", "mine"])

    assert code == 0
    out = capsys.readouterr().out
    assert "会话 mine 的这场对话" in out
    store = Store(db)
    try:
        body = store.talk("mine")
    finally:
        store.close()
    assert "第一个问题？" in body


def test_the_next_talk_of_a_session_goes_on(tmp_path, monkeypatch, capsys):
    """The talk of a session comes back: the question before is known again."""
    db, models = _talk_index(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n"))
    assert cli.main(["--lang", "zh", "talk", "--db", str(db), "--session", "mine"]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO("第二个问题？\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db), "--session", "mine"])

    assert code == 0
    assert "第一个问题？" in models.talker.messages[-1]["content"]


def test_the_answers_of_a_talk_know_the_conversation_they_are_in(tmp_path, monkeypatch, capsys):
    """A talk with a session is a conversation: its answers say so.

    The history of the page gathers the answers of one conversation into one
    line, and the line is named by the first question of it.
    """
    db, _ = _talk_index(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n"))
    assert cli.main(["--lang", "zh", "talk", "--db", str(db), "--session", "mine"]) == 0

    store = Store(db)
    try:
        series = store.series()
    finally:
        store.close()
    assert len(series) == 1
    assert series[0].name == "第一个问题？"
    assert series[0].session == "mine"


def test_a_talk_without_a_session_is_not_written_down(tmp_path, monkeypatch, capsys):
    """A talk without a session is a talk of this process and nothing else."""
    db, _ = _talk_index(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.stdin", io.StringIO("第一个问题？\n"))

    code = cli.main(["--lang", "zh", "talk", "--db", str(db)])

    assert code == 0
    store = Store(db)
    try:
        assert store.talk("") == ""
    finally:
        store.close()


def test_two_runs_that_share_the_work_do_not_embed_the_corpus_twice(tmp_path, monkeypatch):
    """The cache of the embeddings is in the folder of the work: the second run reuses it."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    embedder = FakeEmbedder()
    models = FakeModels()
    monkeypatch.setattr(models, "embedder", lambda: embedder)
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    chosen = evaluate.load_golden(GOLDEN)[:1]
    args = SimpleNamespace(corpus=str(CORPUS), top_n=0, top_k=0, weights="", mmr_lambda=None)
    work = str(tmp_path / "work")
    Path(work).mkdir()

    cli._run_golden(args, chosen, "A_EMBED", "en", None, work)
    first = sum(len(call) for call in embedder.calls)
    cli._run_golden(args, chosen, "A_EMBED", "en", None, work)
    again = sum(len(call) for call in embedder.calls)

    # Only the questions are embedded again: the corpus is in the cache.
    assert first > len(chosen)
    assert again - first == len(chosen)


def test_two_runs_that_do_not_share_the_work_embed_the_corpus_again(tmp_path, monkeypatch):
    """A run of its own pays for its own vectors: the folder is its own."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    embedder = FakeEmbedder()
    models = FakeModels()
    monkeypatch.setattr(models, "embedder", lambda: embedder)
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    chosen = evaluate.load_golden(GOLDEN)[:1]
    args = SimpleNamespace(corpus=str(CORPUS), top_n=0, top_k=0, weights="", mmr_lambda=None)

    cli._run_golden(args, chosen, "A_EMBED", "en", None)
    first = sum(len(call) for call in embedder.calls)
    cli._run_golden(args, chosen, "A_EMBED", "en", None)
    again = sum(len(call) for call in embedder.calls)

    assert again == first * 2


def test_the_documents_of_a_dual_write_are_read_once(tmp_path, monkeypatch):
    """Two collections are written at once: the files are read once, and cut once."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    green = Store(db, "green")
    green.bind("C_EMBED-model", CHUNKER)
    green.close()
    reads: list[str] = []
    real = index.read_file

    def counted(path, model=None, root="", progress=None):
        """The reading of a file: it is counted, and it goes on."""
        reads.append(str(path))
        return real(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)

    code = cli.main(
        [
            "ingest",
            str(docs),
            "--db",
            str(db),
            "--collection",
            "blue",
            "--embedding",
            "B_EMBED",
            "--also",
            "green",
        ]
    )

    assert code == 0
    assert len(reads) == 1


def test_the_ingest_says_where_the_reader_is(tmp_path, monkeypatch, capsys):
    """A document of a hundred pages takes a minute, and the one who waits wants to know.

    The reading of the documents is said while it goes on, and it goes to the
    error output: the answer of the command is on the standard output, and a
    program that reads it must not find the reading of a document in it.
    """
    pytest.importorskip("pypdf")
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.pdf").write_bytes(pdf_bytes(["The cat sleeps in the room of the context."]))
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(docs), "--db", str(db)])

    err = capsys.readouterr().err
    assert code == 0
    assert "reading a.pdf: page 1 of 1" in err
    """The page the reader is on is said, and the pages there are."""

    code = cli.main(["--lang", "zh", "ingest", str(docs), "--db", str(db)])

    err = capsys.readouterr().err
    assert code == 0
    assert "正在读 a.pdf：第 1 页，共 1 页" in err
    """The words of the command are in both languages."""


def test_the_ingest_says_what_it_cost(tmp_path, monkeypatch, capsys):
    """Writing into the index asks the embedding model: it costs money."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    embedder = FakeEmbedder(cost=0.25)
    models = FakeModels()
    monkeypatch.setattr(models, "embedder", lambda: embedder)
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(document), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "0.25" in out


def test_the_ingest_of_a_model_without_a_price_says_the_cost_is_unknown(tmp_path, monkeypatch, capsys):
    """A model without a price has an unknown cost, not a cost of zero."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    embedder = FakeEmbedder(priced=False)
    models = FakeModels()
    monkeypatch.setattr(models, "embedder", lambda: embedder)
    monkeypatch.setattr(cli, "_models", lambda embedding="": models)
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    db = tmp_path / "index.db"

    code = cli.main(["ingest", str(document), "--db", str(db)])

    out = capsys.readouterr().out
    assert code == 0
    assert "unknown" in out


def test_a_model_cannot_be_compared_with_itself(tmp_path, monkeypatch, capsys):
    """The two names are one: there is nothing to compare."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)

    code = cli.main(["eval", "--compare", "A_CHAT,A_CHAT", "--golden", str(GOLDEN), "--subset", "full"])

    out = capsys.readouterr().out
    assert code == 1
    assert "same" in out


def test_the_corpus_of_a_comparison_is_read_once(tmp_path, monkeypatch):
    """Two runs, one corpus: the files are read once, and the pieces are cut once."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    reads: list[str] = []
    real = index.read_file

    def counted(path, model=None, root="", progress=None):
        """The reading of a file: it is counted, and it goes on."""
        reads.append(str(path))
        return real(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)
    corpus = len(index.documents([str(CORPUS)]))

    code = cli.main(
        [
            "eval",
            "--compare",
            "B_EMBED,C_EMBED",
            "--golden",
            str(GOLDEN),
            "--subset",
            "full",
            "--corpus",
            str(CORPUS),
        ]
    )

    assert code == 0
    assert len(reads) == corpus


def test_the_eval_says_what_it_cost(tmp_path, monkeypatch, capsys):
    """The run asks real models: what it cost is said."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    golden = evaluate.load_golden(GOLDEN)
    item = evaluate.Item(
        golden=golden[0],
        retrieved=["a"],
        context=["a"],
        relevant={"a"},
        groups=[{"a"}],
        cited=["a"],
        valid=1,
        tokens=12,
        cost=0.25,
    )
    monkeypatch.setattr(cli, "_run_golden", lambda *args, **kwargs: (evaluate.score([item]), [item]))

    code = cli.main(["eval", "--golden", str(GOLDEN), "--subset", "full"])

    out = capsys.readouterr().out
    assert code == 0
    assert "0.25" in out


def test_the_eval_of_a_model_without_a_price_says_the_cost_is_unknown(tmp_path, monkeypatch, capsys):
    """A model without a price has an unknown cost, not a cost of zero."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)
    golden = evaluate.load_golden(GOLDEN)
    item = evaluate.Item(
        golden=golden[0],
        retrieved=["a"],
        context=["a"],
        relevant={"a"},
        groups=[{"a"}],
        cited=["a"],
        valid=1,
        tokens=12,
        cost=None,
        priced=False,
    )
    monkeypatch.setattr(cli, "_run_golden", lambda *args, **kwargs: (evaluate.score([item]), [item]))

    code = cli.main(["eval", "--golden", str(GOLDEN), "--subset", "full"])

    out = capsys.readouterr().out
    assert code == 0
    assert "unknown" in out


def test_the_documents_of_one_collection_go_into_the_other(tmp_path, monkeypatch):
    """The blue-green writes two at once; the sync brings the other up to date."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe words of the document\n", encoding="utf-8")
    green = Store(db, "green")
    green.bind("C_EMBED-model", CHUNKER)
    green.close()

    code = cli.main(["ingest", str(docs), "--db", str(db), "--collection", "blue", "--embedding", "B_EMBED"])
    assert code == 0

    code = cli.main(["sync", "--from", "blue", "--db", str(db), "--collection", "green"])

    assert code == 0
    green = Store(db, "green")
    assert green.count() > 0
    green.close()


def test_a_document_that_is_there_already_is_not_read_again(tmp_path, monkeypatch):
    """The sync leaves alone what the other collection already has."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe words of the document\n", encoding="utf-8")
    green = Store(db, "green")
    green.bind("C_EMBED-model", CHUNKER)
    green.close()
    cli.main(["ingest", str(docs), "--db", str(db), "--collection", "blue", "--embedding", "B_EMBED"])
    cli.main(["sync", "--from", "blue", "--db", str(db), "--collection", "green"])
    reads: list[str] = []
    real = index.read_file

    def counted(path, model=None, root="", progress=None):
        """The reading of a file: it is counted, and it goes on."""
        reads.append(str(path))
        return real(path, model, root, progress)

    monkeypatch.setattr(index, "read_file", counted)

    code = cli.main(["sync", "--from", "blue", "--db", str(db), "--collection", "green"])

    assert code == 0
    assert reads == []


def test_a_collection_is_not_synced_with_itself(tmp_path, monkeypatch, capsys):
    """A collection is not synced with itself: there is nothing to bring up to date."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)

    code = cli.main(["sync", "--from", "blue", "--db", str(tmp_path / "index.db"), "--collection", "blue"])

    out = capsys.readouterr().out
    assert code == 1
    assert "same" in out


def test_a_collection_that_is_not_there_cannot_be_synced(tmp_path, monkeypatch, capsys):
    """There is no collection to take the documents from: the user is told."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    monkeypatch.setattr(cli.compat, "registry", lambda: REGISTRY, raising=False)

    code = cli.main(["sync", "--from", "blue", "--db", str(tmp_path / "index.db"), "--collection", "green"])

    out = capsys.readouterr().out
    assert code == 1
    assert "blue" in out


def test_the_file_that_is_gone_is_not_synced(tmp_path, monkeypatch, capsys):
    """A document whose file is gone has nothing to read: it is left out."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
        "C_EMBED": {"model_name": "C_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nthe words of the document\n", encoding="utf-8")
    green = Store(db, "green")
    green.bind("C_EMBED-model", CHUNKER)
    green.close()
    cli.main(["ingest", str(docs), "--db", str(db), "--collection", "blue", "--embedding", "B_EMBED"])
    (docs / "a.md").unlink()

    code = cli.main(["sync", "--from", "blue", "--db", str(db), "--collection", "green"])

    assert code == 0
    green = Store(db, "green")
    assert green.count() == 0
    green.close()


def test_a_collection_of_an_old_cut_is_said_so(tmp_path, monkeypatch, capsys):
    """The vectors of two cuts are not comparable: the command says so."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    blue = Store(db, "blue")
    blue.bind("B_EMBED-model", "token-old-cut")
    blue.close()

    code = cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue"])

    out = capsys.readouterr().out
    assert code == 5
    assert "blue" in out


def test_a_collection_is_cut_again_when_the_user_says_so(tmp_path, monkeypatch, capsys):
    """The pieces of the old cut go, and the new ones come in their place."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "B_EMBED-model", "mode": "embedding"},
    }
    monkeypatch.setattr(cli.compat, "registry", lambda: registry, raising=False)
    monkeypatch.setattr(cli, "_models", lambda embedding="": FakeModels(embedding=embedding))
    db = tmp_path / "index.db"
    document = tmp_path / "a.md"
    document.write_text("# 标题\n\n一些文字。\n", encoding="utf-8")
    blue = Store(db, "blue")
    blue.bind("B_EMBED-model", "token-old-cut")
    blue.close()

    code = cli.main(["ingest", str(document), "--db", str(db), "--collection", "blue", "--replace"])

    out = capsys.readouterr().out
    assert code == 0
    assert "cut again" in out
    blue = Store(db, "blue")
    assert str(blue.collection_row()["chunker"]) == CHUNKER
    assert str(blue.collection_row()["embedding_model"]) == "B_EMBED-model"
    assert blue.count() > 0
    blue.close()
