"""The command: the words of the agent, and the files it writes."""

from __future__ import annotations

import json
from pathlib import Path

from rag_agent import cli, config, evaluate

GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "golden.yaml"
"""The golden set of the repository: the questions the agent is measured on."""

REGISTRY = {
    "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
    "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
}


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
            "chunker": "token-160-800-40",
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
    assert data["chunker"] == "token-160-800-40"
