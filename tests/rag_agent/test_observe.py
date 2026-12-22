"""The log of the agent: a line for every stage, and nothing that is secret."""

import json

from rag_agent import observe


def test_the_log_is_a_line_of_text_for_people(monkeypatch, capsys):
    monkeypatch.delenv("RAG_AGENT_LOG", raising=False)

    observe.log("run.start", trace="abc123", route="single")

    err = capsys.readouterr().err
    assert "run.start" in err
    assert "route=single" in err


def test_the_log_is_a_line_of_json_for_a_machine(monkeypatch, capsys):
    monkeypatch.setenv("RAG_AGENT_LOG", "json")

    observe.log("run.start", trace="abc123", route="single")

    line = json.loads(capsys.readouterr().err.strip())
    assert line["event"] == "run.start"
    assert line["route"] == "single"
    assert line["trace"] == "abc123"


def test_the_log_may_be_turned_off(monkeypatch, capsys):
    """A log that is always there is a log that is never read."""
    monkeypatch.setenv("RAG_AGENT_LOG", "off")

    observe.log("run.start", trace="abc123")

    assert capsys.readouterr().err == ""


def test_the_question_is_not_written_down():
    """The log says which question it is about, not what the question says."""
    name = observe.name_of("what is the storage of the library?")

    assert "storage" not in name
    assert len(name) == 6


def test_the_same_question_has_the_same_name():
    """Two logs of the same question must be told apart by the name."""
    assert observe.name_of("what is it?") == observe.name_of("what is it?")
    assert observe.name_of("what is it?") != observe.name_of("what is that?")
