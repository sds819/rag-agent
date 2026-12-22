"""The home of the agent, in the tests, is a home of the test.

The file of the user pins the roles of the models. A test that read it would
answer for the machine of the user, not for the test.
"""

import pytest


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """The home of the agent: an empty one, for every test."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path / "rag-agent"))
