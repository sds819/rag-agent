"""The page: the form, the answer, and the requests that are refused.

The page is served on the machine of the test, and the questions are not
asked: the index is empty, and the page says so without asking a model.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from rag_agent import web


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the token of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(address: str, token: str, question: str = "", before: str = "") -> str:
    """A question is asked of the page, and the page is read."""
    body = urllib.parse.urlencode({"token": token, "question": question, "before": before}).encode("utf-8")
    request = urllib.request.Request(address, data=body, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


def test_the_page_comes_up_with_a_form(served):
    _, address = served

    with urllib.request.urlopen(address, timeout=10) as response:
        page = response.read().decode("utf-8")

    assert "rag-agent" in page
    assert 'name="token"' in page


def test_a_request_without_the_token_of_the_page_is_refused(served):
    _, address = served

    with pytest.raises(urllib.error.HTTPError) as error:
        _post(address, "not-the-token", "a question")

    assert error.value.code == 403


def test_the_page_says_that_the_index_is_empty(served):
    _, address = served

    page = _post(address, "the-token", "a question")

    assert "index" in page.lower()


def test_the_question_before_is_carried_in_the_form(served):
    """The state of the talk is data: the form holds it."""
    _, address = served

    page = _post(address, "the-token", "and its default?", before="what is the window?")

    assert "what is the window?" in page


def test_a_body_that_is_too_big_is_not_a_question(served):
    _, address = served

    body = urllib.parse.urlencode({"token": "the-token", "question": "x" * (web.MAX_BODY + 10)}).encode("utf-8")
    request = urllib.request.Request(address, data=body, method="POST")

    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=10)

    assert error.value.code == 413


def test_the_words_of_the_user_are_escaped():
    assert web._escape("<script>") == "&lt;script&gt;"
