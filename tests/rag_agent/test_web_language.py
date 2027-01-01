"""The language of the page: the address of the reader, and the button.

The page is served to the world when the user says so, and the words of
it follow the reader: an address in China gets the Chinese page, and the
button of the page is the reader's own word about it.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.request

import pytest

from rag_agent import cli, web


@pytest.fixture
def served(tmp_path):
    """The page, served on a port of the machine, and the address of it."""
    server = web.Server(("127.0.0.1", 0), web.Handler)
    server.token = "the-token"
    server.db = str(tmp_path / "index.db")
    server.language = "en"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """The redirect is not followed: the cookie of the answer is wanted."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        return None


def _ask(address: str, forwarded: str = "", cookie: str = "") -> str:
    """The page is asked for, as a reader from somewhere."""
    headers = {}
    if forwarded:
        headers["X-Forwarded-For"] = forwarded
    if cookie:
        headers["Cookie"] = cookie
    request = urllib.request.Request(address, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read().decode("utf-8")


def test_the_page_is_in_the_language_of_the_address_of_the_reader(served):
    """An address in China gets the Chinese page, and another one the English page."""
    _, address = served

    chinese = _ask(address, forwarded="114.114.114.114")
    english = _ask(address, forwarded="8.8.8.8")

    assert 'lang="zh"' in chinese
    assert 'lang="en"' in english
    assert "中文" in english
    assert "English" in chinese


def test_the_choice_of_the_reader_wins_over_the_address(served):
    """The button of the page says what the reader wants, and the browser keeps it."""
    _, address = served

    page = _ask(address, forwarded="114.114.114.114", cookie=f"{web.LANGUAGE_COOKIE}=en")

    assert 'lang="en"' in page


def test_the_page_of_this_machine_says_what_it_was_started_with(served):
    """The address of the machine is in no country: the page says what it was started with."""
    _, address = served

    assert 'lang="en"' in _ask(address)


def test_the_button_gives_the_language_to_the_browser(served):
    """The button is a question, and the answer is a cookie the browser keeps."""
    _, address = served

    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(f"{address}/?lang=zh")
    with pytest.raises(urllib.error.HTTPError) as caught:
        opener.open(request, timeout=10)

    assert caught.value.code == 303
    cookies = caught.value.headers.get_all("Set-Cookie") or []
    assert any(f"{web.LANGUAGE_COOKIE}=zh" in one for one in cookies)
    assert caught.value.headers.get("Location") == "/"


def test_the_button_of_the_documents_page_keeps_the_page(served):
    """The button of the documents page is a question of that page."""
    _, address = served

    opener = urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(f"{address}/documents?lang=zh")
    with pytest.raises(urllib.error.HTTPError) as caught:
        opener.open(request, timeout=10)

    assert caught.value.code == 303
    assert caught.value.headers.get("Location") == "/documents"


def test_a_page_for_the_world_asks_no_name_of_the_machine(served):
    """When the user gives the page to the world, the check follows the bind."""
    server, address = served
    server.public = True

    request = urllib.request.Request(address, headers={"Host": "the-page.example"})
    with urllib.request.urlopen(request, timeout=10) as response:
        page = response.read().decode("utf-8")

    assert 'lang="en"' in page


def test_the_button_of_the_page_says_the_other_language(served):
    """The button of an English page says 中文, and the button of a Chinese page says English."""
    _, address = served

    english = _ask(address, forwarded="8.8.8.8")
    chinese = _ask(address, forwarded="114.114.114.114")

    assert 'href="/?lang=zh">中文' in english
    assert 'href="/?lang=en">English' in chinese


def test_the_page_starts_in_chinese(monkeypatch):
    """The house speaks Chinese to its own user: the page starts in Chinese."""
    seen: dict[str, object] = {}

    def fake_serve(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(web, "serve", fake_serve)

    assert cli.main(["web"]) == 0
    assert seen["language"] == "zh"


def test_the_language_of_the_shell_is_not_the_language_of_the_page(monkeypatch):
    """The shell of the user does not decide the language of the page."""
    seen: dict[str, object] = {}

    def fake_serve(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(web, "serve", fake_serve)
    monkeypatch.setenv("LANG", "en_US.UTF-8")

    assert cli.main(["web"]) == 0
    assert seen["language"] == "zh"


def test_the_user_may_start_the_page_in_another_language(monkeypatch):
    """The flag of the user is the last word of the page."""
    seen: dict[str, object] = {}

    def fake_serve(**kwargs: object) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(web, "serve", fake_serve)

    assert cli.main(["--lang", "en", "web"]) == 0
    assert seen["language"] == "en"
