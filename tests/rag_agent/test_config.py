"""The roles: which entry of the registry does what."""

import pytest

from rag_agent import config, words

REGISTRY = {
    "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
    "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
    "C_RERANK": {"model_name": "openai/c", "mode": "rerank"},
    "D_PLAIN": {"model_name": "openai/d"},
    "E_VISION": {"model_name": "openai/e", "mode": "vision"},
}


def test_the_roles_are_found_by_the_mode_of_the_entries():
    roles = config.roles(REGISTRY)

    assert roles.embedding == "B_EMBED"
    assert roles.rerank == "C_RERANK"
    assert roles.chat == "A_CHAT"
    assert roles.vision == "E_VISION"


def test_a_model_that_sees_is_a_role_of_its_own():
    """The model that sees a picture is not the model that writes the answer."""
    roles = config.roles(REGISTRY)

    assert "E_VISION" in roles.options("vision")
    assert "E_VISION" not in roles.options("chat")


def test_an_entry_without_a_mode_chats():
    roles = config.roles({"ONLY": {"model_name": "openai/only"}})

    assert roles.chat == "ONLY"
    assert roles.embedding == ""


def test_the_first_entry_of_a_role_wins():
    roles = config.roles({"Z_EMBED": {"mode": "embedding"}, "A_EMBED": {"mode": "embedding"}})

    assert roles.embedding == "A_EMBED"


def test_the_file_of_the_user_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_roles({"embedding": "MY_EMBED"})

    roles = config.roles(REGISTRY)

    assert roles.embedding == "MY_EMBED"
    assert roles.rerank == "C_RERANK"


def test_the_file_of_the_user_that_is_broken_says_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    (tmp_path / "settings.yaml").write_text(": not yaml", encoding="utf-8")

    assert config.roles(REGISTRY).embedding == "B_EMBED"


def test_the_file_of_the_user_is_written(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    path = config.write_roles({"embedding": "E", "chat": "C"})

    assert "embedding: E" in path.read_text(encoding="utf-8")
    assert "rerank" not in path.read_text(encoding="utf-8")


def test_setting_one_role_keeps_the_others(tmp_path, monkeypatch):
    """The user pins one role and does not unpin the rest."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_roles({"embedding": "E", "chat": "C"})

    config.write_roles({"chat": "OTHER"})

    roles = config.roles(REGISTRY)
    assert roles.embedding == "E"
    assert roles.chat == "OTHER"


def test_a_role_that_is_set_to_nothing_is_unpinned(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_roles({"embedding": "E"})

    config.write_roles({"embedding": ""})

    assert config.roles(REGISTRY).embedding == "B_EMBED"


def test_every_role_says_where_it_came_from(tmp_path, monkeypatch):
    """A setting without a source is a guess: the user wants to know who decided."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_roles({"chat": "MINE"})

    sources = config.sources(REGISTRY)

    assert sources["chat"] == config.USER
    assert sources["embedding"] == config.REGISTRY
    assert sources["rerank"] == config.REGISTRY


def test_a_role_that_nobody_offers_says_so():
    assert config.sources({"A_CHAT": {"mode": "chat"}})["embedding"] == config.NONE


def test_the_configuration_is_described_with_its_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_roles({"chat": "MINE"})

    shown = config.describe(REGISTRY)

    assert shown["home"] == str(tmp_path)
    assert shown["settings_exists"] is True
    assert shown["roles"]["chat"] == {"name": "MINE", "source": config.USER}
    assert shown["roles"]["embedding"]["source"] == config.REGISTRY
    assert shown["index"].endswith("index.db")


def test_the_collection_in_use_is_pinned_by_the_user(tmp_path, monkeypatch):
    """The blue-green switch: the setting says which collection is used."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    config.write_collection("blue")

    assert config.collection() == "blue"


def test_a_collection_that_is_set_to_nothing_is_unpinned(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_collection("blue")

    config.write_collection("")

    assert config.collection() == ""


def test_the_collection_says_where_it_came_from(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_collection("blue")

    shown = config.describe(REGISTRY)

    assert shown["collection"] == {"name": "blue", "source": config.USER}
    assert config.describe(REGISTRY)["collection"]["source"] in (config.USER, config.NONE)


def test_the_judge_is_pinned_by_the_user(tmp_path, monkeypatch):
    """The judge is a setting of the user, like the collection is."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    config.write_judge("A_JUDGE")

    assert config.judge() == "A_JUDGE"
    assert config.describe(REGISTRY)["judge"] == {"name": "A_JUDGE", "source": config.USER}


def test_a_judge_that_is_set_to_nothing_is_unpinned(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_judge("A_JUDGE")

    config.write_judge("")

    assert config.judge() == ""
    assert config.describe(REGISTRY)["judge"]["source"] == config.NONE


def test_the_numbers_of_the_search_are_pinned_by_the_user(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))

    config.write_knob("top_n", "3")
    config.write_knob("weights", "1.0,0.8")
    config.write_knob("mmr_lambda", "0.3")

    numbers = config.numbers()
    assert numbers["top_n"] == 3
    assert numbers["weights"] == [1.0, 0.8]
    assert numbers["mmr_lambda"] == pytest.approx(0.3)


def test_the_dpi_of_the_user_is_pinned():
    """The user may say how many dots an inch of a page is drawn with."""
    config.write_knob("ocr_dpi", "200")

    numbers = config.numbers()

    assert numbers["ocr_dpi"] == 200


def test_a_dpi_that_is_not_a_number_is_not_pinned():
    """A number that is not a number is not pinned: the default is used."""
    config.write_knob("ocr_dpi", "many")

    numbers = config.numbers()

    assert "ocr_dpi" not in numbers


def test_a_dpi_that_is_too_small_or_too_big_is_not_pinned():
    """A page that is drawn with too few dots has no words in it."""
    config.write_knob("ocr_dpi", "12")
    numbers = config.numbers()
    config.write_knob("ocr_dpi", "4000")
    other = config.numbers()

    assert "ocr_dpi" not in numbers
    assert "ocr_dpi" not in other


def test_a_number_that_is_not_a_number_is_not_pinned(tmp_path, monkeypatch):
    """A broken file says nothing: the default is used."""
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_knob("top_n", "many")
    config.write_knob("weights", "1.0")
    config.write_knob("mmr_lambda", "2.0")

    assert config.numbers() == {}


def test_a_number_that_is_set_to_nothing_is_unpinned(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_knob("top_n", "3")

    config.write_knob("top_n", "")

    assert "top_n" not in config.numbers()


def test_the_numbers_say_where_they_came_from(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_AGENT_HOME", str(tmp_path))
    config.write_knob("top_n", "3")

    shown = config.describe(REGISTRY, {"top_k": 40, "top_n": 6, "weights": None, "mmr_lambda": 0.7})

    assert shown["knobs"]["top_n"] == {"value": 3, "source": config.USER}
    assert shown["knobs"]["top_k"] == {"value": 40, "source": config.DEFAULT}


@pytest.mark.parametrize("key", sorted(words.WORDS))
def test_every_word_exists_in_both_languages(key):
    word = words.WORDS[key]

    assert word.get("en"), f"the word '{key}' has no English"
    assert word.get("zh"), f"the word '{key}' has no Chinese"
