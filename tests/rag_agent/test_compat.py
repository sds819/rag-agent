"""The compatibility layer: the door to the models, and what the agent adds."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from rag_agent import compat
from rag_agent.protocols import Usage

DASHSCOPE = "https://cn-beijing.maas.qianwenaiapi.com"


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


def _models(registry: dict[str, dict], **roles: str) -> compat.Models:
    """The models of the roles, over a registry that the test wrote."""
    return compat.Models(saved=_saved(registry), **roles)


def test_the_texts_are_cut_in_batches():
    assert compat._batches(["a", "b", "c"], 2) == [["a", "b"], ["c"]]
    assert compat._batches([], 2) == []
    assert compat._batches(["a"], 0) == [["a"]]


def test_the_key_is_not_a_parameter_of_the_spec():
    """The spec is shown to people: it holds no secret."""
    assert compat._without_key({"api_key": "secret", "api_base": "https://x"}) == {"api_base": "https://x"}


def test_an_embedding_model_of_the_anthropic_protocol_is_allowed_on_a_gateway_that_has_one():
    """The layer moves such a model to the face of the gateway that embeds."""
    registry = {
        "E": {
            "model_name": "anthropic/qwen3.7-text-embedding-flash",
            "mode": "embedding",
            "api_base": f"{DASHSCOPE}/apps/anthropic",
        }
    }

    spec = _models(registry, embedding="E").spec("embedding")

    assert spec.family == "dashscope"
    assert spec.protocol == "anthropic"
    assert spec.supports == ("embedding",)


def test_an_embedding_model_of_the_anthropic_protocol_is_refused_when_there_is_no_such_face():
    """The Anthropic protocol has no embeddings: the agent says so in words."""
    registry = {
        "E": {
            "model_name": "anthropic/some-other-model",
            "mode": "embedding",
            "api_base": "https://example.com/anthropic",
        }
    }
    models = _models(registry, embedding="E")

    with pytest.raises(compat.MissingModelError) as error:
        models.model("embedding")

    assert "anthropic" in str(error.value)


def test_the_spec_of_a_model_holds_no_key():
    registry = {"E": {"model_name": "openai/qwen3-embedding", "mode": "embedding", "api_key": "secret"}}

    spec = _models(registry, embedding="E").spec("embedding")

    assert "api_key" not in spec.kwargs
    assert spec.model == "openai/qwen3-embedding"


def test_a_model_without_a_price_says_the_money_is_unknown():
    """An empty field is not a value: the cost is unknown, not zero."""
    registry = {"E": {"model_name": "openai/a-model-nobody-knows", "mode": "embedding"}}

    spec = _models(registry, embedding="E").spec("embedding")

    assert spec.priced is False


def test_a_model_that_sees_is_a_model_of_the_role_of_the_one_that_sees():
    """The layer does not know this role: the registry says what the entry is for."""
    registry = {"V": {"model_name": "openai/qwen-vl-max", "mode": "vision"}}

    spec = _models(registry, vision="V").spec("vision")

    assert spec.supports == ("vision",)
    assert spec.model == "openai/qwen-vl-max"


def test_a_model_that_sees_is_not_a_model_that_answers():
    """The figure is read by the model that sees, not by the one that writes."""
    registry = {"V": {"model_name": "openai/qwen-vl-max", "mode": "vision"}}

    models = _models(registry, vision="V")

    assert models.of("vision") == "V"
    assert models.of("chat") == ""


def test_the_money_of_two_calls_is_added():
    one = Usage(cost=0.25, tokens=10)
    other = Usage(cost=0.75, tokens=5)

    total = one + other

    assert total.cost == pytest.approx(1.0)
    assert total.tokens == 15


def test_a_call_without_a_price_makes_the_sum_unknown():
    """Unknown plus known is unknown: the agent does not add a zero."""
    total = Usage(cost=0.25, tokens=10) + Usage(cost=None, tokens=5, priced=False)

    assert total.cost is None
    assert total.priced is False
    assert total.tokens == 15


def _model(timeout: float = 0.0) -> compat.Model:
    """A model that is never called: the door is all that is tested."""
    spec = compat.ModelSpec(
        role="chat",
        name="C",
        model="openai/a-model",
        family="",
        protocol="openai",
        declared_mode="chat",
        supports=("chat",),
        priced=False,
        kwargs={},
    )
    resolved = {"model_name": "openai/a-model", "model_kwargs": {}}
    return compat.Model(spec, resolved, timeout=timeout)


def test_a_call_that_answers_in_time_is_given_back():
    assert _model()._call(lambda: "the answer") == "the answer"


def test_a_call_that_hangs_is_given_up_on():
    """The layer has no timeout: the agent does not hang with it."""
    model = _model(timeout=0.05)

    with pytest.raises(compat.ModelTimeout):
        model._call(lambda: time.sleep(5))


def test_the_error_of_the_layer_is_given_back():
    """The failure of the layer is the failure of the agent, said in its words."""
    model = _model(timeout=1.0)

    def broken() -> None:
        raise ValueError("the layer says no")

    with pytest.raises(compat.ModelFailure) as caught:
        model._call(broken)
    assert "the layer says no" in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


def test_a_call_without_a_deadline_also_says_the_failure_in_words():
    """A model with no timeout is guarded as well: the words do not depend on the deadline."""
    model = _model(timeout=0.0)

    def broken() -> None:
        raise ValueError("the layer says no")

    with pytest.raises(compat.ModelFailure) as caught:
        model._call(broken)
    assert "the layer says no" in str(caught.value)


class _Small:
    """A model that holds two texts and says so."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]):
        """The vectors of the texts — or a complaint about the size of them."""
        self.calls.append(list(texts))
        if len(texts) > 2:
            raise ValueError("batch size is invalid, it should not be larger than 2")
        return SimpleNamespace(vectors=[[1.0, 0.0] for _ in texts], cost=0.0, tokens=1)


def test_a_batch_the_model_cannot_hold_is_cut_in_half():
    """The layer does not know the limit of the model: the agent finds it out."""
    model = _model()
    backend = _Small()
    model._backend = backend

    vectors, usage = model.embed(["a", "b", "c", "d"])

    assert len(vectors) == 4
    assert usage.tokens == 2
    assert model.batch == 2
    assert backend.calls[0] == ["a", "b", "c", "d"]
    assert all(len(call) <= 2 for call in backend.calls[1:])


def test_an_error_that_is_not_about_the_batch_is_given_back():
    """The error of the layer comes back in the words of the agent."""
    model = _model()

    def broken(texts: list[str]):
        raise ValueError("the layer says no")

    model._backend = SimpleNamespace(embed=broken)

    with pytest.raises(compat.ModelFailure) as caught:
        model.embed(["a", "b"])
    assert "the layer says no" in str(caught.value)
    assert isinstance(caught.value.__cause__, ValueError)


def test_the_mode_that_the_layer_drops_is_read_from_its_file(tmp_path, monkeypatch):
    """The layer knows three modes: the fourth is the agent's own, and it is read."""
    file = tmp_path / "settings.yaml"
    file.write_text(
        "models:\n  V:\n    model_name: qwen3-vl-plus\n    mode: vision\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(compat, "settings_path", lambda: file)
    monkeypatch.setattr(
        compat, "layer_settings", lambda: SimpleNamespace(models={"V": {"model_name": "qwen3-vl-plus"}})
    )

    registry = compat.registry()

    assert registry["V"]["mode"] == "vision"


def test_the_entry_of_a_model_is_found_by_the_model_behind_it():
    """A collection remembers the model, and the registry is written in names."""
    registry = {
        "A_CHAT": {"model_name": "openai/a", "mode": "chat"},
        "B_EMBED": {"model_name": "openai/b", "mode": "embedding"},
    }

    assert compat.entry_of_model("openai/b", registry, _saved(registry)) == "B_EMBED"
    assert compat.entry_of_model("openai/a", registry, _saved(registry)) == "A_CHAT"
    assert compat.entry_of_model("openai/nothing", registry, _saved(registry)) == ""


def test_the_entry_that_embeds_wins_over_the_one_that_only_talks():
    """Only the entry that embeds may make the vectors of a collection."""
    registry = {
        "A_CHAT": {"model_name": "openai/same", "mode": "chat"},
        "B_EMBED": {"model_name": "openai/same", "mode": "embedding"},
    }

    assert compat.entry_of_model("openai/same", registry, _saved(registry)) == "B_EMBED"


def _two_talkers() -> dict[str, dict]:
    """A registry with two models that talk, of two families."""
    return {
        "A_CHAT": {"model_name": "anthropic/MiniMax-M2.5", "mode": "chat"},
        "B_CHAT": {"model_name": "openai/qwen3-max", "mode": "chat"},
        "C_EMBED": {"model_name": "openai/qwen3.7-text-embedding-flash", "mode": "embedding"},
    }


def test_the_judge_is_never_the_model_that_writes_the_answer():
    """A model that grades its own words is not a judge."""
    models = _models(_two_talkers(), chat="A_CHAT", judge="A_CHAT")

    with pytest.raises(compat.MissingModelError) as error:
        models.judge_model("minimax")

    assert "judge itself" in str(error.value)


def test_the_judge_is_another_model_of_the_registry():
    """The judge is found in the registry, and it is not the writer."""
    models = _models(_two_talkers(), chat="A_CHAT")

    judge, note = models.judge_model("minimax")

    assert judge is not None
    assert judge.spec.name == "B_CHAT"
    assert note == ""


def test_an_embedding_model_is_not_a_judge():
    """A model that embeds is not asked to read an answer."""
    registry = {"A_CHAT": {"model_name": "anthropic/MiniMax-M2.5", "mode": "chat"}}

    judge, _ = _models(registry, chat="A_CHAT").judge_model("minimax")

    assert judge is None


def test_a_judge_of_the_same_family_is_said_so():
    """A judge of the same family is the model telling itself that it is right."""
    registry = {
        "A_CHAT": {"model_name": "anthropic/MiniMax-M2.5", "mode": "chat"},
        "B_CHAT": {"model_name": "anthropic/MiniMax-M3", "mode": "chat"},
    }
    models = _models(registry, chat="A_CHAT")

    judge, note = models.judge_model("minimax")

    assert judge is not None
    assert judge.spec.name == "B_CHAT"
    assert "minimax" in note


def test_a_judge_that_is_the_writer_behind_another_name_is_said_so():
    """Two roads to one model: the judge is the writer, and the note says so."""
    registry = {
        "A_CHAT": {"model_name": "anthropic/MiniMax-M2.5", "mode": "chat"},
        "B_CHAT": {"model_name": "openai/MiniMax-M2.5", "mode": "chat"},
    }
    models = _models(registry, chat="A_CHAT")

    judge, note = models.judge_model("minimax")

    assert judge is not None
    assert judge.spec.name == "B_CHAT"
    assert "same model" in note


def test_the_judge_the_user_pinned_is_the_judge():
    """The user wins, as with every other pin."""
    registry = {
        "A_CHAT": {"model_name": "anthropic/MiniMax-M2.5", "mode": "chat"},
        "B_CHAT": {"model_name": "openai/qwen3-max", "mode": "chat"},
        "C_CHAT": {"model_name": "openai/gpt-4o", "mode": "chat"},
    }
    models = _models(registry, chat="A_CHAT", judge="C_CHAT")

    judge, _ = models.judge_model("minimax")

    assert judge is not None
    assert judge.spec.name == "C_CHAT"
