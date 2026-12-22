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
    model = _model(timeout=1.0)

    def broken() -> None:
        raise ValueError("the layer says no")

    with pytest.raises(ValueError):
        model._call(broken)
