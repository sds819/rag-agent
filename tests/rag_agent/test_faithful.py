"""The judge of the faithfulness: is the answer behind the pieces it was given?

Nothing here calls a network: the judge is a fake that writes the verdicts it
was told to write, and the reading of those verdicts is what is checked.
"""

from __future__ import annotations

import json

from rag_agent import faithful

from .fakes import FakeJudge


def _judge(answer: str) -> FakeJudge:
    """A judge that writes what it was told to write."""
    return FakeJudge(answer=answer)


def test_the_judge_is_given_the_pieces_the_question_and_the_answer():
    """The judge reads what the answer was made of."""
    judge = _judge('{"claims": []}')

    faithful.judge("q", "the answer", [("c7f3a2", "the text of the piece")], judge)

    given = judge.messages[1]["content"]
    assert "[c7f3a2] the text of the piece" in given
    assert "The question: q" in given
    assert "The answer: the answer" in given


def test_the_share_of_the_claims_the_pieces_back_is_the_number():
    """The number of the faithfulness is the share of the claims that stand."""
    judge = _judge(
        json.dumps(
            {
                "claims": [
                    {"claim": "the first", "supported": True, "because": "the piece says it"},
                    {"claim": "the second", "supported": False, "because": "the piece does not"},
                ]
            },
            ensure_ascii=False,
        )
    )

    said = faithful.judge("q", "the answer", [], judge)

    assert said.score == 0.5
    assert said.unfaithful == ("the second",)
    assert said.cost == 0.25
    assert said.model == "fake-judge"


def test_a_verdict_that_cannot_be_read_is_unknown_and_not_zero():
    """A judge that answers with prose has not answered."""
    judge = _judge("I think the answer is fine.")

    said = faithful.judge("q", "the answer", [], judge)

    assert said.score is None
    assert said.verdicts == ()


def test_an_answer_that_makes_no_claim_has_no_faithfulness_to_measure():
    """A refusal must not look like a perfect answer."""
    judge = _judge('{"claims": []}')

    said = faithful.judge("q", "the library does not say", [], judge)

    assert said.score is None


def test_the_money_of_the_judge_is_the_money_of_the_judge():
    """Looking at an answer costs money, and that money is its own."""
    judge = FakeJudge(answer='{"claims": []}', priced=False)

    said = faithful.judge("q", "the answer", [], judge)

    assert said.cost is None
    assert said.priced is False


def test_the_verdicts_are_read_even_when_the_judge_writes_around_them():
    """A judge that writes a word before the JSON still has answered."""
    judge = _judge('Here it is: {"claims": [{"claim": "c", "supported": true}]} done.')

    said = faithful.judge("q", "the answer", [], judge)

    assert said.score == 1.0
    assert said.verdicts[0].claim == "c"
