"""The two roads of the search are put together, and the best pieces are chosen."""

import pytest

from rag_agent.fusion import Candidate, ceiling, mmr, overlap, rrf


def test_a_piece_that_both_roads_know_beats_a_piece_that_one_knows():
    """The roads know different things: a piece both of them like is worth having."""
    scores = rrf([["a", "b"], ["c", "a"]])

    assert scores["a"] > scores["b"]
    assert scores["a"] > scores["c"]


def test_the_ranks_are_fused_and_not_the_scores():
    """The first of a road is worth a lot, the tenth is worth little."""
    scores = rrf([["a", "b", "c"]])

    assert scores["a"] > scores["b"] > scores["c"]
    assert scores["a"] == pytest.approx(1 / 61)


def test_the_weight_of_a_road_is_told():
    scores = rrf([["a"], ["b"]], weights=[2.0, 1.0])

    assert scores["a"] > scores["b"]


def test_the_ceiling_is_the_score_of_the_first_of_every_road():
    assert ceiling(2) == pytest.approx(2 / 61)
    assert ceiling(1) == pytest.approx(1 / 61)


def test_the_same_words_make_the_same_text():
    assert overlap("the cat sleeps", "the cat sleeps") == pytest.approx(1.0)
    assert overlap("the cat sleeps", "the dog runs") == pytest.approx(1 / 5)


def test_the_chinese_is_compared_by_its_pairs():
    """The words of the index: the Chinese of the two is cut into pairs."""
    assert overlap("重排模型", "重排模型在哪里") > 0.0
    assert overlap("重排模型", "向量召回") == pytest.approx(0.0)


def test_a_piece_that_says_the_same_thing_is_put_apart():
    """The answer is short: five pieces of one paragraph are worth less than five places."""
    candidates = [
        Candidate(key="a", score=1.0, text="the cat sleeps", source="one.md"),
        Candidate(key="b", score=0.7, text="the cat sleeps again", source="two.md"),
        Candidate(key="c", score=0.6, text="the dog runs", source="three.md"),
    ]

    names = mmr(candidates, 2)

    assert names == ["a", "c"]


def test_a_second_piece_of_the_same_document_is_put_down():
    candidates = [
        Candidate(key="a", score=1.0, text="the cat sleeps", source="one.md"),
        Candidate(key="b", score=0.9, text="the dog runs", source="one.md"),
        Candidate(key="c", score=0.8, text="the bird flies", source="two.md"),
    ]

    names = mmr(candidates, 2)

    assert names == ["a", "c"]


def test_the_relevance_wins_when_nothing_is_alike():
    candidates = [
        Candidate(key="a", score=1.0, text="the cat sleeps", source="one.md"),
        Candidate(key="b", score=0.9, text="the dog runs", source="two.md"),
    ]

    assert mmr(candidates, 2) == ["a", "b"]
