"""The router: the road a question takes."""

import re

from rag_agent import route


def test_a_simple_question_takes_the_short_road():
    """Most questions are simple: one search, one answer."""
    road = route.classify("what is the storage?")

    assert road.name == route.SINGLE
    assert road.hops == 1


def test_a_question_that_compares_two_things_takes_the_loop():
    road = route.classify("存储和检索的区别是什么？")

    assert road.name == route.LOOP
    assert road.hops == route.HOPS


def test_a_comparison_in_english_is_a_comparison_too():
    assert route.classify("what is the difference between the two?").name == route.LOOP


def test_a_question_that_asks_two_things_in_turn_takes_the_loop():
    assert route.classify("先说什么是嵌入，然后说什么是重排？").name == route.LOOP


def test_a_long_question_takes_the_loop():
    """A long question wants room to think: it is not a single hop."""
    assert route.classify("x" * (route.LONG + 1)).name == route.LOOP


def test_an_empty_question_takes_no_road_at_all():
    """Nothing was asked, so there is nothing to answer: no money is spent."""
    road = route.classify("   ")

    assert road.name == route.ABSTAIN
    assert road.hops == 0


def test_the_rules_of_the_house_may_be_replaced():
    """A rule that fires on the wrong question is a rule to change."""
    rules = {"only_this": re.compile("only this")}

    assert route.classify("only this question", rules=rules).name == route.LOOP
    assert route.classify("what is the difference?", rules=rules).name == route.SINGLE


def test_the_road_says_why_it_was_chosen():
    assert route.classify("存储和检索的区别是什么？").reason == "comparison"
    assert route.classify("what is it?").reason == "simple"
