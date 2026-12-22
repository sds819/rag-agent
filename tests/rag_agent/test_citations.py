"""The citations of an answer: the names it gave, and what is behind them."""

from rag_agent import citations
from rag_agent.chunk import identifier


def test_the_names_of_an_answer_are_read():
    """The model is told to write the name of the piece after every claim."""
    text = "The cut is by tokens [c7f3a2]. The parent is the context [a1b2c3]."

    assert citations.parse(text) == ["c7f3a2", "a1b2c3"]


def test_a_name_that_is_written_twice_is_one_name():
    assert citations.parse("[c7f3a2] and again [c7f3a2]") == ["c7f3a2"]


def test_a_name_that_is_not_a_name_is_not_a_citation():
    """A number in square brackets is not the name of a piece."""
    assert citations.parse("the answer [1] and [2]") == []


def test_a_name_that_was_given_to_the_model_is_valid():
    found = citations.check("the cut [c7f3a2]", retrieved={"c7f3a2"})

    assert found[0].id == "c7f3a2"
    assert found[0].in_retrieved is True
    assert found[0].valid is True


def test_a_name_that_was_never_given_is_not_in_the_retrieved():
    found = citations.check("the cut [zz9999]", retrieved={"c7f3a2"}, known={"c7f3a2"})

    assert found[0].in_retrieved is False
    assert found[0].valid is False


def test_a_name_of_a_piece_that_is_in_the_library_is_valid():
    """The piece was not given to the model, but it is a piece of the library."""
    found = citations.check("the cut [c7f3a2]", retrieved=set(), known={"c7f3a2"})

    assert found[0].in_retrieved is False
    assert found[0].valid is True


def test_the_name_of_a_piece_is_the_same_and_another_collection_is_another():
    """The name of a piece is the same wherever it is asked for."""
    assert identifier("a.md", 0, "default") == identifier("a.md", 0, "default")
    assert identifier("a.md", 0, "default") != identifier("a.md", 0, "another")


def test_a_title_that_was_written_instead_of_a_name_is_turned_back():
    """The model wrote the title of the piece: the piece is still known."""
    text = "The window is 8192 tokens [Defaults v2 > Context window]."

    out = citations.normalize(text, {"Defaults v2 > Context window": "c7f3a2"})

    assert out == "The window is 8192 tokens [c7f3a2]."


def test_a_bracket_that_is_not_a_title_is_left_alone():
    """A word in square brackets may be a word of the answer, and not a reference."""
    out = citations.normalize("the answer is [unknown] here", {"A title": "c7f3a2"})

    assert out == "the answer is [unknown] here"


def test_an_answer_without_titles_is_left_as_it_is():
    assert citations.normalize("[c7f3a2]", {}) == "[c7f3a2]"
