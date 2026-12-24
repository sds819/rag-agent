"""The context of an answer is a budget, and the pieces that go into it are chosen to fit."""

from rag_agent import context, words
from rag_agent.context import Budget
from rag_agent.retrieve import Passage

WORDS = ("library", "search", "answer", "library", "paper", "sentence")
"""A word of its own for every piece, so that no two pieces say the same thing."""


def _passages(count: int = 5) -> list[Passage]:
    """The pieces of a library, the best first."""
    return [
        Passage(
            source=f"doc-{at}.md",
            ordinal=at,
            title="",
            text=f"the piece number {at} speaks of {WORDS[at % len(WORDS)]} and of its own work",
            score=1.0 - at / 10,
            identifier=f"id-{at}",
            chunk_id=at + 1,
        )
        for at in range(count)
    ]


def test_the_room_of_the_answer_is_kept_apart():
    """An input that fills the window cuts the answer."""
    budget = Budget(window=12000, knowledge=6000, reserve=2000)

    assert budget.room == 6000


def test_the_room_is_never_more_than_the_window_leaves():
    assert Budget(window=1000, knowledge=6000, reserve=2000).room == 0


def test_a_smaller_budget_gives_fewer_pieces():
    """The budget is a room: it holds what it holds."""
    wide = Budget(window=12000, knowledge=6000, reserve=2000)
    narrow = Budget(window=12000, knowledge=30, reserve=2000)

    many = context.build(_passages(), wide)
    few = context.build(_passages(), narrow)

    assert len(many.pieces) > len(few.pieces)


def test_a_piece_that_does_not_fit_is_left_out_whole():
    """Half a sentence is worse than one piece less."""
    narrow = Budget(window=12000, knowledge=30, reserve=2000)
    passages = _passages()

    built = context.build(passages, narrow)

    texts = [piece.text for piece in built.pieces]
    assert all(text in [passage.text for passage in passages] for text in texts)


def test_the_piece_that_does_not_fit_is_rejected_with_a_reason():
    narrow = Budget(window=12000, knowledge=30, reserve=2000)

    built = context.build(_passages(), narrow)

    assert any(item["reason"] == "budget" for item in built.manifest.rejected)


def test_the_same_words_twice_are_one_piece():
    """Two pieces that say the same thing are one piece."""
    passages = [
        Passage(source="a.md", ordinal=0, title="", text="the cat sleeps", score=0.9, identifier="one"),
        Passage(source="b.md", ordinal=0, title="", text="the cat sleeps", score=0.8, identifier="two"),
    ]

    built = context.build(passages)

    assert len(built.pieces) == 1
    assert built.manifest.rejected[0]["reason"] == "duplicate"


def test_a_piece_under_the_floor_is_left_out():
    built = context.build(_passages(), floor=0.85)

    assert any(item["reason"] == "low_score" for item in built.manifest.rejected)


def test_a_piece_of_a_document_that_is_not_wanted_is_left_out():
    built = context.build(_passages(), wanted={"doc-0.md"})

    assert any(item["reason"] == "filtered" for item in built.manifest.rejected)
    assert all(piece.passage.source == "doc-0.md" for piece in built.pieces)


def test_the_best_piece_goes_first_and_the_second_best_goes_last():
    """The model reads the two ends of a long context more closely."""
    built = context.build(_passages(4))

    assert [piece.passage.identifier for piece in built.pieces] == ["id-0", "id-2", "id-3", "id-1"]


def test_the_parent_is_brought_in_when_there_is_room():
    """The parent is the context around the piece: it is worth more."""
    passages = [
        Passage(source="a.md", ordinal=0, title="", text="the small piece", score=0.9, chunk_id=1),
    ]

    built = context.build(passages, parent_of=lambda chunk_id: "the big piece around it")

    assert built.pieces[0].text == "the big piece around it"


def test_the_small_piece_is_the_fallback_when_the_parent_does_not_fit():
    narrow = Budget(window=12000, knowledge=4, reserve=2000)
    passages = [
        Passage(source="a.md", ordinal=0, title="", text="the small piece", score=0.9, chunk_id=1),
    ]

    built = context.build(passages, narrow, parent_of=lambda chunk_id: "the big piece around it")

    assert built.pieces[0].text == "the small piece"


def test_the_manifest_says_what_went_in_and_what_did_not():
    built = context.build(_passages(3))

    manifest = built.manifest
    assert len(manifest.selected) == len(built.pieces)
    assert manifest.selected[0]["id"] == "id-0"
    assert manifest.budget["reserved_output"] == 2000
    assert manifest.budget["fill_rate"] > 0.0
    assert manifest.trimmed["dropped"] >= 0


def test_the_manifest_is_a_plain_thing():
    """It goes into the run table as it is."""
    built = context.build(_passages(2))

    thing = built.manifest.as_dict()

    assert set(thing) == {"selected", "rejected", "trimmed", "budget", "cache", "conflicts", "history"}
    assert thing["cache"]["prefix_hit"] is False


def test_every_reason_has_a_word_in_both_languages():
    """A reason is a word of the command: it exists in English and in Chinese."""
    for reason in context.REASONS:
        key = context.reason_word(reason)

        assert key in words.WORDS
        assert words.WORDS[key]["en"]
        assert words.WORDS[key]["zh"]


def test_two_documents_that_hold_the_same_section_are_a_conflict():
    """The same section in two documents is a place where they may disagree."""
    passages = [
        Passage(
            source="a.md",
            ordinal=0,
            title="Design > Storage",
            text="the old words of the storage",
            score=0.9,
            identifier="one",
            ingested_at=100.0,
        ),
        Passage(
            source="b.md",
            ordinal=0,
            title="Design > Storage",
            text="the new words of the storage",
            score=0.8,
            identifier="two",
            ingested_at=200.0,
        ),
    ]

    built = context.build(passages)

    assert built.manifest.conflicts[0]["sources"] == ["a.md", "b.md"]
    assert built.manifest.conflicts[0]["ids"] == ["two", "one"]


def test_the_newer_document_comes_first_when_they_conflict():
    """The rule is the plain one: the newer document wins, the older is still there."""
    passages = [
        Passage(
            source="a.md",
            ordinal=0,
            title="Design > Storage",
            text="the old words of the storage",
            score=0.9,
            identifier="one",
            ingested_at=100.0,
        ),
        Passage(
            source="b.md",
            ordinal=0,
            title="Design > Storage",
            text="the new words of the storage",
            score=0.8,
            identifier="two",
            ingested_at=200.0,
        ),
    ]

    built = context.build(passages)

    assert [piece.passage.source for piece in built.pieces] == ["b.md", "a.md"]
