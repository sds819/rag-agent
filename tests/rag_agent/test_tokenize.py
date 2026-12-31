"""The count of the tokens: the tokenizer of the industry, and the guess.

The agent counts with the tokenizer of the industry, `o200k_base`: the words
of it live in the layer, so the count needs no key and no network, and it is
the same in every room.
"""

import socket

from rag_agent import chunk, tokenize
from rag_agent.compat import ENCODING, counter


def test_the_count_is_the_count_of_the_industry():
    """The words are counted by the tokenizer, and the numbers are the ones of it."""
    count = counter()

    assert count("hello world") == 2
    assert count("print(0)") == 4
    assert count("the quick brown fox jumps over the lazy dog") == 9
    assert count("") == 0


def test_the_count_needs_no_network(monkeypatch):
    """The words of the tokenizer are in the layer: no key and no network."""

    def deny(*args, **kwargs):
        raise AssertionError("the count went to the network")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    counter.cache_clear()
    """The file of the words is read again, from the layer: it is not fetched."""

    assert counter()("hello world") == 2


def test_the_guess_is_still_there():
    """The guess is kept for the words that are counted before the layer is asked.

    The guess of the code is short: a letter of Latin is worth a quarter of a
    token, and the code is letters.
    """
    text = "print(0)\n" * 20

    assert tokenize.estimate(text) > 0
    assert tokenize.estimate(text) < counter()(text)


def test_the_agent_counts_with_the_tokenizer():
    """The one who counts the tokens is the one of the industry."""
    assert tokenize.counted("hello world") == counter()("hello world")
    assert tokenize.ESTIMATOR is tokenize.counted


def test_the_fingerprint_of_the_cut_names_the_encoding():
    """A cut that counts with another tokenizer cuts the same words differently."""
    assert chunk.CHUNKER.startswith("token-level-")
    assert chunk.CHUNKER.endswith(f"-quarter-sentence-fit-tree-cohesion-joined-{ENCODING}")


def test_the_fingerprint_of_the_cut_names_the_sizes_of_every_level():
    """The level of a heading says how big its pieces are, and the name says so."""
    for _level, (parent, child) in chunk.LEVELS.items():
        assert f"{parent}/{child}" in chunk.CHUNKER
    assert chunk.sizes_of(2) == (chunk.PARENT, chunk.CHILD, chunk.OVERLAP)
    """The second level is the size that is used most."""
    assert chunk.sizes_of(0) == chunk.sizes_of(2)
    """A document without a heading is the second level."""
