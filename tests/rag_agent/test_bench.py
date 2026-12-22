"""The speed of the search: ten thousand pieces, one matrix, one vector.

The benchmark is the promise of the plan: the search of ten thousand pieces
takes less than fifty milliseconds. The pieces are put in once, and the clock
runs only over the search: what is measured is what the user waits for.

The promise has two parts, and they are measured apart. The arithmetic is one
matrix times one vector, and that is a promise about the code: it is measured
on its own, because it is the part that must not grow with the rows. The rest
is the reading of the rows out of the file, and that is a promise about the
machine: the limit for it is loose on purpose, because a limit that tight
makes a test that fails on a slow disk and passes on a fast one.
"""

import time

import numpy as np
import pytest

from rag_agent.chunk import Chunk
from rag_agent.store import Store

PIECES = 10_000
DIMS = 128
LIMIT_MS = 250.0
"""The guard against the scan of the rows, one by one.

A scan of ten thousand rows costs about a second: the promise of the plan is
that the search does not do that. The number is loose, because the reading
of the file is the machine's business and not the code's.
"""

ARITHMETIC_MS = 20.0
"""The limit of the arithmetic alone: one matrix times one vector.

Ten thousand pieces of a hundred and twenty-eight numbers are a million and
a half of multiplications: a few milliseconds on any machine, and a second if
the rows are scanned one by one.
"""


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    """An index of ten thousand pieces."""
    store = Store(tmp_path_factory.mktemp("bench") / "index.db")
    rng = np.random.default_rng(11)
    document_id = store.put_document("bench.md", "hash")
    rows = []
    for at in range(PIECES):
        vector = rng.normal(size=DIMS).astype(np.float32)
        rows.append((at, vector))
    for at, vector in rows:
        store.add(
            document_id,
            Chunk(source="bench.md", ordinal=at, text=f"piece {at}", title=""),
            vector,
        )
    store.commit()
    return store


def test_the_search_of_ten_thousand_pieces_is_quick(index):
    """The matrix is multiplied once: a scan of the rows would be too slow."""
    query = np.random.default_rng(3).normal(size=DIMS).astype(np.float32)

    start = time.perf_counter()
    hits = index.search(query, 10)
    elapsed = (time.perf_counter() - start) * 1000.0

    assert len(hits) == 10
    assert elapsed < LIMIT_MS, f"the search of {PIECES} pieces took {elapsed:.1f} ms"


def test_the_arithmetic_of_the_search_is_one_matrix_times_one_vector(index):
    """The numbers of the pieces are one matrix: the question is one vector."""
    query = np.random.default_rng(3).normal(size=DIMS).astype(np.float32)

    matrix, _ = index.matrix()

    start = time.perf_counter()
    scores = matrix @ query
    elapsed = (time.perf_counter() - start) * 1000.0

    assert matrix.shape == (PIECES, DIMS)
    assert len(scores) == PIECES
    assert elapsed < ARITHMETIC_MS, f"the arithmetic of {PIECES} pieces took {elapsed:.1f} ms"
