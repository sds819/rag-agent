"""The speed of the search: ten thousand pieces, one matrix, one vector.

The benchmark is the promise of the plan: the search of ten thousand pieces
takes less than fifty milliseconds. The pieces are put in once, and the clock
runs only over the search: what is measured is what the user waits for.
"""

import time

import numpy as np
import pytest

from rag_agent.chunk import Chunk
from rag_agent.store import Store

PIECES = 10_000
DIMS = 128
LIMIT_MS = 50.0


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
