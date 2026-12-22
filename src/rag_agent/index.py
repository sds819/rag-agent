"""The index: the documents are read, cut into pieces, embedded, and written down."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_agent.chunk import chunk_text
from rag_agent.store import Store

SUFFIXES = (".md", ".markdown", ".txt", ".rst")
"""The kinds of file that are read. A file of another kind is not a document."""

BATCH = 16
"""How many texts are sent to the model at once."""


def documents(paths: list[str]) -> list[Path]:
    """The files of the paths: a file, or every document under a directory."""
    out: list[Path] = []
    for given in paths:
        path = Path(given)
        if path.is_dir():
            out += [found for found in sorted(path.rglob("*")) if found.is_file() and found.suffix.lower() in SUFFIXES]
        elif path.is_file():
            out.append(path)
    return out


class Indexer:
    """The writing of the index: a document goes in, its pieces and their vectors come out."""

    def __init__(self, store: Store, embedder: Any, batch: int = BATCH) -> None:
        self.store = store
        self.embedder = embedder
        self.batch = batch

    def add_text(self, source: str, text: str) -> int:
        """A text goes into the index. The answer is how many pieces it became."""
        chunks = chunk_text(text, source)
        if not chunks:
            return 0
        vectors = self.embedder.embed([chunk.text for chunk in chunks]).vectors
        for chunk, vector in zip(chunks, vectors, strict=False):
            self.store.add(chunk, vector)
        return len(chunks)

    def add_batch(self, items: list[tuple[str, str]]) -> int:
        """Many texts go in at once, and the model is asked in batches."""
        count = 0
        for start in range(0, len(items), self.batch):
            group = items[start : start + self.batch]
            chunks = []
            for source, text in group:
                chunks += chunk_text(text, source)
            if not chunks:
                continue
            vectors = self.embedder.embed([chunk.text for chunk in chunks]).vectors
            for chunk, vector in zip(chunks, vectors, strict=False):
                self.store.add(chunk, vector)
            count += len(chunks)
        return count

    def add(self, path: Path) -> int:
        """A document of the disk goes into the index."""
        text = path.read_text(encoding="utf-8", errors="replace")
        return self.add_text(str(path), text)
