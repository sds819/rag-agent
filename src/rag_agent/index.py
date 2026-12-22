"""The index: the documents are read, cut into pieces, embedded, and written down.

A document that is read twice is written once: the pieces of a source are taken
away before the new ones are put down. The model is asked in batches, and the
money of the call is kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_agent.chunk import chunk_text
from rag_agent.protocols import Usage
from rag_agent.store import Store

SUFFIXES = (".md", ".markdown", ".txt", ".rst")
"""The kinds of file that are read. A file of another kind is not a document."""

BATCH = 16
"""How many texts are sent to the model at once."""


def _hidden(path: Path) -> bool:
    """Whether a file is in a hidden directory: the index does not read those."""
    return any(part.startswith(".") and part not in (".", "..") for part in path.parts)


def documents(paths: list[str]) -> list[Path]:
    """The files of the paths: a file, or every document under a directory.

    The same file is given once: a directory given twice does not write the
    same document twice.
    """
    out: list[Path] = []
    seen: set[str] = set()
    for given in paths:
        path = Path(given)
        if path.is_dir():
            found = [
                item
                for item in sorted(path.rglob("*"))
                if item.is_file() and item.suffix.lower() in SUFFIXES and not _hidden(item)
            ]
        elif path.is_file():
            found = [path]
        else:
            found = []
        for item in found:
            key = str(item.absolute())
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
    return out


class Indexer:
    """The writing of the index: a document goes in, its pieces and their vectors come out."""

    def __init__(self, store: Store, embedder: Any, batch: int = BATCH) -> None:
        self.store = store
        self.embedder = embedder
        self.batch = batch
        self.usage = Usage()
        """What the embedding of the documents cost. Unknown is not zero."""

    def add_text(self, source: str, text: str) -> int:
        """A text goes into the index. The answer is how many pieces it became."""
        return self.add_batch([(source, text)])

    def add_batch(self, items: list[tuple[str, str]]) -> int:
        """Many texts go in at once, and the model is asked in batches.

        The pieces of a source are taken away before the new ones are put down:
        a document that is read twice is in the index once.
        """
        prepared: list[tuple[str, Any]] = []
        for source, text in items:
            prepared += [(source, chunk) for chunk in chunk_text(text, source)]
        vectors: list[list[float]] = []
        for start in range(0, len(prepared), self.batch):
            group = prepared[start : start + self.batch]
            found, usage = self.embedder.embed([chunk.text for _, chunk in group])
            vectors += list(found)
            self.usage = self.usage + usage
        for source in {source for source, _ in items}:
            self.store.delete(source)
        for (_, chunk), vector in zip(prepared, vectors, strict=False):
            self.store.add(chunk, vector)
        return len(prepared)

    def add(self, path: Path) -> int:
        """A document of the disk goes into the index."""
        text = path.read_text(encoding="utf-8", errors="replace")
        return self.add_text(str(path), text)
