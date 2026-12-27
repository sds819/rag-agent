"""The words of a document that was read, kept for the writing into the index.

The page reads a document to show the user its words, and the user then
writes it into the index: the document is read a second time, and a book of
forty-two megabytes is read for nothing. The words of the first reading are
kept here, and the second reading is not needed as long as the file has not
changed since.

The keeping is in the memory of the page and not on the disk: the words are
the user's own and the index keeps them anyway, and the page does not fill
the disk of the machine with copies of the books of the user.
"""

from __future__ import annotations

import threading
from pathlib import Path

from rag_agent import document

LIMIT = 8
"""How many documents are kept: the oldest one is let go."""


class Kept:
    """The words of the documents that were read, by the file they came from.

    The file is the key and its time is the seal: a file that has changed
    since it was read is read again, because its words are not the words
    that were read.
    """

    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = limit
        """How many documents are kept: the oldest one is let go."""
        self._documents: dict[str, tuple[float, int, document.Document]] = {}
        self._lock = threading.Lock()
        """The lock of the keeping: two requests of two threads share it."""

    def put(self, path: Path | str, read: document.Document) -> None:
        """The words of a document that was read are kept."""
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            """A file that is not there has no words to keep."""
            return
        with self._lock:
            self._documents[str(path)] = (float(stat.st_mtime), int(stat.st_size), read)
            while len(self._documents) > self.limit:
                self._documents.pop(next(iter(self._documents)))

    def get(self, path: Path | str) -> document.Document | None:
        """The words of the document, if the file has not changed since.

        The words are none when the file was never read here, and when the
        file has changed since it was: the words that were read are the
        words of the file that was read, and not of another one.
        """
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            return None
        with self._lock:
            found = self._documents.get(str(path))
        if found is None:
            return None
        mtime, size, read = found
        if mtime != float(stat.st_mtime) or size != int(stat.st_size):
            """The file has changed since it was read: it is read again."""
            with self._lock:
                self._documents.pop(str(path), None)
            return None
        return read

    def forget(self, path: Path | str) -> None:
        """The words of a document are let go."""
        with self._lock:
            self._documents.pop(str(path), None)
