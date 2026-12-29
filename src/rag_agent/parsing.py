"""The parses of the documents: they run in the background, and the page says where they are.

A book of pictures takes a minute to be read, and a page that waits for it
looks frozen: the browser waits, the reader waits, and nobody says what is
happening. So the read runs in a thread of its own, and the page is told
where the read is — and it asks again, and again, until the document is
read.

The parses are kept in the memory of the page and not on the disk: the words
of the document are the user's own, and the page does not fill the disk of
the machine with copies of the books of the user.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

LIMIT = 4
"""How many parses are kept: the oldest one is let go."""

WAIT = 1.0
"""How long the page waits for a document before it goes on without it.

A moment is enough for a text and for a page of a book. A book of pictures
takes a minute, and the page does not wait for it: it says where the read
is, and it comes back for the words.
"""


@dataclass
class Parse:
    """One parse of one document: where it is, and what it found."""

    state: str = "running"
    """running, done or failed."""
    progress: str = ""
    """The last line of the progress of the read."""
    original: str = ""
    """The words of the document."""
    parsed: str = ""
    """The pieces the document was cut into."""
    trouble: str = ""
    """What was not read of the document, when something was not."""
    wanted: str = ""
    """The piece the reader came for: it is marked among the pieces."""
    stamp: tuple[float, int] = (0.0, 0)
    """The time and the size of the file, when it was read."""
    done: threading.Event = field(default_factory=threading.Event)
    """The read is over: the page may stop waiting for it."""

    def wait(self, seconds: float = WAIT) -> bool:
        """The page waits a moment for the read, and then goes on without it.

        The answer says whether the read is over: the page that is answered
        "true" has the words of the document, and the page that is answered
        "false" has to come back for them.
        """
        return self.done.wait(seconds)

    def is_fresh(self, path: str | Path) -> bool:
        """Whether the words of the parse are the words of the file now.

        A file that has changed since it was read is not the file that was
        read: the words of the parse are of another file, and the document
        is read again.
        """
        try:
            stat = Path(path).stat()
        except OSError:
            return False
        return (float(stat.st_mtime), int(stat.st_size)) == self.stamp


class Parses:
    """The parses of the documents, by the file they read."""

    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = limit
        """How many parses are kept: the oldest one is let go."""
        self._parses: dict[str, Parse] = {}
        self._lock = threading.Lock()
        """The lock of the parses: the page and the thread of the read share them."""

    def start(self, path: str, wanted: str = "") -> tuple[Parse, bool]:
        """The parse of the document begins, and the page may ask for it.

        A parse that is already running is not begun again: the document is
        read once, and the page waits for that reading. The second value of
        the answer says whether this call is the one that began the read.
        """
        with self._lock:
            found = self._parses.get(path)
            if found is not None and found.state == "running":
                if wanted:
                    found.wanted = wanted
                return found, False
            parse = Parse(wanted=wanted)
            self._parses[path] = parse
            while len(self._parses) > self.limit:
                self._parses.pop(next(iter(self._parses)))
            return parse, True

    def get(self, path: str) -> Parse | None:
        """The parse of the document, if the page knows of one."""
        with self._lock:
            return self._parses.get(path)

    def want(self, path: str, wanted: str) -> None:
        """The piece the reader came for is remembered, so that it is marked.

        The reader comes from a citation, and the piece is marked among the
        pieces of the document: the eye finds it without a search.
        """
        if not wanted:
            return
        with self._lock:
            parse = self._parses.get(path)
            if parse is not None:
                parse.wanted = wanted

    def say(self, path: str, text: str) -> None:
        """The read of the document says where it is."""
        with self._lock:
            parse = self._parses.get(path)
            if parse is not None:
                parse.progress = text

    def finish(self, path: str, original: str, parsed: str, trouble: str = "") -> None:
        """The document has been read: its words are here now.

        A read that broke is a read that is over: the page says what was not
        read, and it does not wait for it again.
        """
        try:
            stat = Path(path).stat()
            stamp = (float(stat.st_mtime), int(stat.st_size))
        except OSError:
            stamp = (0.0, 0)
        with self._lock:
            parse = self._parses.get(path)
            if parse is None:
                parse = Parse()
                self._parses[path] = parse
            parse.original = original
            parse.parsed = parsed
            parse.trouble = trouble
            parse.stamp = stamp
            parse.state = "failed" if trouble and not original else "done"
            parse.done.set()
