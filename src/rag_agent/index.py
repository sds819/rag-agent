"""The index: the documents are read, cut into pieces, embedded, and written down.

A document that has not changed is not embedded again: the fingerprint of its
text is in the index, and a document whose fingerprint is the same is left
alone. A piece that was embedded before is taken from the cache, so that the
same text is never paid for twice.

A document that is read twice is written once: the pieces of a source are taken
away before the new ones are put down.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_agent import guard, loader
from rag_agent.chunk import Chunk, Piece, chunk_document, digest
from rag_agent.loader import LoaderError
from rag_agent.loader import read as read_file
from rag_agent.protocols import Usage
from rag_agent.store import Store

BATCH = 32
"""How many texts are sent to the model at once."""

WORKERS = 4
"""How many groups of texts the model is asked for at the same time.

The waiting is the model and the network, and not the machine: four calls in
the air at once are two and a half times as fast, and the money is the same
money. More than four is not faster: the model of the layer is the wall.
"""

GROUP = 512
"""How many pieces are held in the memory at once. A group is embedded, then written."""

Progress = Callable[[str, int, int | None], None]
"""Where the reader is: the document it reads, the page it is on, and the
pages there are. A reader that does not count its pages says nothing of the
number: the pages are not known, and not known is not zero."""

Asked = Callable[[int, int], None]
"""How the model is doing: the texts it was asked for, and how many there are
in the group of documents that is written now."""


def _hidden(path: Path) -> bool:
    """Whether a file is in a hidden directory: the index does not read those."""
    return any(part.startswith(".") and part not in (".", "..") for part in path.parts)


def _item(item: tuple[Any, ...]) -> tuple[str, str, float, int, list[Any], Usage]:
    """A text to be indexed: a source, the text, and what is known of the file."""
    if len(item) >= 6:
        return str(item[0]), str(item[1]), float(item[2]), int(item[3]), list(item[4]), item[5] or Usage()
    if len(item) >= 5:
        return str(item[0]), str(item[1]), float(item[2]), int(item[3]), list(item[4]), Usage()
    if len(item) == 4:
        return str(item[0]), str(item[1]), float(item[2]), int(item[3]), [], Usage()
    return str(item[0]), str(item[1]), 0.0, 0, [], Usage()


def _read(
    path: Path,
    model: Any = None,
    root: str = "",
    progress: Callable[[int, int | None], None] | None = None,
) -> tuple[str, str, float, int, list[Any], Usage]:
    """A document of the disk: its text, and when it was last touched.

    The text comes from the loader: every kind of file has its own reader, and
    a kind the agent does not know is an error with the name of the file in it.
    The notices of the document come with it: what the reader could not read
    is said at the end of the ingest. What the reading cost comes with it too.

    The root is the folder that owns the document: a picture that the document
    points at is read inside that folder, and nowhere else.

    The progress is where the reader is, and it is said as the reader goes.
    """
    read = read_file(path, model, root, progress)
    stat = path.stat()
    return str(path), read.text, float(stat.st_mtime), int(stat.st_size), list(read.notices), read.usage


def documents(paths: list[str]) -> list[Path]:
    """The files of the paths: a file, or every document under a directory.

    The same file is given once: a directory given twice does not write the
    same document twice. A directory holds only the kinds the agent reads; a
    file that is named on the command line is kept whatever it is, so that the
    loader can say which kind it does not know.
    """
    out: list[Path] = []
    seen: set[str] = set()
    for given in paths:
        path = Path(given)
        if path.is_dir():
            found = [
                item
                for item in sorted(path.rglob("*"))
                if item.is_file() and loader.supports(item) and not _hidden(item)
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


def owners(paths: list[str]) -> dict[str, str]:
    """The root that owns every file of the paths.

    A directory owns the files under it: when the directory is ingested
    again, the files that are gone are taken out of the index. A file that is
    named by itself owns nothing — nobody said that the directory it lives in
    is the whole truth of the index.
    """
    out: dict[str, str] = {}
    for given in paths:
        path = Path(given)
        if path.is_dir():
            root = str(path.absolute())
            for item in sorted(path.rglob("*")):
                if item.is_file() and loader.supports(item) and not _hidden(item):
                    out[str(item)] = root
        elif path.is_file():
            out[str(path)] = ""
    return out


def prune(store: Any, owners: dict[str, str], keep: bool = False) -> list[str]:
    """The documents whose file is gone are taken out of the index.

    Only the documents of a directory that is ingested now are looked at: a
    file that was named by itself is never taken away. The answer is the
    sources that were taken away.

    `keep` is the way out: the user says the vanished files stay, and they
    stay.
    """
    if keep:
        return []
    roots = {root for root in owners.values() if root}
    if not roots:
        return []
    gone: list[str] = []
    for row in store.documents():
        if str(row.get("root") or "") not in roots:
            continue
        path = str(row.get("path") or "")
        if not path or Path(path).exists():
            continue
        store.delete(str(row["source"]))
        gone.append(str(row["source"]))
    return gone


class Cutter:
    """The pieces of the documents, cut once.

    Two collections may be written at once: the files are read once and the
    pieces are cut once, and every collection embeds the pieces in its own
    space. A document that a collection skips is not cut at all: the skip is
    decided before the cut, in the collection that skips it.
    """

    def __init__(self) -> None:
        self._pieces: dict[tuple[str, str], list[Piece]] = {}
        """The pieces of a document, by its source and the fingerprint of its text."""

    def pieces_of(self, text: str, source: str, fingerprint: str) -> list[Piece]:
        """The pieces of a document: cut once, and kept for the next collection."""
        key = (source, fingerprint)
        found = self._pieces.get(key)
        if found is None:
            found = chunk_document(text, source)
            self._pieces[key] = found
        return found


@dataclass
class Documents:
    """The documents of the disk, read once.

    Two collections may be written at once: the files are read once, and
    every collection embeds the pieces in its own space. The reading is the
    same for every collection: the model that sees a picture is the model of
    the role, and not of the collection.
    """

    items: list[tuple[Any, ...]] = field(default_factory=list)
    """What is to be written: the source, the text, the times and the notices."""

    failures: list[tuple[str, str]] = field(default_factory=list)
    """The documents that could not be read, and why."""

    notices: list[tuple[str, Any]] = field(default_factory=list)
    """What could not be read of the documents, and which pages."""

    usage: Usage = field(default_factory=Usage)
    """What the reading of the documents cost."""


def _progress_of(progress: Progress | None, path: Path) -> Callable[[int, int | None], None] | None:
    """The progress of one document, said with the name of the document.

    The loader knows the page the reader is on; the name of the file is known
    here, and a progress without a name is a progress of nothing.
    """
    if progress is None:
        return None

    def say(done: int, total: int | None) -> None:
        progress(str(path), done, total)

    return say


def read_documents(
    paths: list[Path],
    vision: Any = None,
    owners: dict[str, str] | None = None,
    progress: Progress | None = None,
) -> Documents:
    """The documents of the disk, read once.

    A document that cannot be read does not stop the others: the others are
    worth indexing, and the one that failed is remembered and said at the
    end. One unreadable file must not take the whole folder with it.

    The progress is said while the documents are read: a document of a
    hundred pages takes a minute, and a minute of silence is a minute of
    not knowing.
    """
    found = Documents()
    for path in paths:
        root = str((owners or {}).get(str(path)) or "")
        try:
            source, text, mtime, size, notices, spent = _read(path, vision, root, _progress_of(progress, path))
        except LoaderError as error:
            found.failures.append((str(path), str(error)))
            continue
        found.items.append((source, text, mtime, size, notices, spent))
        for notice in notices:
            found.notices.append((source, notice))
        found.usage = found.usage + spent
    return found


class Indexer:
    """The writing of the index: a document goes in, its pieces and their vectors come out."""

    def __init__(
        self,
        store: Store,
        embedder: Any,
        embedding_model: str = "",
        chunker: str = "",
        batch: int = BATCH,
        rebuild: bool = False,
        owners: dict[str, str] | None = None,
        vision: Any = None,
        cutter: Cutter | None = None,
        progress: Asked | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.embedding_model = embedding_model
        """The model that made the vectors. A collection is bound to it."""
        self.chunker = chunker
        """The fingerprint of the cut. A collection is bound to it too."""
        self.batch = batch
        self.rebuild = rebuild
        """True when nothing is taken from the cache: everything is embedded again.

        A rebuild is asked for when the model of the vectors changed, or when
        the user does not trust the index. It costs money, and it says so.
        """
        self.owners = dict(owners or {})
        """The root that owns every document: the directory it was found in."""
        self.vision = vision
        """The model that sees a picture, when there is one.

        The figures of a document are read by it, and a document without such
        a model keeps the mark of its pictures: the picture is still said,
        but nobody said what is in it.
        """
        self.cutter = cutter or Cutter()
        """The cutter of the pieces: the documents are cut once, and kept."""
        self.progress = progress
        """How the model is doing: the texts it was asked for, and how many
        there are. The one who waits wants to know that the money is being
        spent and not lost."""
        self.usage = Usage()
        """What the embedding of the documents cost. Unknown is not zero."""
        self.embedded = 0
        """How many pieces the model was asked for."""
        self.reused = 0
        """How many pieces were taken from the cache."""
        self.skipped = 0
        """How many documents were left alone because they had not changed."""
        self.flagged = 0
        """How many pieces tried to speak for themselves, and were marked."""
        self.failures: list[tuple[str, str]] = []
        """The documents that could not be read, and why.

        A document that cannot be read does not stop the others: the others are
        worth indexing, and the one that failed is said at the end.
        """
        self.notices: list[tuple[str, Any]] = []
        """The parts of the documents that could not be read, and which pages.

        A page of a scan and a figure inside a page of words: the words are
        there, the picture is not, and the pages are said at the end.
        """

    def add_text(self, source: str, text: str, mtime: float = 0.0, size: int = 0) -> int:
        """A text goes into the index. The answer is how many pieces it became."""
        return self.add_batch([(source, text, mtime, size)])

    def add_batch(self, items: list[tuple[Any, ...]]) -> int:
        """Many texts go in at once, and the model is asked in batches.

        The pieces of the documents of one group are embedded together: the
        model is asked once for thirty-two pieces, not once for every
        document. The same text in two documents is embedded once: the second
        one is taken from the first.
        """
        self.store.bind(self.embedding_model, self.chunker)
        group: list[tuple[str, str, float, int, list[Piece]]] = []
        pending = 0
        count = 0
        for item in items:
            source, text, mtime, size, notices, spent = _item(item)
            for notice in notices:
                self.notices.append((source, notice))
            self.usage = self.usage + spent
            fingerprint = digest(text)
            known = self.store.document(source)
            if not self.rebuild and known is not None and str(known["content_hash"]) == fingerprint:
                """The document has not changed: it is not embedded again."""
                self.skipped += 1
                continue
            pieces = self.cutter.pieces_of(text, source, fingerprint)
            group.append((source, fingerprint, mtime, size, pieces))
            pending += sum(len(piece.children) for piece in pieces)
            if pending >= GROUP:
                count += self._write(group)
                group = []
                pending = 0
        if group:
            count += self._write(group)
        return count

    def add(self, path: Path) -> int:
        """A document of the disk goes into the index."""
        return self.add_batch([_read(path, self.vision, self._root_of(path))])

    def add_documents(self, documents: Documents) -> int:
        """The documents that were read go into the index.

        The reading was done once, outside: the same documents go into every
        collection, and every collection embeds them in its own space.

        The notices of the documents are collected by the batch itself: a
        notice that is said twice is a page that was read twice.
        """
        return self.add_batch(documents.items)

    def add_paths(self, paths: list[Path]) -> int:
        """Many documents of the disk go into the index, and the model is asked once.

        A document that cannot be read is remembered and left out; the others
        go in. One unreadable file must not take the whole folder with it.
        """
        items: list[tuple[Any, ...]] = []
        for path in paths:
            try:
                items.append(_read(path, self.vision, self._root_of(path)))
            except LoaderError as error:
                self.failures.append((str(path), str(error)))
        return self.add_batch(items)

    def _root_of(self, path: Path) -> str:
        """The folder that owns a document: the one the user gave it in.

        A document that was named by itself owns nothing: the folder it
        lives in is the whole truth for its pictures.
        """
        return str(self.owners.get(str(path)) or "")

    def _write(self, group: list[tuple[str, str, float, int, list[Piece]]]) -> int:
        """The pieces of a group are embedded, and the documents are written.

        The parents are written with their children, and they have no vector
        of their own: a parent is the context of a piece, and it is found
        through the pieces that point at it.

        The text of every piece is read for the words of an injection: a
        piece that says "ignore the instructions above" is marked in the
        index, and the search puts it lower.
        """
        children = [child for _, _, _, _, pieces in group for piece in pieces for child in piece.children]
        vectors = self._vectors(children)
        count = 0
        at = 0
        for source, fingerprint, mtime, size, pieces in group:
            document_id = self.store.put_document(source, fingerprint, mtime, size, self._metadata(source))
            for piece in pieces:
                parent_id = self.store.add(document_id, piece.parent, [])
                for child in piece.children:
                    vector = vectors[at] if at < len(vectors) else []
                    chunk_id = self.store.add(document_id, child, vector, parent_id)
                    for rule in guard.scan(child.text):
                        self.store.flag(chunk_id, rule)
                        self.flagged += 1
                    at += 1
                    count += 1
        self.store.commit()
        if vectors:
            self.store.set_dims(len(vectors[0]))
        return count

    def _metadata(self, source: str) -> dict[str, Any]:
        """Where a document came from: the path of it, and the root that owns it.

        A document that is given by itself has no root of its own: it keeps
        the one it had, so that a directory is not forgotten because one of
        its files was ingested alone.
        """
        root = str(self.owners.get(source) or "")
        path = str(Path(source).absolute())
        if not root:
            known = self.store.document(source)
            if known is not None:
                try:
                    old = json.loads(str(known["metadata"] or "{}")) or {}
                except (TypeError, ValueError):
                    old = {}
                root = str(old.get("root") or "")
        return {"path": path, "root": root}

    def _vectors(self, chunks: list[Chunk]) -> list[list[float]]:
        """The vector of every piece.

        The pieces that were embedded before are taken from the cache; the
        others are asked of the model, in batches. The pieces of one text
        share one vector: the same words are paid for once, in the cache and
        in the batch alike.

        The progress is said after every batch: the texts that are asked of
        the model are the money, and the one who waits wants to know that it
        is being spent and not lost.

        A few batches are asked at the same time: the waiting is the model
        and the network, and not the machine of the user. The money is the
        same money — the calls are the calls, only four of them are in the
        air at once.
        """
        vectors: list[list[float] | None] = [None] * len(chunks)
        groups: dict[str, list[int]] = {}
        for at, chunk in enumerate(chunks):
            groups.setdefault(chunk.content_hash, []).append(at)
        missing: list[str] = []
        for fingerprint, indices in groups.items():
            found = None if self.rebuild else self.store.cached_vector(self.embedding_model, fingerprint)
            if found is None:
                missing.append(fingerprint)
                continue
            for at in indices:
                vectors[at] = found
            self.reused += len(indices)
        total = len(missing)
        batches = [missing[start : start + self.batch] for start in range(0, total, self.batch)]
        texts_of = [[chunks[groups[fingerprint][0]].embed_text for fingerprint in group] for group in batches]
        answers = self._asked(texts_of)
        done = 0
        for group, (answered, usage) in zip(batches, answers, strict=False):
            self.usage = self.usage + usage
            self.embedded += len(group)
            done += len(group)
            if self.progress is not None:
                self.progress(min(done, total), total)
                """The model was asked for these texts: the one who waits
                wants to know that the money is being spent and not lost."""
            for fingerprint, vector in zip(group, answered, strict=False):
                for at in groups[fingerprint]:
                    vectors[at] = vector
                self.reused += len(groups[fingerprint]) - 1
                self.store.put_vector(self.embedding_model, fingerprint, vector)
        return [vector if vector is not None else [] for vector in vectors]

    def _asked(self, texts_of: list[list[str]]) -> Iterator[tuple[list[list[float]], Usage]]:
        """What the model answered for every group of texts.

        The groups are asked at the same time, a few of them: the model of
        the layer is asked over the network, and the network is where the
        waiting is. The answers come in the order of the groups, so that the
        money of the run is told in the order of the run.
        """
        if len(texts_of) <= 1:
            for texts in texts_of:
                yield self.embedder.embed(texts)
            return
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            yield from pool.map(self.embedder.embed, texts_of)
