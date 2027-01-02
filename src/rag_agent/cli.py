"""The command of the agent.

rag-agent ingest PATH...     read documents into the index
rag-agent sync              write the documents of one collection into another one
rag-agent mirror NAME       write two collections together, so they do not drift apart
rag-agent mcp               the tools of the agent, spoken to another client
rag-agent ask QUESTION       answer a question with the documents
rag-agent talk               ask a question after a question: the talk is remembered
rag-agent models             the models of the roles
rag-agent web                the page that asks
rag-agent migrate            bring an index of the old shape into a new one
rag-agent reading            measure the reading of the documents
rag-agent agree DOCUMENT     let the two readers read the same page
rag-agent reread DOCUMENT    cut the doubtful places out of the pages
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_agent import (
    agree,
    check,
    compat,
    config,
    crop,
    document,
    evaluate,
    fusion,
    index,
    loader,
    mcp,
    memory,
    migrate,
    ocr,
    pdf,
    reading,
    report,
    reread,
    scan,
    suites,
    words,
)
from rag_agent.agent import RagAgent
from rag_agent.chunk import CHUNKER
from rag_agent.collection import embedding_model, entry_of_embedding, mirror_of
from rag_agent.evalrun import run as run_golden
from rag_agent.models import MissingModelError, ModelFailure, Models, ModelTimeout
from rag_agent.retrieve import TOP_K, TOP_N, Retriever
from rag_agent.store import DEFAULT_COLLECTION, Store, StoreMismatchError
from rag_agent.tools import Toolbox

DEFAULT_PORT = 8787
DEFAULT_GOLDEN = "eval/golden.yaml"
DEFAULT_CORPUS = "eval/corpus"
DEFAULT_BASELINE = "eval/baseline.json"
DEFAULT_READING = "eval/reading.yaml"
EVAL_COLLECTION = "eval"
"""The collection of the evaluation: it is its own, so it never meets the index of the user."""


def _parser() -> argparse.ArgumentParser:
    """The command, and its words."""
    parser = argparse.ArgumentParser(prog="rag-agent", description="An agent that answers with its documents")
    parser.add_argument("--lang", default="", help=words.text("lang_option"))
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help=words.text("ingest"))
    ingest.add_argument("paths", nargs="+", help="the documents, or the directories of them")
    ingest.add_argument("--db", default="", help="the file of the index")
    ingest.add_argument("--collection", default="", help=words.text("collection"))
    ingest.add_argument("--rebuild", action="store_true", help="embed everything again, and forget the cache")
    ingest.add_argument(
        "--replace",
        dest="replace",
        action="store_true",
        help=words.text("replace"),
    )
    ingest.add_argument("--embedding", default="", help="the model of the registry that makes the vectors")
    ingest.add_argument("--also", dest="also", default="", help="another collection that gets the same documents")
    ingest.add_argument(
        "--keep-missing",
        dest="keep_missing",
        action="store_true",
        help="keep the documents whose file is gone",
    )

    ask = sub.add_parser("ask", help=words.text("ask"))
    ask.add_argument("question", help=words.text("question"))
    ask.add_argument("--db", default="", help="the file of the index")
    ask.add_argument("--collection", default="", help=words.text("collection"))
    ask.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")
    ask.add_argument("--top-k", type=int, default=0, help="how many pieces the search recalls")
    ask.add_argument("--weights", default="", help="the weight of the two roads: 1.0,0.8")
    ask.add_argument(
        "--mmr-lambda", dest="mmr_lambda", type=float, default=None, help="the diversity against the relevance"
    )
    ask.add_argument("--route", default="", choices=["", "single", "loop", "abstain"], help="the road of the question")
    ask.add_argument("--json", default="", help="the file the answer is written to, as json")

    talk = sub.add_parser("talk", help=words.text("talk"))
    talk.add_argument("--db", default="", help="the file of the index")
    talk.add_argument("--collection", default="", help=words.text("collection"))
    talk.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")
    talk.add_argument("--top-k", type=int, default=0, help="how many pieces the search recalls")
    talk.add_argument("--weights", default="", help="the weight of the two roads: 1.0,0.8")
    talk.add_argument(
        "--mmr-lambda", dest="mmr_lambda", type=float, default=None, help="the diversity against the relevance"
    )
    talk.add_argument("--route", default="", choices=["", "single", "loop", "abstain"], help="the road of the question")
    talk.add_argument(
        "--session",
        default="",
        help="the name of the talk: the talk is written down, and the next one goes on",
    )

    sub.add_parser("models", help=words.text("models"))

    lists = sub.add_parser("collections", help=words.text("collections"))
    lists.add_argument("--db", default="", help="the file of the index")
    lists.add_argument("--json", default="", help="the file the collections are written to, as json")

    settings = sub.add_parser("config", help=words.text("config"))
    settings.add_argument(
        "what", nargs="?", default="show", choices=["show", "set"], help="what to do with the settings"
    )
    settings.add_argument("role", nargs="?", default="", help="the role, the collection, or the number to set")
    settings.add_argument("name", nargs="?", default="", help="the model of that role")
    settings.add_argument("--db", default="", help="the file of the index")
    settings.add_argument("--json", default="", help="the file the settings are written to, as json")

    web = sub.add_parser("web", help=words.text("web"))
    web.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address of the page: 127.0.0.1 for this machine, 0.0.0.0 for the world",
    )
    web.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"the port of the page ({DEFAULT_PORT})")
    web.add_argument("--db", default="", help="the file of the index")
    web.add_argument("--collection", default="", help=words.text("collection"))

    sync = sub.add_parser("sync", help=words.text("sync"))
    sync.add_argument("--from", dest="old", required=True, help="the collection the documents come from")
    sync.add_argument("--db", default="", help=words.text("the_file_of_the_index"))
    sync.add_argument("--collection", default="", help=words.text("collection"))

    mirror = sub.add_parser("mirror", help=words.text("mirror"))
    mirror.add_argument("name", nargs="?", default="", help=words.text("the_mirror_of_the_collection"))
    mirror.add_argument("--db", default="", help=words.text("the_file_of_the_index"))
    mirror.add_argument("--collection", default="", help=words.text("collection"))

    surface = sub.add_parser("mcp", help=words.text("mcp"))
    surface.add_argument("--db", default="", help=words.text("the_file_of_the_index"))
    surface.add_argument("--collection", default="", help=words.text("collection"))

    move = sub.add_parser("migrate", help=words.text("migrate"))
    move.add_argument("--from", dest="old", required=True, help="the index of the old shape")
    move.add_argument("--db", default="", help="the file of the new index")
    move.add_argument("--collection", default="", help=words.text("collection"))

    history = sub.add_parser("runs", help=words.text("runs"))
    history.add_argument("--db", default="", help="the file of the index")
    history.add_argument("--collection", default="", help=words.text("collection"))
    history.add_argument("--limit", type=int, default=20, help="how many runs are shown")
    history.add_argument("--json", default="", help="the file the history is written to, as json")

    scores = sub.add_parser("eval", help=words.text("eval"))
    scores.add_argument("--golden", default=DEFAULT_GOLDEN, help="the golden set of the questions")
    scores.add_argument("--corpus", default=DEFAULT_CORPUS, help="the documents the questions are about")
    scores.add_argument("--baseline", default=DEFAULT_BASELINE, help="the scores the run is compared with")
    scores.add_argument("--subset", default="smoke", choices=["smoke", "full"], help="how many questions are asked")
    scores.add_argument("--limit", type=int, default=evaluate.SMOKE, help="how many questions the smoke subset asks")
    scores.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")
    scores.add_argument("--top-k", type=int, default=0, help="how many pieces the search recalls")
    scores.add_argument("--weights", default="", help="the weight of the two roads: 1.0,0.8")
    scores.add_argument(
        "--mmr-lambda", dest="mmr_lambda", type=float, default=None, help="the diversity against the relevance"
    )
    scores.add_argument("--json", default="", help="the file the scores are written to")
    scores.add_argument("--check", action="store_true", help="compare the scores with the baseline and the floors")
    scores.add_argument("--suites", action="store_true", help="run the failure suites: free, offline, no models")
    scores.add_argument("--rescore", default="", help="score a run that was run before, without asking the models")
    scores.add_argument("--embedding", default="", help="the model of the registry that makes the vectors")
    scores.add_argument("--compare", default="", help="the models of the registry to compare, separated by commas")
    scores.add_argument(
        "--faithful",
        action="store_true",
        help="a judge reads every answer and the pieces it was made of: it costs money",
    )

    ruler = sub.add_parser("reading", help=words.text("reading"))
    ruler.add_argument("--golden", default=DEFAULT_READING, help=words.text("the_golden_of_the_reading"))
    ruler.add_argument("--corpus", default=DEFAULT_CORPUS, help=words.text("the_corpus_of_the_reading"))
    ruler.add_argument("--json", default="", help="the file the measurements are written to")
    ruler.add_argument("--check", action="store_true", help="the gate: the readings must be what the documents say")

    quarrel = sub.add_parser("agree", help=words.text("agree"))
    quarrel.add_argument("document", help=words.text("the_document_to_read_twice"))
    quarrel.add_argument("--pages", default="", help=words.text("the_pages_to_read"))
    quarrel.add_argument("--json", default="", help="the file the places are written to")

    again = sub.add_parser("reread", help=words.text("reread"))
    again.add_argument("document", help=words.text("the_document_to_read_again"))
    again.add_argument("--pages", default="", help=words.text("the_pages_to_read"))
    again.add_argument("--crops", default="", help=words.text("the_folder_the_pieces_are_written_to"))
    again.add_argument("--see", action="store_true", help=words.text("the_door_is_opened"))

    return parser


def _store(given: str, collection: str = DEFAULT_COLLECTION) -> Store:
    """The index: the file of the user, or the one that was given."""
    return Store(given or config.index_path(), collection)


def _collection(args: Any) -> str:
    """The collection of the command.

    What was said comes first, then what the user pinned, then the default.
    A pinned collection is the blue-green switch: the old one stays in the
    index, and only the setting says which one the commands reach for.
    """
    given = str(getattr(args, "collection", "") or "").strip()
    return given or config.collection() or DEFAULT_COLLECTION


def _models(embedding: str = "") -> Models:
    """The models of the roles. The embedding may be named for this run.

    Naming a model is how the blue-green is built: the new collection is
    made by the new model, and the old one keeps the model it has.
    """
    roles = config.roles(compat.registry())
    return Models(
        embedding or roles.embedding,
        roles.rerank,
        roles.chat,
        judge=config.judge(),
        vision=roles.vision,
        compress=config.compress(),
    )


def _embedding_model_of_collection(db: str, name: str) -> str:
    """The model that made the vectors of a collection."""
    return embedding_model(db, name)


def _models_of_collection(db: str, name: str, fallback: str = "") -> Models:
    """The models of a collection: the model that made its vectors.

    A collection is bound to the model of its vectors, and the vectors of two
    models are not comparable. Writing into a collection with another model
    would mix them, so the collection keeps the model it was made with.
    """
    entry = entry_of_embedding(db, name)
    return _models(entry or fallback)


def _write_json(path: str, payload: Any) -> None:
    """The data is written to a file, for a script to read.

    The words of the agent are not in the file: the file holds data, and the
    data is in the language of every script.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _tuning(args: Any) -> dict[str, Any]:
    """The numbers of the search: the flag first, then the setting, then the default.

    The order is the order of the house: what the user says now beats what the
    user wrote down, and what the user wrote down beats the built-in default.
    """
    pinned = config.numbers()
    top_k = int(getattr(args, "top_k", 0) or 0) or int(pinned.get("top_k") or 0) or TOP_K
    top_n = int(getattr(args, "top_n", 0) or 0) or int(pinned.get("top_n") or 0) or TOP_N
    weights = _weights(getattr(args, "weights", "") or "") or pinned.get("weights")
    lambda_ = getattr(args, "mmr_lambda", None)
    if lambda_ is None:
        lambda_ = pinned.get("mmr_lambda", fusion.LAMBDA)
    return {"top_k": top_k, "top_n": top_n, "weights": weights, "lambda_": float(lambda_)}


def _weights(given: str) -> list[float] | None:
    """The weight of the two roads, as the user wrote them: "1.0,0.8"."""
    raw = str(given or "").strip()
    if not raw:
        return None
    try:
        values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        return None
    if len(values) != 2 or any(value < 0 for value in values):
        return None
    return values


def _progress(language: str) -> index.Progress:
    """Where the reader is, said while the documents are read.

    A document of a hundred pages takes a minute, and a minute of silence is
    a minute of not knowing. The words go to the error output: the answer of
    the command is on the standard output, and a program that reads it must
    not find the reading of a document in the middle of it.
    """

    def say(source: str, done: int, total: int | None) -> None:
        name = Path(source).name
        if total is None:
            """The reader does not count its pages: it says that it is reading."""
            said = words.text("reading_the_document", language).format(name=name)
        else:
            said = words.text("reading_the_page", language).format(name=name, done=done, total=total)
        print(said, file=sys.stderr, flush=True)

    return say


def _ingest(args: Any, language: str) -> int:
    """The documents are read, and the index is written.

    The documents may go into two collections at once: the new one, made by
    the new model, and the old one, which keeps the model it was made with.
    That is the blue-green: the old collection is never overwritten, it is
    written again beside the new one.
    """
    registry = compat.registry()
    if args.embedding and args.embedding not in registry:
        """A model of the registry that is not there is said so."""
        print(words.text("no_such_model", language).format(name=args.embedding))
        return 1
    files = index.documents(args.paths)
    owners = index.owners(args.paths)
    primary = _collection(args)
    # A collection keeps the model that made it, unless a model is named on the
    # command line: that is how a new collection is made with a new model.
    # The `--also` collection keeps its own model for the same reason.
    models = _models(args.embedding) if args.embedding else _models_of_collection(args.db, primary)
    targets = [(primary, models)]
    failures: list[tuple[str, str]] = []
    """The documents that could not be read: said once, after every collection."""
    notices: list[tuple[str, Any]] = []
    """The pages that could not be read: said once, after every collection."""
    other = str(getattr(args, "also", "") or "").strip()
    if other:
        targets.append((other, _models_of_collection(args.db, other, args.embedding)))
    """The mirror of the collection gets the documents too: the two are
    written together, so the documents that come later do not leave one of
    them behind."""
    mirror = mirror_of(args.db, primary)
    if mirror and mirror != primary and all(mirror != name for name, _ in targets):
        targets.append((mirror, _models_of_collection(args.db, mirror, args.embedding)))
    """The documents are read once: every collection embeds them in its own space."""
    documents = index.read_documents(files, models.vision_model(), owners, progress=_progress(language))
    cutter = index.Cutter()
    for name, models in targets:
        try:
            embedder = models.embedder()
        except MissingModelError:
            print(words.text("no_model", language).format(role="embedding"))
            return 2
        store = _store(args.db, name)
        if bool(getattr(args, "replace", False)):
            """The collection is cut again: the pieces of the old cut go."""
            store.replace(models.spec("embedding").model, CHUNKER)
            print(words.text("replace", language))
        indexer = index.Indexer(
            store,
            embedder,
            models.spec("embedding").model,
            CHUNKER,
            rebuild=bool(getattr(args, "rebuild", False)),
            owners=owners,
            vision=models.vision_model(),
            cutter=cutter,
        )
        try:
            pieces = indexer.add_documents(documents)
        except StoreMismatchError as error:
            """The vectors of two models are not comparable: say so, do not crash."""
            store.close()
            print(words.text("collection_mismatch", language).format(name=name, what=str(error)))
            return 5
        except ModelFailure as error:
            """The model did not answer: the user is told in words."""
            store.close()
            print(words.text("model_failed", language).format(what=str(error)))
            return 6
        gone = index.prune(store, owners, keep=bool(getattr(args, "keep_missing", False)))
        store.close()
        if not failures:
            """The documents that could not be read are the same in every collection."""
            failures = documents.failures
        if not notices:
            """The pages that could not be read are the same in every collection."""
            notices = documents.notices
        read = len(files) - len(documents.failures)
        print(words.text("indexed", language).format(pieces=pieces, documents=read))
        print(
            words.text("embedded", language).format(
                embedded=indexer.embedded, reused=indexer.reused, skipped=indexer.skipped
            )
        )
        if gone:
            """The files that are gone do not answer questions any more."""
            print(words.text("gone_documents", language).format(count=len(gone)))
        if indexer.flagged:
            print(words.text("flagged", language).format(count=indexer.flagged))
        print(f"{words.text('collection', language)}: {name}")
        """What the writing cost is said: the reading of the documents and the embedding."""
        if indexer.usage.priced:
            print(
                f"{words.text('cost', language)}: {indexer.usage.cost or 0.0:.6f}"
                f"   {words.text('tokens', language)}: {indexer.usage.tokens}"
            )
        else:
            print(f"{words.text('cost_unknown', language)}   {words.text('tokens', language)}: {indexer.usage.tokens}")
    if failures:
        """The documents that were not read are said: one of them is not worth the rest."""
        for path, reason in failures:
            print(words.text("cannot_read", language).format(what=f"{path}: {reason}"))
        print(words.text("not_read", language).format(count=len(failures)))
        if len(files) == len(failures):
            return 4
    if notices:
        """The pages that were not read are said: a page of a scan has no words."""
        guessed_kinds = (scan.READ, scan.SEEN, document.GUESSED)
        unread = [(path, notice) for path, notice in notices if notice.kind not in guessed_kinds]
        guessed = [(path, notice) for path, notice in notices if notice.kind in guessed_kinds]
        if unread:
            pages = 0
            for path, notice in unread:
                print(f"{path}: {document.notice_words(notice, language)}")
                pages += len(notice.pages)
            if pages:
                """The number of the pages that were not read is said — and only
                when there are pages: a file that was not read is not a page."""
                print(words.text("pages_not_read", language).format(count=pages))
        if guessed:
            """The pages that were read by guessing are said too."""
            for path, notice in guessed:
                print(f"{path}: {document.notice_words(notice, language)}")
    return 0


def _sync(args: Any, language: str) -> int:
    """The documents of one collection are written into another one.

    The blue-green writes two collections at once with `--also`, but the
    documents that come later go into one of them only. The sync brings the
    other one up to date: the sources of the first are read, and the ones the
    second does not have are written into it.

    The words come from the disk, not from the other collection: a collection
    is an index of the files, and the files are the truth. A document the
    second collection already has, with the same words, is left alone — it
    is not read again, and it is not embedded again.

    The second collection keeps the model it was made with: the vectors of
    two models are not comparable, and a sync that mixed them would be a
    lie.
    """
    old = str(getattr(args, "old", "") or "").strip()
    name = _collection(args)
    if not old:
        print(words.text("no_such_collection", language).format(name=old))
        return 1
    if old == name:
        """A collection is not synced with itself."""
        print(words.text("the_same_collection", language))
        return 1
    source = _store(args.db, old)
    target = _store(args.db, name)
    if not any(str(row["name"]) == old for row in source.collections()):
        """There is no collection to take the documents from."""
        source.close()
        target.close()
        print(words.text("no_such_collection", language).format(name=old))
        return 1
    models = _models_of_collection(args.db, name)
    try:
        embedder = models.embedder()
    except MissingModelError:
        source.close()
        target.close()
        print(words.text("no_model", language).format(role="embedding"))
        return 2
    files: list[Path] = []
    owners: dict[str, str] = {}
    already = 0
    for row in source.documents():
        known = target.document(str(row["source"]))
        if known is not None and str(known["content_hash"]) == str(row["content_hash"]):
            """The other collection has this document as it is: it is left alone."""
            already += 1
            continue
        path = Path(str(row["path"] or ""))
        if not path.is_file():
            """The file is gone: there is nothing to read."""
            continue
        files.append(path)
        owners[str(path)] = str(row["root"] or "")
    source.close()
    documents = index.read_documents(files, models.vision_model(), owners, progress=_progress(language))
    indexer = index.Indexer(
        target,
        embedder,
        models.spec("embedding").model,
        CHUNKER,
        owners=owners,
        vision=models.vision_model(),
    )
    try:
        pieces = indexer.add_documents(documents)
    except StoreMismatchError as error:
        target.close()
        print(words.text("collection_mismatch", language).format(name=name, what=str(error)))
        return 5
    except ModelFailure as error:
        target.close()
        print(words.text("model_failed", language).format(what=str(error)))
        return 6
    target.close()
    if already:
        print(words.text("the_collection_is_already", language).format(count=already))
    print(
        words.text("the_collection_is_synced", language).format(
            pieces=pieces, documents=len(files) - len(documents.failures), name=name
        )
    )
    for unread, reason in documents.failures:
        print(words.text("cannot_read", language).format(what=f"{unread}: {reason}"))
    if documents.failures and not documents.items:
        return 4
    return 0


def _mirror(args: Any, language: str) -> int:
    """The collection and another one are mirrors of each other.

    A mirror is another collection that gets the same documents: the two are
    written together, and each of them keeps the model of its own. The
    documents that come later go into both, and a document that changes goes
    into both — so the two collections do not drift apart, and the `sync`
    that brings them together is not needed any more.

    A mirror without a name is taken away: the two are written apart from
    now on, and the `sync` is the way to bring them together again.
    """
    name = _collection(args)
    other = str(getattr(args, "name", "") or "").strip()
    store = _store(args.db, name)
    if not other:
        """The mirror is taken away."""
        had = store.mirror_of()
        store.clear_mirror()
        store.close()
        if had:
            print(words.text("the_mirror_is_gone", language).format(name=name, other=had))
        else:
            print(words.text("there_is_no_mirror", language).format(name=name))
        return 0
    if other == name:
        """A collection is not its own mirror."""
        store.close()
        print(words.text("the_same_collection", language))
        return 1
    store.set_mirror(other)
    store.close()
    print(words.text("the_mirror_is_set", language).format(name=name, other=other))
    return 0


def _mcp(args: Any, language: str) -> int:
    """The tools of the agent, spoken to a client that speaks the protocol.

    The standard output belongs to the protocol: the answers of the server
    go there and nothing else does, so the words of the agent go to the
    error output. A client that reads the standard output must not find a
    sentence of the agent in it.
    """
    name = _collection(args)
    store = _store(args.db, name)
    if not store.count():
        """There is nothing to search: the client is told, on the error output."""
        print(words.text("index_empty", language), file=sys.stderr)
        store.close()
        return 1
    model = _embedding_model_of_collection(args.db, name)
    if model and not compat.entry_of_model(model, compat.registry()):
        """The model of the collection is not in the registry: the question
        would be asked in a space the vectors are not in."""
        print(words.text("no_such_embedding", language).format(name=name, model=model), file=sys.stderr)
        store.close()
        return 2
    models = _models_of_collection(args.db, name)
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"), file=sys.stderr)
        store.close()
        return 2
    retriever = Retriever(store, embedder, models.reranker(), **_tuning(args))
    server = mcp.Server(Toolbox(retriever, store), language, name)
    try:
        return mcp.serve(server)
    finally:
        store.close()


def _searcher(args: Any, name: str, language: str) -> tuple[Store, Retriever | None, Models | None, int]:
    """The searcher of a question: the index, the models of the roles, the retriever.

    The embedding model is the one of the collection being searched: the
    vectors of two models are not comparable, and a question asked in the
    wrong space finds the wrong pieces. A failure is said in words, and the
    code says how far it went.
    """
    store = _store(args.db, name)
    if not store.count():
        print(words.text("index_empty", language))
        return store, None, None, 1
    models = _models_of_collection(args.db, name)
    model = _embedding_model_of_collection(args.db, name)
    if model and not compat.entry_of_model(model, compat.registry()):
        """The model of the collection is not in the registry: the question
        would be asked in a space the vectors are not in."""
        print(words.text("no_such_embedding", language).format(name=name, model=model))
        return store, None, None, 2
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return store, None, None, 2
    retriever = Retriever(
        store,
        embedder,
        models.reranker(),
        **_tuning(args),
    )
    return store, retriever, models, 0


def _ask(args: Any, language: str) -> int:
    """The question is answered with the documents of the index.

    The embedding model is the one of the collection being searched: the
    vectors of two models are not comparable, and a question asked in the
    wrong space finds the wrong pieces.
    """
    name = _collection(args)
    store, retriever, models, code = _searcher(args, name, language)
    if retriever is None or models is None:
        store.close()
        return code
    try:
        answer = RagAgent(retriever, models.chatter()).ask(args.question, route=args.route)
    except ModelTimeout:
        """The model did not answer in time: the user is not kept waiting."""
        store.close()
        print(words.text("model_timeout", language))
        return 3
    except ModelFailure as error:
        """The model did not answer at all: the user is told in words."""
        store.close()
        print(words.text("model_failed", language).format(what=str(error)))
        return 6
    store.close()
    if args.json:
        _write_json(args.json, report.answer(answer))
    print(answer.text)
    print()
    print(words.text("pieces_of", language))
    for passage in answer.passages:
        print(f"  [{passage.identifier}] {passage.where()}  {passage.score:.3f}")
    if not answer.passages:
        print(words.text("no_pieces", language))
    for note in answer.degraded:
        print(f"  {words.text(note, language)}")
    for citation in answer.invalid_citations():
        print(f"  {words.text('citation_invalid', language).format(id=citation.id)}")
    if answer.abstained:
        print(words.text("abstained", language))
    print(f"{words.text('route', language)}: {answer.route}")
    for step in answer.steps:
        print(f"  hop {step.hop} {step.tool} ({step.pieces})")
    print()
    if answer.priced:
        print(
            f"{words.text('cost', language)}: {answer.cost or 0.0:.6f}   {words.text('tokens', language)}: {answer.tokens}"
        )
    else:
        print(f"{words.text('cost_unknown', language)}   {words.text('tokens', language)}: {answer.tokens}")
    return 0


def _talk(args: Any, language: str) -> int:
    """The talk: a question after a question, and the memory of the talk.

    The questions come from the standard input, one per line, and every answer
    knows the ones before it: the last turns are kept as they are, and the
    older ones are compressed into the state of the talk at a checkpoint. The
    state is shown, because it is the memory of the talk and the user should
    see what the agent remembers.

    A session is the name of a talk. A talk with a session is written down,
    and the next talk of the same session goes on where this one stopped: it
    is the same table the page writes its talks in, so a talk of the command
    line and a talk of the browser are the same thing when they have the same
    name. A talk without a session is a talk of this process and nothing else.
    """
    name = _collection(args)
    store, retriever, models, code = _searcher(args, name, language)
    if retriever is None or models is None:
        store.close()
        return code
    try:
        chatter = models.chatter()
    except MissingModelError:
        print(words.text("no_model", language).format(role="chat"))
        store.close()
        return 2
    try:
        compressor = models.compressor()
    except MissingModelError:
        """The model that compresses the talk is pinned and it is not there."""
        print(words.text("no_model", language).format(role="compress"))
        store.close()
        return 2
    session = str(getattr(args, "session", "") or "").strip()
    talk = memory.from_json(store.talk(session)) if session else memory.Memory()
    """The talk that came before: the turns of it, and the state they leave."""
    if session:
        print(words.text("the_talk_of_the_session", language).format(name=session))
    agent = RagAgent(retriever, chatter, talk=talk, compressor=compressor)
    try:
        for line in sys.stdin:
            question = line.strip()
            if not question:
                continue
            print(f"{words.text('question', language)}: {question}")
            try:
                answer = agent.ask(question, route=args.route)
            except ModelTimeout:
                """The model did not answer in time: the talk goes on."""
                print(words.text("model_timeout", language))
                _write_talk(store, session, agent)
                continue
            except ModelFailure as error:
                """The model did not answer at all: the user is told in words."""
                print(words.text("model_failed", language).format(what=str(error)))
                _write_talk(store, session, agent)
                continue
            print(answer.text)
            print()
            print(words.text("pieces_of", language))
            for passage in answer.passages:
                print(f"  [{passage.identifier}] {passage.where()}  {passage.score:.3f}")
            for note in answer.degraded:
                print(f"  {words.text(note, language)}")
            if agent.memory.state:
                print(words.text("the_state_of_the_talk", language))
                for entry in agent.memory.state:
                    print(f"  - {entry.kind}: {entry.words}")
            print()
            _name_the_run(store, session, answer)
            _write_talk(store, session, agent)
    finally:
        _write_talk(store, session, agent)
        store.close()
    return 0


def _write_talk(store: Store, session: str, agent: Any) -> None:
    """The talk of a session is written down.

    The talk is written after every answer: the compression that happened
    before the question cost money, and what it wrote down is what the agent
    remembers. A talk that cannot be written is not a lost answer: the answer
    is the answer.
    """
    if not session:
        """A talk without a session is a talk of this process and nothing else."""
        return
    with contextlib.suppress(Exception):
        store.write_talk(session, memory.as_json(agent.memory))


def _name_the_run(store: Store, session: str, answer: Any) -> None:
    """The answer is put into the conversation it was asked in.

    The agent writes the answer before it knows which conversation it belongs
    to: the name of the talk is the name of the conversation, and it is
    written here, after the fact, so that the history of the page gathers
    the turns of one conversation instead of one line per answer.
    """
    if not session:
        """A question without a name is a question of a sitting: the history
        gathers the ones that were asked close to each other."""
        return
    trace = str(getattr(answer, "trace", "") or "")
    if not trace:
        return
    with contextlib.suppress(Exception):
        store.name_the_run(trace, session)


def _collections(args: Any, language: str) -> int:
    """The collections of the index, and the model that made each of them.

    A collection is bound to the model that made its vectors: two models are
    two collections, and the listing says which is which. The one the user
    pinned is the one in use. The mirror of a collection is said too: the
    collections that are written together are written together forever.
    """
    store = _store(args.db)
    rows = store.collections()
    store.close()
    current = config.collection() or DEFAULT_COLLECTION
    if args.json:
        _write_json(args.json, {"collections": rows, "current": current})
    print(words.text("the_collections", language))
    if not rows:
        print(f"  {words.text('no_collections', language)}")
        return 0
    for row in rows:
        mark = "*" if row["name"] == current else " "
        line = (
            f" {mark} {row['name']:<20} {row['embedding_model'] or '-':<28} {row['chunker'] or '-':<22}"
            f" {row['documents']:>5} docs  {row['chunks']:>6} pieces  {row['dims']:>5} dims"
        )
        if row["mirror"]:
            line += f"  {words.text('mirror_of', language).format(name=row['mirror'])}"
        print(line)
    return 0


def _known_collection(db: str, name: str) -> bool:
    """Whether the index holds a collection of that name.

    The switch may point at a collection that is not there yet: the setting
    is written either way, and the note says what is missing.
    """
    with contextlib.suppress(Exception):
        store = Store(db or config.index_path(), name)
        known = store.collection_row() is not None
        store.close()
        return known
    return False


def _models_command(language: str) -> int:
    """The models of the roles, and where they come from."""
    roles = config.roles(compat.registry())
    models = _models()
    print(words.text("roles_of", language))
    for role in ("embedding", "rerank", "chat", "vision"):
        name = roles.of(role)
        if not name:
            print(f"  {role:<10} {words.text('none', language)}")
            continue
        entry = models.entry(name)
        try:
            spec = models.spec(role)
        except MissingModelError:
            spec = None
        can = ", ".join(spec.supports) if spec else ""
        price = (
            words.text("price_unknown", language) if spec and not spec.priced else words.text("price_known", language)
        )
        print(f"  {role:<10} {name}  ({entry.get('model_name', '')})  {entry.get('api_base', '')}")
        print(f"             {words.text('can_do', language)}: {can or '-'}   {price}")
    family = ""
    try:
        family = models.spec("chat").family
    except MissingModelError:
        family = ""
    try:
        judge, note = models.judge_model(family)
    except MissingModelError as error:
        judge, note = None, str(error)
    name = judge.spec.name if judge is not None else ""
    print(f"  {'judge':<10} {name or words.text('none', language)}")
    if judge is not None:
        print(f"             {words.text('the_family', language)}: {judge.spec.family}")
    if note:
        print(f"             {note}")
    try:
        compressor = models.compressor()
    except MissingModelError as error:
        """The model of the compression is pinned and it is not there."""
        compressor, note = None, str(error)
    else:
        note = ""
    name = compressor.spec.name if compressor is not None else ""
    print(f"  {'compress':<10} {name or words.text('none', language)}")
    if compressor is not None and name != models.chat:
        """The compression is done by another model: the user should know it."""
        print(f"             {words.text('the_compressor', language).format(family=compressor.spec.family)}")
    if note:
        print(f"             {note}")
    return 0


def _config_command(args: Any, language: str) -> int:
    """The settings of the agent, and the layer that decided each of them.

    A setting without a source is a guess: the user wants to know which layer
    decided, so that a wrong answer can be put where it belongs.
    """
    if args.what == "set":
        return _config_set(args, language)
    shown = config.describe(compat.registry(), _knob_defaults())
    if args.json:
        _write_json(args.json, shown)
    print(words.text("the_config", language))
    print(f"  {words.text('home', language)}: {shown['home']}")
    print(f"  {words.text('settings', language)}: {shown['settings']}")
    print(f"  {words.text('index', language)}: {shown['index']}")
    collection = shown["collection"]
    print(
        f"  {words.text('collection', language)}: {collection['name'] or DEFAULT_COLLECTION}"
        f"  ({collection['source'] if collection['name'] else words.text('the_default', language)})"
    )
    with contextlib.suppress(Exception):
        """A path of the layer that cannot be read is not a reason to fail the command."""
        print(f"  {words.text('registry', language)}: {compat.settings_path()}")
    print(words.text("the_roles", language))
    for role in ("embedding", "rerank", "chat", "vision"):
        entry = shown["roles"][role]
        name = entry["name"] or words.text("none", language)
        print(f"  {role:<10} {name}  ({entry['source']})")
    door = "the_door_is_open" if config.reread() else "the_door_is_shut"
    print(f"  {words.text('the_door', language):<10} {words.text(door, language)}")
    judge = shown["judge"]
    print(f"  {words.text('judge', language):<10} {judge['name'] or words.text('none', language)}  ({judge['source']})")
    compress = shown["compress"]
    print(
        f"  {words.text('compress', language):<10} {compress['name'] or words.text('none', language)}  ({compress['source']})"
    )
    print(words.text("the_knobs", language))
    for name, entry in shown["knobs"].items():
        value = entry["value"]
        print(f"  {name:<14} {_knob_text(value)}  ({entry['source']})")
    return 0


def _knob_defaults() -> dict[str, Any]:
    """The numbers when the user pinned none."""
    return {
        "top_k": TOP_K,
        "top_n": TOP_N,
        "weights": None,
        "mmr_lambda": fusion.LAMBDA,
        "ocr_dpi": ocr.DPI,
        "ocr_confidence": ocr.GATE,
    }


def _knob_text(value: Any) -> str:
    """A number of the search, as it is shown to the user."""
    if value is None:
        return "same for both roads"
    if isinstance(value, list):
        return ",".join(f"{item:g}" for item in value)
    return f"{float(value):g}"


def _config_set(args: Any, language: str) -> int:
    """A role is pinned to a model of the registry, a collection is chosen, a number is set."""
    if args.role == config.COLLECTION:
        """The collection in use is a setting of the user: the blue-green switch."""
        name = str(args.name or "").strip()
        written = config.write_collection(name)
        print(words.text("collection_set", language).format(name=name or words.text("none", language)))
        if name and not _known_collection(str(getattr(args, "db", "") or ""), name):
            print(f"  {words.text('no_such_collection', language).format(name=name)}")
        print(f"  {written}")
        return 0
    if args.role == config.REREAD:
        """The door is opened or shut: the doubtful places are read again."""
        opened = str(args.name or "").strip().lower() in ("true", "yes", "on", "1")
        written = config.write_reread(opened)
        state = words.text("the_door_is_open" if opened else "the_door_is_shut", language)
        print(words.text("reread_set", language).format(door=state))
        print(f"  {written}")
        return 0
    if args.role == config.JUDGE:
        """The judge is a model of the registry: one that is not there is said so."""
        name = str(args.name or "").strip()
        if name and name not in compat.registry():
            print(words.text("no_such_model", language).format(name=name))
            return 1
        written = config.write_judge(name)
        print(words.text("judge_set", language).format(name=name or words.text("none", language)))
        print(f"  {written}")
        return 0
    if args.role == config.COMPRESS:
        """The model that compresses the talk: one that is not there is said so."""
        name = str(args.name or "").strip()
        if name and name not in compat.registry():
            print(words.text("no_such_model", language).format(name=name))
            return 1
        written = config.write_compress(name)
        print(words.text("compress_set", language).format(name=name or words.text("none", language)))
        print(f"  {written}")
        return 0
    if args.role in config.PROGRAMS:
        """The path of a program of the machine: the user names it."""
        value = str(args.name or "").strip()
        written = config.write_knob(args.role, value)
        print(words.text("program_set", language).format(name=args.role, value=value or words.text("none", language)))
        print(f"  {written}")
        return 0
    if args.role in config.KNOBS:
        """A number of the search: the user pins it, and the commands read it."""
        value = str(args.name or "").strip()
        if value and not _number_is_sane(args.role, value):
            print(words.text("bad_knob", language).format(name=args.role, value=value))
            return 1
        written = config.write_knob(args.role, value)
        print(words.text("knob_set", language).format(name=args.role, value=value or words.text("none", language)))
        if args.role == "ocr_dpi" and value.isdigit() and int(value) < ocr.DPI:
            """The dots of a page are the words of a page: the user is told."""
            print(words.text("fewer_dots_fewer_words", language))
        print(f"  {written}")
        return 0
    if args.role not in config.ROLES:
        print(words.text("no_such_role", language).format(role=args.role or "?"))
        return 1
    registry = compat.registry()
    if args.name and args.name not in registry:
        print(words.text("no_such_model", language).format(name=args.name))
        return 1
    written = config.write_roles({args.role: args.name})
    print(words.text("role_set", language).format(role=args.role, name=args.name or words.text("none", language)))
    print(f"  {written}")
    return 0


def _number_is_sane(name: str, value: str) -> bool:
    """Whether a number of the search is a number the search can use."""
    if name in ("top_k", "top_n"):
        try:
            return int(value) >= 1
        except ValueError:
            return False
    if name == "weights":
        """The two roads: the dense one and the word one."""
        weights = _weights(value)
        return weights is not None
    if name == "mmr_lambda":
        try:
            return 0.0 <= float(value) <= 1.0
        except ValueError:
            return False
    if name == "ocr_dpi":
        """The dots of a page: too few and the page has no words in it."""
        try:
            return 72 <= int(value) <= 600
        except ValueError:
            return False
    if name == "ocr_confidence":
        """The share of the words that have to be sure of themselves."""
        try:
            return 0.0 < float(value) <= 1.0
        except ValueError:
            return False
    return False


def _migrate(args: Any, language: str) -> int:
    """An index of the old shape becomes an index of the new one."""
    pieces = migrate.migrate(args.old, args.db or config.index_path(), _collection(args))
    print(words.text("migrated", language).format(pieces=pieces))
    return 0


def _runs(args: Any, language: str) -> int:
    """The history of the answers of the agent.

    The history says which question was slow, which one was dear and which
    one cited a piece that was not there.
    """
    store = _store(args.db, _collection(args))
    history = store.runs(args.limit)
    store.close()
    if args.json:
        _write_json(args.json, report.history(history))
    print(words.text("run_history", language))
    for run in history:
        when = datetime.fromtimestamp(run.started_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        money = words.text("cost_unknown", language) if not run.priced else f"{run.cost or 0.0:.6f}"
        invalid = sum(1 for citation in run.citations if not citation.get("valid"))
        print(
            f"  {when}  {run.route:<8} {run.latency_ms:>7} ms  {run.tokens:>7} tokens  "
            f"{money}  {words.text('invalid', language)}: {invalid}"
        )
    return 0


def _reading(args: Any, language: str) -> int:
    """The readings, measured against the facts of the documents.

    The measure is free and offline: no model, no network, no money. It is
    the gate a CI may run on every change. The documents of the user are not
    in the folder of the project, so the ones that are not here are not
    measured — they are not a failure and they are not a pass.
    """
    expectations = reading.load_golden(args.golden)
    if not expectations:
        print(words.text("the_golden_is_empty", language))
        return 1
    measurements = reading.run(expectations, args.corpus)
    here = [one for one in measurements if one.here]
    stale = [one for one in measurements if one.stale]
    bad = [one for one in measurements if one.here and not one.ok and not one.stale]
    print(words.text("the_readings_are_measured", language).format(count=len(here), total=len(measurements)))
    print(reading.table(measurements, language))
    if args.json:
        _write_json(args.json, [reading.words_of(one) for one in measurements])
    if not here:
        """A ruler that measures nothing is not a ruler."""
        print(words.text("nothing_was_measured", language))
        return 1
    if stale:
        """The annotation was made against another file: the numbers are of another document."""
        print(words.text("the_annotation_is_stale", language).format(count=len(stale)))
        return 1
    if bad and args.check:
        print(words.text("the_reading_is_not_ok", language).format(count=len(bad)))
        return 1
    return 0


def _agree(args: Any, language: str) -> int:
    """The two readers of the machine read the same page, and they are compared.

    Both programs are free, and both can be wrong: the places where they do
    not say the same thing are the places to look again (§7.3). Nothing here
    costs money, and no model is asked.

    The pages of a document of words are not read: the two readers quarrel
    about the pictures of a scan, and a page of words has no picture.
    """
    path = Path(args.document)
    if not path.exists():
        print(words.text("the_file_is_not_there", language).format(name=path.name))
        return 1
    if len(ocr.programs_of()) < 2:
        """There is nothing to quarrel about with one reader: a place where
        one reader stands alone is not a place where two disagree."""
        print(words.text("there_is_only_one_reader", language))
        return 1
    try:
        scans = pdf.scans_of(path)
    except pdf.PdfError as error:
        print(str(error))
        return 1
    if not scans:
        print(words.text("the_document_has_no_scans", language))
        return 1
    wanted = _pages_wanted(args.pages)
    pages = [number for number in wanted if number in scans] if wanted else scans
    if not pages:
        print(words.text("the_document_has_no_scans", language))
        return 1
    comparisons = [agree.of_page(path, number) for number in pages]
    print(
        words.text("the_places_where_they_do_not_agree", language).format(
            count=agree.the_places_of(comparisons), pages=len(pages)
        )
    )
    print(agree.table(comparisons, language))
    if args.json:
        _write_json(args.json, [agree.words_of(one) for one in comparisons])
    return 0


def _reread(args: Any, language: str) -> int:
    """The doubtful places of a document, cut out of the pages they stand on.

    The places are the words a program was not sure of and the words two
    readers do not say the same thing. The places that stand close together
    are one piece, and every piece carries the words above and below it: a
    word is read in the company of the words around it (§7.3).

    The pieces are pictures: they are written out, and a reader at the door
    may be asked about them. Without the flag nothing costs money; with it
    the door is opened, the model that sees is asked about every piece, and
    the money of the asking is said. The words it says are guesses, and
    they do not replace the words of the document (§7.3).
    """
    path = Path(args.document)
    if not path.exists():
        print(words.text("the_file_is_not_there", language).format(name=path.name))
        return 1
    try:
        scans = pdf.scans_of(path)
    except pdf.PdfError as error:
        print(str(error))
        return 1
    if not scans:
        print(words.text("the_document_has_no_scans", language))
        return 1
    wanted = _pages_wanted(args.pages)
    pages = [number for number in wanted if number in scans] if wanted else scans
    if not pages:
        print(words.text("the_document_has_no_scans", language))
        return 1
    places: list[crop.Place] = []
    regions: list[crop.Region] = []
    doubts = 0
    for number in pages:
        readings = ocr.readings_of(path, number, ocr.dpi())
        one = readings[0][1] if readings else []
        other = readings[1][1] if len(readings) > 1 else []
        found_by_code = check.doubts_of(one, number)
        doubts += len(found_by_code)
        found = crop.suspects_of(one, other, number, found_by_code)
        places.extend(found)
        regions.extend(crop.regions_of(found))
        print(
            words.text("reading_the_page", language).format(name=path.name, done=number, total=len(pages)),
            file=sys.stderr,
            flush=True,
        )
    pieces = [crop.with_neighbours(region) for region in regions]
    print(words.text("the_doubtful_places", language).format(count=len(places), pages=len(pages)))
    print(words.text("the_doubts_of_the_code", language).format(count=doubts))
    print(words.text("the_pieces_of_the_places", language).format(count=len(pieces)))
    with _room(args.crops) as folder:
        written = _pieces_written(path, pieces, folder)
        if args.crops:
            print(words.text("the_pieces_are_written", language).format(folder=folder))
        if args.see:
            _ask_the_door(written, language)
    return 0


@contextlib.contextmanager
def _room(given: str) -> Any:
    """The folder the pieces are written to: the one of the user, or one of ours.

    The room of ours is a room of the machine: it is gone when the command is
    done, and the pieces that were in it are gone with it.
    """
    if given:
        folder = Path(given)
        folder.mkdir(parents=True, exist_ok=True)
        yield folder
        return
    with tempfile.TemporaryDirectory() as room:
        yield Path(room)


def _pieces_written(path: Path, pieces: list[crop.Region], folder: Path) -> list[tuple[Path, crop.Region]]:
    """The pictures of the pieces, written out: the file of each, and where it stands."""
    written: list[tuple[Path, crop.Region]] = []
    for number, piece in enumerate(pieces, start=1):
        picture = crop.picture_of(path, piece.page, piece)
        target = folder / f"page-{piece.page}-{number:03d}.png"
        target.write_bytes(picture)
        written.append((target, piece))
    return written


def _ask_the_door(written: list[tuple[Path, crop.Region]], language: str) -> None:
    """The reader at the door is asked about the pieces: the words, and the money.

    The reader of the user comes first: the user may have a reader of the
    pictures of their own. The model that sees is the one of the house, and
    the user may pin another one.
    """
    model = _models().vision_model()
    chosen = loader.reader_of("a.png") or loader.picture_reader()
    readings = reread.of(model, written, chosen)
    print(words.text("what_the_model_that_sees_said", language))
    print(reread.table(readings, language))
    spent = reread.spent_of(readings)
    if spent.priced:
        print(
            f"{words.text('the_money_of_the_reading', language)}: {spent.cost or 0.0:.6f}"
            f"   {words.text('tokens', language)}: {spent.tokens}"
        )
    else:
        print(
            f"{words.text('the_money_of_the_reading_is_unknown', language)}   {words.text('tokens', language)}: {spent.tokens}"
        )


def _pages_wanted(given: str) -> list[int]:
    """The pages the user asked for: a number, a range, or a list of them.

    A page that is not a number is not a page: the pages of the document
    are the ones that are read.
    """
    found: list[int] = []
    for part in str(given or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, _, last = part.partition("-")
            try:
                start, stop = int(first), int(last)
            except ValueError:
                continue
            found.extend(number for number in range(start, stop + 1) if number > 0)
            continue
        try:
            number = int(part)
        except ValueError:
            continue
        if number > 0:
            found.append(number)
    return found


def _suites(language: str) -> int:
    """The failure suites: the eight ways a RAG agent goes wrong.

    The suites are free and offline: no model, no network, no money. This is
    the gate a CI may run on every change.
    """
    print(words.text("the_suites", language))
    failed = 0
    for result in suites.run_all():
        if result.todo:
            print(f"  {result.name:<22} {words.text('suite_todo', language)}  {result.detail}")
            continue
        if not result.ok:
            failed += 1
        mark = words.text("suite_pass", language) if result.ok else words.text("suite_fail", language)
        print(f"  {result.name:<22} {mark}  {result.detail}")
    return 1 if failed else 0


def _eval_payload(
    items: list[evaluate.Item],
    scores: evaluate.Scores,
    args: Any,
    subset: str = "",
    chunker: str = "",
    judge: str = "",
) -> dict[str, Any]:
    """The run, as a file: the scores, the numbers of the measure, and the items.

    The items are in the file so that a run may be scored again without
    asking the models a second time. The subset and the cut of the run come
    from the run itself: a run that is scored again is still the run it was.
    The judge is in the file too: the number of the faithfulness is the
    number of that model, and a number without its judge cannot be argued
    with.
    """
    return {
        "scores": scores.as_dict(),
        "chunker": chunker or CHUNKER,
        "subset": subset or args.subset,
        "golden": args.golden,
        "judge": judge,
        "discrimination": evaluate.discrimination(items),
        "items": [
            {
                "id": item.golden.id,
                "question": item.golden.question,
                "category": item.golden.category,
                "expect": item.golden.expect,
                "answer": item.text,
                "retrieved": item.retrieved,
                "context": item.context,
                "relevant": sorted(item.relevant),
                "groups": [sorted(group) for group in item.groups],
                "cited": item.cited,
                "valid": item.valid,
                "abstained": item.abstained,
                "route": item.route,
                "faithful": item.faithful,
                "unfaithful": list(item.unfaithful),
                "judge_cost": item.judge_cost,
                "judge_tokens": item.judge_tokens,
                "judge_failed": item.judge_failed,
            }
            for item in items
        ],
    }


def _rescore(args: Any, language: str) -> int:
    """The scores of a run that was run before, without asking the models.

    The measure may change while the answers do not: the run is read back and
    scored again, and nothing is paid for it.
    """
    if not Path(args.rescore).exists():
        print(words.text("no_such_run", language).format(path=args.rescore))
        return 1
    scores, items = evaluate.rescore(args.rescore, args.golden)
    if not items:
        print(words.text("the_run_is_empty", language))
        return 1
    stored = evaluate.read_json(args.rescore)
    print(words.text("the_run_is_over", language).format(count=len(items)))
    print(words.text("the_scores", language))
    print(evaluate.table(scores))
    if args.json:
        evaluate.write_json(
            args.json,
            _eval_payload(
                items,
                scores,
                args,
                subset=str(stored.get("subset") or ""),
                chunker=str(stored.get("chunker") or ""),
                judge=str(stored.get("judge") or ""),
            ),
        )
    return _check(args, scores, items, language)


def _check(args: Any, scores: evaluate.Scores, items: list[evaluate.Item], language: str) -> int:
    """The scores are compared with the floors and with the baseline.

    The baseline is a run, and it holds the answers: they are read back and
    scored with the measure of today, and only the questions this run asked
    too are compared. A smoke run of twelve questions and a baseline of
    fifty-six are two different tables, and the difference between the two
    tables is the difference between the questions — not the agent.
    """
    if not args.check:
        return 0
    baseline = _baseline_of(args, items, language)
    reasons = evaluate.check(scores, baseline)
    for reason in reasons:
        print(f"  {reason}")
    return 1 if reasons else 0


def _baseline_of(args: Any, items: list[evaluate.Item], language: str) -> evaluate.Scores | None:
    """The baseline, scored on the questions of this run.

    The answers of the baseline are read back and scored with the measure of
    today, and the questions this run did not ask are left out: two runs of
    two different sets of questions do not say that something fell.
    """
    path = Path(args.baseline)
    if not path.exists():
        return None
    _, baseline_items = evaluate.rescore(path, args.golden)
    same = evaluate.same_questions(baseline_items, items)
    if not same:
        print(words.text("no_common_question", language))
        return None
    return evaluate.score(same)


def _judge_for(args: Any, language: str) -> Any:
    """The model that judges the answers, when the judge was asked for.

    The judge is never the model that writes the answer, and the registry may
    have none that could: then the number of the faithfulness is unknown, and
    the command says so before it spends anything.
    """
    if not getattr(args, "faithful", False):
        return None
    models = _models()
    try:
        generator = models.spec("chat").family
    except MissingModelError:
        print(words.text("no_model", language).format(role="chat"))
        return None
    try:
        judge, note = models.judge_model(generator)
    except MissingModelError as error:
        print(words.text("judge_is_the_writer", language).format(what=str(error)))
        return None
    if judge is None:
        print(words.text("no_judge", language))
        return None
    print(words.text("the_judge", language).format(name=judge.spec.name, family=judge.spec.family))
    if note:
        print(f"  {note}")
    return judge


def _say_the_cost(items: list[evaluate.Item], language: str) -> None:
    """What the run cost is said: the money of the answers, and of the judge.

    A model without a price has an unknown cost, and that is what is said.
    The tokens are said either way: the tokens are comparable, the money is
    not.
    """
    tokens = sum(one.tokens for one in items)
    if all(one.priced for one in items):
        money = sum(one.cost or 0.0 for one in items)
        print(f"{words.text('cost', language)}: {money:.6f}   {words.text('tokens', language)}: {tokens}")
    else:
        print(f"{words.text('cost_unknown', language)}   {words.text('tokens', language)}: {tokens}")
    judged = [one for one in items if one.judge_tokens]
    if not judged:
        return
    judge_tokens = sum(one.judge_tokens for one in judged)
    if all(one.judge_cost is not None for one in judged):
        money = sum(one.judge_cost or 0.0 for one in judged)
        print(
            f"{words.text('the_cost_of_the_judge', language)}: {money:.6f}"
            f"   {words.text('tokens', language)}: {judge_tokens}"
        )
    else:
        print(
            f"{words.text('the_cost_of_the_judge_is_unknown', language)}"
            f"   {words.text('tokens', language)}: {judge_tokens}"
        )


def _eval_collection(embedding: str) -> str:
    """The collection of a run of the golden set.

    Every run has a collection of its own: the vectors of two models are not
    comparable, and a table of two models is worse than two tables. The
    folder of the runs may be one: the cache of the embeddings is in the
    file of the index, and a text that a model has embedded is not embedded
    by it again.
    """
    name = str(embedding or "").strip()
    return f"{EVAL_COLLECTION}-{name}" if name else EVAL_COLLECTION


def _run_golden(
    args: Any,
    chosen: list[evaluate.Golden],
    embedding: str = "",
    language: str = "en",
    judge: Any = None,
    work: str = "",
    documents: index.Documents | None = None,
    cutter: index.Cutter | None = None,
) -> tuple[evaluate.Scores, list[evaluate.Item]]:
    """The golden set is asked with one model of the registry.

    The corpus of the questions is indexed in a file of its own: the index of
    the user is never touched by a measurement.

    The work is a folder of its own, and two runs may share it: the cache of
    the embeddings is in that folder, so the second run with the same model
    does not pay for the vectors of the corpus again. Two models that are
    two exits of one model are the same model, and they share the cache.

    The corpus is read once too, when the caller reads it: the documents and
    the cutter are given in, so two runs do not read the corpus twice either.
    """
    models = _models(embedding)
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return evaluate.Scores(), []
    files = index.documents([args.corpus])
    if not files and documents is None:
        print(words.text("the_golden_is_empty", language))
        return evaluate.Scores(), []
    with contextlib.ExitStack() as stack:
        folder = work or stack.enter_context(tempfile.TemporaryDirectory())
        store = Store(Path(folder) / "eval.db", _eval_collection(embedding))
        indexer = index.Indexer(store, embedder, models.spec("embedding").model, CHUNKER, cutter=cutter)
        if documents is None:
            indexer.add_paths(files)
        else:
            indexer.add_documents(documents)
        retriever = Retriever(store, embedder, models.reranker(), **_tuning(args))
        agent = RagAgent(retriever, models.chatter())
        items = run_golden(chosen, agent, store, judge)
        store.close()
    return evaluate.score(items), items


def _eval(args: Any, language: str) -> int:
    """The golden set, the corpus of it, and the scores.

    This run spends money: it embeds the corpus and it asks the models. The
    suites and the metrics do not.
    """
    goldens = evaluate.load_golden(args.golden)
    if not goldens:
        print(words.text("the_golden_is_empty", language))
        return 1
    bad = evaluate.invalid(goldens)
    if bad:
        """The annotations were made against another cut: their scores would be a lie."""
        print(words.text("annotations_invalid", language).format(count=len(bad)))
        return 1
    chosen = goldens if args.subset == "full" else evaluate.smoke(goldens, args.limit)
    judge = _judge_for(args, language)
    if getattr(args, "faithful", False) and judge is None:
        """The judge was asked for and there is none: nothing is spent."""
        return 2
    names = [name.strip() for name in str(args.compare or "").split(",") if name.strip()]
    if names:
        return _eval_compare(args, chosen, names, language, judge)
    try:
        scores, items = _run_golden(args, chosen, args.embedding, language, judge)
    except ModelFailure as error:
        print(words.text("model_failed", language).format(what=str(error)))
        return 6
    if not items:
        return 1
    print(words.text("the_run_is_over", language).format(count=len(items)))
    print(words.text("the_scores", language))
    print(evaluate.table(scores))
    _say_the_cost(items, language)
    _say_judge(items, language)
    if args.json:
        evaluate.write_json(
            args.json,
            _eval_payload(items, scores, args, judge=judge.spec.name if judge is not None else ""),
        )
    return _check(args, scores, items, language)


def _say_judge(items: list[evaluate.Item], language: str) -> None:
    """The questions the judge did not answer, and the claims it did not back.

    A judge that fails is a number that is unknown: it is said out loud, so
    that nobody reads the table and forgets the hole in it.
    """
    failed = [item for item in items if item.judge_failed]
    if failed:
        print(words.text("judge_failures", language).format(count=len(failed)))
        for item in failed[:3]:
            print(f"  {item.golden.id} {item.judge_failed}")
    unfaithful = [item for item in items if item.unfaithful]
    if unfaithful:
        print(words.text("unfaithful_claims", language).format(count=len(unfaithful)))
        for item in unfaithful[:3]:
            for claim in item.unfaithful[:2]:
                print(f"  {item.golden.id} {claim}")


def _eval_compare(args: Any, chosen: list[evaluate.Golden], names: list[str], language: str, judge: Any = None) -> int:
    """The same questions, asked with two models of the registry.

    The blue-green needs the numbers of both sides before the switch: the new
    model may be better on the recall and worse on the answer, and only the
    two tables say which. It costs twice: two runs are two runs.

    The two runs share the folder of the work: the cache of the embeddings is
    in it, so the second run does not pay for the vectors of the corpus again
    when the two models are two exits of one model. The vectors of two models
    that are not the same model stay apart: every run has a collection of its
    own.
    """
    runs: list[tuple[str, evaluate.Scores]] = []
    registry = compat.registry()
    for name in names:
        if name not in registry:
            """A model of the registry that is not there is said so."""
            print(words.text("no_such_model", language).format(name=name))
            return 1
    if len(set(names)) != len(names):
        """A model cannot be compared with itself: the two names are one."""
        print(words.text("the_same_name_twice", language))
        return 1
    files = index.documents([args.corpus])
    if not files:
        print(words.text("the_golden_is_empty", language))
        return 1
    """The corpus is read once and cut once: the two runs share the work."""
    documents = index.read_documents(files, _models(names[0]).vision_model(), progress=_progress(language))
    cutter = index.Cutter()
    with tempfile.TemporaryDirectory() as work:
        for name in names:
            try:
                scores, items = _run_golden(args, chosen, name, language, judge, work, documents, cutter)
            except ModelFailure as error:
                print(words.text("model_failed", language).format(what=str(error)))
                return 6
            if not items:
                return 1
            print(words.text("the_run_is_over", language).format(count=len(items)))
            print(f"{name}")
            print(evaluate.table(scores))
            _say_the_cost(items, language)
            runs.append((name, scores))
    print(words.text("the_comparison", language))
    print(evaluate.comparison_table(runs))
    return 0


def main(argv: list[str] | None = None) -> int:
    """The command of the agent."""
    parser = _parser()
    args = parser.parse_args(argv)
    language = words.language_of(args.lang)
    if args.command == "ingest":
        return _ingest(args, language)
    if args.command == "sync":
        return _sync(args, language)
    if args.command == "mirror":
        return _mirror(args, language)
    if args.command == "mcp":
        return _mcp(args, language)
    if args.command == "ask":
        return _ask(args, language)
    if args.command == "talk":
        return _talk(args, language)
    if args.command == "models":
        return _models_command(language)
    if args.command == "collections":
        return _collections(args, language)
    if args.command == "config":
        return _config_command(args, language)
    if args.command == "migrate":
        return _migrate(args, language)
    if args.command == "runs":
        return _runs(args, language)
    if args.command == "eval":
        if args.suites:
            return _suites(language)
        if args.rescore:
            return _rescore(args, language)
        return _eval(args, language)
    if args.command == "reading":
        return _reading(args, language)
    if args.command == "agree":
        return _agree(args, language)
    if args.command == "reread":
        return _reread(args, language)
    if args.command == "web":
        from rag_agent import web

        return web.serve(
            host=args.host,
            port=args.port,
            db=args.db,
            # The page's last word is the language the page was started with,
            # and the house speaks Chinese to its own user: the page starts in
            # Chinese unless the user says otherwise. The shell of the user
            # does not decide it — the reader of the page is at the door.
            language="zh" if not args.lang else language,
            collection=str(getattr(args, "collection", "") or "").strip(),
        )
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
