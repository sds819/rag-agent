"""The command of the agent.

rag-agent ingest PATH...     read documents into the index
rag-agent ask QUESTION       answer a question with the documents
rag-agent models             the models of the roles
rag-agent web                the page that asks
rag-agent migrate            bring an index of the old shape into a new one
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any

from rag_agent import compat, config, index, migrate, words
from rag_agent.agent import RagAgent
from rag_agent.chunk import CHUNKER
from rag_agent.models import MissingModelError, Models, ModelTimeout
from rag_agent.retrieve import TOP_N, Retriever
from rag_agent.store import DEFAULT_COLLECTION, Store

DEFAULT_PORT = 8787


def _parser() -> argparse.ArgumentParser:
    """The command, and its words."""
    parser = argparse.ArgumentParser(prog="rag-agent", description="An agent that answers with its documents")
    parser.add_argument("--lang", default="", help=words.text("lang_option"))
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help=words.text("ingest"))
    ingest.add_argument("paths", nargs="+", help="the documents, or the directories of them")
    ingest.add_argument("--db", default="", help="the file of the index")
    ingest.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))

    ask = sub.add_parser("ask", help=words.text("ask"))
    ask.add_argument("question", help=words.text("question"))
    ask.add_argument("--db", default="", help="the file of the index")
    ask.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))
    ask.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")

    sub.add_parser("models", help=words.text("models"))

    web = sub.add_parser("web", help=words.text("web"))
    web.add_argument("--host", default="127.0.0.1", help="the address of the page")
    web.add_argument("--port", type=int, default=DEFAULT_PORT, help="the port of the page")
    web.add_argument("--db", default="", help="the file of the index")
    web.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))

    move = sub.add_parser("migrate", help=words.text("migrate"))
    move.add_argument("--from", dest="old", required=True, help="the index of the old shape")
    move.add_argument("--db", default="", help="the file of the new index")
    move.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))

    history = sub.add_parser("runs", help=words.text("runs"))
    history.add_argument("--db", default="", help="the file of the index")
    history.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))
    history.add_argument("--limit", type=int, default=20, help="how many runs are shown")

    return parser


def _store(given: str, collection: str = DEFAULT_COLLECTION) -> Store:
    """The index: the file of the user, or the one that was given."""
    return Store(given or config.index_path(), collection)


def _models() -> Models:
    """The models of the roles."""
    roles = config.roles(compat.registry())
    return Models(roles.embedding, roles.rerank, roles.chat)


def _ingest(args: Any, language: str) -> int:
    """The documents are read, and the index is written."""
    store = _store(args.db, args.collection)
    models = _models()
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return 2
    indexer = index.Indexer(store, embedder, models.spec("embedding").model, CHUNKER)
    files = index.documents(args.paths)
    pieces = indexer.add_paths(files)
    store.close()
    print(words.text("indexed", language).format(pieces=pieces, documents=len(files)))
    print(
        words.text("embedded", language).format(
            embedded=indexer.embedded, reused=indexer.reused, skipped=indexer.skipped
        )
    )
    if indexer.flagged:
        print(words.text("flagged", language).format(count=indexer.flagged))
    return 0


def _ask(args: Any, language: str) -> int:
    """The question is answered with the documents of the index."""
    store = _store(args.db, args.collection)
    if not store.count():
        print(words.text("index_empty", language))
        return 1
    models = _models()
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return 2
    retriever = Retriever(
        store,
        embedder,
        models.reranker(),
        top_n=args.top_n or TOP_N,
    )
    try:
        answer = RagAgent(retriever, models.chatter()).ask(args.question)
    except ModelTimeout:
        """The model did not answer in time: the user is not kept waiting."""
        store.close()
        print(words.text("model_timeout", language))
        return 3
    store.close()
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


def _models_command(language: str) -> int:
    """The models of the roles, and where they come from."""
    roles = config.roles(compat.registry())
    models = _models()
    print(words.text("roles_of", language))
    for role in ("embedding", "rerank", "chat"):
        name = roles.of(role)
        if not name:
            print(f"  {role:<10} {words.text('none', language)}")
            continue
        entry = models.entry(name)
        print(f"  {role:<10} {name}  ({entry.get('model_name', '')})  {entry.get('api_base', '')}")
    return 0


def _migrate(args: Any, language: str) -> int:
    """An index of the old shape becomes an index of the new one."""
    pieces = migrate.migrate(args.old, args.db or config.index_path(), args.collection)
    print(words.text("migrated", language).format(pieces=pieces))
    return 0


def _runs(args: Any, language: str) -> int:
    """The history of the answers of the agent.

    The history says which question was slow, which one was dear and which
    one cited a piece that was not there.
    """
    store = _store(args.db, args.collection)
    history = store.runs(args.limit)
    store.close()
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


def main(argv: list[str] | None = None) -> int:
    """The command of the agent."""
    parser = _parser()
    args = parser.parse_args(argv)
    language = words.language_of(args.lang)
    if args.command == "ingest":
        return _ingest(args, language)
    if args.command == "ask":
        return _ask(args, language)
    if args.command == "models":
        return _models_command(language)
    if args.command == "migrate":
        return _migrate(args, language)
    if args.command == "runs":
        return _runs(args, language)
    if args.command == "web":
        from rag_agent import web

        return web.serve(
            host=args.host,
            port=args.port,
            db=args.db,
            language=language,
            collection=args.collection,
        )
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
