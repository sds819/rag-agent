"""The command of the agent.

rag-agent ingest PATH...     read documents into the index
rag-agent ask QUESTION       answer a question with the documents
rag-agent models             the models of the roles
rag-agent web                the page that asks
"""

from __future__ import annotations

import argparse
from typing import Any

from rag_agent import compat, config, index, words
from rag_agent.agent import RagAgent
from rag_agent.models import MissingModelError, Models
from rag_agent.retrieve import Retriever
from rag_agent.store import Store

DEFAULT_PORT = 8787


def _parser() -> argparse.ArgumentParser:
    """The command, and its words."""
    parser = argparse.ArgumentParser(prog="rag-agent", description="An agent that answers with its documents")
    parser.add_argument("--lang", default="", help=words.text("lang_option"))
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help=words.text("ingest"))
    ingest.add_argument("paths", nargs="+", help="the documents, or the directories of them")
    ingest.add_argument("--db", default="", help="the file of the index")

    ask = sub.add_parser("ask", help=words.text("ask"))
    ask.add_argument("question", help=words.text("question"))
    ask.add_argument("--db", default="", help="the file of the index")
    ask.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")

    sub.add_parser("models", help=words.text("models"))

    web = sub.add_parser("web", help=words.text("web"))
    web.add_argument("--host", default="127.0.0.1", help="the address of the page")
    web.add_argument("--port", type=int, default=DEFAULT_PORT, help="the port of the page")
    web.add_argument("--db", default="", help="the file of the index")

    return parser


def _store(given: str) -> Store:
    """The index: the file of the user, or the one that was given."""
    return Store(given or config.index_path())


def _models() -> Models:
    """The models of the roles."""
    roles = config.roles(compat.registry())
    return Models(roles.embedding, roles.rerank, roles.chat)


def _ingest(args: Any, language: str) -> int:
    """The documents are read, and the index is written."""
    store = _store(args.db)
    try:
        embedder = _models().embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return 2
    indexer = index.Indexer(store, embedder)
    files = index.documents(args.paths)
    pieces = 0
    for path in files:
        pieces += indexer.add(path)
    print(words.text("indexed", language).format(pieces=pieces, documents=len(files)))
    return 0


def _ask(args: Any, language: str) -> int:
    """The question is answered with the documents of the index."""
    store = _store(args.db)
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
        top_n=args.top_n or 5,
    )
    answer = RagAgent(retriever, models.chatter()).ask(args.question)
    print(answer.text)
    print()
    print(words.text("pieces_of", language))
    for passage in answer.passages:
        print(f"  {passage.where()}  {passage.score:.3f}")
    if not answer.passages:
        print(words.text("no_pieces", language))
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
    if args.command == "web":
        from rag_agent import web

        return web.serve(host=args.host, port=args.port, db=args.db, language=language)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
