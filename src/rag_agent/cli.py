"""The command of the agent.

rag-agent ingest PATH...     read documents into the index
rag-agent ask QUESTION       answer a question with the documents
rag-agent models             the models of the roles
rag-agent web                the page that asks
rag-agent migrate            bring an index of the old shape into a new one
"""

from __future__ import annotations

import argparse
import contextlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_agent import compat, config, evaluate, index, loader, migrate, report, suites, words
from rag_agent.agent import RagAgent
from rag_agent.chunk import CHUNKER
from rag_agent.evalrun import run as run_golden
from rag_agent.models import MissingModelError, Models, ModelTimeout
from rag_agent.retrieve import TOP_K, TOP_N, Retriever
from rag_agent.store import DEFAULT_COLLECTION, Store

DEFAULT_PORT = 8787
DEFAULT_GOLDEN = "eval/golden.yaml"
DEFAULT_CORPUS = "eval/corpus"
DEFAULT_BASELINE = "eval/baseline.json"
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
    ingest.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))
    ingest.add_argument("--rebuild", action="store_true", help="embed everything again, and forget the cache")

    ask = sub.add_parser("ask", help=words.text("ask"))
    ask.add_argument("question", help=words.text("question"))
    ask.add_argument("--db", default="", help="the file of the index")
    ask.add_argument("--collection", default=DEFAULT_COLLECTION, help=words.text("collection"))
    ask.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")
    ask.add_argument("--top-k", type=int, default=0, help="how many pieces the search recalls")
    ask.add_argument("--route", default="", choices=["", "single", "loop", "abstain"], help="the road of the question")
    ask.add_argument("--json", default="", help="the file the answer is written to, as json")

    sub.add_parser("models", help=words.text("models"))

    settings = sub.add_parser("config", help=words.text("config"))
    settings.add_argument(
        "what", nargs="?", default="show", choices=["show", "set"], help="what to do with the settings"
    )
    settings.add_argument("role", nargs="?", default="", help="the role to set")
    settings.add_argument("name", nargs="?", default="", help="the model of that role")
    settings.add_argument("--json", default="", help="the file the settings are written to, as json")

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
    history.add_argument("--json", default="", help="the file the history is written to, as json")

    scores = sub.add_parser("eval", help=words.text("eval"))
    scores.add_argument("--golden", default=DEFAULT_GOLDEN, help="the golden set of the questions")
    scores.add_argument("--corpus", default=DEFAULT_CORPUS, help="the documents the questions are about")
    scores.add_argument("--baseline", default=DEFAULT_BASELINE, help="the scores the run is compared with")
    scores.add_argument("--subset", default="smoke", choices=["smoke", "full"], help="how many questions are asked")
    scores.add_argument("--limit", type=int, default=evaluate.SMOKE, help="how many questions the smoke subset asks")
    scores.add_argument("--top-n", type=int, default=0, help="how many pieces go into the answer")
    scores.add_argument("--json", default="", help="the file the scores are written to")
    scores.add_argument("--check", action="store_true", help="compare the scores with the baseline and the floors")
    scores.add_argument("--suites", action="store_true", help="run the failure suites: free, offline, no models")
    scores.add_argument("--rescore", default="", help="score a run that was run before, without asking the models")

    return parser


def _store(given: str, collection: str = DEFAULT_COLLECTION) -> Store:
    """The index: the file of the user, or the one that was given."""
    return Store(given or config.index_path(), collection)


def _write_json(path: str, payload: Any) -> None:
    """The data is written to a file, for a script to read.

    The words of the agent are not in the file: the file holds data, and the
    data is in the language of every script.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
    indexer = index.Indexer(
        store,
        embedder,
        models.spec("embedding").model,
        CHUNKER,
        rebuild=bool(getattr(args, "rebuild", False)),
    )
    files = index.documents(args.paths)
    try:
        pieces = indexer.add_paths(files)
    except loader.LoaderError as error:
        store.close()
        print(words.text("cannot_read", language).format(what=str(error)))
        return 4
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
        top_k=args.top_k or TOP_K,
        top_n=args.top_n or TOP_N,
    )
    try:
        answer = RagAgent(retriever, models.chatter()).ask(args.question, route=args.route)
    except ModelTimeout:
        """The model did not answer in time: the user is not kept waiting."""
        store.close()
        print(words.text("model_timeout", language))
        return 3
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
    return 0


def _config_command(args: Any, language: str) -> int:
    """The settings of the agent, and the layer that decided each of them.

    A setting without a source is a guess: the user wants to know which layer
    decided, so that a wrong answer can be put where it belongs.
    """
    if args.what == "set":
        return _config_set(args, language)
    shown = config.describe(compat.registry())
    if args.json:
        _write_json(args.json, shown)
    print(words.text("the_config", language))
    print(f"  {words.text('home', language)}: {shown['home']}")
    print(f"  {words.text('settings', language)}: {shown['settings']}")
    print(f"  {words.text('index', language)}: {shown['index']}")
    with contextlib.suppress(Exception):
        """A path of the layer that cannot be read is not a reason to fail the command."""
        print(f"  {words.text('registry', language)}: {compat.settings_path()}")
    print(words.text("the_roles", language))
    for role in ("embedding", "rerank", "chat"):
        entry = shown["roles"][role]
        name = entry["name"] or words.text("none", language)
        print(f"  {role:<10} {name}  ({entry['source']})")
    return 0


def _config_set(args: Any, language: str) -> int:
    """A role is pinned to a model of the registry."""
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
) -> dict[str, Any]:
    """The run, as a file: the scores, the numbers of the measure, and the items.

    The items are in the file so that a run may be scored again without
    asking the models a second time. The subset and the cut of the run come
    from the run itself: a run that is scored again is still the run it was.
    """
    return {
        "scores": scores.as_dict(),
        "chunker": chunker or CHUNKER,
        "subset": subset or args.subset,
        "golden": args.golden,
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
            ),
        )
    return _check(args, scores, language)


def _check(args: Any, scores: evaluate.Scores, language: str) -> int:
    """The scores are compared with the floors and with the baseline."""
    if not args.check:
        return 0
    baseline = None
    if Path(args.baseline).exists():
        baseline = evaluate.Scores.from_dict(evaluate.read_json(args.baseline).get("scores", {}))
    reasons = evaluate.check(scores, baseline)
    for reason in reasons:
        print(f"  {reason}")
    return 1 if reasons else 0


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
    models = _models()
    try:
        embedder = models.embedder()
    except MissingModelError:
        print(words.text("no_model", language).format(role="embedding"))
        return 2
    files = index.documents([args.corpus])
    if not files:
        print(words.text("the_golden_is_empty", language))
        return 1
    with tempfile.TemporaryDirectory() as work:
        store = Store(Path(work) / "eval.db", EVAL_COLLECTION)
        indexer = index.Indexer(store, embedder, models.spec("embedding").model, CHUNKER)
        indexer.add_paths(files)
        retriever = Retriever(store, embedder, models.reranker(), top_n=args.top_n or TOP_N)
        agent = RagAgent(retriever, models.chatter())
        items = run_golden(chosen, agent, store)
        store.close()
    scores = evaluate.score(items)
    print(words.text("the_run_is_over", language).format(count=len(items)))
    print(words.text("the_scores", language))
    print(evaluate.table(scores))
    if args.json:
        evaluate.write_json(args.json, _eval_payload(items, scores, args))
    return _check(args, scores, language)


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
