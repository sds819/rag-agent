"""The runner of the evaluation: the corpus, the questions, and the scores.

This module spends money: it embeds the corpus and it asks the models. The
metrics (`evaluate.py`) spend nothing, and the failure suites (`suites.py`)
spend nothing either: a CI may run those two for free, and this one only
when a person asks for the numbers of the real models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_agent import evaluate, faithful
from rag_agent.store import Store


def _in_section(title: str, sections: tuple[str, ...]) -> bool:
    """Whether a piece is under one of the sections of the annotation.

    The section of a piece is the path of the headings above it, and the
    match is exact: the section "存储设计" is the piece under the title
    itself, not every piece of the document under it. An empty section means
    the whole document.
    """
    if not sections:
        return True
    if "" in sections:
        return True
    return any(title == section for section in sections)


def groups_of(golden: evaluate.Golden, store: Store) -> list[set[str]]:
    """The pieces of every requirement, as the index knows them.

    The annotations name documents and sections; the metrics count pieces.
    The name of a document is the last part of its path, so the annotations
    do not care where the corpus is checked out.
    """
    if golden.gold_chunk_ids:
        return [set(golden.gold_chunk_ids)]
    rows = store.sources()
    out: list[set[str]] = []
    for group in golden.requirements:
        pieces: set[str] = set()
        for name in golden.gold_sources:
            for row in rows:
                if Path(str(row["source"])).name != name:
                    continue
                for piece in store.pieces_of(str(row["source"])):
                    if _in_section(str(piece["title"]), group):
                        pieces.add(str(piece["id"]))
        out.append(pieces)
    return out


def relevant_of(golden: evaluate.Golden, store: Store) -> set[str]:
    """Every piece that holds the answer, of every requirement."""
    out: set[str] = set()
    for group in groups_of(golden, store):
        out |= group
    return out


def run(goldens: list[evaluate.Golden], agent: Any, store: Store, judge: Any = None) -> list[evaluate.Item]:
    """The questions, one after the other, and what each of them brought.

    A judge may be given: it reads every answer and the pieces it was made
    of, and says which claims of it stand behind them. The judge is never the
    model that wrote the answer, and it costs money — so it is asked for, not
    paid for by default.
    """
    items: list[evaluate.Item] = []
    for golden in goldens:
        answer = agent.ask(golden.question)
        groups = groups_of(golden, store)
        said = _judged(golden, answer, judge)
        items.append(
            evaluate.Item(
                golden=golden,
                relevant=relevant_of(golden, store),
                groups=groups,
                retrieved=ranked_of(agent),
                context=[passage.identifier for passage in answer.passages],
                text=answer.text,
                cited=[citation.id for citation in answer.citations],
                valid=sum(1 for citation in answer.citations if citation.valid),
                abstained=answer.abstained,
                latency_ms=answer.latency_ms,
                tokens=answer.tokens,
                cost=answer.cost,
                priced=answer.priced,
                route=answer.route,
                faithful=said.score,
                unfaithful=said.unfaithful,
                judge_cost=said.cost,
                judge_tokens=said.tokens,
                judge_failed=said.failed,
            )
        )
    return items


def _judged(golden: evaluate.Golden, answer: Any, judge: Any) -> faithful.Result:
    """What the judge said of the answer, when there was a judge.

    A judge that does not answer is a number that is unknown: the run goes
    on, and the reason is kept with the question.
    """
    if judge is None:
        return faithful.Result()
    pieces = [(passage.identifier, passage.text) for passage in answer.passages]
    try:
        said = faithful.judge(golden.question, answer.text, pieces, judge)
    except Exception as error:  # noqa: BLE001 - a judge that fails is an unknown number
        return faithful.Result(failed=f"the judge did not answer: {error}")
    return said


def ranked_of(agent: Any) -> list[str]:
    """The names the search ranked, in rank.

    The wide list of the search is not the context: the context is the part
    of it that fit in the room. The retrieval is measured on the wide one."""
    retriever = getattr(agent, "retriever", None)
    candidates = getattr(retriever, "candidates", None) or []
    return [str(passage.identifier) for passage in candidates]
