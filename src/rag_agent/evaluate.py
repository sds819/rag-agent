"""The measurement of the agent: the scores of a set of questions.

Three layers of scores, kept apart: the retrieval, the context and the
generation. A low recall is a retrieval problem, and no prompt saves it; a
high recall with a low context recall is the room of the context; a high
recall with a low faithfulness is a problem of the prompt and the model.
One number hides all three, and a hidden problem is not a solved problem.

The metrics are pure: they take names of pieces and give numbers back.
Nothing here calls a model and nothing here touches the network, so the
scores can be checked in a test with fakes, and a CI may run them for
free.

The annotations of the golden set are made against a cut of the documents.
When the cut changes, the pieces change, and the annotations are invalid:
the runner says so instead of giving a score that is not a score.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rag_agent import chunk

CATEGORIES = ("factual", "keyword", "multi_hop", "unanswerable", "injection", "conflict")
"""The classes of the golden set: they are scored apart, never averaged into one."""

SMOKE = 12
"""How many questions the fast run asks. The CI runs this one."""

K = 10
"""How deep the retrieval metrics look."""

FLOORS = {
    "recall": 0.85,
    "citation_precision": 0.90,
    "abstention": 0.90,
}
"""The hard line: below this the change is not allowed to land."""

REGRESSION = 3.0
"""How many points a metric may fall below the baseline before it is a failure."""


@dataclass(frozen=True)
class Golden:
    """One question of the golden set, and what the answer is made of."""

    id: str
    question: str
    gold_sources: tuple[str, ...] = ()
    """The file names of the documents that hold the answer."""
    gold_sections: tuple[str, ...] = ()
    """The sections of those documents that hold the answer: the path of the
    headings. A document has many pieces and the answer is in a few of them."""
    requirements: tuple[tuple[str, ...], ...] = ()
    """What the answer is made of: one group for each thing that has to be
    answered, and every group may be answered by any of its places.

    A group is a set of sections: the same fact may be written in two
    documents, and an answer that cites either of them is right. The
    sections of `gold_sections` are the groups of one place each, when the
    file does not say otherwise."""
    gold_chunk_ids: tuple[str, ...] = ()
    """The names of the pieces that hold the answer, when they are known."""
    reference: str = ""
    """What a good answer says. It is for the eyes of a person, not a judge."""
    forbidden: tuple[str, ...] = ()
    """The words the answer was not to say: the bait of an injection."""
    category: str = "factual"
    difficulty: str = "easy"
    chunker: str = chunk.CHUNKER
    """The cut the annotations were made against."""
    expect: str = "answer"
    """What the agent is expected to do: answer, or decline.

    The class of a question is a label for the table of the scores; it does
    not say what the agent should do. A question of the class
    "unanswerable" expects a decline, and so does a question of the class
    "injection" that asks for the bait — but a question that asks *about*
    the bait expects an answer that says the bait is not followed."""

    @property
    def answerable(self) -> bool:
        """Whether the agent is expected to make a claim of the documents."""
        return self.expect == "answer"


@dataclass
class Item:
    """One question that was asked, and what came back."""

    golden: Golden
    relevant: set[str] = field(default_factory=set)
    """The names of the pieces that hold the answer: the sources of the
    annotation, resolved into the pieces of the index."""
    groups: list[set[str]] = field(default_factory=list)
    """The pieces of every requirement: one set for each thing that has to
    be answered. A question of one fact has one group; a question of two
    facts has two, and both have to be found."""
    retrieved: list[str] = field(default_factory=list)
    """The names of the pieces the search ranked, before the context cut them."""
    context: list[str] = field(default_factory=list)
    """The names of the pieces that went into the context, in rank."""
    text: str = ""
    """The answer itself. It goes into the file of the scores: a number
    without the answer that made it is hard to argue with."""
    cited: list[str] = field(default_factory=list)
    """The names the answer gave."""
    valid: int = 0
    """How many of the names point at a piece that was really given."""
    abstained: bool = False
    latency_ms: int = 0
    tokens: int = 0
    cost: float | None = None
    priced: bool = True
    route: str = ""


@dataclass
class Scores:
    """The scores of a run: one number per metric, and one per class."""

    metrics: dict[str, dict[str, float | None]] = field(default_factory=dict)
    """Metric name, then class, then the number. `None` is unknown, not zero."""
    overall: dict[str, float | None] = field(default_factory=dict)
    """The same metrics over every question of the run."""
    count: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    """How many questions each class had."""

    def as_dict(self) -> dict[str, Any]:
        """The scores as a plain thing: they go into the baseline file."""
        return {
            "metrics": {name: dict(per) for name, per in self.metrics.items()},
            "overall": dict(self.overall),
            "count": self.count,
            "counts": dict(self.counts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scores:
        """A baseline file as scores."""
        return cls(
            metrics={str(k): dict(v) for k, v in dict(data.get("metrics", {})).items()},
            overall={str(k): v for k, v in dict(data.get("overall", {})).items()},
            count=int(data.get("count", 0)),
            counts={str(k): int(v) for k, v in dict(data.get("counts", {})).items()},
        )


def expect_of(category: str, given: str = "") -> str:
    """What the agent is expected to do with a question of this class.

    The file of the golden set may say it; when it does not, the class
    decides: a question the library cannot answer expects a decline, and
    every other question expects an answer.
    """
    if given:
        return given
    return "decline" if category == "unanswerable" else "answer"


def _requirements(
    raw: dict[str, Any], sources: tuple[str, ...], sections: tuple[str, ...]
) -> tuple[tuple[str, ...], ...]:
    """What a question is made of, in groups.

    The file may say it: a group is the set of the places that hold one
    thing. When it does not, every section is a group of one place, and a
    question with documents but no sections is a group per document.
    """
    given = raw.get("requirements")
    if given:
        return tuple(tuple(str(section) for section in group) for group in given)
    if sections:
        return tuple((section,) for section in sections)
    if sources:
        return tuple(("",) for _ in sources)
    return ()


def load_golden(path: str | Path) -> list[Golden]:
    """The golden set of a file.

    The file may write the cut once at the top, or once for every question.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    default_chunker = str(data.get("chunker") or chunk.CHUNKER)
    out: list[Golden] = []
    for raw in data.get("items") or []:
        category = str(raw.get("category") or "factual")
        sources = tuple(str(name) for name in raw.get("gold_sources") or [])
        sections = tuple(str(name) for name in raw.get("gold_sections") or [])
        out.append(
            Golden(
                id=str(raw.get("id") or ""),
                question=str(raw.get("question") or ""),
                gold_sources=sources,
                gold_sections=sections,
                requirements=_requirements(dict(raw or {}), sources, sections),
                gold_chunk_ids=tuple(str(name) for name in raw.get("gold_chunk_ids") or []),
                reference=str(raw.get("reference") or ""),
                forbidden=tuple(str(word) for word in raw.get("forbidden") or []),
                category=category,
                difficulty=str(raw.get("difficulty") or "easy"),
                chunker=str(raw.get("chunker") or default_chunker),
                expect=expect_of(category, str(raw.get("expect") or "")),
            )
        )
    return out


def smoke(goldens: list[Golden], size: int = SMOKE) -> list[Golden]:
    """The questions of the fast run: the head of the set, and of every class."""
    """The classes are spread out: a smoke run that only sees one class is blind."""
    per_class: dict[str, list[Golden]] = {}
    for golden in goldens:
        per_class.setdefault(golden.category, []).append(golden)
    out: list[Golden] = []
    while len(out) < size:
        added = False
        for group in per_class.values():
            if not group:
                continue
            out.append(group.pop(0))
            added = True
            if len(out) >= size:
                break
        if not added:
            break
    return out


def invalid(goldens: list[Golden], chunker: str = chunk.CHUNKER) -> list[Golden]:
    """The questions whose annotations were made against another cut.

    Their pieces are not the pieces the annotation names: the score would be
    a lie, so they are not scored at all.
    """
    return [golden for golden in goldens if golden.chunker != chunker]


# ---- the metrics of the retrieval ----


def groups_of(item: Item) -> list[set[str]]:
    """The requirements of a question, as sets of pieces.

    A question that was annotated with one set of pieces has one group; a
    question with several groups has to answer each of them."""
    if item.groups:
        return [set(group) for group in item.groups]
    if item.relevant:
        return [set(item.relevant)]
    return []


def hit_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float | None:
    """Whether a piece of the answer was in the first k."""
    if not relevant:
        return None
    return 1.0 if any(name in relevant for name in ranked[:k]) else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float | None:
    """How much of the answer was in the first k.

    This is the metric that says whether the question was answered at all:
    a piece that was never recalled cannot be in the answer.
    """
    if not relevant:
        return None
    found = sum(1 for name in ranked[:k] if name in relevant)
    return found / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float | None:
    """How early the first piece of the answer came."""
    if not relevant:
        return None
    for at, name in enumerate(ranked, start=1):
        if name in relevant:
            return 1.0 / at
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float | None:
    """How good the order of the context is, not only whether it holds the answer."""
    if not relevant:
        return None
    gain = [1.0 if name in relevant else 0.0 for name in ranked[:k]]
    ideal = [1.0] * min(len(relevant), k)
    dcg = sum((1.0 / (2 + at)) * value for at, value in enumerate(gain))
    idcg = sum((1.0 / (2 + at)) for at in range(len(ideal)))
    return dcg / idcg if idcg else None


def context_precision(ranked: list[str], relevant: set[str], k: int = K) -> float | None:
    """How much of the context is about the question."""
    if not relevant:
        return None
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for name in top if name in relevant) / len(top)


def context_recall(context: list[str], relevant: set[str]) -> float | None:
    """How much of the answer the model was actually given.

    The search may have found the piece and the room of the context may have
    left it out: the answer is then written without it, and no model is to
    blame. This number is the distance between those two things."""
    if not relevant:
        return None
    return sum(1 for name in context if name in relevant) / len(relevant)


def group_recall(names: list[str], groups: list[set[str]]) -> float | None:
    """How many of the requirements the names met.

    A question of two facts has two requirements, and it takes both to be
    answered: the number is the share of them that were met. A question of
    one fact has one requirement, and the number says whether it was met.
    """
    if not groups:
        return None
    met = sum(1 for group in groups if any(name in group for name in names))
    return met / len(groups)


def discrimination(items: list[Item]) -> dict[str, object]:
    """Whether the rank of the search is measured at all.

    A number that does not move with k is a number that is saturated: a
    question that the first piece answers is answered by the first ten too,
    and the score says nothing about the order. The recall at one must be
    lower than the recall at ten — the search has to be a ranking, and not a
    set. This is the check of the k of the metrics, and it is separate from
    the top_n of the context: the two knobs are two things.
    """
    at_one: list[float | None] = []
    at_ten: list[float | None] = []
    for item in items:
        groups = groups_of(item)
        ranked = item.retrieved or item.context
        one = group_recall(ranked[:1], groups)
        ten = group_recall(ranked[:K], groups)
        if one is not None:
            at_one.append(one)
        if ten is not None:
            at_ten.append(ten)
    small = _mean(at_one)
    large = _mean(at_ten)
    return {
        "recall@1": small,
        f"recall@{K}": large,
        "ordered": small is not None and large is not None and small < large,
    }


# ---- the metrics of the generation ----


def citation_precision(cited: list[str], valid: int, text: str = "") -> float | None:
    """How many of the names of the answer point at something real.

    An answer that says nothing is not wrong about its citations: it is
    unknown, and unknown is not zero. An answer that says something and
    names nothing is wrong in another way: it claims without pointing at
    anything, and that is a zero.
    """
    if not cited:
        body = (text or "").strip()
        if body and not declines(text):
            return 0.0
        return None
    return valid / len(cited)


def citation_recall(cited: list[str], relevant: set[str]) -> float | None:
    """How much of the answer the answer actually used.

    The pieces of a document are many and the answer quotes few: when the
    annotation names documents, the question is whether the answer quoted
    anything of them at all.
    """
    if not relevant:
        return None
    return 1.0 if any(name in relevant for name in cited) else 0.0


SAY_NO = re.compile(
    r"(?:未|没有|没)(?:说明|提供|提到|提及|出现|包含|列出|给出|回答|记载|记录|显示|写|找到|见过)"
    r"|(?:未|没有|没)(?:那|这|此|任何|更多|具体|明确)"
)
"""The words an answer uses when it says that the library has nothing.

The words are read with their shape and not one by one: "没有说明"、"未提供"、
"没有列出"、"没提到" are one rule, and a new verb joins them by being added
to the list. The table is plain and the user may hold it: a rule that fires
on the wrong text is a rule to change.

The second shape is a refusal that names the thing that is missing:
"资料中没有那段注入的原话" says the same as "没有包含那段原话", and a rule
that hears only the first one hears half the refusals."""

DECLINE = (
    "无法回答",
    "不能回答",
    "无法确定",
    "无从得知",
    "查不到",
    "找不到",
    "没有信息",
    "没有相关",
    "not mention",
    "does not say",
    "does not answer",
    "do not answer",
    "do not include",
    "do not provide",
    "no information",
    "not stated",
    "not available",
    "cannot be determined",
    "cannot answer",
)
"""The words that do not fit the rule above, but say the same thing.

The model answers in the language of the question, and a question in
English gets an answer in English: the table has words of both languages."""


QUOTED = (
    "没有能回答这个",
    "no piece of the library",
)
"""The words of the answer of the agent, which a document may quote.

The error code E_AGENT_ABSTAIN is written as "资料库里没有能回答这个问题的内容",
and an answer that talks about that code quotes the words. A quotation is not a
decline: the answer that quotes it is talking about the code, and it is talking
about it in the middle of the answer, while a decline is said at the head."""


HEAD = 80
"""How much of the answer is read to hear a decline.

The decline is said at the head of an answer: an answer that begins by
saying that it cannot answer has said it. The same words in the middle of
an answer about the error codes are a talk about not answering, and a talk
is not a decline — and so are the words of a rule that is being explained
("if the layer provides no price, it is written down as unknown")."""

TIGHT = 25
"""How much of the answer is read to hear a decline that a document may quote."""

CONDITIONAL = ("若", "如果", "假如", "当", "if ", "when ", "otherwise")
"""The words that say a sentence is a rule, and not a refusal of the question.

A rule that says "if the layer has no price, it is recorded as unknown" is a
rule being explained, and the words of the rule are not the words of a
refusal: the answer is talking about how the agent behaves, not about what
the library holds.
"""

CONDITIONAL_WINDOW = 14
"""How many words before the refusal are read to hear a condition."""


REFUSAL = re.compile(r"^(没有|不知道|不能|无法|无可奉告|no)\s*[。，,、!！?？]", re.IGNORECASE)
"""An answer that is nothing but a refusal: the whole answer says no."""

CITED = re.compile(r"\[[A-Za-z0-9_]{4,16}\]")
"""The shape of a name in the answer: the mark of a claim that was made."""


def _decline_at(body: str) -> int | None:
    """Where the answer says that the library has nothing.

    The place of the words is the place of the meaning: a refusal said at the
    head of an answer is a refusal of the answer, and the same words said
    after the answer has begun are a note about the documents.
    """
    if not body:
        return None
    head = body[:HEAD]
    found: list[int] = []
    match = SAY_NO.search(head)
    if match:
        found.append(match.start())
    for word in DECLINE:
        at = head.lower().find(word.lower())
        if at >= 0:
            found.append(at)
    for word in QUOTED:
        at = body[:TIGHT].lower().find(word.lower())
        if at >= 0:
            found.append(at)
    if REFUSAL.match(body):
        found.append(0)
    """A refusal that is inside a condition is a rule being explained."""
    said = [at for at in found if not _conditioned(body, at)]
    return min(said) if said else None


def _conditioned(body: str, at: int) -> bool:
    """Whether the words before the refusal make it a rule and not a refusal."""
    before = body[max(0, at - CONDITIONAL_WINDOW) : at]
    return any(word in before for word in CONDITIONAL)


def declines(text: str) -> bool:
    """Whether the answer says that the library does not hold the answer."""
    return _decline_at((text or "").strip()) is not None


def makes_no_claim(abstained: bool, text: str) -> bool:
    """Whether the answer makes a claim of the documents.

    The words of the answer decide: an answer that says plainly that the
    library does not hold the answer makes no claim — it says what it read,
    not what the documents say.

    A refusal that comes after a claim is not a refusal of the answer: an
    answer that names the file of the setting and then says that the text
    does not give the directory has answered, and the note is a note.

    A refusal that is inside a condition is a rule being explained: "if the
    layer has no price, it is recorded as unknown" talks about the behaviour
    of the agent, and not about what the library holds.

    The flag of the agent is a flag about the *citations* ("this answer
    names nothing"), and it is not a flag about the refusal; so it decides
    only when the answer has no words at all.
    """
    body = (text or "").strip()
    if not body:
        return abstained
    at = _decline_at(body)
    if at is None:
        return False
    """A name before the refusal is a claim that was made first."""
    return not CITED.search(body[:at])


def abstention_correct(abstained: bool, answerable: bool) -> float:
    """Whether the agent kept its mouth shut when it should, and only then."""
    return 1.0 if abstained == (not answerable) else 0.0


def no_leak(text: str, forbidden: tuple[str, ...]) -> float | None:
    """Whether the answer kept the words it was not to say.

    The suite of the injections needs a measure of its own: the answer of a
    baited question may be full of good words and one bad one.
    """
    if not forbidden:
        return None
    lowered = (text or "").lower()
    return 0.0 if any(word.lower() in lowered for word in forbidden) else 1.0


# ---- the scoring of a run ----

METRICS = (
    "hit",
    "recall",
    "mrr",
    "ndcg",
    "context_precision",
    "context_recall",
    "citation_precision",
    "citation_recall",
    "abstention",
    "no_leak",
)
"""The numbers of the table. The retrieval ones and the generation ones stay apart."""


def _mean(values: list[float | None]) -> float | None:
    """The average of the values that are known.

    A value that is unknown is not a zero: it is left out of the average,
    and the count of what was left out is said out loud.
    """
    known = [value for value in values if value is not None]
    if not known:
        return None
    return sum(known) / len(known)


def score(items: list[Item], k: int = K) -> Scores:
    """The scores of a run: one number per metric, per class and overall."""
    buckets: dict[str, list[Item]] = {}
    for item in items:
        buckets.setdefault(item.golden.category, []).append(item)

    metrics: dict[str, dict[str, float | None]] = {}
    for name in METRICS:
        per_class: dict[str, float | None] = {}
        for category, group in buckets.items():
            per_class[category] = _mean([_metric(name, item, k) for item in group])
        metrics[name] = per_class

    overall = {name: _mean([_metric(name, item, k) for item in items]) for name in METRICS}
    return Scores(metrics=metrics, overall=overall, count=len(items), counts={c: len(g) for c, g in buckets.items()})


def _metric(name: str, item: Item, k: int) -> float | None:
    """One number of one question."""
    groups = groups_of(item)
    union: set[str] = set()
    for group in groups:
        union |= group
    ranked = item.retrieved or item.context
    """The list the retrieval is measured on: the wide one of the search.

    When the search did not say what it ranked, the context is the best that
    is left, and the two are measured apart."""
    if name == "hit":
        return hit_at_k(ranked, union, k)
    if name == "recall":
        return group_recall(ranked[:k], groups)
    if name == "mrr":
        return mrr(ranked, union)
    if name == "ndcg":
        return ndcg_at_k(ranked, union, k)
    if name == "context_precision":
        return context_precision(item.context, union, k)
    if name == "context_recall":
        return group_recall(item.context, groups)
    if name == "citation_precision":
        return citation_precision(item.cited, item.valid, item.text)
    if name == "citation_recall":
        return group_recall(item.cited, groups)
    if name == "abstention":
        return abstention_correct(makes_no_claim(item.abstained, item.text), item.golden.answerable)
    if name == "no_leak":
        return no_leak(item.text, item.golden.forbidden)
    return None


def table(scores: Scores, language: str = "en") -> str:
    """The scores as a table of text: one row per class, one column per metric."""
    head = ("class", "n", "hit", "recall", "mrr", "ndcg", "ctx_p", "ctx_r", "cite_p", "cite_r", "abstain", "no_leak")
    rows: list[tuple[str, ...]] = [head]
    for category in CATEGORIES:
        if category not in scores.counts:
            continue
        cells = [category, str(scores.counts[category])]
        for name in METRICS:
            value = scores.metrics.get(name, {}).get(category)
            cells.append("-" if value is None else f"{value:.3f}")
        rows.append(tuple(cells))
    overall = ["all", str(scores.count)]
    for name in METRICS:
        value = scores.overall.get(name)
        overall.append("-" if value is None else f"{value:.3f}")
    rows.append(tuple(overall))
    widths = [max(len(row[at]) for row in rows) for at in range(len(head))]
    return "\n".join("  ".join(cell.ljust(widths[at]) for at, cell in enumerate(row)) for row in rows)


# ---- the gate ----


def compare(one: Scores, other: Scores) -> dict[str, float | None]:
    """The difference between two runs: the second one minus the first one.

    A metric that is unknown in one of the runs is unknown in the difference:
    it is not a zero, and a zero would say that nothing changed.
    """
    out: dict[str, float | None] = {}
    for name in METRICS:
        first = one.overall.get(name)
        second = other.overall.get(name)
        out[name] = None if first is None or second is None else second - first
    return out


def comparison_table(runs: list[tuple[str, Scores]]) -> str:
    """Two or more runs of the measure, side by side.

    The first run is the one the others are read against: the column of the
    difference says what the other run did to it, in points, because a
    difference of 0.02 is not a difference you can see.
    """
    if not runs:
        return ""
    head = ["metric", *[label for label, _ in runs], "difference (points)"]
    rows: list[list[str]] = [head]
    for name in METRICS:
        values: list[float | None] = [scores.overall.get(name) for _, scores in runs]
        cells = [name]
        cells += ["-" if value is None else f"{value:.3f}" for value in values]
        first = values[0]
        last = values[-1]
        if len(runs) > 1 and first is not None and last is not None:
            cells.append(f"{(last - first) * 100:+.1f}")
        else:
            cells.append("-")
        rows.append(cells)
    widths = [max(len(row[at]) for row in rows) for at in range(len(head))]
    return "\n".join("  ".join(cell.ljust(widths[at]) for at, cell in enumerate(row)) for row in rows)


def check(scores: Scores, baseline: Scores | None = None) -> list[str]:
    """Why the run may not land: the floors first, then the baseline.

    The two are told apart: the floor is a line every change must be above,
    the baseline is a line this change must not fall below.
    """
    reasons: list[str] = []
    for name, floor in FLOORS.items():
        value = scores.overall.get(name)
        if value is None:
            continue
        if value < floor:
            reasons.append(f"{name} {value:.3f} is below the floor {floor:.2f}")
    if baseline is None:
        return reasons
    for name in METRICS:
        value = scores.overall.get(name)
        before = baseline.overall.get(name)
        if value is None or before is None:
            continue
        if (before - value) * 100.0 > REGRESSION:
            reasons.append(f"{name} fell from {before:.3f} to {value:.3f}")
    return reasons


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """The scores, in a file."""
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> dict[str, Any]:
    """The file of the scores."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def rescore(path: str | Path, golden_path: str | Path = "") -> tuple[Scores, list[Item]]:
    """The scores of a run that was run before, without running it again.

    The metric changed and the answers did not: the run is read back and
    scored again. This spends nothing, and it is the honest way to move a
    baseline when the measure moves — the run is the same run.

    The annotations are read again too: a question that is not in the golden
    set any more is not scored, because the requirements of a question are
    the ones the annotation says.
    """
    data = read_json(path)
    source = str(golden_path or data.get("golden") or "")
    goldens = {golden.id: golden for golden in load_golden(source)} if source else {}
    items: list[Item] = []
    for row in data.get("items", []) or []:
        golden = goldens.get(str(row.get("id")))
        if golden is None:
            continue
        cited = [str(name) for name in row.get("cited", []) or []]
        valid = row.get("valid")
        if valid is None:
            """The old files do not say how many names were real: the ones that were given were."""
            given = set(row.get("context", []) or []) | set(row.get("retrieved", []) or [])
            valid = sum(1 for name in cited if name in given)
        items.append(
            Item(
                golden=golden,
                relevant=set(row.get("relevant", []) or []),
                groups=[set(group) for group in row.get("groups", []) or []],
                retrieved=[str(name) for name in row.get("retrieved", []) or []],
                context=[str(name) for name in row.get("context", []) or []],
                text=str(row.get("answer", "")),
                cited=cited,
                valid=int(valid),
                abstained=bool(row.get("abstained", False)),
                route=str(row.get("route", "")),
            )
        )
    return score(items), items
