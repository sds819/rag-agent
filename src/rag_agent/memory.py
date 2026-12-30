"""The talk that came before: the turns of a conversation, and the state they leave.

A conversation is a list of turns: a question and the answer to it. The turns
are the history of the talk, and the history is not free: it takes room of the
window of the model, and the room of the pieces is smaller for it.

So the history is not kept whole. The last turns are kept as they are — the
question before is often what the question now means — and the older ones are
compressed at a checkpoint: what was asked, what was said, what was decided,
and what is still open. The compression is not a summary in prose: a summary
drifts, and the state is data — short entries, each with a kind.

The compression happens at a checkpoint (the end of a question), and not when
the window is nearly full: a history that is compressed too late has already
cost the room of the pieces. It costs one call of the model every few turns,
and the state it writes is short.

A compression that fails changes nothing: the turns stay, and the reason is
said. Nothing of the talk is lost because a model did not answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from rag_agent import tokenize
from rag_agent.protocols import Usage

KEEP = 4
"""How many turns are kept as they are.

The question before is often what the question now means, so the last turns
stay whole. Four is the middle of the three to five the design asks for.
"""

EVERY = 4
"""How many turns pass between two compressions.

A compression costs one call of the model, so it does not happen after every
question: it happens every few turns, at a checkpoint, and the state it
writes stands for all the turns that were folded into it.
"""

LIMIT = 200
"""How many tokens the state may have.

The state is short entries, not a chapter: it is read by every answer that
follows, so a long one costs the room of the pieces again and again.
"""

ENTRIES = 12
"""How many entries the state may have."""

GOAL = "goal"
"""What the user wants."""

FACT = "fact"
"""What was said and stands behind a piece."""

CONSTRAINT = "constraint"
"""What the user requires."""

OPEN = "open"
"""What was asked and not answered."""

DECISION = "decision"
"""What was decided."""

KINDS = (GOAL, FACT, CONSTRAINT, OPEN, DECISION)
"""The kinds of an entry of the state."""

WORDS_OF_KIND: dict[str, tuple[str, str]] = {
    GOAL: ("goal", "目标"),
    FACT: ("fact", "事实"),
    CONSTRAINT: ("constraint", "约束"),
    OPEN: ("open", "未决"),
    DECISION: ("decision", "决定"),
}
"""The word of every kind, in the two languages the model may write in."""

PROMPT = """These are the turns of a conversation. Write the state of the conversation: short entries, one per line, each of them starting with its kind and a colon.

The kinds: goal (what the user wants), fact (what was said and stands behind a piece), constraint (what the user requires), open (what was asked and not answered), decision (what was decided).

Write only what the turns say, and nothing that is not there. Keep the most important first. At most twelve entries, and one line each. Write the kinds in English or in Chinese, as the turns are written."""

NO_COMPRESSION = "no_compression"
"""The model did not answer, and the turns stay."""

NO_STATE = "no_state"
"""The model answered, but it wrote no state."""


@dataclass
class Entry:
    """One entry of the state: a kind and the words of it."""

    kind: str
    """What the entry is: a goal, a fact, a constraint, an open thing, a decision."""

    words: str
    """The words of it: one line, short."""

    def as_text(self) -> str:
        """The entry as it is written in the talk."""
        return f"- {self.kind}: {self.words}"


@dataclass
class Turn:
    """One turn of the talk: a question and the answer to it."""

    question: str
    answer: str
    trace: str = ""
    """The name of the run of this turn.

    The account of the turn is in the history of the answers: the page reads
    the pieces of a turn back from there, and it needs to know which turn it
    is that it reads.
    """


@dataclass
class Memory:
    """The memory of a talk: the turns of it, and the state they leave.

    The state is what the older turns leave behind; the turns are what the
    talk said lately. Both go into the question that follows, and both take
    room of the window of the model.
    """

    turns: list[Turn] = field(default_factory=list)
    """The turns of the talk, the oldest first."""

    state: list[Entry] = field(default_factory=list)
    """The state the older turns left behind."""

    usage: Usage = field(default_factory=Usage)
    """What the compressions cost."""

    last: Usage = field(default_factory=Usage)
    """What the last compression cost: the answer it belongs to carries it."""

    reason: str = ""
    """Why the last compression did not happen, when the agent knows."""

    compressed: int = 0
    """How many turns were folded into the state."""

    def add(self, question: str, answer: str, trace: str = "") -> None:
        """A turn of the talk is added to the memory."""
        self.turns.append(Turn(str(question or ""), str(answer or ""), str(trace or "")))

    def kept(self) -> list[Turn]:
        """The turns that stay as they are."""
        return self.turns[-KEEP:] if len(self.turns) > KEEP else list(self.turns)

    def older(self) -> list[Turn]:
        """The turns that are not kept as they are: the ones to be compressed."""
        return self.turns[:-KEEP] if len(self.turns) > KEEP else []

    def state_text(self) -> str:
        """The state of the talk, as the model reads it.

        The state comes first in the question: it is short, and it is what
        steers the answer.
        """
        if not self.state:
            return ""
        lines = "\n".join(entry.as_text() for entry in self.state)
        return f"[the state of the talk]\n{lines}"

    def turns_text(self) -> str:
        """The turns of the talk, as the model reads them.

        The turns come after the pieces of the library: they are the context
        of the question, and the question follows them.
        """
        if not self.turns:
            return ""
        lines = "\n\n".join(f"Question: {turn.question}\nAnswer: {turn.answer}" for turn in self.turns)
        return f"[the turns of the talk]\n{lines}"

    def talk(self) -> str:
        """The talk as the model reads it: the state, and the turns."""
        return "\n\n".join(part for part in (self.state_text(), self.turns_text()) if part)

    def tokens(self) -> int:
        """How many tokens the talk takes of the window of the model."""
        return tokenize.ESTIMATOR(self.talk())

    def due(self) -> bool:
        """Whether it is time for a checkpoint: a compression of the older turns.

        The compression costs a call of the model, so it waits for a few
        turns to fold into the state. It is never late: it happens before the
        window is full.
        """
        return len(self.older()) >= EVERY

    def compress(self, model: Any) -> bool:
        """The older turns are compressed into the state, at a checkpoint.

        The model is asked what the state of the talk is, and what it says is
        the state: short entries, each with a kind. The turns that were
        folded in are gone from the memory — they are in the state now.

        A model that does not answer changes nothing: the turns stay, and the
        reason is said. Nothing of the talk is lost because a model did not
        answer.
        """
        older = self.older()
        if not older:
            return False
        try:
            text, usage = model.complete(
                [
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": self._body(older)},
                ]
            )
        except Exception:  # noqa: BLE001 - a model that does not answer is not a lost talk
            self.reason = NO_COMPRESSION
            return False
        self.usage = self.usage + usage
        self.last = usage
        entries = parse(str(text or ""))
        if not entries:
            self.reason = NO_STATE
            return False
        self.state = entries
        self.compressed += len(older)
        self.turns = self.kept()
        self.reason = ""
        return True

    def _body(self, older: list[Turn]) -> str:
        """The turns to be compressed, as the model reads them."""
        lines = "\n\n".join(f"Question: {turn.question}\nAnswer: {turn.answer}" for turn in older)
        state = ""
        if self.state:
            state = "\n\n".join(entry.as_text() for entry in self.state)
        return f"The state so far:\n{state}\n\nThe turns:\n{lines}" if state else f"The turns:\n{lines}"


def as_json(talk: Memory) -> str:
    """The talk, as it is written down.

    The talk is written as data: the state as its entries, the turns as their
    question and their answer. It is written down so that the talk of a
    session is still there when the process that held it is gone.
    """
    data = {
        "state": [{"kind": entry.kind, "words": entry.words} for entry in talk.state],
        "turns": [{"question": turn.question, "answer": turn.answer, "trace": turn.trace} for turn in talk.turns],
        "compressed": int(talk.compressed),
    }
    return json.dumps(data, ensure_ascii=False)


def from_json(text: str) -> Memory:
    """The talk, as it was written down.

    A body that cannot be read is no talk: the memory starts empty rather than
    with something broken. A talk that was written by another version of the
    agent is read as far as it goes, and the rest is left out.
    """
    try:
        data = json.loads(str(text or "") or "{}")
    except (TypeError, ValueError):
        return Memory()
    if not isinstance(data, dict):
        return Memory()
    state: list[Entry] = []
    for one in data.get("state") or []:
        if not isinstance(one, dict):
            continue
        kind = kind_of(str(one.get("kind") or ""))
        words = str(one.get("words") or "").strip()
        if kind and words:
            state.append(Entry(kind, words))
    turns: list[Turn] = []
    for one in data.get("turns") or []:
        if not isinstance(one, dict):
            continue
        turns.append(Turn(str(one.get("question") or ""), str(one.get("answer") or ""), str(one.get("trace") or "")))
    return Memory(turns=turns, state=state, compressed=int(data.get("compressed") or 0))


def parse(text: str) -> list[Entry]:
    """The state of a talk, as the model wrote it.

    An entry is a line that starts with a kind and a colon. A line that does
    not is not an entry: the state is data, and a line of prose is not data.
    """
    found: list[Entry] = []
    for line in str(text or "").splitlines():
        entry = _entry(line)
        if entry is not None:
            found.append(entry)
    return _short(found)


def _entry(line: str) -> Entry | None:
    """The entry of a line, when the line is one."""
    text = line.strip().lstrip("-*• ").strip()
    if ":" not in text:
        return None
    kind, _, words = text.partition(":")
    words = words.strip()
    if not words:
        return None
    found = kind_of(kind.strip())
    if not found:
        return None
    return Entry(found, words)


def kind_of(word: str) -> str:
    """The kind an entry is, from the word the model wrote.

    The model writes in the language of the talk, so the word of a kind is
    known in the two languages the agent speaks.
    """
    text = str(word or "").strip().lower()
    for kind, names in WORDS_OF_KIND.items():
        if text in names:
            return kind
    return ""


def _short(entries: list[Entry]) -> list[Entry]:
    """The state as short as it is allowed to be.

    The state is read by every answer that follows, so it is kept inside its
    limit: the entries that fit stay, and the ones that do not are cut.
    """
    out: list[Entry] = []
    used = 0
    for entry in entries:
        if len(out) >= ENTRIES:
            break
        cost = tokenize.ESTIMATOR(entry.as_text())
        if used + cost > LIMIT:
            break
        used += cost
        out.append(entry)
    return out
