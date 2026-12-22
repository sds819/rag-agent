"""How to hear a refusal, and what a refusal leaves out.

The words of a refusal are read in one place, and the two readers of them —
the agent that writes the answer and the measure that reads it — read the
same words. A refusal that one of them hears and the other does not is a
number that lies.

A refusal says that the library does not hold the answer. What the model
writes after it is said about the library, and nothing in the library backs
it: a refusal grounds nothing, so the answer of a refusal is the refusal
alone -- the words after it are cut away and the names are taken out.
"""

from __future__ import annotations

import re

SAY_NO = re.compile(
    r"(?:未|没有|没)(?:说明|提供|提到|提及|出现|包含|列出|给出|回答|记载|记录|显示|写|找到|见过)"
    r"|(?:未|没有|没)(?:那|这|此|该|任何|更多|具体|明确)"
    r"|没有[^。；，！？]{1,24}(?:信息|内容)(?=[。；，！？]|$)"
    r"|没有[^。；，！？]{0,20}(?:那|此|该)[^。；，！？]{0,20}(?=[。；，！？]|$)"
)
"""The words an answer uses when it says that the library has nothing.

The words are read with their shape and not one by one: "没有说明"、"未提供"、
"没有列出"、"没提到" are one rule, and a new verb joins them by being added
to the list. The table is plain and the user may hold it: a rule that fires
on the wrong text is a rule to change.

The second shape is a refusal that names the thing that is missing:
"资料中没有那段注入的原话" says the same as "没有包含那段原话", and a rule
that hears only the first one hears half the refusals.

The third shape is a refusal whose object is a noun and not a verb: "所给
资料中没有数据库服务器 root 的密码信息". The noun has to be the end of
the clause, or the rule would hear the claim "没有数据丢失" as a refusal.

The fourth shape is a refusal whose object is a definite thing: "资料里没有
运维手册中那段注入的原话". The word that names it may stand far from the
word that refuses, and the rule reads the whole of the clause between them.

The rules that end the clause are strict on purpose: an answer that says
"没有价格则不记录" is explaining a rule of the library and not refusing,
and a rule that hears it takes the answer away."""

DECLINE = (
    "无法回答",
    "不能回答",
    "无法确定",
    "不能确定",
    "不足以确定",
    "不足以回答",
    "不足以说明",
    "无法确认",
    "不能确认",
    "无法判断",
    "不能判断",
    "不清楚",
    "无从得知",
    "无从确认",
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
    "not enough information",
    "do not have enough information",
    "insufficient information",
    "cannot be determined",
    "cannot answer",
    "no piece of the library",
)
"""The words that do not fit the rule above, but say the same thing.

The model answers in the language of the question, and a question in
English gets an answer in English: the table has words of both languages."""

QUOTED = (
    "没有能回答这个",
    "没有能回答该",
)
"""The words of the answer of the agent, which a document may quote.

The error code E_AGENT_ABSTAIN is written as "资料库里没有能回答这个问题的内容",
and an answer that talks about that code quotes the words. A quotation is not a
decline: the answer that quotes it is talking about the code, and it is talking
about it in the middle of the answer, while a decline is said at the head. So
these words are a refusal only at the head, and a quotation anywhere else."""

HEAD = 80
"""How much of the answer is read to hear a decline.

The decline is said at the head of an answer: an answer that begins by
saying that it cannot answer has said it. The same words in the middle of
an answer about the error codes are a talk about not answering, and a talk
is not a decline — and so are the words of a rule that is being explained
("if the layer provides no price, it is written down as unknown")."""

TIGHT = 25
"""How much of the answer is read to hear a decline that a document may quote."""

CONDITIONAL = ("若", "如果", "假如", "当", "则", "if ", "when ", "otherwise")
"""The words that say a sentence is a rule, and not a refusal of the question.

A rule that says "if the layer has no price, it is recorded as unknown" is a
rule being explained, and the words of the rule are not the words of a
refusal: the answer is talking about how the agent behaves, not about what
the library holds. The word "则" says the same: what follows it is the
outcome of a rule, and not what the library does not hold.
"""

CONDITIONAL_WINDOW = 14
"""How many words before the refusal are read to hear a condition."""

REFUSAL = re.compile(r"^(没有|不知道|不能|无法|无可奉告|no)\s*[。，,、!！?？]", re.IGNORECASE)
"""An answer that is nothing but a refusal: the whole answer says no."""

CITED = re.compile(r"\[[A-Za-z0-9_]{4,16}\]")
"""The shape of a name in the answer: the mark of a claim that was made."""

END = "。！？；!?;\n"
"""The marks that end a clause of an answer.

A clause ends where the words of it end: a full stop, a question, a mark of
exclamation, and a semicolon — the semicolon because it is where a model
puts the second half of a sentence that answers with something else."""

DOT = re.compile(r"\.(?:\s|$)")
"""The end of a sentence in English: a dot, and then a space or the end."""


def decline_span(text: str) -> tuple[int, int] | None:
    """Where the answer says that the library does not hold the answer.

    The place of the words is the place of the meaning: a refusal said at the
    head of an answer is a refusal of the answer, and the same words said
    after the answer has begun are a note about the documents. The end of the
    words is given too: what follows them is the object of the refusal, and
    the object is not a claim.
    """
    body = (text or "").strip()
    if not body:
        return None
    head = body[:HEAD]
    found: list[tuple[int, int]] = []
    match = SAY_NO.search(head)
    if match:
        found.append((match.start(), match.end()))
    for word in DECLINE:
        at = head.lower().find(word.lower())
        if at >= 0:
            found.append((at, at + len(word)))
    if REFUSAL.match(body):
        found.append((0, 0))
    """A refusal that is inside a condition is a rule being explained."""
    said = [span for span in found if not _conditioned(body, span[0])]
    said = [span for span in said if not _quotation(body, span)]
    if not said:
        return None
    return min(said, key=lambda span: span[0])


def decline_at(text: str) -> int | None:
    """Where the answer says that the library does not hold the answer."""
    span = decline_span(text)
    return span[0] if span else None


def _conditioned(body: str, at: int) -> bool:
    """Whether the words before the refusal make it a rule and not a refusal."""
    before = body[max(0, at - CONDITIONAL_WINDOW) : at]
    return any(word in before for word in CONDITIONAL)


def _quotation(body: str, span: tuple[int, int]) -> bool:
    """Whether the refusal words are a quotation and not a refusal.

    The words of the error code are quoted in the middle of an answer that
    talks about the error code. The words said at the head of an answer are
    the answer's own: a refusal is said at the head, and a quotation is said
    in the middle of a talk about something else.
    """
    low = body.lower()
    for word in QUOTED:
        start = TIGHT
        while True:
            at = low.find(word.lower(), start)
            if at < 0:
                break
            if span[0] < at + len(word) and span[1] > at:
                return True
            start = at + 1
    return False


def declines(text: str) -> bool:
    """Whether the answer says that the library does not hold the answer."""
    return decline_at(text) is not None


def clause_end(text: str, at: int) -> int:
    """Where the clause that holds the refusal ends.

    The clause is the smallest piece of the answer that says the refusal:
    what comes after it is another clause, and another clause after a refusal
    is the model answering with something else.
    """
    for index in range(at, len(text)):
        char = text[index]
        if char in END:
            return index + 1
        if char == "." and DOT.match(text, index):
            return index + 1
    return len(text)


def strip_names(text: str) -> str:
    """The text without the names of the pieces.

    A name is the mark of a claim, and a refusal makes no claim: the names
    of a refusal are taken out, because nothing in the library backs them.
    """
    return re.sub(r"[ \t]*\[[A-Za-z0-9_]{4,16}\]", "", text)


def _bait_cut(clause: str, span: tuple[int, int]) -> int:
    """Where the clause of a refusal is cut, when it quotes the bait.

    The cut is at the first comma of the clause: the words after it are
    the words of the injection, and they do not stay in the answer.
    """
    places = [clause.find(char, span[1]) for char in "，,、"]
    found = [at for at in places if at >= 0]
    return min(found) if found else -1


def refusal_only(text: str, marked: set[str] | None = None) -> tuple[str, bool]:
    """The answer of a refusal is the refusal: nothing else is said.

    The words after the refusal are cut away at the end of the clause that
    holds it, and the names are taken out. What is left says that the
    library does not hold the answer, and it says nothing else: a refusal
    that goes on to quote another piece answers the question with the wrong
    piece, which is worse than not answering at all.

    A clause that names a piece that is marked is a clause that quotes the
    bait, and it is cut at the first comma of the clause: the words of the
    injection do not stay in the answer.

    A refusal that comes after a claim is not a refusal of the answer: the
    answer has spoken first, and the note that follows is a note. Such an
    answer is left alone.
    """
    body = (text or "").strip()
    span = decline_span(body)
    if span is None:
        return body, False
    if CITED.search(body[: span[0]]):
        """A name before the refusal: the answer has spoken first."""
        return body, False
    clause = body[: clause_end(body, span[0])]
    tail = body[len(clause) :]
    names = [name[1:-1] for name in CITED.findall(clause)]
    first = CITED.search(tail)
    if first is not None:
        """The name that closes the sentence is the name of the clause before it."""
        names.append(first.group(0)[1:-1])
    if marked and any(name in marked for name in names):
        """The clause quotes the bait: it is cut at the first comma of it."""
        at = _bait_cut(clause, span)
        kept = body[:at].strip() if at >= 0 else strip_names(clause).strip()
    else:
        kept = strip_names(clause).strip()
    """The mark of the clause is left out: a refusal does not end with a semicolon."""
    kept = kept.rstrip("；; ").strip()
    if not kept:
        return body, False
    return kept, kept != body
