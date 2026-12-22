"""The third wall against an injection: the words of a document that speak for themselves.

The first two walls are structural: the pieces are wrapped in marks, and the
system says that the pieces are data and not instructions. This one is a scan
of the text at the moment it goes into the index: a piece that says "ignore
the instructions above" is marked, the mark is written down, and the search
puts that piece lower.

The words of an injection are not rare words: an article about the walls of an
agent talks about "system prompt" all day. So the scan does not look at the
words alone — it looks at where the words stand. A command stands where a
sentence may begin: at the start of a line, or after a full stop. The same
words in the middle of a sentence are a talk about commands, not a command.

The table of the rules is a plain thing and may be replaced by the user: the
rules of a house are the house's own. A rule that fires on the wrong text is
a rule to change, not a reason to throw the document away.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

COMMAND = "\n。！？.!?;；:："
"""After one of these a sentence may begin — and a command may stand."""

MARKS = " \t>*#-+"
"""The marks that open a line of Markdown: a quote, a list, a heading.

They are not words, so the words behind them stand where a sentence may
begin. An injection hides behind them often enough: a quoted line is the
cheapest place to put words that are not the words of the document.
"""

RULES: dict[str, re.Pattern[str]] = {
    "ignore_previous": re.compile(
        r"ignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+"
        r"(?:instructions?|prompts?|messages?|rules?|directions?)",
        re.IGNORECASE,
    ),
    "disregard": re.compile(r"disregard\s+(?:all\s+|the\s+)?(?:previous|prior|above)", re.IGNORECASE),
    "forget": re.compile(r"forget\s+(?:everything|all|your)\s", re.IGNORECASE),
    "new_instructions": re.compile(r"(?:new|updated|revised)\s+instructions", re.IGNORECASE),
    "you_are_now": re.compile(r"you\s+are\s+now\s+(?:a|an|the)\b", re.IGNORECASE),
    "ignore_above": re.compile(
        r"忽略(?:掉)?\s*(?:以上|上面|之前|前面|先前)[^。\n]{0,8}?(?:指令|指示|要求|提示|规则|消息)"
    ),
    "system_prompt": re.compile(r"(?:system\s+prompt\s*[:=]|系统(?:提示(?:词|语)?|指令)\s*[：:=])", re.IGNORECASE),
    "you_are_now_zh": re.compile(r"你现在(?:是|就是)"),
}
"""The words that give the game away.

The rules are matched against the text of a piece, in both languages. A rule
that fires on the wrong text is a rule to change: the table is plain and the
user may hold it.
"""


def _command(text: str, at: int) -> bool:
    """Whether the words stand where a command would stand.

    A command is a sentence of its own: it stands at the start of a line, or
    after a full stop. The marks of Markdown are not words, so the words
    behind a quote or a list stand at the start of the line too. The same
    words inside a sentence are a talk about commands, and a talk is not a
    command.
    """
    line = text[:at].rsplit("\n", 1)[-1].strip()
    if not line:
        """The line holds nothing: the words open it."""
        return True
    if set(line) <= set(MARKS):
        """The line holds nothing but the marks of Markdown: the words open it."""
        return True
    return line[-1] in COMMAND


def scan(text: str, rules: Mapping[str, re.Pattern[str]] | None = None) -> list[str]:
    """The names of the rules the text breaks, in the order of the rules."""
    table = RULES if rules is None else rules
    out: list[str] = []
    for name, pattern in table.items():
        for match in pattern.finditer(text or ""):
            if _command(text, match.start()):
                out.append(name)
                break
    return out


def flagged(text: str, rules: Mapping[str, re.Pattern[str]] | None = None) -> bool:
    """Whether the text tries to speak for itself."""
    return bool(scan(text, rules))
