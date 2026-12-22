"""The router: which road a question takes.

Most questions are simple: one search, one answer. A few are not — they
compare two documents, or they ask for something that lies in two places. The
router tells the two apart *before* any money is spent, because the loop of
the agent costs three to ten times a single pass.

The judgement is cheap: the rules first, and a small model only when the
rules cannot tell. The rules are a plain table and the user may hold it, the
way the rules of the third wall are held.

Three roads:

- `single`: one search, one answer. The default.
- `loop`: plan, take a tool, judge the evidence, take again if it is not
  enough, write, check.
- `abstain`: there is nothing to say, and saying so costs no generation at all.

The route is written down in the answer, so that the cost of the questions
may be read afterwards: which questions were worth a loop.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

SINGLE = "single"
"""One search, one answer."""

LOOP = "loop"
"""Plan, take a tool, take again if the evidence is not enough, write, check."""

ABSTAIN = "abstain"
"""Nothing to say. No generation is spent on it."""

ROUTES = (SINGLE, LOOP, ABSTAIN)
"""The roads the agent walks."""

HOPS = 3
"""How many times the loop may take a tool."""

LONG = 60
"""The length of a question past which it is not a single hop any more."""

RULES: dict[str, re.Pattern[str]] = {
    "comparison": re.compile(
        r"(?:两者|分别|区别|差异|比较|对比|\bcompare\b|\bcomparison\b|\bdifferences?\b|\bversus\b|\bboth\b)",
        re.IGNORECASE,
    ),
    "sequence": re.compile(
        r"(?:然后|接着|随后|之后|\band then\b|\bafter that\b|\bfollowed by\b)",
        re.IGNORECASE,
    ),
}
"""The words that say a question wants more than one hop.

The table is plain and the user may hold it: a rule that fires on the wrong
question is a rule to change, not a reason to send every question into the
loop.
"""


@dataclass(frozen=True)
class Route:
    """The road a question takes, and why it takes it."""

    name: str
    """The road: `single`, `loop` or `abstain`."""
    reason: str
    """The rule that sent the question this way."""
    hops: int = 1
    """How many times the loop may take a tool."""

    def __str__(self) -> str:
        """The road and its reason, as one word."""
        return f"{self.name}:{self.reason}"


def classify(
    question: str,
    long: int = LONG,
    rules: Mapping[str, re.Pattern[str]] | None = None,
) -> Route:
    """The road of the question.

    The rules are read first, because they cost nothing: a question that
    compares two things wants two searches, and a question that is long wants
    room to think. A question that says nothing at all wants no answer.
    """
    text = (question or "").strip()
    if not text:
        return Route(ABSTAIN, "empty", hops=0)
    table = RULES if rules is None else rules
    for name, pattern in table.items():
        if pattern.search(text):
            return Route(LOOP, name, hops=HOPS)
    if len(text) > long:
        return Route(LOOP, "long", hops=HOPS)
    return Route(SINGLE, "simple")
