"""The agent: it looks for the pieces that answer the question, and it writes the answer.

The pieces are numbered, and the model is told to write the number of the piece
it took the answer from. The number is turned back into a place in a document,
so every claim of the answer can be followed to its source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_agent.retrieve import Passage, Retriever

SYSTEM = """You are the assistant of a library. You answer with the passages you are given.

Rules:
- Use only the passages. If the passages do not answer the question, say that they do not.
- Write the number of the passage in square brackets after every claim, like [1] or [2].
- Answer in the language of the question.
- Be short. A paragraph at most, unless the question asks for more."""


@dataclass
class Answer:
    """What the agent answered, and what it spent."""

    question: str
    text: str
    passages: list[Passage] = field(default_factory=list)
    cost: float = 0.0
    tokens: int = 0
    priced: bool = True
    """False when the model has no price: the money of the answer is unknown, not zero."""

    def sources(self) -> list[str]:
        """The places the answer came from."""
        return [passage.where() for passage in self.passages]


def prompt(question: str, passages: list[Passage]) -> str:
    """The message of the user: the passages, and the question."""
    if not passages:
        return (
            "The library has nothing that answers this question. Say that you have no passage "
            "about it, and ask for a document to be read.\n\n"
            f"Question: {question}\nAnswer:"
        )
    blocks = []
    for number, passage in enumerate(passages, start=1):
        head = f"[{number}] {passage.where()}"
        blocks.append(f"{head}\n{passage.text}")
    body = "\n\n".join(blocks)
    return f"{body}\n\nQuestion: {question}\nAnswer:"


class RagAgent:
    """The agent: a search and a talk."""

    def __init__(self, retriever: Retriever, chatter: Any) -> None:
        self.retriever = retriever
        self.chatter = chatter

    def ask(self, question: str) -> Answer:
        """The answer of the question, with the pieces it was made of."""
        passages = self.retriever.retrieve(question)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt(question, passages)},
        ]
        before = float(getattr(self.chatter, "total_cost", 0.0))
        text = self.chatter.complete(messages)
        cost = float(getattr(self.chatter, "total_cost", 0.0)) - before
        tokens = int(getattr(self.chatter, "total_tokens", 0))
        return Answer(
            question=question,
            text=str(text or ""),
            passages=passages,
            cost=cost,
            tokens=tokens,
            priced=bool(getattr(self.chatter, "priced", True)),
        )
