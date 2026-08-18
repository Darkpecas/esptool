"""Chat History Librarian & Oracle agent.

A lightweight, framework-agnostic agent that:
1) indexes conversation history,
2) retrieves relevant moments,
3) answers with citations back to the conversation turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Iterable

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


@dataclass(frozen=True)
class Turn:
    role: str
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class RetrievedTurn:
    index: int
    score: float
    turn: Turn


class ChatHistoryLibrarianOracle:
    """A retrieval-first conversational memory oracle.

    Design goals:
    - Deterministic and dependency-light.
    - Easy to embed in CLI, web apps, or tests.
    - Explainable answers that cite turn indices.
    """

    def __init__(self) -> None:
        self._history: list[Turn] = []

    @property
    def history(self) -> tuple[Turn, ...]:
        return tuple(self._history)

    def clear(self) -> None:
        self._history.clear()

    def add_turn(self, role: str, content: str, timestamp: datetime | None = None) -> None:
        cleaned_role = role.strip().lower()
        if cleaned_role not in VALID_ROLES:
            raise ValueError(f"Unsupported role: {role}")
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Turn content must not be empty.")

        ts = timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        self._history.append(Turn(role=cleaned_role, content=cleaned_content, timestamp=ts))

    def bulk_add(self, turns: Iterable[tuple[str, str]]) -> None:
        for role, content in turns:
            self.add_turn(role, content)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedTurn]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scored: list[RetrievedTurn] = []
        for i, turn in enumerate(self._history):
            turn_tokens = self._tokenize(turn.content)
            score = self._jaccard(query_tokens, turn_tokens)
            if score > 0:
                scored.append(RetrievedTurn(index=i, score=score, turn=turn))

        # Stable and deterministic sort: highest score first, then newest turn first.
        scored.sort(key=lambda t: (t.score, t.index), reverse=True)
        return scored[:top_k]

    def answer(self, question: str, top_k: int = 5) -> str:
        matches = self.retrieve(question, top_k=top_k)
        if not matches:
            return "I cannot infer that from the chat history yet."

        evidence_lines = []
        for m in matches:
            snippet = m.turn.content.replace("\n", " ")
            if len(snippet) > 140:
                snippet = snippet[:137] + "..."
            evidence_lines.append(f"[turn {m.index} | {m.turn.role} | score={m.score:.3f}] {snippet}")

        return (
            "Oracle synthesis based on conversation memory:\n"
            + "\n".join(f"- {line}" for line in evidence_lines)
            + "\n\n"
            + "Best-effort answer: "
            + self._synthesize(matches, question)
        )

    def _synthesize(self, matches: list[RetrievedTurn], question: str) -> str:
        # Intentionally straightforward: combine most relevant evidence and bound output.
        evidence = " ".join(m.turn.content for m in matches[:3])
        max_len = max(180, min(600, len(question) * 8))
        return evidence[:max_len].strip()

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {t for t in re.findall(r"[a-zA-Z0-9_']+", text.lower()) if len(t) > 1}

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0


if __name__ == "__main__":
    agent = ChatHistoryLibrarianOracle()
    agent.bulk_add(
        [
            ("user", "I prefer concise answers with bullet points."),
            ("assistant", "Understood. I will keep replies concise and structured."),
            ("user", "My project deadline is June 30 and budget is $50k."),
            ("user", "I also want sources whenever possible."),
        ]
    )
    q = "What style and constraints did I mention?"
    print(agent.answer(q, top_k=3))
