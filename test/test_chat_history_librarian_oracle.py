from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.chat_history_librarian_oracle import ChatHistoryLibrarianOracle


def test_retrieve_orders_by_score_then_recency():
    agent = ChatHistoryLibrarianOracle()
    agent.bulk_add(
        [
            ("user", "alpha beta gamma"),
            ("assistant", "alpha beta"),
            ("user", "alpha beta"),
        ]
    )

    results = agent.retrieve("alpha beta", top_k=2)
    assert len(results) == 2
    assert results[0].index == 2
    assert results[1].index == 1


def test_answer_contains_evidence_and_synthesis():
    agent = ChatHistoryLibrarianOracle()
    agent.add_turn("user", "My favorite language is Python.")
    answer = agent.answer("What is my favorite language?")

    assert "Oracle synthesis based on conversation memory" in answer
    assert "[turn 0 | user | score=" in answer
    assert "Python" in answer


def test_validation_and_clear():
    agent = ChatHistoryLibrarianOracle()

    try:
        agent.add_turn("narrator", "hello")
        assert False, "Expected ValueError for invalid role"
    except ValueError:
        pass

    try:
        agent.add_turn("user", "   ")
        assert False, "Expected ValueError for empty content"
    except ValueError:
        pass

    agent.add_turn("user", "valid")
    assert len(agent.history) == 1
    agent.clear()
    assert len(agent.history) == 0
