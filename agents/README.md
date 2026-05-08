# Chat History Librarian & Oracle

This folder contains a lightweight agent implementation:

- `chat_history_librarian_oracle.py` - a dependency-light Python agent that stores chat turns, retrieves relevant memories, and answers with turn-index citations.

## Quick start

```bash
python agents/chat_history_librarian_oracle.py
```

## Embed in your code

```python
from agents.chat_history_librarian_oracle import ChatHistoryLibrarianOracle

agent = ChatHistoryLibrarianOracle()
agent.add_turn("user", "Remember my favorite language is Python")
print(agent.answer("What is my favorite language?"))
```
