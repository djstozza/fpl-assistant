"""Logs every orchestrator interaction to a local JSONL file (ARCHITECTURE.md
section 6: log question, tools called, retrieved context, final answer for
every interaction). "Retrieved context" isn't a separate field -- a
search_strategy_corpus call's logged result already contains the retrieved
chunks, same as any other tool call.

This is the raw material both the eval runner (fpl_assistant/eval/runner.py)
scores against and what you'd read by hand to catch a hallucination a
metric missed.
"""

import json
import sys
import time
from pathlib import Path

from fpl_assistant.cache import DEFAULT_CACHE_DIR

DEFAULT_LOG_PATH = DEFAULT_CACHE_DIR / "interactions.jsonl"


class InteractionLogger:
    def __init__(self, path: Path = DEFAULT_LOG_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, question: str, tool_calls: list[dict], final_answer: str) -> None:
        """Append one interaction. Never raises -- a logging failure (e.g.
        disk full) must not break the user-facing chat, same best-effort
        philosophy as Retriever construction in agent/orchestrator.py.
        """
        entry = {
            "timestamp": time.time(),
            "question": question,
            "tool_calls": tool_calls,
            "final_answer": final_answer,
        }
        try:
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            # OSError: disk/permission failures. TypeError/ValueError:
            # json.dumps on non-serializable content -- shouldn't happen
            # given execute_tool's JSON-safe contract, but "never raises"
            # has to actually mean never, not just "never for disk errors".
            print(f"Note: failed to log interaction ({exc}).", file=sys.stderr)
