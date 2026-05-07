"""
Scratchpad memory for the ReAct agent.
Manages conversation history with a sliding window to prevent context overflow,
and persists structured trace logs to disk for observability.
"""

import json
import os
from datetime import datetime
from pathlib import Path


class Scratchpad:
    """
    Manages the in-context conversation history for one agent run.

    Design decisions:
    - history: raw list of {role, content} dicts — sent directly to Anthropic API
    - trace: structured log with types (thought | observation) — used for eval + display
    - Sliding window keeps the original task + last N messages to avoid context overflow
    """

    def __init__(self, task: str, session_id: str = None):
        self.task = task
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.history: list[dict] = []
        self.trace: list[dict] = []
        # The first message is always the user task
        self.history.append({"role": "user", "content": task})

    def add_assistant(self, text: str):
        """Record an LLM response (thought + action block)."""
        self.history.append({"role": "assistant", "content": text})
        self.trace.append({
            "type": "thought",
            "content": text,
            "timestamp": datetime.now().isoformat()
        })

    def add_observation(self, obs: str):
        """
        Inject a tool observation as the next user turn.
        The Anthropic API requires alternating user/assistant turns,
        so observations are injected as user messages.
        """
        self.history.append({"role": "user", "content": f"Observation: {obs}"})
        self.trace.append({
            "type": "observation",
            "content": obs,
            "timestamp": datetime.now().isoformat()
        })

    def to_messages(self, window: int = 20) -> list[dict]:
        """
        Sliding window context management.

        Always keeps:
          - history[0]: the original task (user)
          - history[-window:]: the most recent N messages

        Inserts a summary message when truncation occurs to inform
        the model that earlier context was dropped.
        """
        if len(self.history) <= window + 1:
            return self.history

        truncated_count = len(self.history) - window - 1
        summary = {
            "role": "user",
            "content": (
                f"[Note: {truncated_count} earlier messages were truncated to stay within "
                f"context limits. Original task: {self.task[:200]}]"
            )
        }
        return [self.history[0], summary] + self.history[-window:]

    def get_trace(self) -> list[dict]:
        """Return the full structured trace for eval and display."""
        return self.trace

    def save(self, output_dir: str = "traces") -> str:
        """Persist trace to disk as JSON. Returns the path written."""
        Path(output_dir).mkdir(exist_ok=True)
        path = f"{output_dir}/{self.session_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "session_id": self.session_id,
                "task": self.task,
                "trace": self.trace,
                "message_count": len(self.history)
            }, f, indent=2)
        return path

    def __len__(self) -> int:
        return len(self.history)
