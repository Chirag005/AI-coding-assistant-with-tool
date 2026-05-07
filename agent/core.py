"""
ReAct agent core loop engine.

Architecture:
  run(task)
    └─ loop up to max_iterations:
         ├─ _call_llm(pad)      → get Thought + Action from Claude
         ├─ check Final Answer  → return if done
         ├─ _parse_action(text) → extract {tool, args} from JSON
         └─ _execute_tool(...)  → call tool, add observation, continue

LangSmith @traceable decorators log every LLM call, tool call,
latency, and token usage to smith.langchain.com when env vars are set.
"""

import json
import re
import os
import anthropic

from .prompts import SYSTEM_PROMPT
from .tools import ToolRegistry
from .memory import Scratchpad

# LangSmith tracing — graceful fallback if not configured
try:
    from langsmith import traceable
    _LANGSMITH_AVAILABLE = True
except ImportError:
    # No LangSmith installed — create a no-op decorator
    def traceable(**kwargs):
        def decorator(fn):
            return fn
        return decorator
    _LANGSMITH_AVAILABLE = False


def _traceable(**kwargs):
    """Wrapper that handles both installed and missing langsmith."""
    return traceable(**kwargs) if _LANGSMITH_AVAILABLE else (lambda fn: fn)


class ReActAgent:
    """
    ReAct (Reasoning + Acting) agent loop.

    Each iteration:
      1. Call Claude with the full scratchpad context
      2. Check if the response contains "Final Answer:" — if so, return
      3. Parse the Action JSON block from the response
      4. Execute the specified tool with the given args
      5. Add the tool result as an Observation and loop

    Token cost control:
      - Sliding window memory (20 messages) prevents unbounded context growth
      - max_iterations hard cap ensures bounded API spend per task
    """

    def __init__(
        self,
        tools: ToolRegistry,
        max_iterations: int = 10,
        model: str = "claude-sonnet-4-5",
        max_tokens: int = 2048
    ):
        self.client = anthropic.Anthropic()
        self.tools = tools
        self.max_iter = max_iterations
        self.model = model
        self.max_tokens = max_tokens

    def run(self, task: str) -> dict:
        """
        Execute the ReAct loop for a given task.

        Returns:
            {
                "answer":     str,        # Final answer or timeout message
                "steps":      int,        # Number of iterations used
                "trace":      list[dict], # Full structured trace
                "trace_path": str,        # Path to saved trace JSON
                "success":    bool        # True if Final Answer was reached
            }
        """
        return self._run_traced(task)

    @_traceable(name="react_agent_run", run_type="chain")
    def _run_traced(self, task: str) -> dict:
        pad = Scratchpad(task)

        for i in range(self.max_iter):
            # ── 1. Call LLM ────────────────────────────────────────────────
            response = self._call_llm(pad)
            text = response.content[0].text
            pad.add_assistant(text)

            # ── 2. Check for completion ────────────────────────────────────
            if "Final Answer:" in text:
                answer = text.split("Final Answer:", 1)[1].strip()
                trace_path = pad.save()
                return {
                    "answer": answer,
                    "steps": i + 1,
                    "trace": pad.get_trace(),
                    "trace_path": trace_path,
                    "success": True
                }

            # ── 3. Parse action ────────────────────────────────────────────
            action = self._parse_action(text)
            if not action:
                pad.add_observation(
                    "Error: Could not parse Action block. "
                    "You MUST include an Action in this exact format:\n"
                    'Action: {"tool": "tool_name", "args": {"key": "value"}}\n'
                    f"Available tools: {self.tools.list_names()}"
                )
                continue

            # ── 4. Execute tool ────────────────────────────────────────────
            tool_name = action.get("tool", "")
            args = action.get("args", {})
            result = self._execute_tool(tool_name, args)
            pad.add_observation(result)

        # ── Max iterations reached ─────────────────────────────────────────
        trace_path = pad.save()
        return {
            "answer": (
                f"Could not complete the task within {self.max_iter} iterations. "
                "Partial trace available. Try increasing max_iterations or "
                "breaking the task into smaller steps."
            ),
            "steps": self.max_iter,
            "trace": pad.get_trace(),
            "trace_path": trace_path,
            "success": False
        }

    @_traceable(name="llm_call", run_type="llm")
    def _call_llm(self, pad: Scratchpad):
        """Call Claude with the current scratchpad context."""
        return self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT.format(
                tool_descriptions=self.tools.describe(),
                max_iterations=self.max_iter
            ),
            messages=pad.to_messages()
        )

    @_traceable(name="tool_call", run_type="tool")
    def _execute_tool(self, name: str, args: dict) -> str:
        """
        Execute a tool by name with kwargs.
        Always returns a string — exceptions are caught and returned as
        descriptive error messages so the agent can adapt its strategy.
        """
        try:
            result = self.tools.call(name, **args)
            return str(result)
        except TypeError as e:
            return (
                f"Tool '{name}' received wrong arguments: {e}. "
                f"Check the args schema and try again."
            )
        except Exception as e:
            return (
                f"Tool error [{name}]: {e}. "
                "Try a different approach or different arguments."
            )

    def _parse_action(self, text: str) -> dict | None:
        """
        Extract the JSON action block from model output.

        Matches: Action: {"tool": "...", "args": {...}}
        Handles multi-line JSON via DOTALL flag.
        Returns None if no valid JSON is found.
        """
        # Try to find Action: {...} block
        match = re.search(r'Action:\s*(\{.*?\})', text, re.DOTALL)
        if not match:
            return None

        raw = match.group(1)
        try:
            parsed = json.loads(raw)
            # Validate expected structure
            if "tool" not in parsed:
                return None
            return parsed
        except json.JSONDecodeError:
            # Try to salvage by finding the outermost JSON object
            try:
                # Find all {...} blocks and try each
                for m in re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', text, re.DOTALL):
                    try:
                        candidate = json.loads(m.group(0))
                        if "tool" in candidate:
                            return candidate
                    except json.JSONDecodeError:
                        continue
            except Exception:
                pass
            return None
