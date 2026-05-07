"""
Tool registry for the ReAct agent.

Design: Tools are registered as Tool dataclasses with metadata used to
auto-generate the system prompt's tool descriptions. Adding a new tool
requires only one Tool() registration — no changes to the core loop.
"""

import json
from dataclasses import dataclass
from typing import Callable, Any


@dataclass
class Tool:
    name: str
    description: str       # What it does + when to use it (shown to LLM)
    args_schema: dict      # {"arg_name": "type: description"}
    fn: Callable


class ToolRegistry:
    """
    Central registry for all agent tools.
    Provides call() for execution and describe() for prompt injection.
    """

    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        """Register a tool. Overwrites if same name is registered twice."""
        self._tools[tool.name] = tool

    def call(self, name: str, **kwargs) -> Any:
        """
        Execute a registered tool by name with the given kwargs.
        Raises ValueError for unknown tools (caller handles this as observation).
        """
        if name not in self._tools:
            available = list(self._tools.keys())
            raise ValueError(
                f"Unknown tool: '{name}'. Available tools: {available}"
            )
        return self._tools[name].fn(**kwargs)

    def describe(self) -> str:
        """
        Format all registered tools for injection into the system prompt.
        Each tool shows: name, description, and JSON args schema.
        """
        lines = []
        for t in self._tools.values():
            schema = json.dumps(t.args_schema, indent=4)
            lines.append(
                f"\n{t.name}:\n"
                f"  Description: {t.description}\n"
                f"  Args: {schema}"
            )
        return "\n".join(lines)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)


def build_registry() -> ToolRegistry:
    """
    Instantiate and register all agent tools.
    Called at agent startup in main.py and ui/app.py.

    To add a new tool:
      1. Implement it in tools_impl.py
      2. Import it here
      3. Call registry.register(Tool(...))
    That's it — the core loop requires no changes.
    """
    from .tools_impl import (
        execute_code,
        read_github_file,
        list_github_files,
        search_stackoverflow,
        read_file,
        write_file,
    )

    registry = ToolRegistry()

    registry.register(Tool(
        name="execute_code",
        description=(
            "Runs Python code in a secure E2B cloud sandbox. Returns stdout and stderr. "
            "Use for: running tests, verifying bug fixes, computing outputs, "
            "validating that written code actually works. Never runs on the host machine."
        ),
        args_schema={
            "code": "str: valid Python code to execute",
            "language": "str: programming language, default 'python'"
        },
        fn=execute_code
    ))

    registry.register(Tool(
        name="read_github_file",
        description=(
            "Read a file from a GitHub repository. Use to understand existing code "
            "before modifying or explaining it. Output capped at 8000 chars."
        ),
        args_schema={
            "owner": "str: GitHub username or organization name",
            "repo": "str: repository name",
            "path": "str: file path within the repo (e.g. 'src/main.py')",
            "branch": "str: branch name, default 'main'"
        },
        fn=read_github_file
    ))

    registry.register(Tool(
        name="list_github_files",
        description=(
            "List files and directories in a GitHub repo at a given path. "
            "Use before read_github_file to explore repo structure."
        ),
        args_schema={
            "owner": "str: GitHub username or organization name",
            "repo": "str: repository name",
            "path": "str: directory path within the repo, default '' (root)"
        },
        fn=list_github_files
    ))

    registry.register(Tool(
        name="search_stackoverflow",
        description=(
            "Search Stack Overflow for questions with accepted answers. "
            "Use when you need to look up: library APIs, error messages, "
            "Python patterns, or best practices. Returns title, score, and answer text."
        ),
        args_schema={
            "query": "str: search query (e.g. 'python asyncio gather vs wait')",
            "num_results": "int: number of results to return, default 3, max 5"
        },
        fn=search_stackoverflow
    ))

    registry.register(Tool(
        name="read_file",
        description=(
            "Read a file from the local workspace/ directory. "
            "Use to inspect code files the user has placed in the workspace. "
            "Output capped at 6000 chars."
        ),
        args_schema={
            "path": "str: filename only — no directory traversal allowed (e.g. 'main.py')"
        },
        fn=read_file
    ))

    registry.register(Tool(
        name="write_file",
        description=(
            "Write or overwrite a file in the local workspace/ directory. "
            "Use to save code edits, bug fixes, or newly written files. "
            "Always use read_file first if overwriting an existing file."
        ),
        args_schema={
            "path": "str: filename only (e.g. 'solution.py')",
            "content": "str: complete file content to write"
        },
        fn=write_file
    ))

    return registry
