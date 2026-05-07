"""
Tool implementations for the ReAct coding agent.

All tools follow the contract:
  - Accept keyword arguments matching their args_schema
  - Always return a string (never raise exceptions)
  - Truncate output to prevent context window overflow

Tools implemented:
  1. execute_code     — E2B sandboxed Python execution
  2. read_github_file — Read file from GitHub via API
  3. list_github_files— List directory contents on GitHub
  4. search_stackoverflow — Search SO for accepted answers
  5. read_file        — Read from sandboxed workspace/
  6. write_file       — Write to sandboxed workspace/
"""

import os
import re as _re
import json
import base64
import pathlib

import requests


# ─── Workspace sandbox ────────────────────────────────────────────────────────
# The agent can only read/write inside this directory.
# Using pathlib.Path(path).name strips any directory traversal from LLM args.
WORKSPACE = pathlib.Path("./workspace")
WORKSPACE.mkdir(exist_ok=True)


# ─── TOOL 1: Code Executor (E2B Sandbox) ──────────────────────────────────────

def execute_code(code: str, language: str = "python") -> str:
    """
    Run code in an isolated E2B cloud sandbox.
    Returns stdout + stderr. Never runs code on the host machine.

    Security note: E2B resets the container between sessions.
    Each Sandbox() context manager creates a fresh isolated environment.
    """
    try:
        from e2b_code_interpreter import Sandbox

        with Sandbox() as sbx:
            result = sbx.run_code(code)
            output = []

            if result.logs.stdout:
                output.append("STDOUT:\n" + "\n".join(result.logs.stdout))
            if result.logs.stderr:
                output.append("STDERR:\n" + "\n".join(result.logs.stderr))
            if result.error:
                output.append(f"Runtime Error: {result.error.value}")

            return "\n".join(output) if output else "(no output produced)"

    except ImportError:
        return (
            "Error: e2b-code-interpreter not installed. "
            "Run: pip install e2b-code-interpreter"
        )
    except Exception as e:
        return f"Sandbox error: {e}"


# ─── TOOL 2: GitHub File Reader ───────────────────────────────────────────────

def _github_headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN", "")
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"
    return headers


def read_github_file(owner: str, repo: str, path: str, branch: str = "main") -> str:
    """
    Read a file from a public or private GitHub repo via the Contents API.
    Returns up to 8000 characters to avoid context window overflow.
    """
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"
    params = {"ref": branch}

    try:
        r = requests.get(url, headers=_github_headers(), params=params, timeout=15)
        r.raise_for_status()
        data = r.json()

        if isinstance(data, list):
            return (
                f"Path '{path}' is a directory, not a file. "
                f"Use list_github_files to see its contents."
            )

        if data.get("encoding") == "base64":
            content = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
            if len(content) > 8000:
                content = content[:8000] + "\n\n[... truncated at 8000 chars ...]"
            return content

        return f"Unexpected encoding: {data.get('encoding')}"

    except requests.HTTPError as e:
        status = e.response.status_code
        if status == 404:
            return f"File not found: {owner}/{repo}/{path} (branch: {branch})"
        if status == 403:
            return "GitHub API rate limit exceeded. Set GITHUB_TOKEN in .env to increase limits."
        return f"GitHub API error {status}: {e.response.text[:300]}"
    except Exception as e:
        return f"Error reading GitHub file: {e}"


def list_github_files(owner: str, repo: str, path: str = "") -> str:
    """
    List files and directories at a path in a GitHub repo.
    Returns a JSON array of {name, type, size} objects.
    """
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}"

    try:
        r = requests.get(url, headers=_github_headers(), timeout=15)
        r.raise_for_status()
        raw = r.json()

        if not isinstance(raw, list):
            return f"Path '{path}' is a file, not a directory. Use read_github_file instead."

        items = [
            {
                "name": i["name"],
                "type": i["type"],   # "file" or "dir"
                "size": i.get("size", 0)
            }
            for i in raw
        ]
        return json.dumps(items, indent=2)

    except requests.HTTPError as e:
        status = e.response.status_code
        if status == 404:
            return f"Path not found: {owner}/{repo}/{path}"
        return f"GitHub API error {status}: {e.response.text[:300]}"
    except Exception as e:
        return f"Error listing GitHub files: {e}"


# ─── TOOL 3: Stack Overflow Search ────────────────────────────────────────────

def search_stackoverflow(query: str, num_results: int = 3) -> str:
    """
    Search Stack Overflow for questions with accepted answers.
    Returns title, vote score, and cleaned answer body for top results.
    Uses the public StackExchange API (no key needed for basic usage).
    """
    url = "https://api.stackexchange.com/2.3/search/advanced"
    params = {
        "order": "desc",
        "sort": "votes",
        "q": query,
        "accepted": "True",
        "site": "stackoverflow",
        "filter": "withbody",
        "pagesize": min(int(num_results), 5)
    }

    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        items = r.json().get("items", [])

        if not items:
            return (
                f"No accepted answers found for: '{query}'. "
                "Try a more specific or different query."
            )

        results = []
        for item in items:
            # Strip HTML tags for clean plaintext
            body = _re.sub(r"<[^>]+>", "", item.get("body", ""))
            # Collapse excessive whitespace
            body = _re.sub(r"\n{3,}", "\n\n", body).strip()[:800]
            results.append(
                f"Title: {item['title']}\n"
                f"Score: {item.get('score', 0)} votes\n"
                f"URL: https://stackoverflow.com/q/{item.get('question_id', '')}\n"
                f"Answer:\n{body}"
            )

        return "\n\n---\n\n".join(results)

    except requests.exceptions.Timeout:
        return "Stack Overflow API timeout. Try again or rephrase your query."
    except Exception as e:
        return f"Stack Overflow search error: {e}"


# ─── TOOL 4: File Read/Write (Sandboxed Workspace) ────────────────────────────

def read_file(path: str) -> str:
    """
    Read a file from the workspace/ directory.
    Strips directory components to prevent path traversal attacks.
    Returns up to 6000 characters.
    """
    safe_path = WORKSPACE / pathlib.Path(path).name

    if not safe_path.exists():
        available = [f.name for f in WORKSPACE.iterdir() if f.is_file()]
        return (
            f"File not found: {path}\n"
            f"Available files in workspace: {available if available else '(empty)'}"
        )

    try:
        content = safe_path.read_text(encoding="utf-8")
        if len(content) > 6000:
            content = content[:6000] + "\n\n[... truncated at 6000 chars ...]"
        return content
    except Exception as e:
        return f"Error reading file '{path}': {e}"


def write_file(path: str, content: str) -> str:
    """
    Write or overwrite a file in the workspace/ directory.
    Strips directory components to prevent path traversal attacks.
    Returns a confirmation with character count and file path.
    """
    safe_path = WORKSPACE / pathlib.Path(path).name

    try:
        safe_path.write_text(content, encoding="utf-8")
        return (
            f"Successfully wrote {len(content)} characters to workspace/{safe_path.name}"
        )
    except Exception as e:
        return f"Error writing file '{path}': {e}"
