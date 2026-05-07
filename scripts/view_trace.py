"""
Local trace viewer — view any saved trace JSON in the terminal.

Usage:
    python scripts/view_trace.py                     # latest trace
    python scripts/view_trace.py traces/20240101.json  # specific file
"""

import json
import sys
from pathlib import Path


def view_trace(path: str):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n{'═' * 60}")
    print(f"Session : {data.get('session_id', 'unknown')}")
    print(f"Task    : {data['task'][:100]}")
    print(f"Messages: {data.get('message_count', '?')}")
    print("═" * 60)

    for i, step in enumerate(data.get("trace", [])):
        ts = step.get("timestamp", "")
        label = "THOUGHT" if step["type"] == "thought" else "OBSERVATION"
        bar = "─" * 60
        print(f"\n{bar}")
        print(f"[Step {i+1}] {label}  {ts}")
        print("─" * 60)
        content = step["content"]
        if len(content) > 600:
            content = content[:600] + "\n... [truncated]"
        print(content)

    print(f"\n{'═' * 60}")


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        trace_files = sorted(Path("traces").glob("*.json"))
        if not trace_files:
            print("No trace files found in traces/ directory.")
            print("Run the agent first: python main.py")
            sys.exit(1)
        path = str(trace_files[-1])
        print(f"Viewing latest trace: {path}")

    view_trace(path)


if __name__ == "__main__":
    main()
