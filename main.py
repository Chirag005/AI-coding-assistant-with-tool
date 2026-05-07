"""
Entry point for the ReAct Coding Assistant Agent (CLI mode).

Usage:
    python main.py                    # Interactive prompt
    python main.py "your task here"   # Task from command line arg

Run the Streamlit UI with:
    streamlit run ui/app.py
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

# Load API keys from .env before importing agent modules
load_dotenv()

from agent.core import ReActAgent
from agent.tools import build_registry


def print_banner():
    print("\n" + "═" * 60)
    print("  🤖  ReAct Coding Assistant Agent")
    print("  Powered by Claude + E2B Sandboxed Execution")
    print("═" * 60 + "\n")


def main():
    print_banner()

    # ── Get task ──────────────────────────────────────────────────────────────
    if len(sys.argv) > 1:
        task = " ".join(sys.argv[1:])
        print(f"Task (from args): {task}\n")
    else:
        task = input("Enter task: ").strip()
        if not task:
            task = (
                "Write a Python function that checks if a number is prime, "
                "then test it with 17 and 18."
            )
            print(f"Using default task: {task}")

    print("\n--- Agent running ---\n")

    # ── Build and run agent ───────────────────────────────────────────────────
    registry = build_registry()
    agent = ReActAgent(tools=registry, max_iterations=10)
    result = agent.run(task)

    # ── Display result ────────────────────────────────────────────────────────
    status = "✓ SUCCESS" if result["success"] else "✗ INCOMPLETE"
    print(f"\n{status} — Completed in {result['steps']} steps")
    print(f"Trace saved to: {result.get('trace_path', 'N/A')}")
    print(f"\n{'═' * 60}")
    print("FINAL ANSWER")
    print("═" * 60)
    print(result["answer"])

    # ── Optionally show trace summary ─────────────────────────────────────────
    if os.environ.get("SHOW_TRACE", "").lower() in ("1", "true", "yes"):
        print(f"\n{'─' * 60}")
        print("TRACE SUMMARY")
        print("─" * 60)
        for i, step in enumerate(result["trace"]):
            label = "THOUGHT" if step["type"] == "thought" else "OBSERVATION"
            print(f"\n[Step {i+1}] {label}")
            print(step["content"][:400] + ("..." if len(step["content"]) > 400 else ""))


if __name__ == "__main__":
    main()
