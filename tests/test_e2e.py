"""
End-to-end integration test — requires ANTHROPIC_API_KEY in .env
Run with: python tests/test_e2e.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


def test_end_to_end():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key or api_key.startswith("sk-ant-..."):
        print("SKIP: ANTHROPIC_API_KEY not configured in .env")
        print("      Set a real key to run the end-to-end test.")
        return True

    from agent.core import ReActAgent
    from agent.tools import build_registry

    print("Running end-to-end agent test...")
    task = (
        "Write a Python function to check if a number is prime. "
        "Test it with 17 (should be prime) and 4 (should not be prime). "
        "Show the output."
    )
    print(f"Task: {task}\n")

    registry = build_registry()
    agent = ReActAgent(tools=registry, max_iterations=6)
    result = agent.run(task)

    print("Success:", result["success"])
    print("Steps:  ", result["steps"])
    print("Trace path:", result.get("trace_path", "N/A"))
    print()
    print("=== Final Answer (first 600 chars) ===")
    print(result["answer"][:600])
    print()

    # Verify the result makes sense
    assert result["steps"] >= 1, "Should have at least 1 step"
    assert isinstance(result["answer"], str) and len(result["answer"]) > 10
    assert isinstance(result["trace"], list)
    print("[OK] End-to-end test assertions passed")
    return result["success"]


if __name__ == "__main__":
    ok = test_end_to_end()
    sys.exit(0 if ok else 1)
