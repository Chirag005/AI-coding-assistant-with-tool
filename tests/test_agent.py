"""Unit tests for the ReAct agent — run with: python tests/test_agent.py"""

import sys
import os
import json
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_scratchpad():
    from agent.memory import Scratchpad

    # Test 1: basic history tracking
    pad = Scratchpad("test task")
    action_json = '{"tool": "read_file", "args": {"path": "foo.py"}}'
    pad.add_assistant("Thought: Let me think.\nAction: " + action_json)
    pad.add_observation("file contents here")
    assert len(pad.history) == 3, f"Expected 3, got {len(pad.history)}"
    assert len(pad.trace) == 2, "Expected 2 trace steps"
    print("[OK] Scratchpad: basic add/retrieve")

    # Test 2: sliding window truncation
    pad2 = Scratchpad("original task")
    for i in range(25):
        pad2.add_assistant(f"Thought {i}")
        pad2.add_observation(f"Obs {i}")
    msgs = pad2.to_messages(window=20)
    assert msgs[0]["content"] == "original task", "Task lost in truncation"
    assert len(msgs) <= 22, f"Window not applied: {len(msgs)}"
    found_summary = any(
        "truncated" in str(m.get("content", "")).lower() for m in msgs
    )
    assert found_summary, "No truncation summary found"
    print(f"[OK] Scratchpad: sliding window ({len(msgs)} msgs from 51)")

    # Test 3: trace structure
    trace = pad.get_trace()
    assert trace[0]["type"] == "thought"
    assert trace[1]["type"] == "observation"
    assert "timestamp" in trace[0]
    print("[OK] Scratchpad: trace structure")

    # Test 4: save/load
    path = pad.save("traces")
    with open(path) as f:
        data = json.load(f)
    assert data["task"] == "test task"
    assert len(data["trace"]) == 2
    os.remove(path)
    print("[OK] Scratchpad: save/load trace")


def test_tool_registry():
    from agent.tools import build_registry, ToolRegistry, Tool

    # Test 1: registry builds with 6 tools
    registry = build_registry()
    assert len(registry) == 6, f"Expected 6 tools, got {len(registry)}"
    print(f"[OK] ToolRegistry: {len(registry)} tools registered")

    # Test 2: describe() output contains all tool names
    desc = registry.describe()
    for name in ["execute_code", "read_github_file", "list_github_files",
                 "search_stackoverflow", "read_file", "write_file"]:
        assert name in desc, f"Tool '{name}' missing from describe()"
    print("[OK] ToolRegistry: describe() contains all tool names")

    # Test 3: unknown tool raises ValueError
    try:
        registry.call("nonexistent_tool")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "nonexistent_tool" in str(e)
    print("[OK] ToolRegistry: unknown tool raises ValueError")

    # Test 4: list_names()
    names = registry.list_names()
    assert isinstance(names, list)
    assert len(names) == 6
    print(f"[OK] ToolRegistry: list_names() = {names}")


def test_file_tools():
    from agent.tools_impl import read_file, write_file

    # Write a file
    result = write_file("test_tool_check.py", "print('hello')\n")
    assert "Successfully" in result, f"Write failed: {result}"
    print(f"[OK] write_file: {result}")

    # Read it back
    content = read_file("test_tool_check.py")
    assert "print('hello')" in content, f"Content mismatch: {content}"
    print(f"[OK] read_file: content verified")

    # Path traversal protection
    result = write_file("../evil.py", "bad code")
    assert "workspace" in result or "Successfully" in result
    # The file should land in workspace/, not parent dir
    import pathlib
    assert not pathlib.Path("../evil.py").exists(), "Path traversal not blocked!"
    print("[OK] write_file: path traversal blocked")

    # Read missing file
    result = read_file("definitely_missing_file_xyz.py")
    assert "not found" in result.lower() or "Available" in result
    print("[OK] read_file: missing file returns helpful error")

    # Cleanup
    import pathlib
    pathlib.Path("workspace/test_tool_check.py").unlink(missing_ok=True)
    pathlib.Path("workspace/evil.py").unlink(missing_ok=True)


def test_action_parser():
    from agent.core import ReActAgent
    from agent.tools import build_registry

    registry = build_registry()
    agent = ReActAgent(tools=registry, max_iterations=3)

    # Valid action
    text = 'Thought: I need to run some code.\nAction: {"tool": "execute_code", "args": {"code": "print(1)"}}'
    action = agent._parse_action(text)
    assert action is not None, "Should parse valid action"
    assert action["tool"] == "execute_code"
    assert action["args"]["code"] == "print(1)"
    print("[OK] _parse_action: valid JSON")

    # Malformed JSON
    bad_text = "Thought: I'll call a tool.\nAction: {tool: execute_code, args: {}}"
    action = agent._parse_action(bad_text)
    assert action is None, "Should return None for malformed JSON"
    print("[OK] _parse_action: malformed JSON returns None")

    # No action at all
    no_action = "Thought: I already know the answer.\nFinal Answer: 42"
    action = agent._parse_action(no_action)
    assert action is None
    print("[OK] _parse_action: no action returns None")

    # Missing 'tool' key
    missing_tool = 'Thought: hmm.\nAction: {"name": "execute_code", "args": {}}'
    action = agent._parse_action(missing_tool)
    assert action is None, "Should return None if 'tool' key missing"
    print("[OK] _parse_action: missing 'tool' key returns None")


def test_stackoverflow_tool():
    from agent.tools_impl import search_stackoverflow

    result = search_stackoverflow("python list comprehension vs generator", num_results=1)
    # Should return content (not an error for a valid query)
    assert isinstance(result, str), "Result should be a string"
    assert len(result) > 10, "Result too short"
    print(f"[OK] search_stackoverflow: returned {len(result)} chars")
    # Check it's not an error
    if "error" in result.lower() and "timeout" in result.lower():
        print("   [WARN] Got timeout - network may be slow")
    else:
        print(f"   Preview: {result[:120]}...")


def run_all_tests():
    tests = [
        ("Scratchpad memory", test_scratchpad),
        ("Tool registry", test_tool_registry),
        ("File tools", test_file_tools),
        ("Action parser", test_action_parser),
        ("Stack Overflow tool", test_stackoverflow_tool),
    ]

    passed = 0
    failed = 0

    print("\n" + "=" * 60)
    print("ReAct Agent — Unit Test Suite")
    print("=" * 60)

    for name, test_fn in tests:
        print(f"\n--- {name} ---")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} test groups")
    print("=" * 60)
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
