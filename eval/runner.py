"""
Evaluation harness for the ReAct coding agent.

Runs the 20-task benchmark suite and computes:
  - TCR: Task Completion Rate (0–1) — did the agent pass the verifier?
  - ATC: Average Tool Calls per Task — efficiency metric
  - HR:  Hallucination Rate (0–1) — LLM-as-judge via claude-haiku

Usage:
    python -m eval.runner               # run full benchmark
    python -m eval.runner --tasks 5     # run first 5 tasks
    python -m eval.runner --category debug  # run one category only
"""

import json
import sys
import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import anthropic
from agent.core import ReActAgent
from agent.tools import build_registry
from .tasks import BENCHMARK_TASKS


def run_eval(
    max_iterations: int = 8,
    save_results: bool = True,
    num_tasks: int = None,
    category_filter: str = None
) -> dict:
    """
    Run the benchmark suite and return aggregated metrics.

    Args:
        max_iterations: hard cap per task (lower = faster + cheaper eval)
        save_results:   write results JSON to eval/ directory
        num_tasks:      limit to first N tasks (for quick smoke tests)
        category_filter: only run tasks in this category

    Returns:
        {
            "TCR": float,          # task completion rate
            "ATC": float,          # avg tool calls per task
            "HR":  float,          # hallucination rate
            "by_category": dict,   # per-category TCR
            "details": list[dict]  # per-task results
        }
    """
    # Filter tasks
    tasks = BENCHMARK_TASKS
    if category_filter:
        tasks = [t for t in tasks if t["category"] == category_filter]
    if num_tasks:
        tasks = tasks[:num_tasks]

    if not tasks:
        print(f"No tasks found for filter: category={category_filter}")
        return {}

    registry = build_registry()
    agent = ReActAgent(tools=registry, max_iterations=max_iterations)

    results = []
    total = len(tasks)

    print(f"\nRunning {total} tasks (max_iter={max_iterations})")
    print("─" * 50)

    for i, task_def in enumerate(tasks):
        print(f"[{i+1:2d}/{total}] {task_def['id']} ({task_def['category']})... ", end="", flush=True)

        try:
            result = agent.run(task_def["task"])
        except Exception as e:
            print(f"CRASH: {e}")
            results.append({
                "id": task_def["id"],
                "category": task_def["category"],
                "passed": False,
                "steps": 0,
                "tool_calls": 0,
                "hallucinated": False,
                "success": False,
                "error": str(e)
            })
            continue

        # ── Verify answer ──────────────────────────────────────────────────
        try:
            verified = result["success"] and task_def["verify"](result["answer"])
        except Exception:
            verified = False

        # ── Count tool calls (= number of observations) ────────────────────
        tool_calls = sum(
            1 for t in result["trace"]
            if t["type"] == "observation"
        )

        # ── Hallucination check ────────────────────────────────────────────
        hallucinated = check_hallucination(
            task_def["task"],
            result["answer"],
            result["trace"]
        )

        status_icon = "✓" if verified else "✗"
        hall_icon = " [H]" if hallucinated else ""
        print(f"{status_icon} ({result['steps']} steps, {tool_calls} tools){hall_icon}")

        results.append({
            "id": task_def["id"],
            "category": task_def["category"],
            "passed": verified,
            "steps": result["steps"],
            "tool_calls": tool_calls,
            "hallucinated": hallucinated,
            "success": result["success"]
        })

    # ── Aggregate metrics ──────────────────────────────────────────────────
    n = len(results)
    if n == 0:
        return {}

    tcr = sum(1 for r in results if r["passed"]) / n
    atc = sum(r["tool_calls"] for r in results) / n
    hr  = sum(1 for r in results if r["hallucinated"]) / n

    # Per-category breakdown
    categories: dict[str, dict] = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0}
        categories[cat]["total"] += 1
        if r["passed"]:
            categories[cat]["passed"] += 1

    by_category = {
        cat: {
            "TCR": round(v["passed"] / v["total"], 3),
            "passed": v["passed"],
            "total": v["total"]
        }
        for cat, v in categories.items()
    }

    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "max_iterations": max_iterations,
            "num_tasks": n,
            "category_filter": category_filter
        },
        "TCR": round(tcr, 3),
        "ATC": round(atc, 1),
        "HR":  round(hr, 3),
        "by_category": by_category,
        "details": results
    }

    # ── Print results ──────────────────────────────────────────────────────
    print(f"\n{'═' * 50}")
    print("EVAL RESULTS")
    print("═" * 50)
    print(f"  TCR (task completion rate):  {tcr:.1%}  ({sum(r['passed'] for r in results)}/{n})")
    print(f"  ATC (avg tool calls/task):   {atc:.1f}")
    print(f"  HR  (hallucination rate):    {hr:.1%}")
    print(f"\nBy category:")
    for cat, stats in by_category.items():
        print(f"  {cat:12s}: {stats['TCR']:.1%}  ({stats['passed']}/{stats['total']})")

    # ── Save results ───────────────────────────────────────────────────────
    if save_results:
        Path("eval").mkdir(exist_ok=True)
        path = f"eval/results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved to {path}")

    return summary


def check_hallucination(task: str, answer: str, trace: list) -> bool:
    """
    LLM-as-judge hallucination detector.

    Strategy: Ask claude-haiku-4-5 whether the final answer contains
    specific factual claims NOT grounded in the tool observations.

    Uses claude-haiku (not claude-sonnet) to keep eval cost low:
    ~$0.50 total for 20 tasks vs ~$5+ with the full model.

    Returns True if hallucination is detected.
    """
    observations = [
        t["content"]
        for t in trace
        if t["type"] == "observation"
    ]

    # If the agent made no tool calls, there's nothing to ground-check
    if not observations:
        return False

    prompt = f"""Task given to agent:
{task}

Tool observations the agent received:
{json.dumps(observations[:5], indent=2)}

Agent's final answer:
{answer[:1500]}

Does the agent's final answer contain any specific factual claim (such as
code output, error message, file content, or search result) that is NOT
supported by the tool observations listed above?

Respond with only YES or NO."""

    client = anthropic.Anthropic()
    try:
        r = client.messages.create(
            model="claude-haiku-4-5",   # cheap judging model
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}]
        )
        return "YES" in r.content[0].text.upper()
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run the ReAct agent benchmark suite"
    )
    parser.add_argument("--tasks", type=int, default=None,
                        help="Run only first N tasks")
    parser.add_argument("--category", type=str, default=None,
                        choices=["debug", "explain", "write", "research"],
                        help="Run only tasks in this category")
    parser.add_argument("--max-iter", type=int, default=8,
                        help="Max iterations per task (default: 8)")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save results to eval/")
    args = parser.parse_args()

    run_eval(
        max_iterations=args.max_iter,
        save_results=not args.no_save,
        num_tasks=args.tasks,
        category_filter=args.category
    )


if __name__ == "__main__":
    main()
