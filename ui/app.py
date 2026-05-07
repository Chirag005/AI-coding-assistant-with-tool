"""
Streamlit UI for the ReAct Coding Assistant Agent.

Run with: streamlit run ui/app.py

Features:
  - Task input with example presets
  - Real-time step-by-step trace viewer
  - Metrics dashboard (steps, tool calls, status)
  - Trace JSON download
  - Sidebar configuration
"""

import sys
import os
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import json

from dotenv import load_dotenv
load_dotenv()

from agent.core import ReActAgent
from agent.tools import build_registry


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ReAct Coding Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark header area */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .main-header h1 { color: #e2e8f0; margin: 0; font-size: 2rem; }
    .main-header p  { color: #94a3b8; margin: 0.25rem 0 0 0; }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.75rem;
    }

    /* Step expanders */
    .thought-step  { border-left: 3px solid #6366f1; padding-left: 0.75rem; }
    .observe-step  { border-left: 3px solid #10b981; padding-left: 0.75rem; }

    /* Final answer box */
    .final-answer {
        background: #0f2027;
        border: 1px solid #10b981;
        border-radius: 8px;
        padding: 1.25rem;
        margin-top: 1rem;
    }

    /* Hide Streamlit default elements */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤖 ReAct Coding Assistant</h1>
    <p>Powered by Claude + E2B Sandboxed Execution · Reasoning + Acting loop</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    max_iter = st.slider("Max iterations", min_value=3, max_value=15, value=8)
    show_trace = st.checkbox("Show step-by-step trace", value=True)
    show_raw_thoughts = st.checkbox("Show raw LLM responses", value=False)

    st.divider()
    st.markdown("**🛠 Available Tools**")
    st.markdown("""
| Tool | Purpose |
|------|---------|
| 🐍 `execute_code` | E2B sandbox |
| 🐙 `read_github_file` | GitHub API |
| 📋 `list_github_files` | GitHub API |
| 🔍 `search_stackoverflow` | SO search |
| 📄 `read_file` | Local workspace |
| ✏️ `write_file` | Local workspace |
""")
    st.divider()
    st.markdown("**📁 Workspace files**")
    workspace_files = list(Path("workspace").glob("*")) if Path("workspace").exists() else []
    if workspace_files:
        for f in workspace_files:
            st.caption(f"• {f.name} ({f.stat().st_size} bytes)")
    else:
        st.caption("_(empty — agent can write files here)_")


# ── Example presets ───────────────────────────────────────────────────────────
EXAMPLE_TASKS = {
    "🐛 Debug: Infinite recursion": (
        "Fix the bug in this Python function:\n"
        "def factorial(n):\n"
        "    if n == 0: return 1\n"
        "    return n * factorial(n)\n"
        "Then run it to verify factorial(5) == 120."
    ),
    "🔢 Write: Sieve of Eratosthenes": (
        "Write a Python function that finds all prime numbers up to N "
        "using the Sieve of Eratosthenes. Run it for N=50 and show the results."
    ),
    "📚 Research: asyncio.gather vs wait": (
        "What is the difference between asyncio.gather and asyncio.wait in Python? "
        "Show a concrete working example of each."
    ),
    "📝 Explain: LRU cache decorator": (
        "Explain what @functools.lru_cache(maxsize=128) does, when to use it, "
        "and demonstrate it with a fibonacci function. Show cache hits in action."
    ),
    "🏗️ Write: Context manager": (
        "Write a Python context manager (using __enter__ and __exit__) that "
        "temporarily changes the working directory. Demonstrate it with 'with'."
    ),
    "🔍 Debug: Mutable default arg": (
        "Fix this mutable default argument bug in Python:\n"
        "def append_item(item, lst=[]):\n"
        "    lst.append(item)\n"
        "    return lst\n"
        "Then explain why it's a bug and verify your fix works."
    ),
}


# ── Main layout ───────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.subheader("📝 Task")

    # Preset selector
    preset = st.selectbox(
        "Quick examples",
        ["(type your own task below)"] + list(EXAMPLE_TASKS.keys()),
        label_visibility="collapsed"
    )

    default_task = EXAMPLE_TASKS.get(preset, "")
    task = st.text_area(
        "Task description",
        value=default_task,
        height=200,
        placeholder=(
            "Describe what you need...\n\n"
            "Examples:\n"
            "• Debug a function with a bug\n"
            "• Write a Python class and test it\n"
            "• Read a GitHub file and explain it\n"
            "• Research a Python concept with examples"
        ),
        label_visibility="collapsed"
    )

    run_btn = st.button(
        "▶  Run Agent",
        type="primary",
        use_container_width=True,
        disabled=not task.strip()
    )

    # API key status
    st.divider()
    keys = {
        "ANTHROPIC_API_KEY": "Claude (required)",
        "E2B_API_KEY": "E2B sandbox",
        "GITHUB_TOKEN": "GitHub API",
    }
    st.markdown("**🔑 API Key Status**")
    for env_var, label in keys.items():
        val = os.environ.get(env_var, "")
        icon = "✅" if val else "❌"
        st.caption(f"{icon} {label}")

with col2:
    st.subheader("🤖 Agent Output")
    output_placeholder = st.empty()

    if not run_btn:
        with output_placeholder.container():
            st.info(
                "Enter a task on the left and click **▶ Run Agent** to start. "
                "The agent will reason step-by-step, call tools, and return a final answer."
            )


# ── Run agent ─────────────────────────────────────────────────────────────────
if run_btn and task.strip():
    with col2:
        output_placeholder.empty()

        # Check for required API key
        if not os.environ.get("ANTHROPIC_API_KEY"):
            st.error("❌ ANTHROPIC_API_KEY not set. Add it to your .env file.")
            st.stop()

        with st.spinner("🔄 Agent running..."):
            try:
                registry = build_registry()
                agent = ReActAgent(tools=registry, max_iterations=max_iter)
                result = agent.run(task)
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.stop()

        # ── Metrics row ───────────────────────────────────────────────────
        tool_calls = sum(1 for t in result["trace"] if t["type"] == "observation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Steps taken", result["steps"])
        m2.metric("Tool calls", tool_calls)
        m3.metric("Max iterations", max_iter)
        m4.metric("Status", "✓ Done" if result["success"] else "✗ Timeout")

        # ── Trace viewer ──────────────────────────────────────────────────
        if show_trace and result["trace"]:
            st.markdown("---")
            st.subheader("🔍 Step-by-step trace")

            thought_idx = 0
            obs_idx = 0

            for i, step in enumerate(result["trace"]):
                if step["type"] == "thought":
                    thought_idx += 1
                    with st.expander(
                        f"💭 Step {i+1} — Thought #{thought_idx}",
                        expanded=False
                    ):
                        if show_raw_thoughts:
                            st.text(step["content"])
                        else:
                            # Extract just the Thought: line for cleaner display
                            lines = step["content"].strip().split("\n")
                            thought_lines = []
                            action_lines = []
                            in_action = False
                            for line in lines:
                                if line.startswith("Action:"):
                                    in_action = True
                                if in_action:
                                    action_lines.append(line)
                                else:
                                    thought_lines.append(line)
                            if thought_lines:
                                st.markdown("\n".join(thought_lines))
                            if action_lines:
                                st.code("\n".join(action_lines), language="json")
                else:
                    obs_idx += 1
                    content = step["content"]
                    truncated = len(content) > 1000
                    display = content[:1000] + ("\n... [truncated]" if truncated else "")
                    with st.expander(
                        f"🔧 Step {i+1} — Tool Result #{obs_idx}",
                        expanded=False
                    ):
                        st.code(display, language="text")

        # ── Final answer ──────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("✅ Final Answer")
        st.markdown(result["answer"])

        # ── Downloads ─────────────────────────────────────────────────────
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            trace_json = json.dumps(result["trace"], indent=2)
            st.download_button(
                "⬇ Download trace JSON",
                data=trace_json,
                file_name="agent_trace.json",
                mime="application/json",
                use_container_width=True
            )
        with c2:
            full_result = json.dumps({
                "task": task,
                "answer": result["answer"],
                "steps": result["steps"],
                "success": result["success"],
                "trace": result["trace"]
            }, indent=2)
            st.download_button(
                "⬇ Download full result",
                data=full_result,
                file_name="agent_result.json",
                mime="application/json",
                use_container_width=True
            )

elif run_btn:
    st.warning("Please enter a task above.")
