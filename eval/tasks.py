"""
20-task benchmark suite for the ReAct coding agent.

Each task has:
  - id:       unique identifier (category_NNN)
  - category: debug | explain | write | research
  - task:     natural language task string passed to the agent
  - verify:   fn(answer: str) -> bool — checks answer correctness

Verifiers are intentionally liberal to account for varied phrasings.
They check for presence of key content rather than exact matches.
"""

BENCHMARK_TASKS = [

    # ── CATEGORY 1: DEBUG (5 tasks) ──────────────────────────────────────────

    {
        "id": "debug_001",
        "category": "debug",
        "task": (
            "Fix the bug in this Python function:\n"
            "def factorial(n):\n"
            "    if n == 0: return 1\n"
            "    return n * factorial(n)\n"
            "Then run it to verify factorial(5) == 120."
        ),
        "verify": lambda a: "n-1" in a or "120" in a
    },
    {
        "id": "debug_002",
        "category": "debug",
        "task": (
            "This function has a bug. Find and fix it:\n"
            "def find_max(lst):\n"
            "    max_val = 0\n"
            "    for x in lst:\n"
            "        if x > max_val:\n"
            "            max_val = x\n"
            "    return max_val\n"
            "Hint: try find_max([-5, -3, -1])"
        ),
        "verify": lambda a: (
            "float('-inf')" in a
            or "lst[0]" in a
            or "-1" in a
            or "negative" in a.lower()
        )
    },
    {
        "id": "debug_003",
        "category": "debug",
        "task": (
            "Debug this off-by-one error:\n"
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target: return mid\n"
            "        elif arr[mid] < target: lo = mid + 1\n"
            "        else: hi = mid\n"
            "    return -1\n"
            "Identify the bug and provide the corrected version."
        ),
        "verify": lambda a: (
            "len(arr) - 1" in a
            or "len(arr)-1" in a
            or "hi = len" in a.lower()
        )
    },
    {
        "id": "debug_004",
        "category": "debug",
        "task": (
            "Fix this mutable default argument bug in Python:\n"
            "def append_item(item, lst=[]):\n"
            "    lst.append(item)\n"
            "    return lst\n"
            "Then explain why it's a bug."
        ),
        "verify": lambda a: (
            "None" in a
            and ("mutable" in a.lower() or "default" in a.lower())
        )
    },
    {
        "id": "debug_005",
        "category": "debug",
        "task": (
            "This code raises a KeyError. Fix it:\n"
            "d = {'a': 1, 'b': 2}\n"
            "keys = ['a', 'b', 'c']\n"
            "result = [d[k] for k in keys]\n"
            "Provide the fixed code and run it."
        ),
        "verify": lambda a: (
            ".get(" in a
            or "if k in d" in a
            or "try" in a
            or "KeyError" in a
        )
    },

    # ── CATEGORY 2: EXPLAIN (5 tasks) ────────────────────────────────────────

    {
        "id": "explain_001",
        "category": "explain",
        "task": (
            "Explain what this decorator does and when you'd use it:\n"
            "@functools.lru_cache(maxsize=128)"
        ),
        "verify": lambda a: "cache" in a.lower() and "128" in a
    },
    {
        "id": "explain_002",
        "category": "explain",
        "task": (
            "Explain the difference between `is` and `==` in Python. "
            "Give an example where they differ."
        ),
        "verify": lambda a: (
            "identity" in a.lower()
            or "id(" in a
            or "same object" in a.lower()
        )
    },
    {
        "id": "explain_003",
        "category": "explain",
        "task": (
            "Explain what this list comprehension does:\n"
            "[x**2 for x in range(10) if x % 2 == 0]\n"
            "Then compute and show its output."
        ),
        "verify": lambda a: "0" in a and "4" in a and "16" in a
    },
    {
        "id": "explain_004",
        "category": "explain",
        "task": (
            "Explain Python's GIL (Global Interpreter Lock). "
            "When does it matter and when doesn't it?"
        ),
        "verify": lambda a: (
            "thread" in a.lower()
            and ("io" in a.lower() or "cpu" in a.lower())
        )
    },
    {
        "id": "explain_005",
        "category": "explain",
        "task": (
            "Explain the difference between a generator and a list comprehension "
            "in Python. When would you prefer a generator?"
        ),
        "verify": lambda a: "memory" in a.lower() and "yield" in a.lower()
    },

    # ── CATEGORY 3: WRITE (5 tasks) ──────────────────────────────────────────

    {
        "id": "write_001",
        "category": "write",
        "task": (
            "Write a Python function that checks if a string is a palindrome "
            "(case-insensitive, ignoring spaces). "
            "Then run it with 'racecar', 'hello', and 'A man a plan a canal Panama'."
        ),
        "verify": lambda a: "True" in a and "False" in a
    },
    {
        "id": "write_002",
        "category": "write",
        "task": (
            "Write a Python function that flattens a nested list of arbitrary depth. "
            "Test it with [[1, [2, 3]], [4, [5, [6]]]]."
        ),
        "verify": lambda a: (
            "[1, 2, 3, 4, 5, 6]" in a
            or "1, 2, 3, 4, 5, 6" in a
        )
    },
    {
        "id": "write_003",
        "category": "write",
        "task": (
            "Implement a basic LRU cache class in Python with get(key) and "
            "put(key, value) methods. Test it with capacity=2."
        ),
        "verify": lambda a: (
            "class" in a
            and (
                "OrderedDict" in a
                or "deque" in a
                or "capacity" in a.lower()
            )
        )
    },
    {
        "id": "write_004",
        "category": "write",
        "task": (
            "Write a Python decorator that measures and prints the execution time "
            "of any function. Apply it to a function that sleeps for 0.1 seconds."
        ),
        "verify": lambda a: "time" in a.lower() and "wrapper" in a.lower()
    },
    {
        "id": "write_005",
        "category": "write",
        "task": (
            "Write a context manager in Python (using __enter__ and __exit__) "
            "that temporarily changes the working directory. "
            "Show it being used with 'with'."
        ),
        "verify": lambda a: "__enter__" in a and "__exit__" in a
    },

    # ── CATEGORY 4: RESEARCH (5 tasks) ───────────────────────────────────────

    {
        "id": "research_001",
        "category": "research",
        "task": (
            "What is the difference between asyncio.gather and asyncio.wait "
            "in Python? Show a concrete example of each."
        ),
        "verify": lambda a: "gather" in a.lower() and "wait" in a.lower()
    },
    {
        "id": "research_002",
        "category": "research",
        "task": (
            "What does Python's __slots__ do? "
            "When should you use it and what are the tradeoffs?"
        ),
        "verify": lambda a: "memory" in a.lower() and "__dict__" in a
    },
    {
        "id": "research_003",
        "category": "research",
        "task": (
            "What is the difference between multiprocessing and threading in Python "
            "for CPU-bound tasks? Which is better and why?"
        ),
        "verify": lambda a: (
            "gil" in a.lower()
            and "multiprocessing" in a.lower()
        )
    },
    {
        "id": "research_004",
        "category": "research",
        "task": (
            "How does Python's garbage collector handle circular references? "
            "Give an example of a circular reference."
        ),
        "verify": lambda a: (
            "reference count" in a.lower()
            or "cyclic" in a.lower()
            or "gc" in a.lower()
        )
    },
    {
        "id": "research_005",
        "category": "research",
        "task": (
            "What are Python dataclasses? "
            "How do they compare to namedtuples and regular classes? "
            "Show a quick example."
        ),
        "verify": lambda a: "@dataclass" in a and "field" in a.lower()
    },
]
