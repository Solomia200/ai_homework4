"""Run Python code written by the model (tool use) and return its result.

The executor knows nothing about the problems: it only runs the model's code
in a separate process with time and memory limits and reads the result.
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from src.parsing import last_number, normalize_number

TIMEOUT_S = 5
MEMORY_MB = 1024

# Opening fence with any (or no) language tag; the closing fence is optional,
# because a generation can stop before it.
CODE_BLOCK_RE = re.compile(r"```[ \t]*[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL)

# Runs inside the child process. The model's code arrives on stdin.
_RUNNER = f"""
import resource, sys, io, contextlib
limit = {MEMORY_MB} * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
from fractions import Fraction
import math
code = sys.stdin.read()
ns = {{"Fraction": Fraction, "math": math, "__name__": "__main__"}}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, "<model>", "exec"), ns)
printed = [l for l in buf.getvalue().splitlines() if l.strip()]
if "answer" in ns:
    v = ns["answer"]
    if isinstance(v, Fraction):
        out = str(v.numerator) if v.denominator == 1 else f"{{v.numerator}}/{{v.denominator}}"
    elif isinstance(v, float):
        out = format(round(v, 9), "f")
    else:
        out = str(v)
elif printed:
    out = printed[-1]
else:
    out = ""
print("__RESULT__" + out)
"""


def extract_code(text: str) -> str | None:
    """Last fenced code block in the text, or None."""
    blocks = CODE_BLOCK_RE.findall(text)
    blocks = [b for b in blocks if b.strip()]
    return blocks[-1] if blocks else None


def run_code(code: str, timeout: float = TIMEOUT_S) -> tuple[str | None, str | None]:
    """Run code; return (canonical answer or None, error message or None)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=code, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return None, lines[-1] if lines else f"exit code {proc.returncode}"
    marker = [l for l in proc.stdout.splitlines() if l.startswith("__RESULT__")]
    raw = marker[-1][len("__RESULT__"):] if marker else ""
    if not raw.strip():
        return None, "no answer variable and nothing printed"
    value = normalize_number(raw) or last_number(raw)
    return (value, None) if value is not None else (None, f"not a number: {raw[:50]}")


def solve_with_code(text: str) -> tuple[str | None, str | None]:
    """Extract the model's code from its output and run it."""
    code = extract_code(text)
    if code is None:
        return None, "no code block"
    return run_code(code)


def run_many(texts: list[str], workers: int = 8) -> list[tuple[str | None, str | None]]:
    """solve_with_code for many outputs in parallel."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(solve_with_code, texts))
