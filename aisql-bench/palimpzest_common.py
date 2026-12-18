"""Shared pieces of the Palimpzest runners (MOVIE/palimpzest_movie.py, ECOMM/palimpzest_ecomm.py,
MMQA/palimpzest_mmqa.py): where Palimpzest's interpreter is, one query execution through palimpzest_exec.py,
and the accounting.

Palimpzest (PyPI `palimpzest`, MIT DSG; the Abacus cost-based optimizer is its query optimizer) runs in its own
interpreter (`setup_palimpzest.sh` creates `aisql-bench/.venv-palimpzest`; `PALIMPZEST_PYTHON` names another).
It is run under Abacus's pareto plan search (SemBench ran 0.8.2 with the optimizer off; its sample-based
cost estimation needs a validator or training set, which the suites do not supply) under SemBench's
other settings (MaxQuality, parallel execution, 20 workers). The benchmark model goes in as a self-hosted
model through the cache proxy, which Palimpzest prices at zero, so calls and tokens are the proxy's counter
deltas during the query (run the suites one at a time through a proxy nothing else is using) and cost is
estimated from those tokens at the model's prices (runner_common.py), as for PLOP and BlendSQL.
"""
import json
import os
import subprocess
import time
import urllib.request

import runner_common

HERE = os.path.dirname(os.path.abspath(__file__))
EXEC = os.path.join(HERE, "palimpzest_exec.py")
PROXY = os.environ.get("AI_PROXY_URL", "http://localhost:4001")
MODEL = os.environ.get("AI_MODEL", "gpt-5.6-luna")
DOP = int(os.environ.get("AI_MAX_CONCURRENCY", "20"))
POLICY = os.environ.get("PALIMPZEST_POLICY", "MaxQuality")
OPTIMIZER = os.environ.get("PALIMPZEST_OPTIMIZER", "pareto")  # Abacus's plan search; "none" = SemBench's setting
runner_common.token_prices(MODEL)  # a model without a listed price stops the run here


def python() -> str:
    for c in (os.environ.get("PALIMPZEST_PYTHON"), os.path.join(HERE, ".venv-palimpzest", "bin", "python")):
        if c and os.path.isfile(c):
            return c
    raise SystemExit("Palimpzest's interpreter is missing: run aisql-bench/setup_palimpzest.sh or set PALIMPZEST_PYTHON")


def child_env() -> dict:
    """The environment of Palimpzest's interpreter, with the hash seed pinned (PALIMPZEST_HASHSEED, default 0).
    Palimpzest names an operator's input types (text, image) in set order when it writes its system prompt, so
    without a pin a query over text and images sends one of two prompt wordings, chosen per process, and each
    wording has its own recorded answers."""
    return dict(os.environ, PYTHONHASHSEED=os.environ.get("PALIMPZEST_HASHSEED", "0"))


def proxy_counters():
    """(requests, misses, prompt tokens, completion tokens) from the proxy's running counters."""
    try:
        s = json.load(urllib.request.urlopen(PROXY + "/cache/stats", timeout=5))
        return s["hits"] + s["misses"], s["misses"], s.get("prompt_tokens", 0), s.get("completion_tokens", 0)
    except Exception:
        return 0, -1, 0, 0


def run_query(module_path: str, function: str, data_dir: str, timeout: int = 7200, execution: str | None = None) -> dict:
    """One Palimpzest execution; returns the exec script's JSON (its `seconds` is the query's latency: the wall
    time of the program inside the interpreter, with palimpzest imported, the program loaded and its tables in
    memory, to its rows; see timing.py) plus `error`, `llm_calls`, `llm_calls_fresh`, `tokens`, `priced_tokens` (the
    tokens by price class) and `cost_usd` (proxy deltas; the cost is None when the proxy's counts cannot be read). `execution` names a Palimpzest execution strategy other than the parallel one every
    query runs under by default."""
    r0, m0, p0, c0 = proxy_counters()
    s0 = runner_common.reading(PROXY)
    cmd = [python(), EXEC, module_path, function, data_dir, MODEL, PROXY, str(DOP), "--policy", POLICY, "--optimizer", OPTIMIZER]
    if execution:
        cmd += ["--execution", execution]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, input="", text=True, capture_output=True, timeout=timeout, cwd=HERE, env=child_env())
    except subprocess.TimeoutExpired:  # Palimpzest has no cap of its own; record the overrun, keep the suite going
        p = None
    elapsed = time.perf_counter() - t0
    r1, m1, p1, c1 = proxy_counters()
    used = runner_common.tokens_between(s0, runner_common.reading(PROXY))
    # A query that timed out or whose interpreter failed reports no time of its own: its `seconds` are the wall time
    # of the subprocess measured here, start-up included, which is what the hybrid-bench runner records for it too.
    if p is None:
        out = {"error": f"timeout after {timeout} s", "rows": [], "columns": [], "stats": {}, "seconds": elapsed}
    elif p.returncode != 0 or not p.stdout.strip():
        tail = [ln for ln in p.stderr.strip().splitlines() if ln.strip()]
        out = {"error": (tail[-1] if tail else f"exit {p.returncode}")[:300], "rows": [], "columns": [], "stats": {}, "seconds": elapsed}
    else:
        out = json.loads(p.stdout)
        out["error"] = None
    out["llm_calls"] = r1 - r0
    out["llm_calls_fresh"] = m1 - m0
    out["tokens"] = (p1 - p0) + (c1 - c0)
    out["priced_tokens"] = used
    out["cost_usd"] = runner_common.cost(MODEL, used)
    return out


def cell(v, integral_as_int: bool = True) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and integral_as_int and v.is_integer():
        return str(int(v))
    return str(v)
