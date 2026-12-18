#!/usr/bin/env python3
"""The hybrid bench's SWAN and BlendSQL runners on stand-ins (no engine, no BlendSQL, no model): each records, per
query, how many of its requests the cache proxy had to send on to the provider -- llm_calls_fresh, the proxy's
miss-counter delta while the query ran, as every other runner records it -- and no count (null) when the endpoint has
no such counter, so that a run which did not go through the cache proxy never reads as "0 fresh".

Run: python3 -m pytest aisql-bench/AGENTBENCH/test_runners.py   (or python3 test_runners.py). Needs pandas, like the
BlendSQL runner. Each test copies the runner into a temporary directory, so nothing under results/ is read or written.
"""
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))

# stands in for the engine's shell: swallows the script, prints one result row and the usage row the runner asks for
FAKE_ENGINE = ("#!/bin/sh\ncat > /dev/null\n"
               "printf 'id\\n7\\n===USAGE===\\nchat,hits,tok,cost,hedged\\n3,1,40,0.00125,0\\n'\n")

# the same shell with its timer on: its line follows the query's rows, and says the query took 12.345 s
TIMED_ENGINE = ("#!/bin/sh\ncat > \"$FAKE_SCRIPT\"\n"
                "printf 'id\\n7\\nRun Time (s): real 12.345 user 0.5 sys 0.1\\n===USAGE===\\nchat,hits,tok,cost,hedged\\n3,1,40,0.00125,0\\n'\n")

# stands in for the blendsql package: one answer row, and the counters the runner reads from the result
FAKE_BLENDSQL = {
    "__init__.py": ("import pandas as pd\n"
                    "class _Meta:\n    num_generation_calls, prompt_tokens, completion_tokens = 4, 1000, 100\n"
                    "class _Smoothie:\n    df, meta = pd.DataFrame({'id': [7]}), _Meta()\n"
                    "class BlendSQL:\n"
                    "    def __init__(self, db, model=None, ingredients=None):\n        pass\n"
                    "    def execute(self, query):\n        return _Smoothie()\n"),
    "db.py": ("import os, time\n"
              "class _Con:\n    def sql(self, stmt):\n        pass\n"
              "class DuckDB:\n    con = _Con()\n"
              "    @classmethod\n    def from_pandas(cls, frames):\n"
              "        time.sleep(float(os.environ.get('FAKE_BUILD_SECONDS', '0')))  # how long building the engine takes\n"
              "        return cls()\n"),
    "ingredients.py": "class LLMMap:\n    pass\nclass LLMQA:\n    pass\n",
    "models.py": "class OpenAI:\n    def __init__(self, model, api_key=None, base_url=None):\n        pass\n",
}
BLENDSQL_QUERY = "-- setup (DuckDB backend)\nCREATE TABLE t AS SELECT 7 AS id;\n-- query (BlendSQL)\nSELECT id FROM t\n"


class Proxy:
    """A stand-in for the cache proxy's /cache/stats: each read answers the next miss count of `counts`, or the
    next reading when `counts` holds whole readings (dicts)."""

    def __init__(self, counts):
        counts = list(counts)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                known = self.path == "/cache/stats" and bool(counts)
                nxt = counts.pop(0) if known else None
                body = json.dumps(nxt if isinstance(nxt, dict) else {"hits": 0, "misses": nxt}).encode() if known else b"{}"
                self.send_response(200 if known else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def closed_port():
    """An address nothing listens on: an endpoint that is not the cache proxy."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def sandbox(tmp, runner, query_dir, text):
    """A scratch aisql-bench/AGENTBENCH holding the runner and the two queries Q1 and Q2."""
    root = os.path.join(tmp, "aisql-bench", "AGENTBENCH")
    os.makedirs(os.path.join(root, query_dir))
    shutil.copy(os.path.join(HERE, runner), root)
    for shared in ("timing.py", "runner_common.py"):      # the runners' shared clock, prices and results-file rule
        shutil.copy(os.path.join(os.path.dirname(HERE), shared), os.path.dirname(root))
    for q in ("Q1", "Q2"):
        with open(os.path.join(root, query_dir, q + ".sql"), "w") as f:
            f.write(text)
    return root


def records(root, runner, **env):
    """(the per-query records of the run tagged `t`, what the runner printed)."""
    base = {k: v for k, v in os.environ.items() if not k.startswith(("SWAN_", "AI_", "BLENDSQL_", "DUCKDB_"))}
    p = subprocess.run([sys.executable, runner, "Q1", "Q2"], cwd=root, capture_output=True, text=True,
                       env={**base, **env})
    assert p.returncode == 0, p.stderr
    with open(os.path.join(root, "results", "t_agentbench_results.json")) as f:
        return json.load(f)["per_query"], p.stdout


def swan_run(tmp, proxy_url, text="SELECT 7 AS id;\n", engine_text=FAKE_ENGINE, **env):
    root = sandbox(tmp, "swan_agentbench.py", "swan_queries", text)
    engine = os.path.join(tmp, "duckdb")
    with open(engine, "w") as f:
        f.write(engine_text)
    os.chmod(engine, 0o755)
    return records(root, "swan_agentbench.py", DUCKDB_BIN=engine, AI_PROXY_URL=proxy_url, SWAN_TAG="t", **env)


def blendsql_run(tmp, proxy_url, **env):
    root = sandbox(tmp, "blendsql_agentbench.py", "blendsql_queries", BLENDSQL_QUERY)
    package = os.path.join(tmp, "fake", "blendsql")
    os.makedirs(package)
    for name, text in FAKE_BLENDSQL.items():
        with open(os.path.join(package, name), "w") as f:
            f.write(text)
    return records(root, "blendsql_agentbench.py", PYTHONPATH=os.path.dirname(package), AI_PROXY_URL=proxy_url,
                   BLENDSQL_TAG="t", **env)


def test_the_swan_runner_records_the_calls_new_to_the_cache():
    # the proxy's miss counter read before and after each query: 5 -> 7 while Q1 ran, 7 -> 7 while Q2 ran
    with tempfile.TemporaryDirectory() as tmp, Proxy([5, 7, 7, 7]) as proxy:
        recs, out = swan_run(tmp, proxy.url)
        assert recs["Q1"]["llm_calls_fresh"] == 2 and recs["Q2"]["llm_calls_fresh"] == 0, recs
        assert recs["Q1"]["llm_calls"] == 3 and recs["Q1"]["rows"] == 1 and recs["Q1"]["error"] is None, recs
        assert "fresh=     2" in out and "fresh=     0" in out, out


def test_the_swan_runner_records_no_count_without_the_proxys_counter():
    with tempfile.TemporaryDirectory() as tmp:
        recs, out = swan_run(tmp, closed_port())
        assert recs["Q1"]["llm_calls_fresh"] is None and recs["Q2"]["llm_calls_fresh"] is None, recs
        assert recs["Q1"]["llm_calls"] == 3 and recs["Q1"]["error"] is None and "fresh=  None" in out, (recs, out)


def test_the_swan_runner_times_the_query_with_the_shells_timer():
    # a query file as the bench's are: statements that load data, then the one that asks the model
    text = ("-- Q: a question; with a semicolon\nCREATE TABLE t AS SELECT * FROM read_csv_auto('./dataset/t.csv');\n"
            "CREATE TEMP TABLE s AS SELECT * FROM t ORDER BY id LIMIT 100;\n\n"
            "-- the query\nSELECT id FROM s WHERE ai_filter('Is it; so? ' || id || e'\\n Answer yes or no.');\n")
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "script")
        recs, out = swan_run(tmp, closed_port(), text, TIMED_ENGINE, FAKE_SCRIPT=script)
        # the latency is the timer's, not the wall time of the stand-in shell (a few milliseconds)
        assert recs["Q1"]["latency_s"] == 12.3 and recs["Q1"]["error"] is None and "lat=   12.3s" in out, (recs, out)
        # the timer's line is not a row: one row counted, and the saved rows are the query's alone
        assert recs["Q1"]["rows"] == 1 and recs["Q1"]["llm_calls"] == 3, recs
        with open(os.path.join(tmp, "aisql-bench", "AGENTBENCH", "results", "t", "Q1.csv")) as f:
            assert f.read() == "id\n7\n"
        with open(script) as f:
            sent = f.read()
        # the file's text is all there, in order; the timer is on for the query statement alone
        assert sent.replace(".timer on\n", "").replace(".timer off\n", "").count(text) == 1, sent
        before, rest = sent.split(".timer on\n")
        timed, after = rest.split(".timer off\n")
        assert before.endswith("LIMIT 100;\n") and ".mode csv\n.headers on\n" in before and "ai_filter(" not in before.split(".headers on\n")[1].split("--")[0]
        assert timed == "\n-- the query\nSELECT id FROM s WHERE ai_filter('Is it; so? ' || id || e'\\n Answer yes or no.');\n", timed
        assert after.lstrip("\n").startswith(".print ===USAGE===\nSELECT ") and "ai_usage()" in after, after


def test_the_swan_runner_falls_back_to_the_shells_wall_time():
    with tempfile.TemporaryDirectory() as tmp:  # the stand-in shell of the tests above prints no timer line
        recs, _ = swan_run(tmp, closed_port())
        assert 0 <= recs["Q1"]["latency_s"] < 12.3 and recs["Q1"]["rows"] == 1 and recs["Q1"]["error"] is None, recs


def test_the_blendsql_runner_starts_its_clock_on_a_built_engine():
    with tempfile.TemporaryDirectory() as tmp:  # building the engine takes 1.5 s here, and is no part of the latency
        recs, _ = blendsql_run(tmp, closed_port(), FAKE_BUILD_SECONDS="1.5")
        assert recs["Q1"]["latency_s"] <= 1.0 and recs["Q2"]["latency_s"] <= 1.0 and recs["Q1"]["error"] is None, recs


def test_the_blendsql_runner_records_the_calls_new_to_the_cache():
    with tempfile.TemporaryDirectory() as tmp, Proxy([10, 13, 13, 13]) as proxy:
        recs, out = blendsql_run(tmp, proxy.url)
        assert recs["Q1"]["llm_calls_fresh"] == 3 and recs["Q2"]["llm_calls_fresh"] == 0, recs
        assert recs["Q1"]["llm_calls"] == 4 and recs["Q1"]["rows"] == 1 and recs["Q1"]["error"] is None, recs
        assert "fresh=     3" in out and "fresh=     0" in out, out


def test_the_blendsql_runner_records_no_count_without_the_proxys_counter():
    with tempfile.TemporaryDirectory() as tmp:
        recs, _ = blendsql_run(tmp, closed_port())
        assert recs["Q1"]["llm_calls_fresh"] is None and recs["Q1"]["llm_calls"] == 4 and recs["Q1"]["error"] is None, recs
        assert recs["Q1"]["cost_usd"] is None and recs["Q1"]["cache_write_tokens"] is None, recs  # nor a cost


def test_the_blendsql_runner_prices_the_tokens_the_proxy_returned():
    """A query's cost is the list price of the answers the proxy returned while it ran, by price class (prompt,
    cached, cache-write and completion tokens); a proxy that reports only its requests gives no cost, and a
    query one of whose answers came back without a usage has none either."""
    def reading(misses, prompt, cached, written, completion, no_usage=0):
        return {"hits": 0, "misses": misses, "in_flight": 0, "prompt_tokens": prompt, "cached_tokens": cached,
                "cache_write_tokens": written, "completion_tokens": completion, "no_usage": no_usage}
    readings = [reading(10, 5000, 0, 0, 100), reading(13, 5000 + 1047, 0, 1044, 100 + 37),
                reading(13, 6047, 0, 1044, 137), reading(13, 6047 + 10347, 3840, 1044, 137 + 12)]
    with tempfile.TemporaryDirectory() as tmp, Proxy(readings) as proxy:
        recs, out = blendsql_run(tmp, proxy.url)
        q1, q2 = recs["Q1"], recs["Q2"]
        assert (q1["prompt_tokens"], q1["cached_tokens"], q1["cache_write_tokens"], q1["completion_tokens"]) == (1047, 0, 1044, 37), q1
        assert q1["cost_usd"] == 0.00031 and q1["llm_calls_fresh"] == 3, q1   # 3 at 0.20, 1,044 at 0.25, 37 at 1.20 per 1M
        assert (q2["prompt_tokens"], q2["cached_tokens"], q2["cache_write_tokens"], q2["completion_tokens"]) == (10347, 3840, 0, 12), q2
        assert q2["cost_usd"] == 0.00139, q2                                  # 6,507 at 0.20, 3,840 at 0.02, 12 at 1.20
        assert "~$0.0003" in out and "~$0.0014" in out, out
    with tempfile.TemporaryDirectory() as tmp, Proxy([10, 13, 13, 13]) as proxy:
        recs, out = blendsql_run(tmp, proxy.url)
        assert recs["Q1"]["cost_usd"] is None and recs["Q1"]["llm_calls_fresh"] == 3 and "~$n/a" in out, (recs, out)
    # Q1 got an answer whose usage the proxy could not read: no cost for Q1, the usual one for Q2
    readings = [reading(10, 5000, 0, 0, 100), reading(13, 5000 + 1047, 0, 1044, 100 + 37, no_usage=1),
                reading(13, 6047, 0, 1044, 137, no_usage=1), reading(13, 6047 + 10347, 3840, 1044, 137 + 12, no_usage=1)]
    with tempfile.TemporaryDirectory() as tmp, Proxy(readings) as proxy:
        recs, out = blendsql_run(tmp, proxy.url)
        assert recs["Q1"]["cost_usd"] is None and recs["Q1"]["prompt_tokens"] is None and recs["Q1"]["error"] is None, recs
        assert recs["Q2"]["cost_usd"] == 0.00139 and "~$n/a" in out and "~$0.0014" in out, (recs, out)


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
