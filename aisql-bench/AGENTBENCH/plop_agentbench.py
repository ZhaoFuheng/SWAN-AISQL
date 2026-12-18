#!/usr/bin/env python3
"""PLOP (Morrila) on its own agent_bench 30 queries, DP cost-model mode (the paper's setting).

Runs the authors' DuckDB fork on this repository's copies of their QN.sql files (plop_queries/: the LIMITs
that select a semantic function's input are ordered by key, see ../PLOP_FORK.md) with
SEMANTIC_OPTIMIZER=true, DUCKDB_SEMANTIC_MODE=costmodel, workers pinned to our concurrency,
model gpt-5.6-luna, routed via the :4001 recording proxy (LLM_API_URL patch). True call
counting = proxy hits+misses delta; tokens from the proxy's prompt/completion counters; cost
ESTIMATED from tokens at luna list price (their /v1/responses path bypasses litellm's cost
header on replay). Result rows go to results/plop/QN.csv for cross-system agreement. A query's latency is the
shell's own timer over the query statement (the first one that calls a semantic function, to the end of the
file), after the statements above it have loaded the data (../timing.py).

  run:  python3 plop_agentbench.py [Q1 Q2 ...]
  env:  PLOP_ROOT (the public Morrila clone, default ../../../Morrila), PLOP_BIN (its shell, default
        $PLOP_ROOT/build/release/duckdb), AI_PROXY_URL, AI_MODEL, AI_MAX_CONCURRENCY,
        PLOP_QUERY_DIR (another query folder: absolute, or relative to the PLOP tree), PLOP_MODE, PLOP_TAG
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import timing  # noqa: E402 -- aisql-bench/timing.py: where the latency clock sits
import runner_common  # noqa: E402 -- one price per model, one configuration per results file
ROOT = os.environ.get("PLOP_ROOT", os.path.normpath(os.path.join(HERE, "..", "..", "..", "Morrila")))
BIN = os.environ.get("PLOP_BIN", os.path.join(ROOT, "build", "release", "duckdb"))
PROXY = os.environ.get("AI_PROXY_URL", "http://localhost:4001")
MODEL = os.environ.get("AI_MODEL", "gpt-5.6-luna")
CONC = os.environ.get("AI_MAX_CONCURRENCY", "20")
runner_common.token_prices(MODEL)  # a model without a listed price stops the run here

# which query folder to read. Default: this repository's copies, the ones behind the published row and the
# ground truth. The fork's own files (PLOP_QUERY_DIR=test/semantic/agent_bench, relative to the PLOP tree) leave
# those LIMITs unordered, so which rows they select depends on the engine and the machine.
QUERY_DIR = os.environ.get("PLOP_QUERY_DIR", os.path.join(HERE, "plop_queries"))
TAG_OVERRIDE = os.environ.get("PLOP_TAG", "")
MODE = os.environ.get("PLOP_MODE", "costmodel")  # costmodel = the paper's DP; none = the paper's QUALITY GROUND TRUTH (un-rewritten UDF execution)
ENV = {**os.environ, "SEMANTIC_OPTIMIZER": "true", "DUCKDB_SEMANTIC_MODE": MODE,
       "LLM_API_URL": PROXY + "/v1/responses", "API_KEY": "sk-test", "LLM_MODEL": MODEL,
       "NUM_LLM_WORKERS": CONC}


def stats():
    try:
        s = json.load(urllib.request.urlopen(PROXY + "/cache/stats", timeout=5))
        return s["hits"] + s["misses"], s["misses"], s.get("prompt_tokens", 0), s.get("completion_tokens", 0)
    except Exception:
        return 0, -1, 0, 0


def main():
    which = sys.argv[1:] or [f"Q{i}" for i in range(1, 31)]
    tag = TAG_OVERRIDE or ("plop" if MODE == "costmodel" else f"plop_{MODE}")
    # a results file of another configuration stops the run here, before any query
    runner_common.saved_queries(os.path.join(HERE, "results", tag + "_agentbench_results.json"),
                                {"model": MODEL, "mode": MODE, "workers": CONC})
    os.makedirs(os.path.join(HERE, "results", tag), exist_ok=True)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    per_query = {}
    log_path = os.path.join(ROOT, f"llm_calls_{MODEL}.log")
    for name in which:
        log0 = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        r0, m0, pt0, ct0 = stats()
        s0 = runner_common.reading(PROXY)
        # the file's text goes to the shell as it is (no newline translation; a relative PLOP_QUERY_DIR is read
        # from the PLOP tree, the shell's directory), with the shell's timer on from the query statement: the
        # statements above it load the data
        with open(os.path.join(ROOT, QUERY_DIR, name + ".sql"), encoding="utf-8", newline="") as fh:
            script = timing.timed(*timing.split_setup(fh.read(), timing.PLOP_CALL))
        t0 = time.time()
        p = subprocess.run([BIN, *timing.NO_RC, "-csv"], input=script,
                           env=ENV, encoding="utf-8", capture_output=True, cwd=ROOT, timeout=3000)
        dt = time.time() - t0
        seconds = timing.shell_seconds(p.stdout)
        if seconds is not None:  # no timer line (the shell stopped before the query finished): the shell's wall time
            dt = seconds
        r1, m1, pt1, ct1 = stats()
        # what is priced: the tokens of the answers the proxy returned while the query ran, by price class
        used = runner_common.tokens_between(s0, runner_common.reading(PROXY))
        # tokens: PLOP's own count, from its per-process log
        p_tok = c_tok = 0
        try:
            with open(log_path) as fh:
                fh.seek(log0)
                chunk = fh.read()
            import re as _re
            totals = _re.findall(r"Total tokens so far: \d+ \(P: (\d+), C: (\d+)", chunk)
            if totals:
                p_tok, c_tok = int(totals[-1][0]), int(totals[-1][1])
        except Exception:
            pass
        err = None
        if p.returncode != 0 or "Error" in p.stderr:
            err = (p.stderr.strip().split("\n")[-1] or "nonzero exit")[:300]
        out = timing.without_timer(p.stdout).strip()  # the timer's line is not a row of the result
        rows = max(0, len(out.split("\n")) - 1) if out else 0
        cost = runner_common.cost(MODEL, used)
        rec = {"latency_s": round(dt, 1), "llm_calls": r1 - r0, "llm_calls_fresh": m1 - m0,
               "tokens": p_tok + c_tok, **used, "cost_usd_est": cost, "rows": rows,
               "error": err, "ran_at": stamp}
        per_query[name] = rec
        open(os.path.join(HERE, "results", tag, name + ".csv"), "w").write(out + "\n")
        print(f"{name:>4} lat={dt:7.1f}s calls={rec['llm_calls']:>6} fresh={rec['llm_calls_fresh']:>6} "
              f"tok={rec['tokens']:>8} ~${runner_common.usd(cost)} rows={rows}" + (f"  ERR {err}" if err else ""), flush=True)
        path = os.path.join(HERE, "results", tag + "_agentbench_results.json")
        old = json.load(open(path)) if os.path.exists(path) else {"per_query": {}}
        old["model"], old["mode"], old["workers"], old["updated"] = MODEL, MODE, CONC, stamp
        old["per_query"].update(per_query)
        tot = old["per_query"]
        old["total"] = {"n_queries": len(tot),
                        "latency_s": round(sum(q["latency_s"] for q in tot.values()), 1),
                        "llm_calls": sum(q["llm_calls"] for q in tot.values()),
                        "cost_usd_est": runner_common.total_cost(tot.values(), "cost_usd_est"),
                        "tokens": sum(q["tokens"] for q in tot.values()),
                        "errors": sum(1 for q in tot.values() if q["error"])}
        json.dump(old, open(path, "w"), indent=1)
    print("\nTOTAL", json.load(open(os.path.join(HERE, "results", tag + "_agentbench_results.json")))["total"])


main()
