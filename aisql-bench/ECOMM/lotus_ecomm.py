#!/usr/bin/env python3
"""LOTUS on SemBench ECOMM sf_500 -- gpt-5.6-luna through the global cache proxy (:4001), concurrency 20.

Runs the VENDORED official SemBench LOTUS dialect scripts (lotus_queries/qN.py, unmodified `run(data_dir)`
functions) and scores them with the TOML metrics: f1 over the output ids, adjusted-rand-index for q3-q6.
Reports llm calls (fresh via proxy misses), tokens+cost (litellm physical usage), latency, quality. A query's
latency is the wall time of its `run`, from the tables it names already read into memory (the scripts read
their parquet files themselves; here each file is read once and a script gets a copy) and the model object
built, to the rows that are scored (../timing.py).

  run (from aisql-bench/ECOMM):  <swan-env>/bin/python lotus_ecomm.py [q1 q2 ...]
"""
import os, sys
# Pin the hash seed BEFORE importing lotus: multi-column prompts render in set order -> unstable cache keys.
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)
import importlib.util
import json
import time
import urllib.request

import lotus
import pandas as pd

# BENCHMARK RULE: local caches must be query-scoped (Q1's cache must not serve Q2). LOTUS's
# in-process cache has no query boundary, so the runner gives it one: the cache is on (LOTUS's own
# `enable_cache` setting) and is emptied before each query. Cross-run reuse is the server cache's job,
# which replays recorded latency AND cost on every hit.
#   LOTUS_CACHE=0        LOTUS's cache off, as in every run before 2026-11-19
#   LOTUS_CACHE_SIZE=n   entries the cache holds (default 1,000,000, so that it holds a whole query; LOTUS's
#                        own default keeps the last 1,024 answers, fewer than one query here sends)
LOTUS_CACHE = os.environ.get("LOTUS_CACHE", "1") != "0"
LOTUS_CACHE_SIZE = int(os.environ.get("LOTUS_CACHE_SIZE", "1000000"))
lotus.settings.configure(enable_cache=LOTUS_CACHE)
from lotus.models import LM

from ecomm_common import ARI_QUERIES, gt, score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import timing  # noqa: E402 -- aisql-bench/timing.py: where the latency clock sits
import runner_common  # noqa: E402 -- one price per model, one configuration per results file
timing.keep_frames(pd)  # the query scripts call pd.read_parquet themselves: each file is read once and kept
DATA = os.path.join(HERE, "data", "sf_500")
PROXY = os.environ.get("AI_PROXY_URL", "http://localhost:4001")
MODEL = os.environ.get("AI_MODEL", "gpt-5.6-luna")
CONC = int(os.environ.get("AI_MAX_CONCURRENCY", "20"))
# SWAN_TAG suffixes the result files (e.g. "_nocache") so a variant run never clobbers the default run.
TAG = os.environ.get("SWAN_TAG", "")


def cache_requests():
    try:
        s = json.load(urllib.request.urlopen(PROXY + "/cache/stats", timeout=5))
        return s["hits"] + s["misses"]
    except Exception:
        return 0


def cache_misses():
    try:
        return json.load(urllib.request.urlopen(PROXY + "/cache/stats", timeout=5))["misses"]
    except Exception:
        return -1


def load_query(name):
    """The query's script as a module, with the tables it names read into memory."""
    p = os.path.join(HERE, "lotus_queries", name + ".py")
    spec = importlib.util.spec_from_file_location("lq_" + name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(p, encoding="utf-8") as f:
        timing.read_named(pd, f.read(), DATA)
    return mod


def extract(name, res):
    # ARI queries return a DataFrame [id, category]; the rest a Series/list of ids (q12: json strings).
    if name in ARI_QUERIES:
        cols = list(res.columns)
        cat = "category" if "category" in cols else cols[-1]
        return [(str(r["id"]), str(r[cat])) for _, r in res.iterrows()]
    return [str(x) for x in list(res)]


def main():
    from datetime import datetime, timezone
    which = sys.argv[1:] or [f"q{i}" for i in range(1, 15)]
    RES, RAW, LOG = (os.path.join(HERE, f) for f in
                     (f"lotus_ecomm_results{TAG}.json", f"lotus_ecomm_raw{TAG}.json", f"lotus_ecomm_log{TAG}.txt"))
    def _load(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    config = {"model": MODEL, "concurrency": CONC}
    per_query = runner_common.saved_queries(RES, config)  # a file of another configuration stops the run here
    raw = _load(RAW)

    lm = LM(model=MODEL, api_base=PROXY, api_key="dummy", max_batch_size=CONC)
    lotus.settings.configure(lm=lm)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    header = (f"LOTUS ECOMM {MODEL} via {PROXY}  concurrency={CONC}  sf500  "
              f"cache={'on' if LOTUS_CACHE else 'off'}  queries={which}")
    print(header + "\n")
    lines = []
    for name in which:
        lm.reset_stats()
        lm.reset_cache(LOTUS_CACHE_SIZE)   # query-scoped: an earlier query's answers never serve this one
        m0 = cache_misses()
        r0 = cache_requests()
        t0, dt = time.perf_counter(), None  # t0 moves forward once the script and its tables are loaded
        try:
            run = load_query(name).run
            t0 = time.perf_counter()
            out = extract(name, run(DATA))
            dt = time.perf_counter() - t0  # the clock stops on the rows that are scored: the ground truth is read after
            gold, err = gt(name), None
        except Exception as e:
            out, gold, err = [], [], repr(e)[:300]
        if dt is None:  # the script or the query failed: the time until it did
            dt = time.perf_counter() - t0
        P, R, M = score(name, out, gold) if err is None else (0.0, 0.0, 0.0)
        u = lm.stats.physical_usage
        metric = "ari" if name in ARI_QUERIES else "f1"
        rec = {"latency_s": round(dt, 1), "llm_calls_fresh": cache_misses() - m0,
               "llm_calls": cache_requests() - r0,
               "lotus_cache_hits": lm.stats.cache_hits, "lotus_operator_cache_hits": lm.stats.operator_cache_hits,
               "tokens": u.total_tokens, "cost_usd": round(u.total_cost, 5),
               "n_out": len(out), "n_gold": len(gold), "precision": P, "recall": R,
               "metric": metric, "quality": M, "error": err, "ran_at": stamp}
        per_query[name] = rec
        raw[name] = {"predicted": [list(x) if isinstance(x, tuple) else x for x in out][:3000],
                     "gold": [list(x) if isinstance(x, tuple) else x for x in gold][:3000]}
        tag = f"ERR {err}" if err else f"P={P} R={R} {metric}={M}"
        line = (f"{name:4} lat={rec['latency_s']:7.1f}s fresh={rec['llm_calls_fresh']:5} "
                f"tok={rec['tokens']:8} ${rec['cost_usd']:.4f}  n={rec['n_out']}/{rec['n_gold']}  {tag}")
        print(line, flush=True)
        lines.append(line)
    allq = per_query
    tot = {"n_queries": len(allq),
           "latency_s": round(sum(r["latency_s"] for r in allq.values()), 1),
           "cost_usd": round(sum(r["cost_usd"] for r in allq.values()), 4),
           "tokens": sum(r["tokens"] for r in allq.values()),
           "llm_calls_fresh": sum(r["llm_calls_fresh"] for r in allq.values()),
           "macro_quality": round(sum(r["quality"] for r in allq.values()) / len(allq), 3)}
    tline = (f"TOTAL({len(allq)}q)  latency={tot['latency_s']}s  cost=${tot['cost_usd']}  "
             f"tokens={tot['tokens']}  fresh={tot['llm_calls_fresh']}  macro-quality={tot['macro_quality']}")
    print("\n" + tline)
    json.dump({**config, "updated": stamp, "per_query": per_query, "total": tot},
              open(RES, "w"), indent=1)
    json.dump(raw, open(RAW, "w"), indent=1)
    with open(LOG, "a") as f:
        f.write(f"\n== {stamp} ==\n{header}\n" + "\n".join(lines) + "\n" + tline + "\n")
    print(f"logged -> {os.path.basename(RES)} / {os.path.basename(RAW)} / {os.path.basename(LOG)}")


if __name__ == "__main__":
    main()
