#!/usr/bin/env python3
"""Palimpzest (under its Abacus optimizer) on SemBench ECOMM sf_500 -- SemBench's own Palimpzest programs
(palimpzest_queries/qN.py, copied from the SemBench repository for q1-q13 with q12 changed, see
palimpzest_queries/README.md; q14 is OUR program, SemBench wrote none) on the same data, model, proxy and metrics
(ecomm_common) as swan_ecomm.py and lotus_ecomm.py, under SemBench's
Palimpzest settings with the optimizer on (../palimpzest_common.py). Palimpzest takes images, so this is a
text-and-image suite.

Calls, fresh calls and tokens are the proxy's counter deltas while the query runs (run with nothing else
using the proxy); cost is ESTIMATED from those tokens at the luna list price.

  run:  python3 palimpzest_ecomm.py [q1 q2 ...]
  env:  PALIMPZEST_PYTHON, AI_PROXY_URL (:4001), AI_MODEL (gpt-5.6-luna), AI_MAX_CONCURRENCY (20),
        PALIMPZEST_OPTIMIZER (pareto | none), PALIMPZEST_POLICY (MaxQuality | MinCost)
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import palimpzest_common as P  # noqa: E402
import runner_common  # noqa: E402 -- one price per model, one configuration per results file
from ecomm_common import ARI_QUERIES, gt, score  # noqa: E402

TAG = os.environ.get("SWAN_TAG", "")
QUERIES = [f"q{i}" for i in range(1, 15)]
DATA = os.path.join(HERE, "data", "sf_500")


def extract(name, res):
    cols = res["columns"]
    i = cols.index("product_id") if "product_id" in cols else 0  # SemBench's runner renames product_id -> id
    if name in ARI_QUERIES:
        j = cols.index("category")
        return [(P.cell(r[i]), P.cell(r[j])) for r in res["rows"]]
    return [P.cell(r[i]) for r in res["rows"]]


def run_one(name, stamp):
    t0 = time.time()  # wall_s: the whole subprocess, interpreter start-up included
    res = P.run_query(os.path.join(HERE, "palimpzest_queries", name + ".py"), "run", DATA)
    dt = time.time() - t0
    err = res["error"]
    try:
        out = extract(name, res) if err is None else []
    except Exception as ex:  # noqa: BLE001
        out, err = [], f"output: {ex!r}"[:200]
    gold = gt(name)
    Pq, R, M = score(name, out, gold) if err is None else (0.0, 0.0, 0.0)
    # latency_s = the wall time of the program inside Palimpzest's interpreter, from its loaded tables to its rows
    # (../timing.py; for a query that failed or timed out, the wall time of the subprocess, see palimpzest_common);
    # pz_execution_s = Palimpzest's own count of its optimizer and execution time (its execution_stats)
    pz_time = res.get("stats", {}).get("total_execution_time")
    rec = {"latency_s": round(res["seconds"], 1), "pz_execution_s": None if pz_time is None else round(pz_time, 1),
           "wall_s": round(dt, 1), "llm_calls_fresh": res["llm_calls_fresh"], "llm_calls": res["llm_calls"], "cache_hits": None,
           "tokens": res["tokens"], **res["priced_tokens"], "reasoning_tokens": None, "cost_usd": res["cost_usd"], "cost_is_estimate": True,
           "optimizer": P.OPTIMIZER, "policy": P.POLICY, "pz_stats": res.get("stats", {}),
           "n_out": len(out), "n_gold": len(gold), "precision": Pq, "recall": R,
           "metric": "ari" if name in ARI_QUERIES else "f1", "quality": M, "error": err, "ran_at": stamp}
    raw_entry = {"predicted": [list(x) if isinstance(x, tuple) else x for x in out][:3000]}
    tag = f"ERR {err}" if err else f"P={Pq} R={R} quality={M}"
    line = (f"{name:4} lat={rec['latency_s']:7.1f}s calls={rec['llm_calls']:>6} fresh={rec['llm_calls_fresh']:>5} "
            f"tok={rec['tokens']:>9} ~${runner_common.usd(rec['cost_usd'])}  n={rec['n_out']}/{rec['n_gold']}  {tag}")
    return rec, raw_entry, line


def main():
    which = sys.argv[1:] or QUERIES
    RES, RAW, LOG = (os.path.join(HERE, f) for f in
                     (f"palimpzest_ecomm_results{TAG}.json", f"palimpzest_ecomm_raw{TAG}.json", f"palimpzest_ecomm_log{TAG}.txt"))

    def _load(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    config = {"model": P.MODEL, "optimizer": P.OPTIMIZER, "policy": P.POLICY, "concurrency": P.DOP}
    per_query = runner_common.saved_queries(RES, config)  # a file of another configuration stops the run here
    raw = _load(RAW)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    header = f"Palimpzest ECOMM {P.MODEL} via {P.PROXY}  optimizer={P.OPTIMIZER}  policy={P.POLICY}  workers={P.DOP}  sf500  serial  queries={which}"
    print(header + "\n")
    lines = []
    for name in which:
        rec, raw_entry, line = run_one(name, stamp)
        per_query[name], raw[name] = rec, raw_entry
        print(line, flush=True)
        lines.append(line)
    allq = per_query
    tot = {"n_queries": len(allq),
           "latency_s": round(sum(r["latency_s"] for r in allq.values()), 1),
           "cost_usd": runner_common.total_cost(allq.values()), "cost_is_estimate": True,
           "tokens": sum(r.get("tokens") or 0 for r in allq.values()),
           "llm_calls": sum(r.get("llm_calls") or 0 for r in allq.values()),
           "macro_quality": round(sum(r["quality"] for r in allq.values()) / len(allq), 3)}
    tline = (f"TOTAL({len(allq)}q)  latency={tot['latency_s']}s  calls={tot['llm_calls']}  ~cost=${tot['cost_usd']}  "
             f"tokens={tot['tokens']}  macro-quality={tot['macro_quality']}")
    print("\n" + tline)
    json.dump({**config, "updated": stamp,
               "per_query": per_query, "total": tot}, open(RES, "w"), indent=1)
    json.dump(raw, open(RAW, "w"), indent=1)
    with open(LOG, "a") as f:
        f.write(header + "\n" + "\n".join(lines) + "\n" + tline + "\n\n")


if __name__ == "__main__":
    main()
