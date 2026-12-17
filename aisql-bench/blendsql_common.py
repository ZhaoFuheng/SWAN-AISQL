"""What the BlendSQL SemBench runners share (MOVIE/blendsql_movie.py, ECOMM/blendsql_ecomm.py,
MMQA/blendsql_mmqa.py): the engine set-up, one timed query, and the result files.

The queries are the BlendSQL authors' own (<SUITE>/blendsql_queries/QN.sql, see the SOURCE.md next to them). They
run unchanged on this repository's copies of the SemBench data, which each runner loads into an in-memory DuckDB
connection under the table and column names the queries use.

Engine: BlendSQL at its default options and default ingredients, as the authors' runner (eval_blendsql.py) builds
it, with the settings that runner makes: deterministic mode, and DuckDB's seed 0.5. The model is reached through
BlendSQL's OpenAI class at the proxy every runner here uses, with AI_MAX_CONCURRENCY requests in flight. The
authors' runner warms the engine up with two small queries of its own; they send model requests, so they are not
run here. BlendSQL's prompts are sent as it writes them: its LLMMap prompt carries one built-in example.
A query gets a fresh connection, engine and client.

Latency is the time from just before BlendSQL.execute(query text) to the result as the rows that get scored: the
connection, tables, engine and client are built and the query file is read before the clock starts; ground truth,
scoring, the proxy's counters and the result files are outside it.

Calls are the requests BlendSQL sends, counted where it builds each one: its own counter rises when an answer
starts, so it leaves out a request that a LIMIT abandons in flight. Tokens are BlendSQL's own counters (streamed
usage); cost is priced from those tokens at gpt-5.6-luna prices. Fresh calls (llm_calls_fresh) are the requests the proxy had to send on to the
provider while the query ran, its miss-counter delta: 0 in a replay. Run a suite with nothing else on the proxy.

  env:  AI_PROXY_URL (:4001), AI_MODEL (gpt-5.6-luna), AI_MAX_CONCURRENCY (20), SWAN_TAG (suffix of the result files)
"""
import json
import os
import time
import urllib.request
from datetime import datetime, timezone

PROXY = os.environ.get("AI_PROXY_URL", "http://localhost:4001")
MODEL = os.environ.get("AI_MODEL", "gpt-5.6-luna")
CONC = os.environ.get("AI_MAX_CONCURRENCY", "20")
TAG = os.environ.get("SWAN_TAG", "")
P_IN, P_OUT = 0.20, 1.20  # $ per 1M tokens, gpt-5.6-luna (SWAN_bench/src/swan_bench/meter.py)
DUCKDB_SEED = 0.5         # the authors' runner: SELECT setseed(0.5) on its connection

def cache_misses():
    """The requests the cache proxy has sent on to the provider so far (its /cache/stats), or None when that
    cannot be read: the endpoint is not the cache proxy, so what was fresh is not known."""
    try:
        return int(json.load(urllib.request.urlopen(PROXY + "/cache/stats", timeout=5))["misses"])
    except Exception:  # noqa: BLE001
        return None


def query_text(here, upstream_name):
    """The text of <here>/blendsql_queries/<upstream_name>.sql, exactly as the file holds it."""
    with open(os.path.join(here, "blendsql_queries", upstream_name + ".sql")) as f:
        return f.read()


def make_engine(con):
    """BlendSQL over `con`, a DuckDB connection that already holds the tables, and its model client."""
    from blendsql import BlendSQL, config
    from blendsql.db import DuckDB
    from blendsql.models import OpenAI

    class CountingOpenAI(OpenAI):
        spent = (0, 0, 0)  # requests, prompt tokens, completion tokens of the last execute()
        sent = 0           # requests built to be sent (one engine and client per query)

        async def _format_inputs(self, extra_body, item):
            self.sent += 1
            return await super()._format_inputs(extra_body, item)

        def reset_stats(self):  # execute() ends with it, also when the query raises
            self.spent = (self.num_generation_calls, self.prompt_tokens, self.completion_tokens)
            super().reset_stats()

    config.set_deterministic(True)      # inputs reach the model in table order (ORDER BY rowid)
    config.set_async_limit(int(CONC))
    con.execute(f"SELECT setseed({DUCKDB_SEED})")
    llm = CountingOpenAI(MODEL, api_key="sk-test", base_url=PROXY + "/v1")
    return BlendSQL(DuckDB(con), model=llm), llm


def run_query(connect, sql, to_rows):
    """One query on a fresh connection and engine -> (rows, error, seconds, calls, prompt tokens, completion
    tokens, fresh calls). `connect()` gives a DuckDB connection holding the suite's tables; `to_rows(frame)` turns
    BlendSQL's result (a polars frame) into the rows the suite's scorer takes. A query that raises gives no rows
    and its error; what it had sent by then is still counted."""
    engine, llm = make_engine(connect())  # nothing carries over from another query
    m0 = cache_misses()
    err, out = None, []
    t0 = time.perf_counter()
    try:
        smoothie = engine.execute(sql)
        out = to_rows(smoothie.pl())
        dt = time.perf_counter() - t0
        meta = smoothie.meta  # BlendSQL's own accounting of the query: answered requests and streamed usage
        calls, p_tok, c_tok = meta.num_generation_calls or 0, meta.prompt_tokens or 0, meta.completion_tokens or 0
    except Exception as ex:  # noqa: BLE001 - a failed query scores 0 and is reported
        dt = time.perf_counter() - t0
        err = f"blendsql: {type(ex).__name__}: {(str(ex).strip().splitlines() or [''])[0]}"[:300]
        out = []
        calls, p_tok, c_tok = llm.spent
    calls = max(calls, llm.sent)
    m1 = cache_misses()
    fresh = m1 - m0 if m0 is not None and m1 is not None else None
    return out, err, dt, calls, p_tok, c_tok, fresh


def usage_fields(dt, calls, p_tok, c_tok, fresh):
    """The record fields every suite shares, in the order the runners write them."""
    return {"latency_s": round(dt, 1), "llm_calls_fresh": fresh, "llm_calls": calls, "cache_hits": None,
            "tokens": p_tok + c_tok, "reasoning_tokens": None,
            "cost_usd": round(p_tok / 1e6 * P_IN + c_tok / 1e6 * P_OUT, 5), "cost_is_estimate": True}


def usage_text(name, rec, width=4):
    return (f"{name:{width}} lat={rec['latency_s']:7.1f}s calls={rec['llm_calls']:>6} "
            f"fresh={str(rec['llm_calls_fresh']):>5} tok={rec['tokens']:>9} ~${rec['cost_usd']:.4f}")


def run_suite(here, suite, scale, which, run_one, macro_key, quality_key):
    """Run the queries `which` one after another and merge them into the suite's result files
    (<here>/blendsql_<suite>_results{TAG}.json, _raw{TAG}.json, _log{TAG}.txt). `run_one(name, stamp)` gives a
    query's (record, raw entry, log line)."""
    stem = os.path.join(here, f"blendsql_{suite.lower()}")
    RES, RAW, LOG = f"{stem}_results{TAG}.json", f"{stem}_raw{TAG}.json", f"{stem}_log{TAG}.txt"

    def _load(p):
        try:
            return json.load(open(p))
        except Exception:
            return {}
    per_query = _load(RES).get("per_query", {})
    raw = _load(RAW)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    header = f"BlendSQL {suite} {MODEL} via {PROXY}  concurrency={CONC}  {scale}  serial  queries={which}"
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
           "cost_usd": round(sum(r["cost_usd"] for r in allq.values()), 4), "cost_is_estimate": True,
           "tokens": sum(r.get("tokens") or 0 for r in allq.values()),
           "llm_calls": sum(r.get("llm_calls") or 0 for r in allq.values()),
           macro_key: round(sum(r[quality_key] for r in allq.values()) / len(allq), 3)}
    tline = (f"TOTAL({len(allq)}q)  latency={tot['latency_s']}s  calls={tot['llm_calls']}  ~cost=${tot['cost_usd']}  "
             f"tokens={tot['tokens']}  {macro_key.replace('_', '-')}={tot[macro_key]}")
    print("\n" + tline)
    json.dump({"model": MODEL, "concurrency": CONC, "updated": stamp, "per_query": per_query, "total": tot},
              open(RES, "w"), indent=1)
    json.dump(raw, open(RAW, "w"), indent=1)
    with open(LOG, "a") as f:
        f.write(header + "\n" + "\n".join(lines) + "\n" + tline + "\n\n")
