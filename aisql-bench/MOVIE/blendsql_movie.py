#!/usr/bin/env python3
"""BlendSQL on SemBench MOVIE sf_2000 -- the BlendSQL authors' ten queries (blendsql_queries/Q1..Q10.sql,
unmodified; see blendsql_queries/SOURCE.md), on an in-memory DuckDB holding this folder's Reviews and Movies CSVs
as the tables `Reviews` and `Movies`, through the same proxy, model, concurrency and metrics (movie_common) as the
other runners. Engine set-up, timing and accounting: ../blendsql_common.py.

Each query's result columns are, in order, the columns movie_common.score takes, so a row is scored as BlendSQL
returns it (values as text). Q8 groups by the label the model gave: a group without a label (NULL) is left out.

  run:  <python with blendsql> blendsql_movie.py [q1 q2 ...]      (SWAN_bench/.venv has it)
  env:  AI_PROXY_URL (:4001), AI_MODEL (gpt-5.6-luna), AI_MAX_CONCURRENCY (20), SWAN_TAG
"""
import os
import sys

from movie_common import gt, metric_fields, metric_tag, score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import blendsql_common as B  # noqa: E402 -- aisql-bench/blendsql_common.py

DATA = os.path.join(HERE, "data", "sf_2000")
# our query name -> the authors' file in blendsql_queries/
QUERIES = {f"q{i}": f"Q{i}" for i in range(1, 11)}


def connect():
    """An in-memory DuckDB with the tables the queries read: Reviews, Movies."""
    import duckdb
    con = duckdb.connect(database=":memory:")
    for table in ("Reviews", "Movies"):
        con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM read_csv(?)', [os.path.join(DATA, table + ".csv")])
    return con


def to_rows(name, frame):
    """BlendSQL's result -> the rows movie_common.score takes: the result columns in order, values as text."""
    return [tuple(str(v) for v in r) for r in frame.iter_rows() if not (name == "q8" and r[0] is None)]


def run_one(name, stamp):
    sql = B.query_text(HERE, QUERIES[name])
    out, err, dt, calls, p_tok, c_tok, fresh, used = B.run_query(connect, sql, lambda frame: to_rows(name, frame))
    gold = gt(name)
    P, R, M = score(name, out, gold) if err is None else (0.0, 0.0, 0.0)
    rec = {**B.usage_fields(dt, calls, p_tok, c_tok, fresh, used),
           "n_out": len(out), "n_gold": len(gold), **metric_fields(name, P, R),
           "quality": M, "error": err, "ran_at": stamp}
    raw_entry = {"predicted": [list(x) for x in out][:5000]}
    tag = f"ERR {err}" if err else f"{metric_tag(name, P, R)} quality={M}"
    line = f"{B.usage_text(name, rec)}  n={rec['n_out']}/{rec['n_gold']}  {tag}"
    return rec, raw_entry, line


def main():
    which = sys.argv[1:] or list(QUERIES)
    B.run_suite(HERE, "MOVIE", "sf2000", which, run_one, "macro_quality", "quality")


if __name__ == "__main__":
    main()
