#!/usr/bin/env python3
"""BlendSQL on SemBench ECOMM sf_500 -- the BlendSQL authors' fourteen queries (blendsql_queries/Q1..Q14.sql,
unmodified; see blendsql_queries/SOURCE.md), on an in-memory DuckDB holding this folder's sf_500 parquet files as
the tables the queries read, through the same proxy, model, concurrency and metrics (ecomm_common) as
swan_ecomm.py and lotus_ecomm.py. Engine set-up, timing and accounting: ../blendsql_common.py.

Tables: `styles_details` is styles_details.parquet as it is (nested columns kept: the queries read
masterCategory.typeName, productDescriptors.description.value, ...). `image_mapping` is image_mapping.parquet
(id, filename, link) plus `local_image_path`, the absolute path of the image file under data/sf_500/images/.
BlendSQL attaches a value that ends in an image extension as the image itself, so the path is not part of a prompt.

What is scored is each query's `id` column as text (with `category` for the categorization queries q3-q6), the
form ecomm_common.score takes from the other runners. Q12 answers one JSON object per product; it is written the
way the ground truth writes it: {"id":10579,"brand":"puma","category":"apparel"}.

  run:  <python with blendsql> blendsql_ecomm.py [q1 q2 ...]      (SWAN_bench/.venv has it)
  env:  AI_PROXY_URL (:4001), AI_MODEL (gpt-5.6-luna), AI_MAX_CONCURRENCY (20), SWAN_TAG
"""
import json
import os
import sys

from ecomm_common import ARI_QUERIES, gt, score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import blendsql_common as B  # noqa: E402 -- aisql-bench/blendsql_common.py

DATA = os.path.join(HERE, "data", "sf_500")
IMAGES = os.path.join(DATA, "images")
# our query name -> the authors' file in blendsql_queries/
QUERIES = {f"q{i}": f"Q{i}" for i in range(1, 15)}
JSON_KEYS = ("id", "brand", "category")  # the key order of q12's ground truth


def connect():
    """An in-memory DuckDB with the tables the queries read: styles_details, image_mapping."""
    import duckdb
    con = duckdb.connect(database=":memory:")
    con.execute("CREATE TABLE styles_details AS SELECT * FROM read_parquet(?)",
                [os.path.join(DATA, "styles_details.parquet")])
    con.execute("CREATE TABLE image_mapping AS SELECT *, ? || filename AS local_image_path FROM read_parquet(?)",
                [IMAGES + os.sep, os.path.join(DATA, "image_mapping.parquet")])
    return con


def json_id(value):
    """One q12 answer in the ground truth's text form. A JSON object keeps its values and is written without
    spaces, keys in the ground truth's order (others after them); anything else is its text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if not isinstance(value, dict):
        return str(value)
    ordered = {k: value[k] for k in JSON_KEYS if k in value}
    ordered.update((k, v) for k, v in value.items() if k not in ordered)
    return json.dumps(ordered, separators=(",", ":"), ensure_ascii=False)


def to_rows(name, frame):
    """BlendSQL's result -> what ecomm_common.score takes: (id, category) pairs for q3-q6, else the ids."""
    ids = frame.get_column("id").to_list()
    if name in ARI_QUERIES:
        return [(str(i), str(c)) for i, c in zip(ids, frame.get_column("category").to_list())]
    if name == "q12":
        return [json_id(v) for v in ids]
    return [str(i) for i in ids]


def run_one(name, stamp):
    sql = B.query_text(HERE, QUERIES[name])
    out, err, dt, calls, p_tok, c_tok, fresh, used = B.run_query(connect, sql, lambda frame: to_rows(name, frame))
    gold = gt(name)
    P, R, M = score(name, out, gold) if err is None else (0.0, 0.0, 0.0)
    metric = "ari" if name in ARI_QUERIES else "f1"
    rec = {**B.usage_fields(dt, calls, p_tok, c_tok, fresh, used),
           "n_out": len(out), "n_gold": len(gold), "precision": P, "recall": R,
           "metric": metric, "quality": M, "error": err, "ran_at": stamp}
    raw_entry = {"predicted": [list(x) if isinstance(x, tuple) else x for x in out][:3000],
                 "gold": [list(x) if isinstance(x, tuple) else x for x in gold][:3000]}
    tag = f"ERR {err}" if err else f"P={P} R={R} {metric}={M}"
    line = f"{B.usage_text(name, rec)}  n={rec['n_out']}/{rec['n_gold']}  {tag}"
    return rec, raw_entry, line


def main():
    which = sys.argv[1:] or list(QUERIES)
    B.run_suite(HERE, "ECOMM", "sf500", which, run_one, "macro_quality", "quality")


if __name__ == "__main__":
    main()
