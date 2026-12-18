#!/usr/bin/env python3
"""BlendSQL on SemBench MMQA sf_200 -- the BlendSQL authors' eleven queries (blendsql_queries/Q1.sql .. Q7.sql,
unmodified; see blendsql_queries/SOURCE.md), on an in-memory DuckDB holding this folder's sf_200 CSVs as the
tables the queries read, through the same proxy, model, concurrency, ground truth and precision/recall/F1 as
swan_mmqa.py and lotus_mmqa.py. Engine set-up, timing and accounting: ../blendsql_common.py.

Tables: the five CSV tables as setup.sql loads them, and `images(local_image_path)`, the absolute path of every
image listed in thalamusdb_images.csv. BlendSQL attaches a value that ends in an image extension as the image
itself, so the path is not part of a prompt.

What is scored has the form swan_mmqa.py scores for the same query: the named column's values (q1, q3, q5, q6);
(ID, image file name[, color]) for q2a/q2b and (Airlines, image file name) for q7, the file name taken from the
path BlendSQL returns; (genre, title) pairs for q4, whose rows carry one genre with its titles joined by ', '.

  run:  <python with blendsql> blendsql_mmqa.py [q1 q2a ...]      (SWAN_bench/.venv has it)
  env:  AI_PROXY_URL (:4001), AI_MODEL (gpt-5.6-luna), AI_MAX_CONCURRENCY (20), SWAN_TAG
"""
import csv
import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import blendsql_common as B  # noqa: E402 -- aisql-bench/blendsql_common.py
# the suite's ground truth, its form per query and its scorer are the SWAN runner's
from swan_mmqa import QUERIES as SWAN_QUERIES, prf  # noqa: E402

DATA = os.path.join(HERE, "files", "mmqa", "data", "sf_200")
TABLES = ("ben_piazza", "ben_piazza_text_data", "lizzy_caplan_text_data", "tampa_international_airport", "ap_warrior")
# our query name (the suite's) -> the authors' file in blendsql_queries/
QUERIES = {"q1": "Q1", "q2a": "Q2a", "q2b": "Q2b", "q3a": "Q3a", "q3f": "Q3f", "q4": "Q4", "q5": "Q5",
           "q6a": "Q6a", "q6b": "Q6b", "q6c": "Q6c", "q7": "Q7"}


def image_paths():
    """The absolute path of every image in thalamusdb_images.csv, in file order (image_filepath is relative to
    this folder)."""
    with open(os.path.join(DATA, "thalamusdb_images.csv"), newline="") as f:
        return [os.path.normpath(os.path.join(HERE, r["image_filepath"])) for r in csv.DictReader(f)]


@functools.lru_cache(maxsize=None)
def titles():
    """The titles of lizzy_caplan_text_data, longest first."""
    with open(os.path.join(DATA, "lizzy_caplan_text_data.csv"), newline="") as f:
        return tuple(sorted({r["title"] for r in csv.DictReader(f)}, key=lambda t: (-len(t), t)))


def connect():
    """An in-memory DuckDB with the tables the queries read: the five CSV tables and images."""
    import duckdb
    con = duckdb.connect(database=":memory:")
    for table in TABLES:
        con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM read_csv(?, header=true)',
                    [os.path.join(DATA, table + ".csv")])
    con.execute("CREATE TABLE images (local_image_path VARCHAR)")
    con.executemany("INSERT INTO images VALUES (?)", [(p,) for p in image_paths()])
    return con


def split_titles(joined):
    """STRING_AGG(title, ', ') back into its titles. A title can hold ', ' itself ('3, 2, 1... Frankie Go Boom'),
    so the text is read title by title against the table's titles, longest first; text that starts no title is
    cut at the next ', '."""
    out, at = [], 0
    while at < len(joined):
        title = next((t for t in titles() if joined.startswith(t, at)
                      and (at + len(t) == len(joined) or joined.startswith(", ", at + len(t)))), None)
        if title is None:
            end = joined.find(", ", at)
            title = joined[at:] if end < 0 else joined[at:end]
        out.append(title)
        at += len(title) + 2
    return out


def image_name(path):
    return os.path.basename(path) if isinstance(path, str) else path


def to_rows(name, frame):
    """BlendSQL's result -> the form swan_mmqa.py scores for the same query."""
    col = lambda c: frame.get_column(c).to_list()  # noqa: E731
    if name == "q1":
        return col("director")
    if name == "q2a":
        return list(zip(col("ID"), map(image_name, col("local_image_path"))))
    if name == "q2b":
        return list(zip(col("ID"), map(image_name, col("local_image_path")), col("color")))
    if name in ("q3a", "q3f"):
        return col("title")
    if name == "q4":
        return [(genre, title) for genre, joined in zip(col("genre"), col("movies_in_genre"))
                for title in split_titles(joined or "")]
    if name == "q5":
        return col("actor")
    if name in ("q6a", "q6b", "q6c"):
        return col("Airlines")
    if name == "q7":
        return list(zip(col("Airlines"), map(image_name, col("local_image_path"))))
    raise KeyError(name)


def run_one(name, stamp):
    sql = B.query_text(HERE, QUERIES[name])
    titles()  # read before the clock
    out, err, dt, calls, p_tok, c_tok, fresh, used = B.run_query(connect, sql, lambda frame: to_rows(name, frame))
    gold = SWAN_QUERIES[name][2]()
    P, R, F = prf(out, gold) if err is None else (0.0, 0.0, 0.0)
    rec = {**B.usage_fields(dt, calls, p_tok, c_tok, fresh, used),
           "n_out": len(out), "n_gold": len(gold), "precision": P, "recall": R, "f1": F,
           "error": err, "ran_at": stamp}
    raw_entry = {"predicted": [list(x) if isinstance(x, tuple) else x for x in out],
                 "gold": [list(x) if isinstance(x, tuple) else x for x in gold]}
    tag = f"ERR {err}" if err else f"P={P} R={R} F1={F}"
    line = f"{B.usage_text(name, rec, 5)}  n={rec['n_out']}/{rec['n_gold']}  {tag}"
    return rec, raw_entry, line


def main():
    which = sys.argv[1:] or list(QUERIES)
    B.run_suite(HERE, "MMQA", "sf200", which, run_one, "macro_f1", "f1")


if __name__ == "__main__":
    main()
