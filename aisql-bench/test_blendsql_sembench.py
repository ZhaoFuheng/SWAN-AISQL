#!/usr/bin/env python3
"""The BlendSQL SemBench runners (MOVIE/blendsql_movie.py, ECOMM/blendsql_ecomm.py, MMQA/blendsql_mmqa.py,
blendsql_common.py), checked offline against a local stand-in for the model endpoint:

  - every query file is byte-identical to the BlendSQL authors' file of the same name (ECOMM's Q12 and Q14 but for
    the table name on the columns one call passes to the model), and a folder holds exactly their files (needs
    their repository: BLENDSQL_UPSTREAM_QUERIES, or the default location below)
  - every query of the three suites runs on this repository's data without an error, and what the runner hands
    to its suite's scorer is taken by that scorer, which returns numbers
  - the rows a runner makes of BlendSQL's result have the form of the suite's ground truth: the ground truth,
    written the way BlendSQL returns it, scores 1.0
  - an image reaches the model as an attached image, and no request text holds a local image path
  - a prompt reaches the model as BlendSQL writes it, its built-in example included; the engine is BlendSQL
    at its defaults
  - a query that raises is recorded as failed with quality 0 and with what it had sent
  - a query's requests do not depend on Python's hash seed (a replay needs the same requests in every process)

The stand-in answers 'True' to a yes/no question, the first option when options are listed, else a short fixed
answer of the asked type. Filters therefore pass every row and the larger queries send tens of thousands of
requests (about 70,000 in all, at most 400 a second), so the whole file takes several minutes.

Run: <python with blendsql> -m pytest -q -p no:cacheprovider aisql-bench/test_blendsql_sembench.py
(or <python with blendsql> test_blendsql_sembench.py). Tests that need blendsql, duckdb or a suite's data folder
are skipped when those are missing.
"""
import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = os.environ.get("BLENDSQL_UPSTREAM_QUERIES", os.path.expanduser(
    "~/.cache/swan-aisql-scratch/upstream_20261211/play-by-the-type-rules/sembench/src/queries"))
SUITES = {  # suite -> (runner, the data it needs, the authors' folder, our query names)
    "MOVIE": ("blendsql_movie.py", ("data/sf_2000/Reviews.csv", "data/sf_2000/Movies.csv", "gold"), "movie",
              [f"q{i}" for i in range(1, 11)]),
    "ECOMM": ("blendsql_ecomm.py", ("data/sf_500/styles_details.parquet", "data/sf_500/image_mapping.parquet",
                                    "data/sf_500/images", "ground_truth"), "ecomm",
              [f"q{i}" for i in range(1, 15)]),
    "MMQA": ("blendsql_mmqa.py", ("files/mmqa/data/sf_200/thalamusdb_images.csv", "files/mmqa/data/sf_200/images",
                                  "ground_truth"), "mmqa",
             ["q1", "q2a", "q2b", "q3a", "q3f", "q4", "q5", "q6a", "q6b", "q6c", "q7"]),
}
# the queries that hand an image to the model
IMAGE_QUERIES = {"ECOMM": {"q2", "q4", "q6", "q8", "q9", "q10", "q11", "q12", "q13", "q14"},
                 "MMQA": {"q2a", "q2b", "q7"}}
# the queries BlendSQL may leave early (a LIMIT): requests in flight are dropped, so the two counts can differ
EARLY_EXIT = {"MOVIE": {"q1", "q2", "q5", "q6"}}


class Skipped(Exception):
    pass


def skip(why):
    """Leave the running test: a skip under pytest, a printed note when the file is run as a script."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(why)
    raise Skipped(why)


# ---- the stand-in for the model endpoint ----------------------------------------------------------------------

def answer(text):
    """The stand-in's answer to one prompt, told apart by what BlendSQL 0.1.27 writes into the prompt (through its
    OpenAI class a request carries no grammar and no response format, only the prompt)."""
    if "Output 'True' if the context satisfies the filter condition" in text:
        return "True"
    options = re.findall(r"\nOPTIONS:\n(\[.*\])\n", text)
    if options:                                               # the last list: the built-in example has one of its own
        return str(ast.literal_eval(options[-1])[0])
    if "list[str]" in text:  # the instruction's "valid Python `list[str]`", or MMQA Q4's question, cast to VARCHAR[]
        return '["stub one", "stub two"]'
    if "valid Python `list[int]`" in text:
        return "[1, 2]"
    if "valid Python `int`" in text:
        return "3"
    if "valid Python `float`" in text:
        return "0.5"
    if "formatted `YYYY-MM-DD`" in text:
        return "2000-01-01"
    if '"id": <product id>' in text:  # ECOMM Q12 asks for a JSON object about the product in the context
        product = re.search(r'"id": "?(\d+)', text.split("CONTEXT:", 1)[-1])
        return json.dumps({"id": int(product.group(1)) if product else 0, "brand": "stub", "category": "apparel"})
    return "stub"


PRICED = ("prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens")
WRITTEN_FROM = 256    # the stand-in reports a prompt of that many tokens or more as a cache write


class Stub:
    """An OpenAI-compatible endpoint on a free local port: /v1/chat/completions (streamed or not) and the cache
    proxy's /cache/stats, with the proxy's counts of the tokens it returned. It keeps counts and a digest of what it was sent, never the request bodies. It answers
    at most `max_rate` requests a second, since every request arrives on a connection of its own."""

    def __init__(self, max_rate=400):
        self.lock = threading.Lock()
        self.max_rate, self.next_slot, self.busy = max_rate, 0.0, 0
        self.reply = answer
        self.reset()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, body, content_type):
                # the reply ends the connection from this side: BlendSQL's client opens one connection per
                # streamed request and closes it itself otherwise, which keeps its local port busy for 30 s
                self.close_connection = True
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # BlendSQL dropped the request: it had its LIMIT

            def do_GET(self):
                if self.path.startswith("/cache/stats"):
                    with stub.lock:
                        stats = {"hits": stub.calls, "misses": 0, "in_flight": stub.busy, "no_usage": 0, **stub.served}
                    self._send(json.dumps(stats).encode(), "application/json")
                else:
                    self.send_error(404)

            def do_POST(self):
                with stub.lock:
                    stub.busy += 1
                try:
                    raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    if self.path.endswith("/chat/completions"):
                        self.answer(raw)
                    else:
                        self.send_error(404)
                finally:
                    with stub.lock:
                        stub.busy -= 1

            def answer(self, raw):
                request = json.loads(raw)
                text = stub.note(raw, request)      # counted when it arrives, answered when its turn comes
                stub.pace()
                reply = stub.reply(text)
                usage = {"prompt_tokens": max(1, len(text) // 4), "completion_tokens": 1}
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                # a long prompt is reported as written to the provider's prompt cache, all but its last tokens
                written = usage["prompt_tokens"] - 3 if usage["prompt_tokens"] >= WRITTEN_FROM else 0
                usage["prompt_tokens_details"] = {"cached_tokens": 0, "cache_write_tokens": written}
                with stub.lock:   # counted as the cache proxy counts: every answer, when it is returned
                    for kind, n in zip(PRICED, (usage["prompt_tokens"], 0, written, usage["completion_tokens"])):
                        stub.served[kind] += n
                head = {"id": "stub", "created": 0, "model": request.get("model", "stub")}
                if request.get("stream"):
                    head["object"] = "chat.completion.chunk"
                    said = {"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}
                    chunks = [{**head, "choices": [said]},
                              {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
                    if (request.get("stream_options") or {}).get("include_usage"):
                        chunks.append({**head, "choices": [], "usage": usage})
                    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                    self._send(body.encode(), "text/event-stream")
                else:
                    message = {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                    self._send(json.dumps({**head, "object": "chat.completion", "usage": usage,
                                           "choices": [message]}).encode(), "application/json")

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 256

            def handle_error(self, request, client_address):
                pass  # a connection BlendSQL closed early

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def reset(self, forbidden=()):
        """Start counting anew. `forbidden`: texts that no request's text may hold (local image folders)."""
        with self.lock:
            self.forbidden = tuple(forbidden)
            self.calls = self.image_calls = self.images = self.text_chars = 0
            self.leaks = self.one_shot = self.not_data_url = self.streamed = 0
            self.digest = 0          # the sum of the bodies' SHA-256: the same requests in any order give the same
            self.served = dict.fromkeys(PRICED, 0)   # the tokens of the answers returned, by price class
            self.first_text = None   # one request's text, for a look at the prompt

    def settle(self, quiet=0.2, limit=30.0):
        """Wait until no request is being handled any more: the requests BlendSQL dropped at a LIMIT are still
        on their way when its query ends, and belong to that query."""
        end, since = time.monotonic() + limit, None
        while time.monotonic() < end:
            with self.lock:
                idle = self.busy == 0
            now = time.monotonic()
            since = (since or now) if idle else None
            if since is not None and now - since >= quiet:
                return
            time.sleep(0.02)

    def pace(self):
        """Wait for this request's turn: one every 1 / max_rate seconds."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + 1.0 / self.max_rate
        if slot > now:
            time.sleep(slot - now)

    def note(self, raw, request):
        """Count one request; -> its text."""
        texts, images, bad = [], 0, 0
        for message in request.get("messages", []):
            content = message.get("content")
            if isinstance(content, str):
                texts.append(content)
                continue
            for part in content or []:
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    images += 1
                    bad += not part["image_url"]["url"].startswith("data:image/")
        text = "\n".join(texts)
        value = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        with self.lock:
            self.calls += 1
            self.image_calls += images > 0
            self.images += images
            self.text_chars += len(text)
            self.leaks += any(f in text for f in self.forbidden)
            self.one_shot += "An example is shown below" in text
            self.not_data_url += bad
            self.streamed += bool(request.get("stream"))
            self.digest = (self.digest + value) % (1 << 256)
            if self.first_text is None:
                self.first_text = text
        return text

    def counts(self):
        with self.lock:
            return {"calls": self.calls, "image_calls": self.image_calls, "images": self.images,
                    "text_chars": self.text_chars, "leaks": self.leaks, "one_shot": self.one_shot,
                    "not_data_url": self.not_data_url, "streamed": self.streamed, "digest": f"{self.digest:064x}",
                    "served": dict(self.served)}


# ---- a runner against the stand-in ----------------------------------------------------------------------------

_STATE = {}


def stub():
    if "stub" not in _STATE:
        _STATE["stub"] = Stub()
    return _STATE["stub"]


def have(*modules):
    for module in modules:
        if importlib.util.find_spec(module) is None:
            skip(f"needs the {module} module")


def needs(suite):
    """Skip unless blendsql, duckdb and the suite's data are here."""
    have("blendsql", "duckdb", "polars")
    missing = [d for d in SUITES[suite][1] if not os.path.exists(os.path.join(HERE, suite, d))]
    if missing:
        skip(f"needs {suite}/{missing[0]}")


def runner(suite):
    """A suite's runner as a module (its main() is not run), talking to the stand-in."""
    if suite not in _STATE:
        os.environ["AI_PROXY_URL"] = stub().url     # blendsql_common reads it when it is first imported
        folder = os.path.join(HERE, suite)
        sys.path.insert(0, folder)
        try:
            spec = importlib.util.spec_from_file_location(f"blendsql_{suite.lower()}_under_test",
                                                          os.path.join(folder, SUITES[suite][0]))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(folder)
        assert module.B.PROXY == stub().url, "the runners must talk to the stand-in only"
        _STATE[suite] = module
    return _STATE[suite]


def image_folder(suite):
    """The folder a suite's image paths start with, or None for a suite without images."""
    module = runner(suite)
    if suite == "ECOMM":
        return module.IMAGES
    return os.path.join(module.DATA, "images") if suite == "MMQA" else None


def run_on_stub(suite, name):
    """One query through the runner's own path (fresh connection and engine, timed execute, rows for the scorer)
    -> (the runner's record, its raw entry, what the stand-in was sent, BlendSQL's result: columns and rows)."""
    module = runner(suite)
    folder = image_folder(suite)
    stub().settle()
    stub().reset(forbidden=[folder] if folder else [])
    result, to_rows = {}, module.to_rows

    def seen(query, frame):
        result.update(columns=list(frame.columns), rows=frame.height)
        return to_rows(query, frame)
    module.to_rows = seen
    try:
        record, raw, _ = module.run_one(name, "test")
    finally:
        module.to_rows = to_rows
    return record, raw, stub().counts(), result


# ---- the query files ------------------------------------------------------------------------------------------

# BlendSQL 0.1.30 does not parse these two files as written: the columns of one LLMMap call carry the name of the
# CTE they come from. (suite, file) -> (the prefix added, how many times); taking the prefix out gives the authors' file.
QUALIFIED = {("ECOMM", "Q12.sql"): (b"joined_style_details.", 4), ("ECOMM", "Q14.sql"): (b"candidates.", 2)}


def check_files(suite):
    ours = os.path.join(HERE, suite, "blendsql_queries")
    theirs = os.path.join(UPSTREAM, SUITES[suite][2], "blendsql")
    files = sorted(f for f in os.listdir(ours) if f != "SOURCE.md")       # the names as the folder spells them
    assert sorted(runner(suite).QUERIES) == sorted(SUITES[suite][3])
    assert files == sorted(f + ".sql" for f in runner(suite).QUERIES.values()), files
    source = open(os.path.join(ours, "SOURCE.md")).read()
    edited = sorted(f for s, f in QUALIFIED if s == suite)
    for said in ("https://github.com/CapitalOne-Research/play-by-the-type-rules", "6e1b360", "Apache",
                 f"sembench/src/queries/{SUITES[suite][2]}/blendsql",
                 *([f"`{f}`" for f in edited] or ["unmodified"])):
        assert said in source, said
    if not os.path.isdir(theirs):
        skip(f"needs the authors' queries at {theirs}")
    assert files == sorted(os.listdir(theirs)), (files, sorted(os.listdir(theirs)))
    for f in files:
        with open(os.path.join(ours, f), "rb") as a, open(os.path.join(theirs, f), "rb") as b:
            mine, authors = a.read(), b.read()
        if (suite, f) in QUALIFIED:
            prefix, times = QUALIFIED[(suite, f)]
            assert mine.count(prefix) == times and prefix not in authors, f
            mine = mine.replace(prefix, b"")
        assert mine == authors, f"{suite}/blendsql_queries/{f} differs from the authors' file"


def test_movie_query_files_are_the_authors():
    check_files("MOVIE")


def test_ecomm_query_files_are_the_authors():
    check_files("ECOMM")


def test_mmqa_query_files_are_the_authors():
    check_files("MMQA")


# ---- every query runs on our data and is scored ---------------------------------------------------------------

def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


MOVIE_WIDTH = {"q1": 1, "q2": 1, "q3": 1, "q4": 1, "q5": 3, "q6": 3, "q7": 3, "q8": 2, "q9": 2, "q10": 2}


def check_shape(suite, name, predicted):
    """The rows handed to the scorer have the form the suite's other runners hand it."""
    if suite == "MOVIE":
        assert all(len(r) == MOVIE_WIDTH[name] and all(isinstance(v, str) for v in r) for r in predicted)
    elif suite == "ECOMM":
        if name in runner(suite).ARI_QUERIES:
            assert all(len(r) == 2 and all(isinstance(v, str) for v in r) for r in predicted)
        else:
            assert all(isinstance(r, str) for r in predicted)
            if name == "q12":
                assert all(list(json.loads(r)) == ["id", "brand", "category"] and " " not in r for r in predicted)
    else:
        width = {"q2a": 2, "q2b": 3, "q4": 2, "q7": 2}.get(name)
        if width is None:
            assert all(isinstance(r, str) for r in predicted)
        else:
            assert all(len(r) == width for r in predicted)
        if name in ("q2a", "q2b", "q7"):
            assert all(os.sep not in r[1] and r[1].endswith((".png", ".jpg")) for r in predicted)
        if name in ("q2a", "q2b"):
            assert all(isinstance(r[0], int) for r in predicted)


def check_query(suite, name):
    needs(suite)
    record, raw, sent, result = run_on_stub(suite, name)
    assert record["error"] is None, record["error"]
    quality = record["f1"] if suite == "MMQA" else record["quality"]
    assert is_number(quality) and 0.0 <= quality <= 1.0, quality
    metrics = [k for k in ("precision", "recall", "value", "rel_err") if k in record]
    assert len(metrics) == 2 and all(is_number(record[k]) for k in metrics), record
    assert is_number(record["latency_s"]) and is_number(record["cost_usd"]) and record["llm_calls_fresh"] == 0
    # the cost is the list price of the tokens the stand-in returned, by price class: every answer, also one
    # BlendSQL no longer waited for, which its own token count leaves out
    priced = {kind: record[kind] for kind in PRICED}
    assert priced == sent["served"] and priced["prompt_tokens"] > 0, (priced, sent["served"])
    assert record["cost_usd"] == runner(suite).B.runner_common.cost(runner(suite).B.MODEL, priced)
    own = record["tokens"]
    if name in EARLY_EXIT.get(suite, ()):
        assert 0 < own <= priced["prompt_tokens"] + priced["completion_tokens"]
    else:
        assert own == priced["prompt_tokens"] + priced["completion_tokens"], (own, priced)
    assert record["n_out"] >= len(raw["predicted"]) > 0 or result["rows"] == 0
    check_shape(suite, name, raw["predicted"])
    assert sent["calls"] > 0 and sent["streamed"] == sent["calls"]
    if name in EARLY_EXIT.get(suite, ()):
        assert 0 < record["llm_calls"] <= sent["calls"] + 60     # dropped requests may not have reached the stand-in
    else:
        assert record["llm_calls"] == sent["calls"], (record["llm_calls"], sent["calls"])
    assert sent["leaks"] == 0, "a request's text holds the local image folder"
    assert sent["not_data_url"] == 0, "an image was not attached as a data URL"
    assert (sent["image_calls"] > 0) == (name in IMAGE_QUERIES.get(suite, ())), sent
    return record, raw, sent, result


def _query_test(suite, name):
    def test():
        check_query(suite, name)
    test.__name__ = f"test_{suite.lower()}_{name}_runs_and_is_scored"
    return test


for _suite, (_, _, _, _names) in SUITES.items():
    for _name in _names:
        globals()[f"test_{_suite.lower()}_{_name}_runs_and_is_scored"] = _query_test(_suite, _name)


# ---- the rows a runner makes of BlendSQL's result -------------------------------------------------------------

def frame(**columns):
    import polars as pl
    return pl.DataFrame(columns, strict=False)


def test_movie_ground_truth_as_blendsql_returns_it_scores_one():
    """The ground truth in the columns and types of each query's result (ids as integers, a count as an integer,
    a score as a number) is scored 1.0."""
    needs("MOVIE")
    m = runner("MOVIE")
    for name in SUITES["MOVIE"][3]:
        gold = m.gt(name)
        if name in ("q1", "q2"):
            got = frame(reviewId=[int(r[0]) for r in gold])
        elif name == "q3":
            got = frame(positive_review_counts=[int(gold[0][0])])
        elif name == "q4":
            got = frame(positive_reviews_ratio=[float(gold[0][0])])
        elif name in ("q5", "q6", "q7"):
            pairs = {(r[0], *sorted(r[1:3])): r for r in gold}    # a pair once: the scorer counts distinct pairs
            pairs = list(pairs.values())
            got = frame(id1=[r[0] for r in pairs], reviewId1=[int(r[1]) for r in pairs],
                        reviewId2=[int(r[2]) for r in pairs])
        elif name == "q8":
            got = frame(sentiment_label=[r[0] for r in gold] + [None], count=[int(r[1]) for r in gold] + [3])
        elif name == "q9":
            got = frame(reviewId=[int(r[0]) for r in gold], reviewScore=[float(r[1]) for r in gold])
        else:
            got = frame(movieId=[r[0] for r in gold], movieScore=[float(r[1]) for r in gold])
        rows = m.to_rows(name, got)
        check_shape("MOVIE", name, rows)
        assert m.score(name, rows, gold)[2] == 1.0, (name, m.score(name, rows, gold))
    # q8: a group without a label is not a label of its own
    assert m.to_rows("q8", frame(sentiment_label=["POSITIVE", None], count=[14, 2])) == [("POSITIVE", "14")]


def test_ecomm_ground_truth_as_blendsql_returns_it_scores_one():
    """Ids as integers (styles_details.id) or text (image_mapping.id), q12's answer as the object BlendSQL parses."""
    needs("ECOMM")
    m = runner("ECOMM")
    for name in SUITES["ECOMM"][3]:
        gold = m.gt(name)
        if name in m.ARI_QUERIES:
            got = frame(id=[int(i) for i, _ in gold], category=[c for _, c in gold])
        elif name == "q12":
            got = frame(id=[json.loads(g) for g in gold])
        elif name in ("q1", "q14"):
            got = frame(id=[int(g) for g in gold])
        else:
            got = frame(id=list(gold))
        rows = m.to_rows(name, got)
        check_shape("ECOMM", name, rows)
        assert rows and m.score(name, rows, gold) == (1.0, 1.0, 1.0), (name, m.score(name, rows, gold))


def test_ecomm_q12_answer_in_the_ground_truths_text_form():
    needs("ECOMM")
    m = runner("ECOMM")
    gold = '{"id":10579,"brand":"puma","category":"apparel"}'
    assert gold in m.gt("q12")
    assert m.json_id({"id": 10579, "brand": "puma", "category": "apparel"}) == gold
    assert m.json_id({"category": "apparel", "brand": "puma", "id": 10579}) == gold            # any key order
    assert m.json_id('{"id": 10579, "brand": "puma", "category": "apparel"}') == gold          # as JSON text
    assert m.json_id({"id": "10579", "brand": "puma", "category": "apparel"}) != gold          # the id is a number
    assert m.json_id({"id": 10579, "brand": "puma", "category": "apparel", "x": 1}) != gold    # nothing is dropped
    assert m.json_id({"id": 10579, "brand": None, "category": "apparel"}) == gold.replace('"puma"', "null")
    assert m.json_id(None) == "None" and m.json_id("no json") == "no json"


def test_ecomm_image_paths_are_the_files():
    needs("ECOMM")
    m = runner("ECOMM")
    rows = m.connect().execute("SELECT id, filename, local_image_path FROM image_mapping").fetchall()
    assert len(rows) == 500
    for _, filename, path in rows:
        assert path == os.path.join(m.IMAGES, filename) and os.path.isabs(path) and os.path.isfile(path), path


def test_mmqa_ground_truth_as_blendsql_returns_it_scores_one():
    """Image paths instead of file names, and q4 as one row per genre with its titles joined by ', '."""
    needs("MMQA")
    m = runner("MMQA")
    images = os.path.join(m.DATA, "images")
    for name in SUITES["MMQA"][3]:
        gold = m.SWAN_QUERIES[name][2]()
        if name == "q1":
            got = frame(director=list(gold))
        elif name == "q2a":
            got = frame(ID=[a for a, _ in gold], local_image_path=[os.path.join(images, b) for _, b in gold])
        elif name == "q2b":
            got = frame(ID=[a for a, _, _ in gold], local_image_path=[os.path.join(images, b) for _, b, _ in gold],
                        color=[c for _, _, c in gold])
        elif name in ("q3a", "q3f"):
            got = frame(title=list(gold))
        elif name == "q4":
            genres = sorted({g for g, _ in gold})
            got = frame(genre=genres, movies_in_genre=[", ".join(t for g, t in gold if g == genre) for genre in genres])
        elif name == "q5":
            got = frame(actor=list(gold))
        elif name in ("q6a", "q6b", "q6c"):
            got = frame(Airlines=list(gold))
        else:
            got = frame(Airlines=[a for a, _ in gold], local_image_path=[os.path.join(images, b) for _, b in gold])
        rows = m.to_rows(name, got)
        check_shape("MMQA", name, rows)
        assert rows and m.prf(rows, gold) == (1.0, 1.0, 1.0), (name, m.prf(rows, gold))


def test_mmqa_joined_titles_are_split_into_the_tables_titles():
    needs("MMQA")
    m = runner("MMQA")
    split = m.split_titles
    assert split("Bachelorette, 3, 2, 1... Frankie Go Boom, Queens of Country") == \
        ["Bachelorette", "3, 2, 1... Frankie Go Boom", "Queens of Country"]
    assert split("3, 2, 1... Frankie Go Boom") == ["3, 2, 1... Frankie Go Boom"]
    assert split("My Best Friend's Girl, no such title, Cobweb") == ["My Best Friend's Girl", "no such title", "Cobweb"]
    assert split("") == []
    every = list(m.titles())
    assert split(", ".join(every)) == every


def test_mmqa_image_paths_are_the_files_the_ground_truth_names():
    needs("MMQA")
    m = runner("MMQA")
    paths = [r[0] for r in m.connect().execute("SELECT local_image_path FROM images").fetchall()]
    assert len(paths) == 200 and all(os.path.isabs(p) and os.path.isfile(p) for p in paths)
    names = {m.image_name(p) for p in paths}
    assert len(names) == 200
    for name in ("q2a", "q2b", "q7"):
        assert {row[1] for row in m.SWAN_QUERIES[name][2]()} <= names


# ---- the engine -----------------------------------------------------------------------------------------------

def test_engine_is_blendsql_at_its_defaults_and_sends_nothing_when_built():
    needs("MOVIE")
    m = runner("MOVIE")
    stub().reset()
    con = m.connect()
    engine, llm = m.B.make_engine(con)
    assert stub().counts()["calls"] == 0                      # no warm-up queries
    assert sorted(i.__name__ for i in engine.ingredients) == ["LLMJoin", "LLMMap", "LLMQA"]
    assert all(getattr(engine, option) is True for option in (
        "infer_gen_constraints", "enable_constrained_decoding", "enable_cascade_filter", "enable_early_exit",
        "enable_early_deduplication"))
    assert os.environ["BLENDSQL_DETERMINISTIC"] == "1" and os.environ["BLENDSQL_ASYNC_LIMIT"] == m.B.CONC
    assert llm.caching is False and llm.model_name_or_path == m.B.MODEL
    async def base_url():                                     # BlendSQL builds its client inside the running event loop
        return str(llm.client.base_url)
    assert asyncio.run(base_url()).rstrip("/") == stub().url + "/v1"
    assert sorted(t for (t,) in con.execute("SHOW TABLES").fetchall()) == ["Movies", "Reviews"]


def test_the_request_is_the_one_blendsql_itself_sends():
    needs("MOVIE")
    m = runner("MOVIE")
    from blendsql import BlendSQL
    from blendsql.db import DuckDB
    from blendsql.models import OpenAI
    query = "SELECT COUNT(*) FROM Movies WHERE id = 'taken_3' AND {{LLMMap('Is this a thriller?', title)}} = TRUE"
    stub().reset()
    BlendSQL(DuckDB(m.connect()), model=OpenAI(m.B.MODEL, api_key="sk-test", base_url=m.B.PROXY + "/v1")).execute(query)
    plain, its_text = stub().counts(), stub().first_text
    assert plain["calls"] == 1 and plain["one_shot"] == 1     # BlendSQL's prompt carries its built-in example
    stub().reset()
    m.B.make_engine(m.connect())[0].execute(query)
    ours, text = stub().counts(), stub().first_text
    assert ours == plain and text == its_text                 # the same request body, byte for byte
    assert "San Jose" in text
    assert text.endswith('QUESTION:\nIs this a thriller?\n\nCONTEXT:\n{"title": "Taken 3"}\n\nANSWER:\n')


def test_a_query_that_raises_is_a_failed_query_with_what_it_sent():
    needs("MMQA")
    m = runner("MMQA")
    stub().reply = lambda text: "True" if "Output 'True'" in text else "no list"   # Q4 casts the answer to VARCHAR[]
    try:
        record, raw, sent, _ = run_on_stub("MMQA", "q4")
    finally:
        stub().reply = answer
    assert record["error"].startswith("blendsql: ConversionException"), record["error"]
    assert (record["precision"], record["recall"], record["f1"]) == (0.0, 0.0, 0.0)
    assert record["n_out"] == 0 and raw["predicted"] == []
    assert record["llm_calls"] == sent["calls"] == 24 and record["tokens"] > 0
    # a query that cannot start is failed too
    text, m.B.query_text = m.B.query_text, lambda here, name: "SELECT nothing FROM no_such_table"
    try:
        record, _, sent, _ = run_on_stub("MMQA", "q1")
    finally:
        m.B.query_text = text
    assert record["error"].startswith("blendsql: ") and record["f1"] == 0.0
    assert record["llm_calls"] == sent["calls"] == 0


# ---- the same requests in every process -----------------------------------------------------------------------

# options; a struct and four arguments; images; two columns
SEED_CHECK = ("MOVIE:q8", "ECOMM:q12", "MMQA:q2b", "MMQA:q6a")


def digests(pairs):
    out = {}
    for pair in pairs:
        suite, name = pair.split(":")
        record, _, sent, _ = run_on_stub(suite, name)
        out[pair] = [record["error"], sent["calls"], sent["digest"]]
    return out


def test_requests_do_not_depend_on_the_hash_seed():
    for suite in ("MOVIE", "ECOMM", "MMQA"):
        needs(suite)
    seen = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        env.pop("AI_PROXY_URL", None)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "digests", *SEED_CHECK],
                           env=env, capture_output=True, text=True, timeout=1800)
        assert p.returncode == 0, p.stderr[-2000:]
        seen.append(json.loads(p.stdout.strip().splitlines()[-1]))
    assert seen[0] == seen[1], seen
    assert all(error is None and calls > 0 for error, calls, _ in seen[0].values()), seen[0]


if __name__ == "__main__":
    if sys.argv[1:2] == ["digests"]:
        print(json.dumps(digests(sys.argv[2:])))
        sys.exit(0)
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            try:
                f()
                print("ok", n)
            except Skipped as why:
                print(f"ok {n}   (skipped: {why})")
