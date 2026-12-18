#!/usr/bin/env python3
"""The two rules of runner_common.py, checked offline: every system's cost of one model is counted at one price
list, and a results file holds the results of one configuration.

Run: python3 -m pytest -q -p no:cacheprovider aisql-bench/test_runner_common.py   (or python3 test_runner_common.py)
"""
import glob
import http.server
import json
import math
import os
import re
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner_common  # noqa: E402
import swanbench_meter  # noqa: E402

SUITES = ("MOVIE", "ECOMM", "MMQA", "AGENTBENCH")
#: scripts named like a runner that run no query and write no results file
NOT_RUNNERS = {"eval_agentbench.py", "score_agentbench.py", "translate_to_blendsql.py", "translate_to_sema.py"}


def source(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def raises_exit(call):
    try:
        call()
    except SystemExit as stop:
        return str(stop)
    return None


# ---- prices ----

def test_a_listed_price_is_the_meters_price():
    assert runner_common.TOKEN_PRICES
    for model, per_million in runner_common.TOKEN_PRICES.items():
        per_token = swanbench_meter.PRICES[model]              # (input, cached input, cache write, output)
        assert len(per_million) == len(per_token) == 4, model
        assert all(math.isclose(ours, theirs * 1e6) for ours, theirs in zip(per_million, per_token)), model
        assert runner_common.token_prices(model) == per_million
        assert runner_common.token_prices("openai/" + model) == per_million


def tokens(prompt, cached, written, completion):
    return dict(zip(runner_common.PRICED, (prompt, cached, written, completion)))


def counted(prompt, cached, written, completion, no_usage=0):
    """What a reading of the proxy holds about tokens: the four counts and the answers that had no usage."""
    return {**tokens(prompt, cached, written, completion), runner_common.UNCOUNTED: no_usage}


def test_a_cost_prices_each_of_the_four_kinds_of_token():
    """Cached and cache-write tokens are part of the prompt tokens, and each kind has its own price: the cost is
    the one the meter gives the same usage, which is the cost header's."""
    model = "gpt-5.6-luna"
    assert runner_common.cost(model, tokens(1_000_000, 0, 0, 0)) == 0.20
    assert runner_common.cost(model, tokens(1_000_000, 1_000_000, 0, 0)) == 0.02
    assert runner_common.cost(model, tokens(1_000_000, 0, 1_000_000, 0)) == 0.25
    assert runner_common.cost(model, tokens(0, 0, 0, 1_000_000)) == 1.20
    for prompt, cached, written, completion in ((1047, 0, 1044, 37), (10347, 3840, 0, 12), (5000, 1200, 2400, 310)):
        usage = {"prompt_tokens": prompt, "completion_tokens": completion,
                 "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written}}
        ours = runner_common.cost(model, tokens(prompt, cached, written, completion))
        assert ours == round(swanbench_meter.Meter.price(model, usage), 5), usage
    # an answer recorded with its cost header 0.000306: 1,047 prompt tokens of which 1,044 written, 37 out
    assert runner_common.cost(model, tokens(1047, 0, 1044, 37)) == round(0.000306, 5)


class Proxy:
    """A stand-in for the cache proxy's /cache/stats that answers `stats`, or what `stats()` gives."""
    def __init__(self, stats):
        outer = self
        self.stats = stats

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps(outer.stats() if callable(outer.stats) else outer.stats).encode()
                self.send_response(200 if self.path == "/cache/stats" else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def test_a_query_is_priced_from_the_tokens_the_proxy_returned_while_it_ran():
    counts = {"hits": 7, "misses": 2, "errors": 0, "in_flight": 0, **counted(5000, 100, 2000, 300, no_usage=4)}
    with Proxy(dict(counts)) as proxy:
        before = runner_common.reading(proxy.url)
        assert before == counts
        proxy.stats.update(tokens(5000 + 1047, 100, 2000 + 1044, 300 + 37), hits=8, misses=5)
        after = runner_common.reading(proxy.url + "/")
        used = runner_common.tokens_between(before, after)
        assert used == tokens(1047, 0, 1044, 37)
        assert runner_common.cost("gpt-5.6-luna", used) == 0.00031
        assert runner_common.calls_between(before, after) == 3 and runner_common.calls_between(before, after, "hits") == 1


def test_a_reading_waits_for_the_answers_still_on_their_way():
    """An answer a system no longer waited for is returned, and counted, after its query ended: the reading that
    closes the query is taken when the proxy has no request in flight any more."""
    reads = []

    def draining():                                           # the third reading is the first with nothing in flight
        reads.append(1)
        late = len(reads) >= 3
        return {"hits": 1, "misses": 0, "in_flight": 0 if late else 2, **tokens(900 if late else 500, 0, 0, 9 if late else 5)}

    with Proxy(draining) as proxy:
        got = runner_common.reading(proxy.url)
        assert len(reads) == 3 and got["in_flight"] == 0 and got["prompt_tokens"] == 900, (len(reads), got)
    with Proxy({"hits": 1, "misses": 0, "in_flight": 4, **tokens(500, 0, 0, 5)}) as proxy:
        got = runner_common.reading(proxy.url, wait=0.5)       # never drained: taken as it is when the wait is over
        assert got["in_flight"] == 4 and got["prompt_tokens"] == 500


def test_a_cost_is_not_known_without_the_proxys_four_counts():
    """Another endpoint, or a proxy that does not count cached and cache-write tokens, gives no cost: input and
    output tokens alone would price the query on another basis than the other systems' costs."""
    assert runner_common.reading("http://127.0.0.1:9") == {}             # nothing listens there
    with Proxy({"hits": 7, "misses": 0, "prompt_tokens": 5000, "completion_tokens": 300}) as old:
        two_counts = runner_common.reading(old.url)
        assert two_counts == old.stats and runner_common.calls_between(two_counts, two_counts) == 0
    known, four_counts = counted(10, 0, 0, 1), tokens(10, 0, 0, 1)        # the second: no count of unread usages
    assert runner_common.tokens_between(known, known) == tokens(0, 0, 0, 0)
    for before, after in (({}, known), (known, {}), ({}, {}), (two_counts, known), (known, two_counts),
                          (four_counts, known), (known, four_counts), (four_counts, four_counts)):
        used = runner_common.tokens_between(before, after)
        assert used == dict.fromkeys(runner_common.PRICED)
        assert runner_common.cost("gpt-5.6-luna", used) is None
    assert runner_common.calls_between({}, known) is None
    assert runner_common.total_cost([{"cost_usd": 0.1}, {"cost_usd": None}]) is None
    assert runner_common.total_cost([{"cost_usd": 0.1}, {"cost_usd": 0.25}]) == 0.35
    assert runner_common.total_cost([{"cost_usd_est": 0.1}], "cost_usd_est") == 0.1
    assert runner_common.usd(None) == "n/a" and runner_common.usd(0.12345) == "0.1235"


def test_a_query_with_an_answer_of_unknown_tokens_has_no_cost(capsys):
    """The proxy could not read the usage of an answer it returned (a stream cut short, a body with none): its
    tokens are in none of the four counts, so the query's cost is not known. It is not the cost of the rest."""
    before = counted(5000, 100, 2000, 300, no_usage=1)
    after = counted(5000 + 1047, 100, 2000 + 1044, 300 + 37, no_usage=3)
    used = runner_common.tokens_between(before, after)
    assert used == dict.fromkeys(runner_common.PRICED) and runner_common.cost("gpt-5.6-luna", used) is None
    assert "2 answer(s) came back without a usage" in capsys.readouterr().err
    # the count is the proxy's since it started: only its change over the query matters
    assert runner_common.cost("gpt-5.6-luna", runner_common.tokens_between(after, after)) == 0.0
    assert capsys.readouterr().err == ""


def test_a_cost_that_is_not_known_is_never_formatted_as_a_number():
    """A runner's log line shows a cost through runner_common.usd (or the Sema runners' own usd): a format of
    the number itself stops the run on the first query whose cost is not known."""
    for path in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*", "*.py"))):
        text = source(path)
        if os.path.basename(path).startswith("test_") or not ("runner_common.cost(" in text or "priced_tokens" in text
                                                                 or "meter.snapshot()" in text):
            continue
        assert not re.search(r"cost_usd(_est)?'\]:\.\d+f", text), f"{path} formats a cost that can be None"


def test_a_model_without_a_price_is_not_priced():
    why = raises_exit(lambda: runner_common.token_prices("a-model-nobody-listed"))
    assert why and "a-model-nobody-listed" in why and "nothing run" in why


def test_no_runner_keeps_a_price_of_its_own():
    """A system priced from its tokens is priced by runner_common.cost: a number written into one runner is how
    two systems came to count the same model at two prices. The module that prices also checks, when it is
    loaded, that the model has a listed price."""
    priced = []
    for path in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*", "*.py"))):
        name, text = os.path.basename(path), source(path)
        if name.startswith("test_") or name in ("runner_common.py", "swanbench_meter.py"):
            continue
        assert not re.search(r"\bP_(IN|OUT)\b", text), f"{path} keeps a token price of its own"
        assert not re.search(r"/\s*1e6\s*\*", text), f"{path} prices tokens itself"
        if "runner_common.cost(" in text:
            priced.append(os.path.relpath(path, HERE))
            assert "runner_common.reading(" in text and "runner_common.tokens_between(" in text, path
            if name != "palimpzest_agentbench.py":                            # it loads palimpzest_common, which checks
                assert re.search(r"^runner_common\.token_prices\(MODEL\)", text, re.M), path
    assert priced == ["AGENTBENCH/blendsql_agentbench.py", "AGENTBENCH/palimpzest_agentbench.py",
                      "AGENTBENCH/plop_agentbench.py", "MOVIE/plop_movie.py", "blendsql_common.py",
                      "palimpzest_common.py"], priced


# ---- one configuration per results file ----

def test_a_results_file_takes_only_its_own_configuration():
    config = {"model": "model-a", "concurrency": "20"}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "results.json")
        assert runner_common.saved_queries(path, config) == {}                    # no file yet
        with open(path, "w") as f:
            f.write("{ not json")
        assert runner_common.saved_queries(path, config) == {}                    # an unreadable file is no file
        saved = {**config, "updated": "then", "per_query": {"q1": {"quality": 1.0}}, "total": {}}
        with open(path, "w") as f:
            json.dump(saved, f)
        assert runner_common.saved_queries(path, config) == {"q1": {"quality": 1.0}}
        assert runner_common.saved_queries(path, dict(reversed(list(config.items())))) == {"q1": {"quality": 1.0}}
        why = raises_exit(lambda: runner_common.saved_queries(path, {**config, "model": "model-b"}))
        assert why and "model-a" in why and "model-b" in why and "nothing run" in why and path in why
        why = raises_exit(lambda: runner_common.saved_queries(path, {**config, "concurrency": 20}))
        assert why and "concurrency" in why                                       # "20" is not 20: as recorded
        why = raises_exit(lambda: runner_common.saved_queries(path, {**config, "mode": "none"}))
        assert why and "does not record its mode" in why
        with open(path) as f:
            assert json.load(f) == saved                                          # a refusal writes nothing
        with open(path, "w") as f:
            json.dump({"model": "model-b", "per_query": {}}, f)
        assert runner_common.saved_queries(path, config) == {}                    # a file with no query takes any run


def test_every_runner_checks_the_file_before_it_adds_to_it():
    """Every script that runs a suite's queries and adds them to a results file starts from
    runner_common.saved_queries (Sema's runners from sema_common's own check), before its first query."""
    runners = []
    for suite in SUITES:
        pattern = r"^\w+_agentbench\.py$" if suite == "AGENTBENCH" else rf"^\w+_{suite.lower()}\.py$"
        for name in sorted(os.listdir(os.path.join(HERE, suite))):
            if re.match(pattern, name) and not name.startswith("test_") and name not in NOT_RUNNERS:
                runners.append(os.path.join(suite, name))
    assert len(runners) == 20, runners
    for runner in runners:
        text = source(os.path.join(HERE, runner))
        if os.path.basename(runner).startswith("sema_"):
            assert "S.incompatible(" in text, runner
            continue
        if os.path.basename(runner).startswith("blendsql_") and "AGENTBENCH" not in runner:
            assert "B.run_suite(" in text, runner                 # blendsql_common.run_suite does the work
            text = source(os.path.join(HERE, "blendsql_common.py"))
        check = text.find("runner_common.saved_queries(")
        assert check >= 0, f"{runner} adds to its results file without checking whose results it holds"
        first_query = re.search(r"^\s+for name in which", text, re.M)
        assert first_query and check < first_query.start(), runner


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("ok", name)
