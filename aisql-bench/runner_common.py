"""Two rules every runner in this folder follows: one price list per model, and one configuration per results file.

Prices. BlendSQL, PLOP and Palimpzest report no cost of their own, so their runners price a query from the tokens
of the answers the cache proxy returned while it ran: the proxy counts them by price class (`reading`), and
`cost(model, tokens)` prices the four classes (input, cached input, cache write, output) at the provider's list
prices, the figures the SWAN 2.0 meter uses (swanbench_meter.py) and the ones behind the cost header the other
systems' costs come from. Every system's cost of the same model is so counted at the same prices. A model with no
listed price stops the run before it starts: a cost at another model's price would be a wrong number. The proxy's
counters are per proxy, not per client: such a runner needs the proxy to itself. An answer whose usage the proxy
could not read is in none of the token counts; the proxy counts such answers apart, and a query that got one has
no cost: part of what it used is not known.

Results files. A runner called with some of a suite's queries adds them to the suite's results file and leaves
the other queries in it as they are. `saved_queries(path, config)` is what such a run starts from. It stops the
run, before any query, when the file holds queries recorded under another configuration (model, concurrency and
whatever else the runner records about a run): the file would otherwise name this run's configuration over the
earlier run's results.
"""
import json
import sys
import time
import urllib.request

#: USD per 1M tokens (input, cached input, cache write, output): the provider's list prices, as in swanbench_meter.PRICES
TOKEN_PRICES = {"gpt-5.6-luna": (0.20, 0.02, 0.25, 1.20)}

#: the token counts a cost is computed from, under the names of the cache proxy's /cache/stats; cached and
#: cache-write tokens are part of the prompt tokens
PRICED = ("prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens")

#: the proxy's count of the answers it returned whose usage it could not read: their tokens are in no count
UNCOUNTED = "no_usage"


def token_prices(model):
    """USD per 1M (input, cached input, cache write, output) tokens of `model`."""
    prices = TOKEN_PRICES.get(model.split("/")[-1])
    if prices is None:
        raise SystemExit(f"no token price is listed for the model {model} (aisql-bench/runner_common.py), "
                         "so its cost cannot be computed: nothing run")
    return prices


def reading(proxy, wait=120.0):
    """One reading of the counters of the cache proxy at `proxy` (its /cache/stats): hits, misses and the tokens
    of the answers it has returned, by price class. It is taken once no request is in flight there: an answer a
    system no longer waited for (a query that had its LIMIT) is still returned and counted, after the query
    ended, and belongs to that query. After `wait` seconds the reading is taken as it is. {} when nothing
    answers."""
    deadline = time.monotonic() + wait
    while True:
        try:
            with urllib.request.urlopen(proxy.rstrip("/") + "/cache/stats", timeout=20) as r:
                stats = json.load(r)
        except Exception:  # noqa: BLE001 -- not a cache proxy: nothing is known
            return {}
        if not isinstance(stats, dict):
            return {}
        if not stats.get("in_flight") or time.monotonic() >= deadline:
            return stats
        time.sleep(0.2)


def tokens_between(before, after):
    """The tokens returned between two readings, by price class. Every count is None when they are not known:
    a reading lacks one of the four counts or the count of answers without a usage (another endpoint, or a proxy
    that does not keep them), or an answer returned between the two readings had no usage the proxy could read,
    so that its tokens are in none of the counts."""
    if any(name not in reading for reading in (before, after) for name in PRICED + (UNCOUNTED,)):
        return dict.fromkeys(PRICED)
    uncounted = int(after[UNCOUNTED]) - int(before[UNCOUNTED])
    if uncounted:
        print(f"no cost: {uncounted} answer(s) came back without a usage, their tokens are not known", file=sys.stderr)
        return dict.fromkeys(PRICED)
    return {name: int(after[name]) - int(before[name]) for name in PRICED}


def calls_between(before, after, name="misses"):
    """The difference of one of the proxy's request counts (`misses`: the requests it sent on to the provider)
    between two readings, or None when a reading lacks it."""
    if name not in before or name not in after:
        return None
    return int(after[name]) - int(before[name])


def cost(model, tokens):
    """USD of `tokens` (a `tokens_between`) at the list prices of `model`, or None when the counts are not known."""
    if any(tokens.get(name) is None for name in PRICED):
        return None
    p_in, p_cached, p_write, p_out = token_prices(model)
    cached, written = tokens["cached_tokens"], tokens["cache_write_tokens"]
    return round(((tokens["prompt_tokens"] - cached - written) * p_in + cached * p_cached + written * p_write
                  + tokens["completion_tokens"] * p_out) / 1e6, 5)


def total_cost(records, key="cost_usd"):
    """The sum of the queries' costs, or None when one of them is not known."""
    costs = [r.get(key) for r in records]
    return None if any(c is None for c in costs) else round(sum(costs), 4)


def usd(amount):
    """`amount` for a log line."""
    return "n/a" if amount is None else f"{amount:.4f}"


def other_configuration(saved, config):
    """Why the results file `saved` cannot take queries run under `config`, or None. Every part of `config` must
    be recorded in the file and equal; a file with no query yet takes any run."""
    if not saved.get("per_query"):
        return None
    for key, now in config.items():
        if key not in saved:
            return f"it does not record its {key}"
        if saved[key] != now:
            return f"its {key} is {saved[key]}, this run's is {now}"
    return None


def saved_queries(path, config):
    """The queries the results file at `path` holds, for a run under `config` to add its own to; {} when there
    is no such file or it cannot be read. Ends the run when the file belongs to another configuration."""
    try:
        with open(path) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return {}
    why = other_configuration(saved, config)
    if why:
        raise SystemExit(f"{path} holds the results of another configuration ({why}): nothing run. "
                         "Write this run under another tag, or move that file away.")
    return saved.get("per_query", {})
