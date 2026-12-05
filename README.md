# SWAN AISQL

SWAN AISQL introduces the `ai_filter / ai_classify / ai_score / ai_complete / ai_agg / ai_embed / ai_image`
semantic operators to DuckDB, with an optimizer and executor built around **factorized ("two-currency")
execution**: every LLM call runs once per *distinct* input, joins over AI predicates evaluate the distinct
*pair domain* without materializing the cross product, and learned predicate ordering, Yannakakis semi-join
reduction and LIMIT early-stop minimize calls. It is benchmarked against LOTUS, BlendSQL, Palimpzest,
PLOP ([Morrila](https://github.com/DMoRanSky/Morrila), the authors' DuckDB fork) and Sema
([BITQiKangK/Sema](https://github.com/BITQiKangK/Sema), the authors' DuckDB fork) on SemBench
(MOVIE / ECOMM / MMQA), on the 30-query hybrid bench of the PLOP paper, and on
[SWAN 2.0](https://github.com/ZhaoFuheng/SWANBench). The design is in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```sh
pip install "swan-aisql[embed]"        # the extension, the DuckDB it runs in, and the local embeddings server
export OPENAI_API_KEY=sk-...
```

```python
import swan_aisql

con = swan_aisql.connect()             # OpenAI directly, model gpt-5.6-luna; any DuckDB connection otherwise
con.sql("""
    CREATE TABLE reviews AS SELECT * FROM (VALUES
        ('A. Lane',  'A tender, funny film that earns every one of its tears.'),
        ('B. Ruiz',  'Two hours I will not get back; the plot collapses by the second act.'),
        ('C. Okafor', 'Gorgeous to look at, and the lead performance is the best of the year.'),
        ('D. Meyer', 'Competent but forgettable, the kind of sequel nobody asked for.')
    ) v(critic, review)
""")
con.sql("""
    SELECT critic, review
    FROM reviews
    WHERE ai_filter('Is this movie review clearly positive? Review: ' || review)
""").show()                            # the two positive reviews, one model call per row
con.sql("SELECT llm_calls, cache_hits FROM ai_usage()").show()
```

`connect()` returns an ordinary DuckDB connection with the AI functions loaded. The notebook
[python/examples/swan2_formula_1.ipynb](python/examples/swan2_formula_1.ipynb) does this on a SWAN 2.0 benchmark
database: five of its questions, each with the model calls it cost, and a LIMIT push-down comparison.
[python/README.md](python/README.md) has the package details (endpoints, settings, the embeddings server).

## Benchmark results

How SWAN AISQL compares with LOTUS, BlendSQL, Palimpzest, PLOP and Sema on each benchmark (quality, model calls,
cost and latency) is in [docs/RESULTS.md](docs/RESULTS.md), with the protocol behind the numbers and how to replay
every table from the published recordings without a key.

## Build

```sh
git clone --recurse-submodules https://github.com/ZhaoFuheng/SWAN-AISQL
cd SWAN-AISQL
GEN=ninja make reldebug        # or: make release / make debug   (~25 min, builds DuckDB too)
make test_reldebug             # the sqllogictests, on an in-process mock LLM: no network, no key
```

This builds `build/reldebug/duckdb`, a CLI with the extension linked in, the loadable
`aisql.duckdb_extension`, and the test runner, against the DuckDB v2.0.0 LTS the `duckdb/` submodule is pinned
to. TLS, the version string the PyPI wheel requires, packaging and the code-quality checks are in
[docs/GUIDE.md](docs/GUIDE.md).

## Using it

`ai_filter(prompt) → BOOLEAN`, `ai_classify(input, [labels]) → VARCHAR`, `ai_score(input, rubric[, lo, hi])`,
`ai_complete(prompt[, json_schema]) → VARCHAR`, `ai_agg(list, instruction)` (the list as given, repeats
included), `ai_embed(text)`, and `ai_image(path)`
to put an image into a prompt. Prompts are ordinary SQL string expressions, so any column can be concatenated
in; every answer but `ai_complete`'s is structured output. Keys, the local serving stack (cache proxy, litellm,
embedding server), a first query from the CLI, how to write a filter prompt and what a `NULL` answer means are in
[docs/GUIDE.md](docs/GUIDE.md). Everything is a DuckDB setting, per connection, with every optimizer stage
switchable for parity runs: [docs/SETTINGS.md](docs/SETTINGS.md) lists them all.

## Acknowledgements

- The hybrid benchmark and the Morrila fork are the work of the PLOP authors — Qiuyang Mang,
  Yufan Xiang, Hangrui Zhou, Runyuan He, Jiaxiang Yu, Hanchen Li, Aditya Parameswaran and Alvin Cheung,
  *PLOP: Cost-Based Placement of Semantic Operators in Hybrid Query Plans* (arXiv:2604.09944, 2026),
  who shared the queries with us before releasing them. Thank you for making the comparison possible.
- SemBench's MOVIE / ECOMM / MMQA suites and its official LOTUS runners are used as published; the
  LOTUS baselines run on [LOTUS](https://github.com/lotus-data/lotus) unmodified.
