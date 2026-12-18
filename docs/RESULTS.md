# Benchmark results

SWAN AISQL compared with LOTUS, BlendSQL, Palimpzest, PLOP ([Morrila](https://github.com/DMoRanSky/Morrila), the
authors' DuckDB fork) and Sema ([BITQiKangK/Sema](https://github.com/BITQiKangK/Sema), the authors' DuckDB fork)
on SemBench (MOVIE / ECOMM / MMQA), on the 30-query hybrid bench of the PLOP paper, and on
[SWAN 2.0](https://github.com/ZhaoFuheng/SWANBench).

Every system runs with `gpt-5.6-luna`, 20 requests in flight, every call through a cache proxy that records
the answer, its latency and its cost. Every system's prompts are sent as that system writes them (BlendSQL's and
Palimpzest's carry one built-in worked example). The *SWAN-AISQL (Jev)*
rows are the one exception to the model: the same engine under
[`SET ai_typesafe`](SETTINGS.md), where TypeSafe's Jev answers the text filters and classifications (on MOVIE
also the bounded scores) and `gpt-5.6-luna` the rest ([per query](../aisql-bench/typesafe_comparison_20261120.md)).
Quality is each benchmark's own metric; calls are model requests; cost is
the provider's list price for their tokens (input, cached input, cache writes and output); latency is wall-clock over the suite's queries run one after the other. For every
system the clock of a query starts when the system is handed the query, with its data loaded and its client built,
and stops when the last row is delivered. Every
cell is the mean ± standard deviation of three replays of the recorded calls on one machine (a MacBook Air M5,
December 2026), the proxy returning each recorded answer after its recorded response time, with no provider
reachable. Across the three replays, cost varied by less than $0.01 and quality not at all, except where shown. The
protocol behind each table, and how to rerun every system, is in [aisql-bench/README.md](../aisql-bench/README.md).

**SemBench MOVIE** (text sentiment over reviews, 10 queries)

| | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.780 | 201,344 ± 1 | $14.45 | 10,544 ± 17 s |
| BlendSQL 0.1.30 | 0.719 ± 0.000† | 18,803 ± 1 | $1.50 | 947 ± 0 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.756 ± 0.018† | 68,456 ± 0 | $12.82 | 4,760 ± 2 s |
| PLOP-DP | 0.732 ± 0.027† | 19,199 ± 4 | $1.15 | 1,638 ± 13 s |
| Sema | 0.751 | 77,888 ± 0 | $4.46 | 3,179 ± 0 s |
| **SWAN-AISQL** | **0.818** | 18,760 ± 0 | $2.24 | 1,481 ± 0 s |
| SWAN-AISQL (Jev) | 0.795 | 18,798 ± 1 | $0.39 | 456 ± 1 s |

†On MOVIE's unordered LIMIT queries these systems return whichever rows arrive first, so their quality varies
between replays.

**SemBench ECOMM** (14 queries over fashion product listings with photos) and **MMQA** (11 queries over
tables that mix text and images). PLOP and Sema take no images. On the three SemBench suites BlendSQL runs the
queries its authors published ([source](../aisql-bench/MOVIE/blendsql_queries/SOURCE.md)).

| ECOMM | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.639 | 17,804 ± 1 | $6.41 | 1,562 ± 8 s |
| BlendSQL 0.1.30 | 0.773 | 14,116 ± 0 | $5.76 | 980 ± 1 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.739 | 18,194 ± 0 | $13.40 | 1,381 ± 7 s |
| **SWAN-AISQL** | **0.832** | 15,746 ± 0 | $6.74 | 1,218 ± 1 s |
| SWAN-AISQL (Jev) | 0.814 | 15,732 ± 0 | $5.77 | 828 ± 0 s |

On ECOMM, BlendSQL's Q12 and Q14 name the table of each column they pass to the model: BlendSQL 0.1.30 does not
parse the two files as their authors wrote them ([source](../aisql-bench/ECOMM/blendsql_queries/SOURCE.md)).

| MMQA | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.679 | 18,922 ± 0 | $2.51 | 1,368 ± 4 s |
| BlendSQL 0.1.30 | 0.688 | 30,554 ± 0 | $4.09 | 1,775 ± 0 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.687 | 46,343 ± 0 | $10.26 | 3,231 ± 1 s |
| **SWAN-AISQL** | 0.648 | 16,540 ± 0 | $2.41 | 1,259 ± 1 s |
| SWAN-AISQL (Jev) | 0.599 | 14,140 ± 0 | $1.93 | 1,003 ± 1 s |

**Hybrid bench** (the 30 agent_bench queries of the PLOP paper, from the authors' public fork
[Morrila](https://github.com/DMoRanSky/Morrila): relational plans with semantic operators)

| | macro-F1 | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.632* | 25,741 ± 0 | $2.90 | 1,786 ± 1 s |
| BlendSQL 0.1.30 | 0.691* | 25,454 ± 0 | $3.86 | 2,076 ± 14 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.735* | 25,777 ± 0 | $4.79 | 2,032 ± 1 s |
| PLOP-DP | 1.000 | 13,328 ± 1 | $0.36 | 888 ± 1 s |
| Sema | 0.672* | 245,857 ± 0 | $20.40 | 12,999 ± 33 s |
| **SWAN-AISQL** | **1.000** | **10,996 ± 1** | **$0.28** | **729 ± 1 s** |

SWAN and PLOP consume the same recorded verdict per shared prompt, so both match the ground truth (PLOP's
un-rewritten execution) by construction; *the other systems' verdicts are independent samples, so their
quality also measures verdict variance, while their calls, cost and latency are comparable.

**SWAN 2.0** (120 questions over four BIRD databases scaled to ~10k rows; one AISQL query per question that
every system plans itself)

| | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.752 | 69,204 ± 0 | $4.04 | 3,997 ± 6 s |
| BlendSQL 0.1.30 | 0.773 | 30,723 ± 0 | $2.59 | 2,077 ± 2 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.778 | 70,925 ± 0 | $9.81 | 5,166 ± 4 s |
| PLOP-DP | 0.697 ± 0.000 | 25,636 ± 7 | $1.11 | 10,179 ± 4 s |
| Sema | 0.757 | 57,005 ± 0 | $3.05 | 3,243 ± 9 s |
| **SWAN-AISQL** | 0.777 | **18,551 ± 12** | **$1.99** | **1,654 ± 2 s** |

Quality is at parity among LOTUS, BlendSQL, Palimpzest, Sema and SWAN (the model's verdicts bound it); calls, cost
and latency are the separation.

**Reproducing the tables.** The recorded answers of every system on every benchmark live in one store,
`serve/.llm_cache.duckdb` (2.7 M recorded calls, 5.0 GB), which the cache proxy serves to any of them, so a
replay reproduces a table at zero cost and needs no key. The store is published on Zenodo
([10.5281/zenodo.23112764](https://doi.org/10.5281/zenodo.23112764); the DOI resolves to the latest version, which
is the one behind the tables above); `serve/fetch_cache.sh` downloads, checks and unpacks it (1.1 GB download). The
other systems' residual run-to-run differences (random comparison order in LOTUS's ranking operators, result assembly
in BlendSQL and Palimpzest, which rows an unordered LIMIT keeps in BlendSQL, Palimpzest and PLOP) are theirs,
not the cache's.
