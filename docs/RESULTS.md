# Benchmark results

SWAN AISQL compared with LOTUS, BlendSQL, Palimpzest, PLOP ([Morrila](https://github.com/DMoRanSky/Morrila), the
authors' DuckDB fork) and Sema ([BITQiKangK/Sema](https://github.com/BITQiKangK/Sema), the authors' DuckDB fork)
on SemBench (MOVIE / ECOMM / MMQA), on the 30-query hybrid bench of the PLOP paper, and on
[SWAN 2.0](https://github.com/ZhaoFuheng/SWANBench).

Every system runs with `gpt-5.6-luna`, 20 requests in flight, every call through a cache proxy that records
the answer, its latency and its cost. The *SWAN-AISQL (Jev)* rows are the one exception: the same engine under
[`SET ai_typesafe`](SETTINGS.md), where TypeSafe's Jev answers the text filters and classifications (on MOVIE
also the bounded scores) and `gpt-5.6-luna` the rest ([per query](../aisql-bench/typesafe_comparison_20261120.md)).
Quality is each benchmark's own metric; calls are model requests; cost is
the provider's price for them; latency is wall-clock over the suite's queries run one after the other. Every
cell is the mean ± standard deviation of three replays of the recorded calls on one machine (a MacBook Air M5,
November–December 2026), the proxy returning each recorded answer after its recorded response time, with no provider
reachable. Across the three replays, cost varied by less than $0.01 and quality not at all, except where shown. The
protocol behind each table, and how to rerun every system, is in [aisql-bench/README.md](../aisql-bench/README.md).

**SemBench MOVIE** (text sentiment over reviews, 10 queries)

| | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.780 | 201,344 ± 0 | $14.45 | 10,531 ± 7 s |
| BlendSQL 0.1.27 | 0.736 ± 0.026† | 18,704 ± 20 | $1.44 | 1,157 ± 1 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.752 ± 0.010† | 68,456 ± 0 | $17.88 | 4,760 ± 2 s |
| PLOP-DP | 0.690 ± 0.015† | 19,202 ± 15 | $1.70 | 1,637 ± 5 s |
| Sema | 0.751 | 77,888 ± 0 | $4.46 | 3,181 ± 6 s |
| **SWAN-AISQL** | **0.818** | 18,760 ± 0 | $2.24 | 1,482 ± 1 s |
| SWAN-AISQL (Jev) | 0.795 | 18,798 ± 0 | $0.39 | 455 ± 2 s |

†On MOVIE's unordered LIMIT queries these systems return whichever rows arrive first, so their quality varies
between replays.

**SemBench ECOMM** (14 queries over fashion product listings with photos) and **MMQA** (11 queries over
tables that mix text and images). BlendSQL, PLOP and Sema take no images.

| ECOMM | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.639 | 17,805 ± 1 | $6.41 | 1,554 ± 10 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.739 | 18,194 ± 0 | $16.74 | 1,396 ± 0 s |
| **SWAN-AISQL** | **0.832** | 15,746 ± 0 | $6.74 | 1,219 ± 2 s |
| SWAN-AISQL (Jev) | 0.814 | 15,732 ± 0 | $5.77 | 828 ± 1 s |

| MMQA | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.679 | 18,922 ± 0 | $2.51 | 1,359 ± 3 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.687 | 46,343 ± 0 | $13.79 | 3,231 ± 3 s |
| **SWAN-AISQL** | 0.648 | 16,540 ± 0 | $2.41 | 1,259 ± 1 s |
| SWAN-AISQL (Jev) | 0.599 | 14,140 ± 0 | $1.93 | 1,003 ± 1 s |

**Hybrid bench** (the 30 agent_bench queries of the PLOP paper, from the authors' public fork
[Morrila](https://github.com/DMoRanSky/Morrila): relational plans with semantic operators)

| | macro-F1 | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.632* | 25,741 ± 0 | $2.90 | 1,788 ± 4 s |
| BlendSQL 0.1.27 | 0.714* | 25,441 ± 0 | $2.91 | 1,955 ± 5 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.735* | 25,777 ± 0 | $6.82 | 2,037 ± 3 s |
| PLOP-DP | 1.000 | 13,327 ± 0 | $0.50 | 903 ± 0 s |
| Sema | 0.672* | 245,857 ± 0 | $20.40 | 13,009 ± 36 s |
| **SWAN-AISQL** | **1.000** | **10,996 ± 1** | **$0.28** | **730 ± 0 s** |

SWAN and PLOP consume the same recorded verdict per shared prompt, so both match the ground truth (PLOP's
un-rewritten execution) by construction; *the other systems' verdicts are independent samples, so their
quality also measures verdict variance, while their calls, cost and latency are comparable.

**SWAN 2.0** (120 questions over four BIRD databases scaled to ~10k rows; one AISQL query per question that
every system plans itself)

| | quality | calls | cost | latency |
|---|---|---|---|---|
| LOTUS 1.2.4 | 0.752 | 69,204 ± 0 | $4.04 | 3,998 ± 2 s |
| BlendSQL 0.1.27 | 0.761 | 59,620 ± 0 | $4.95 | 4,950 ± 3 s |
| Palimpzest 1.5.3 (Abacus optimizer) | 0.778 | 70,925 ± 0 | $9.81 | 5,181 ± 9 s |
| PLOP-DP | 0.698 ± 0.001 | 25,635 ± 3 | $1.11 | 10,179 ± 2 s |
| Sema | 0.757 | 57,005 ± 0 | $3.05 | 3,246 ± 13 s |
| **SWAN-AISQL** | 0.777 | **18,549 ± 13** | **$1.99** | **1,658 ± 2 s** |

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
